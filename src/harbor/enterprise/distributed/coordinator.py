"""Distributed coordinator for orchestrating trial execution across worker nodes.

The DistributedCoordinator manages the lifecycle of worker nodes, accepts trial
submissions, and delegates execution to available workers via the configured
scheduling strategy.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from harbor.enterprise.distributed.worker import WorkerNode

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration models
# ---------------------------------------------------------------------------


class RetryPolicy(BaseModel):
    """Retry policy for failed trial executions."""

    max_retries: int = 3
    backoff_base: float = 2.0
    max_backoff_sec: float = 60.0

    def delay_for_attempt(self, attempt: int) -> float:
        """Return the backoff delay in seconds for the given attempt number."""
        delay = min(self.backoff_base**attempt, self.max_backoff_sec)
        return delay


class DistributedConfig(BaseModel):
    """Configuration for the distributed coordinator."""

    coordinator_host: str = "localhost"
    coordinator_port: int = 8765
    heartbeat_interval_sec: float = 30.0
    max_workers: int = 100
    task_queue_size: int = 10000
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)


# ---------------------------------------------------------------------------
# Status models
# ---------------------------------------------------------------------------


class TrialStatus(BaseModel):
    """Status of a submitted trial execution."""

    job_id: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    worker_id: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: dict | None = None
    error: str | None = None

    @property
    def is_terminal(self) -> bool:
        """Return True if the trial has reached a terminal state."""
        return self.status in ("completed", "failed", "cancelled")


class ClusterStatus(BaseModel):
    """Aggregate health snapshot of the worker cluster."""

    total_workers: int = 0
    active_workers: int = 0
    queued_trials: int = 0
    running_trials: int = 0
    completed_trials: int = 0
    failed_trials: int = 0
    total_gpu_memory_mb: int = 0
    available_gpu_memory_mb: int = 0


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------


class DistributedCoordinator:
    """Coordinates trial execution across a pool of distributed worker nodes.

    The coordinator maintains a registry of connected workers, accepts trial
    submissions into an internal queue, and dispatches them to workers chosen
    by the configured :class:`TaskScheduler`.

    Parameters
    ----------
    config:
        The distributed configuration governing host, port, heartbeat
        intervals, queue sizes, and retry policy.
    """

    def __init__(self, config: DistributedConfig) -> None:
        self.config = config

        # Worker registry: worker_id -> WorkerNode
        self._workers: dict[str, WorkerNode] = {}

        # Trial tracking: job_id -> TrialStatus
        self._trials: dict[str, TrialStatus] = {}

        # Internal async queue for pending trial configs
        self._task_queue: asyncio.Queue[tuple[str, object]] | None = None

        # Counters for terminal states
        self._completed_count: int = 0
        self._failed_count: int = 0

        # Lifecycle flag
        self._running: bool = False

        # Background dispatcher task
        self._dispatcher_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the coordinator and initialise the worker registry.

        Creates the internal task queue and launches the background
        dispatcher loop that pulls queued trials and assigns them to
        available workers.
        """
        if self._running:
            logger.warning("Coordinator is already running")
            return

        self._task_queue = asyncio.Queue(maxsize=self.config.task_queue_size)
        self._workers.clear()
        self._trials.clear()
        self._completed_count = 0
        self._failed_count = 0
        self._running = True

        self._dispatcher_task = asyncio.create_task(self._dispatch_loop())

        logger.info(
            "DistributedCoordinator started on %s:%d",
            self.config.coordinator_host,
            self.config.coordinator_port,
        )

    async def stop(self) -> None:
        """Gracefully stop all workers and shut down the coordinator.

        Cancels any in-flight dispatching, requests each registered worker
        to disconnect, and resets internal state.
        """
        if not self._running:
            return

        self._running = False

        # Cancel the dispatcher loop
        if self._dispatcher_task is not None:
            self._dispatcher_task.cancel()
            try:
                await self._dispatcher_task
            except asyncio.CancelledError:
                pass
            self._dispatcher_task = None

        # Notify workers (best-effort)
        worker_ids = list(self._workers.keys())
        for wid in worker_ids:
            try:
                await self.unregister_worker(wid)
            except Exception:
                logger.exception("Error unregistering worker %s during shutdown", wid)

        logger.info("DistributedCoordinator stopped")

    # ------------------------------------------------------------------
    # Worker management
    # ------------------------------------------------------------------

    async def register_worker(self, worker: WorkerNode) -> str:
        """Register a worker node with the coordinator.

        Parameters
        ----------
        worker:
            The :class:`WorkerNode` instance to register.

        Returns
        -------
        str
            The unique ``worker_id`` assigned to (or already held by) the
            worker.

        Raises
        ------
        RuntimeError
            If the cluster has already reached the maximum number of
            workers defined in :pyattr:`DistributedConfig.max_workers`.
        """
        if len(self._workers) >= self.config.max_workers:
            raise RuntimeError(
                f"Maximum worker count ({self.config.max_workers}) reached"
            )

        worker_id = worker.worker_id or str(uuid.uuid4())
        worker.worker_id = worker_id
        self._workers[worker_id] = worker

        logger.info(
            "Worker registered: %s (%s:%d)", worker_id, worker.host, worker.port
        )
        return worker_id

    async def unregister_worker(self, worker_id: str) -> None:
        """Remove a worker from the registry.

        Any trials that were running on the worker are marked as
        ``queued`` so they can be rescheduled.

        Parameters
        ----------
        worker_id:
            The identifier of the worker to remove.
        """
        worker = self._workers.pop(worker_id, None)
        if worker is None:
            logger.warning("Attempted to unregister unknown worker: %s", worker_id)
            return

        # Re-queue any trials that were running on this worker
        for trial_status in self._trials.values():
            if trial_status.worker_id == worker_id and trial_status.status == "running":
                trial_status.status = "queued"
                trial_status.worker_id = None
                logger.info(
                    "Trial %s re-queued after worker %s removal",
                    trial_status.job_id,
                    worker_id,
                )

        logger.info("Worker unregistered: %s", worker_id)

    # ------------------------------------------------------------------
    # Trial submission & querying
    # ------------------------------------------------------------------

    async def submit_trial(self, trial_config: "TrialConfig") -> str:  # noqa: F821
        """Submit a trial for execution.

        The trial is placed into the internal queue and will be picked up
        by the dispatcher loop once a suitable worker becomes available.

        Parameters
        ----------
        trial_config:
            A :class:`~harbor.models.trial.config.TrialConfig` describing
            the trial to execute.

        Returns
        -------
        str
            A unique ``job_id`` that can be used to query the trial status
            via :meth:`get_trial_status`.

        Raises
        ------
        RuntimeError
            If the coordinator is not running.
        """
        if not self._running or self._task_queue is None:
            raise RuntimeError("Coordinator is not running")

        job_id = str(uuid.uuid4())
        status = TrialStatus(job_id=job_id, status="queued")
        self._trials[job_id] = status

        await self._task_queue.put((job_id, trial_config))

        logger.info("Trial submitted: %s", job_id)
        return job_id

    async def get_trial_status(self, job_id: str) -> TrialStatus:
        """Return the current status of a submitted trial.

        Parameters
        ----------
        job_id:
            The identifier returned by :meth:`submit_trial`.

        Raises
        ------
        KeyError
            If no trial with the given ``job_id`` is known.
        """
        if job_id not in self._trials:
            raise KeyError(f"Unknown job_id: {job_id}")
        return self._trials[job_id]

    async def get_cluster_status(self) -> ClusterStatus:
        """Return an aggregate health snapshot of the cluster."""
        active = sum(
            1
            for w in self._workers.values()
            if w.status_label in ("idle", "busy")
        )

        queued = sum(
            1 for t in self._trials.values() if t.status == "queued"
        )
        running = sum(
            1 for t in self._trials.values() if t.status == "running"
        )

        total_gpu = sum(
            w.capabilities.gpu_memory_mb for w in self._workers.values()
        )
        available_gpu = sum(
            w.capabilities.gpu_memory_mb
            for w in self._workers.values()
            if w.status_label == "idle"
        )

        return ClusterStatus(
            total_workers=len(self._workers),
            active_workers=active,
            queued_trials=queued,
            running_trials=running,
            completed_trials=self._completed_count,
            failed_trials=self._failed_count,
            total_gpu_memory_mb=total_gpu,
            available_gpu_memory_mb=available_gpu,
        )

    # ------------------------------------------------------------------
    # Internal dispatcher
    # ------------------------------------------------------------------

    async def _dispatch_loop(self) -> None:
        """Background loop that dequeues trials and assigns them to workers."""
        from harbor.enterprise.distributed.scheduler import TaskScheduler

        scheduler = TaskScheduler(strategy="least_loaded")

        while self._running:
            if self._task_queue is None:
                break

            try:
                job_id, trial_config = await asyncio.wait_for(
                    self._task_queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

            workers = list(self._workers.values())
            selected = scheduler.schedule(trial_config, workers)

            if selected is None:
                # No suitable worker available -- re-queue
                await self._task_queue.put((job_id, trial_config))
                await asyncio.sleep(1.0)
                continue

            # Mark as running
            trial_status = self._trials[job_id]
            trial_status.status = "running"
            trial_status.worker_id = selected.worker_id
            trial_status.started_at = datetime.now(timezone.utc)

            # Fire-and-forget the execution (tracked via status updates)
            asyncio.create_task(
                self._execute_on_worker(job_id, trial_config, selected)
            )

    async def _execute_on_worker(
        self,
        job_id: str,
        trial_config: object,
        worker: "WorkerNode",
    ) -> None:
        """Execute a trial on the given worker with retry support."""
        trial_status = self._trials[job_id]
        retry_policy = self.config.retry_policy
        last_error: str | None = None

        for attempt in range(retry_policy.max_retries + 1):
            try:
                result = await worker.execute_trial(trial_config)
                trial_status.status = "completed"
                trial_status.result = result
                trial_status.finished_at = datetime.now(timezone.utc)
                self._completed_count += 1
                logger.info("Trial %s completed on worker %s", job_id, worker.worker_id)
                return
            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    "Trial %s attempt %d failed on worker %s: %s",
                    job_id,
                    attempt + 1,
                    worker.worker_id,
                    last_error,
                )
                if attempt < retry_policy.max_retries:
                    delay = retry_policy.delay_for_attempt(attempt)
                    await asyncio.sleep(delay)

        # Exhausted retries
        trial_status.status = "failed"
        trial_status.error = last_error
        trial_status.finished_at = datetime.now(timezone.utc)
        self._failed_count += 1
        logger.error("Trial %s failed after %d retries", job_id, retry_policy.max_retries)
