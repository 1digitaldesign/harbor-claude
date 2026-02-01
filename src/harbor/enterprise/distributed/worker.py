"""Worker node implementation for distributed trial execution.

Each :class:`WorkerNode` represents a single machine (or container) in the
cluster that can execute one or more trials concurrently.  Workers connect
to a :class:`~harbor.enterprise.distributed.coordinator.DistributedCoordinator`,
send periodic heartbeats, and report their resource availability.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Capability & status models
# ---------------------------------------------------------------------------


class WorkerCapabilities(BaseModel):
    """Hardware and software capabilities advertised by a worker node."""

    max_concurrent_trials: int = 1
    available_gpus: int = 0
    gpu_memory_mb: int = 0
    cpu_cores: int = 1
    memory_mb: int = 1024
    storage_mb: int = 10240
    supported_environments: list[str] = Field(default_factory=lambda: ["docker"])


class WorkerStatus(BaseModel):
    """Point-in-time status report for a worker node."""

    worker_id: str
    status: str = "idle"  # idle | busy | draining | offline
    current_trials: int = 0
    capabilities: WorkerCapabilities = Field(default_factory=WorkerCapabilities)
    last_heartbeat: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    uptime_sec: float = 0.0


# ---------------------------------------------------------------------------
# Worker node
# ---------------------------------------------------------------------------


class WorkerNode:
    """A single worker node that executes trials on behalf of the coordinator.

    Parameters
    ----------
    worker_id:
        Unique identifier for this worker.  If ``None``, an id will be
        assigned by the coordinator upon registration.
    host:
        Hostname or IP address of the worker.
    port:
        Port on which the worker listens.
    capabilities:
        Hardware and software capabilities of this node.
    """

    def __init__(
        self,
        worker_id: str | None = None,
        host: str = "localhost",
        port: int = 0,
        capabilities: WorkerCapabilities | None = None,
    ) -> None:
        self.worker_id: str | None = worker_id
        self.host = host
        self.port = port
        self.capabilities = capabilities or WorkerCapabilities()

        # Internal state
        self._current_trials: int = 0
        self._status: str = "idle"  # idle | busy | draining | offline
        self._coordinator_url: str | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._start_time: float = time.monotonic()
        self._last_heartbeat: datetime = datetime.now(timezone.utc)
        self._connected: bool = False

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def status_label(self) -> str:
        """Return the current status label for this worker."""
        return self._status

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    async def connect(self, coordinator_url: str) -> None:
        """Connect to the coordinator and begin sending heartbeats.

        Parameters
        ----------
        coordinator_url:
            URL of the coordinator (e.g. ``ws://coordinator:8765``).
        """
        self._coordinator_url = coordinator_url
        self._connected = True
        self._start_time = time.monotonic()
        self._status = "idle"

        logger.info(
            "Worker %s connected to coordinator at %s",
            self.worker_id,
            coordinator_url,
        )

    async def disconnect(self) -> None:
        """Disconnect from the coordinator and stop heartbeats."""
        self._connected = False
        self._status = "offline"

        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None

        logger.info("Worker %s disconnected", self.worker_id)

    # ------------------------------------------------------------------
    # Trial execution
    # ------------------------------------------------------------------

    async def execute_trial(self, trial_config: object) -> dict:
        """Execute a single trial and return the result.

        This method manages the worker's concurrency bookkeeping,
        delegates to the actual trial runner, and updates the worker
        status accordingly.

        Parameters
        ----------
        trial_config:
            A :class:`~harbor.models.trial.config.TrialConfig` (or
            compatible object) describing the trial to run.

        Returns
        -------
        dict
            A dictionary containing the trial result, including at
            minimum a ``reward`` key.

        Raises
        ------
        RuntimeError
            If the worker has reached its concurrency limit or is not in
            a state that accepts new work.
        """
        if self._status in ("draining", "offline"):
            raise RuntimeError(
                f"Worker {self.worker_id} is {self._status} and cannot accept trials"
            )

        if self._current_trials >= self.capabilities.max_concurrent_trials:
            raise RuntimeError(
                f"Worker {self.worker_id} has reached max concurrent trials "
                f"({self.capabilities.max_concurrent_trials})"
            )

        self._current_trials += 1
        self._update_status()

        try:
            result = await self._run_trial(trial_config)
            return result
        finally:
            self._current_trials -= 1
            self._update_status()

    async def _run_trial(self, trial_config: object) -> dict:
        """Internal hook for actually running a trial.

        Subclasses or test doubles can override this method.  The default
        implementation raises ``NotImplementedError`` because the real
        execution path depends on environment and agent setup that lives
        outside this module.

        Parameters
        ----------
        trial_config:
            The trial configuration to execute.

        Returns
        -------
        dict
            Trial execution result.
        """
        raise NotImplementedError(
            "WorkerNode._run_trial must be implemented by a subclass or "
            "overridden in tests"
        )

    # ------------------------------------------------------------------
    # Heartbeat
    # ------------------------------------------------------------------

    async def send_heartbeat(self) -> None:
        """Send a single heartbeat to the coordinator.

        In a full deployment this would transmit the current
        :class:`WorkerStatus` over the network.  The base implementation
        simply updates internal bookkeeping.
        """
        self._last_heartbeat = datetime.now(timezone.utc)
        logger.debug("Worker %s heartbeat sent", self.worker_id)

    async def _heartbeat_loop(self, interval_sec: float) -> None:
        """Continuously send heartbeats at the specified interval."""
        while self._connected:
            try:
                await self.send_heartbeat()
                await asyncio.sleep(interval_sec)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Heartbeat failed for worker %s", self.worker_id)
                await asyncio.sleep(interval_sec)

    def start_heartbeat(self, interval_sec: float = 30.0) -> None:
        """Launch the heartbeat loop as a background asyncio task.

        Parameters
        ----------
        interval_sec:
            Seconds between heartbeat transmissions.
        """
        if self._heartbeat_task is not None:
            return
        self._heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(interval_sec)
        )

    # ------------------------------------------------------------------
    # Status reporting
    # ------------------------------------------------------------------

    async def report_status(self) -> WorkerStatus:
        """Build and return the current status of this worker.

        Returns
        -------
        WorkerStatus
            A snapshot of the worker's health and resource utilisation.
        """
        uptime = time.monotonic() - self._start_time
        return WorkerStatus(
            worker_id=self.worker_id or "",
            status=self._status,
            current_trials=self._current_trials,
            capabilities=self.capabilities,
            last_heartbeat=self._last_heartbeat,
            uptime_sec=uptime,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_status(self) -> None:
        """Recalculate the worker status based on current trial count."""
        if self._status == "offline":
            return
        if self._status == "draining" and self._current_trials == 0:
            self._status = "offline"
        elif self._current_trials >= self.capabilities.max_concurrent_trials:
            self._status = "busy"
        elif self._current_trials > 0:
            self._status = "busy"
        else:
            self._status = "idle"

    def drain(self) -> None:
        """Signal the worker to stop accepting new trials.

        Already-running trials will be allowed to complete, after which
        the worker transitions to ``offline``.
        """
        self._status = "draining"
        logger.info("Worker %s is draining", self.worker_id)
