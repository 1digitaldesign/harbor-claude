"""Task scheduler for distributing trials across worker nodes.

Provides multiple scheduling strategies to map incoming trial execution
requests to the most appropriate :class:`~harbor.enterprise.distributed.worker.WorkerNode`
in the cluster.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from harbor.enterprise.distributed.worker import WorkerNode

logger = logging.getLogger(__name__)

# Valid strategy names
STRATEGIES = frozenset({"round_robin", "least_loaded", "gpu_affinity", "resource_fit"})


# ---------------------------------------------------------------------------
# Metrics model
# ---------------------------------------------------------------------------


class SchedulerMetrics(BaseModel):
    """Aggregate metrics tracking scheduler decisions over time."""

    total_scheduled: int = 0
    total_rejected: int = 0
    strategy_counts: dict[str, int] = Field(default_factory=dict)
    avg_queue_wait_sec: float = 0.0
    last_scheduled_at: datetime | None = None
    worker_assignment_counts: dict[str, int] = Field(default_factory=dict)

    def record_assignment(self, strategy: str, worker_id: str) -> None:
        """Record a successful scheduling assignment.

        Parameters
        ----------
        strategy:
            The strategy name that produced this assignment.
        worker_id:
            The worker that received the trial.
        """
        self.total_scheduled += 1
        self.strategy_counts[strategy] = self.strategy_counts.get(strategy, 0) + 1
        self.worker_assignment_counts[worker_id] = (
            self.worker_assignment_counts.get(worker_id, 0) + 1
        )
        self.last_scheduled_at = datetime.now(timezone.utc)

    def record_rejection(self) -> None:
        """Record a scheduling attempt that found no suitable worker."""
        self.total_rejected += 1


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class TaskScheduler:
    """Select the best worker for each incoming trial based on a configurable
    strategy.

    Parameters
    ----------
    strategy:
        One of ``"round_robin"``, ``"least_loaded"``, ``"gpu_affinity"``,
        or ``"resource_fit"``.

    Raises
    ------
    ValueError
        If *strategy* is not one of the recognised values.
    """

    def __init__(self, strategy: str = "least_loaded") -> None:
        if strategy not in STRATEGIES:
            raise ValueError(
                f"Unknown scheduling strategy {strategy!r}. "
                f"Choose from: {', '.join(sorted(STRATEGIES))}"
            )
        self.strategy = strategy
        self.metrics = SchedulerMetrics()

        # Round-robin index (only meaningful for the round_robin strategy)
        self._rr_index: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def schedule(
        self,
        trial_config: object,
        available_workers: list[WorkerNode],
    ) -> WorkerNode | None:
        """Select the best worker to execute *trial_config*.

        Parameters
        ----------
        trial_config:
            The trial configuration describing resource requirements.
            Typed as ``object`` to avoid a hard import on
            :class:`~harbor.models.trial.config.TrialConfig`; the
            scheduler inspects it duck-type style when needed.
        available_workers:
            Workers that are currently registered with the coordinator.

        Returns
        -------
        WorkerNode | None
            The chosen worker, or ``None`` if no worker can accept the
            trial right now.
        """
        # Filter to workers that can accept work
        eligible = [
            w
            for w in available_workers
            if w.status_label in ("idle", "busy")
            and w.capabilities.max_concurrent_trials > w._current_trials
        ]

        if not eligible:
            self.metrics.record_rejection()
            return None

        dispatch = {
            "round_robin": self._round_robin_schedule,
            "least_loaded": self._least_loaded_schedule,
            "gpu_affinity": self._gpu_affinity_schedule,
            "resource_fit": self._resource_fit_schedule,
        }

        handler = dispatch[self.strategy]

        # gpu_affinity and resource_fit need the trial_config
        if self.strategy in ("gpu_affinity", "resource_fit"):
            selected = handler(trial_config, eligible)
        else:
            selected = handler(eligible)

        if selected is not None:
            self.metrics.record_assignment(self.strategy, selected.worker_id or "")
            logger.debug(
                "Scheduled trial on worker %s via %s strategy",
                selected.worker_id,
                self.strategy,
            )
        else:
            self.metrics.record_rejection()

        return selected

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _round_robin_schedule(
        self, workers: list[WorkerNode]
    ) -> WorkerNode | None:
        """Simple round-robin assignment across eligible workers.

        Each call advances the internal index by one, wrapping around when
        the end of the list is reached.
        """
        if not workers:
            return None

        index = self._rr_index % len(workers)
        self._rr_index = index + 1
        return workers[index]

    def _least_loaded_schedule(
        self, workers: list[WorkerNode]
    ) -> WorkerNode | None:
        """Pick the worker with the fewest currently active trials.

        Among workers with equal load the one with higher total capacity
        is preferred, giving larger machines slightly more weight.
        """
        if not workers:
            return None

        return min(
            workers,
            key=lambda w: (
                w._current_trials,
                -w.capabilities.max_concurrent_trials,
            ),
        )

    def _gpu_affinity_schedule(
        self, trial_config: object, workers: list[WorkerNode]
    ) -> WorkerNode | None:
        """Match GPU requirements to workers that have sufficient GPU resources.

        If the trial configuration specifies GPU requirements (via
        ``environment.override_gpus``), only workers meeting that
        threshold are considered.  Among those, the worker with the most
        free GPU memory is selected.  If no GPU requirement is present,
        falls back to :meth:`_least_loaded_schedule`.
        """
        required_gpus = self._extract_gpu_requirement(trial_config)

        if required_gpus == 0:
            return self._least_loaded_schedule(workers)

        gpu_workers = [
            w for w in workers if w.capabilities.available_gpus >= required_gpus
        ]

        if not gpu_workers:
            return None

        # Prefer the worker with the most available GPU memory
        return max(gpu_workers, key=lambda w: w.capabilities.gpu_memory_mb)

    def _resource_fit_schedule(
        self, trial_config: object, workers: list[WorkerNode]
    ) -> WorkerNode | None:
        """Select the worker that best matches the trial's resource profile.

        A simple scoring heuristic ranks workers by how well their
        remaining capacity matches the trial's requirements in terms of
        CPUs, memory, GPUs, and storage.  The worker with the highest
        score wins.  This avoids both under- and over-provisioning.
        """
        required_cpus = self._extract_cpu_requirement(trial_config)
        required_memory_mb = self._extract_memory_requirement(trial_config)
        required_gpus = self._extract_gpu_requirement(trial_config)
        required_storage_mb = self._extract_storage_requirement(trial_config)

        best_worker: WorkerNode | None = None
        best_score: float = -1.0

        for worker in workers:
            cap = worker.capabilities

            # Basic feasibility check
            if cap.available_gpus < required_gpus:
                continue
            if cap.cpu_cores < required_cpus:
                continue
            if cap.memory_mb < required_memory_mb:
                continue
            if cap.storage_mb < required_storage_mb:
                continue

            # Score: prefer tighter fit (less wasted resources)
            score = 0.0
            if required_cpus > 0:
                score += required_cpus / cap.cpu_cores
            if required_memory_mb > 0:
                score += required_memory_mb / cap.memory_mb
            if required_gpus > 0 and cap.available_gpus > 0:
                score += required_gpus / cap.available_gpus
            if required_storage_mb > 0 and cap.storage_mb > 0:
                score += required_storage_mb / cap.storage_mb

            # Penalise workers that are already busy
            load_factor = (
                worker._current_trials / cap.max_concurrent_trials
                if cap.max_concurrent_trials > 0
                else 1.0
            )
            score *= 1.0 - (load_factor * 0.5)

            if score > best_score:
                best_score = score
                best_worker = worker

        return best_worker

    # ------------------------------------------------------------------
    # Requirement extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_gpu_requirement(trial_config: object) -> int:
        """Attempt to read GPU requirement from a TrialConfig-like object."""
        try:
            env = getattr(trial_config, "environment", None)
            if env is not None:
                gpus = getattr(env, "override_gpus", None)
                if gpus is not None:
                    return int(gpus)
        except (TypeError, ValueError):
            pass
        return 0

    @staticmethod
    def _extract_cpu_requirement(trial_config: object) -> int:
        """Attempt to read CPU requirement from a TrialConfig-like object."""
        try:
            env = getattr(trial_config, "environment", None)
            if env is not None:
                cpus = getattr(env, "override_cpus", None)
                if cpus is not None:
                    return int(cpus)
        except (TypeError, ValueError):
            pass
        return 0

    @staticmethod
    def _extract_memory_requirement(trial_config: object) -> int:
        """Attempt to read memory requirement from a TrialConfig-like object."""
        try:
            env = getattr(trial_config, "environment", None)
            if env is not None:
                mem = getattr(env, "override_memory_mb", None)
                if mem is not None:
                    return int(mem)
        except (TypeError, ValueError):
            pass
        return 0

    @staticmethod
    def _extract_storage_requirement(trial_config: object) -> int:
        """Attempt to read storage requirement from a TrialConfig-like object."""
        try:
            env = getattr(trial_config, "environment", None)
            if env is not None:
                storage = getattr(env, "override_storage_mb", None)
                if storage is not None:
                    return int(storage)
        except (TypeError, ValueError):
            pass
        return 0
