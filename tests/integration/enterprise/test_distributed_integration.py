"""Integration tests for the distributed execution architecture.

Tests coordinator lifecycle, worker registration, trial submission,
scheduling strategies, and cluster status reporting.
"""

from __future__ import annotations

import asyncio

import pytest

from harbor.enterprise.distributed.coordinator import (
    ClusterStatus,
    DistributedConfig,
    DistributedCoordinator,
    RetryPolicy,
    TrialStatus,
)
from harbor.enterprise.distributed.scheduler import TaskScheduler
from harbor.enterprise.distributed.worker import WorkerCapabilities, WorkerNode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class MockTrialConfig:
    """Lightweight stand-in for TrialConfig so we can submit trials
    without importing the full model hierarchy."""

    def __init__(self, override_gpus: int = 0) -> None:
        self.environment = _MockEnv(override_gpus)


class _MockEnv:
    def __init__(self, override_gpus: int = 0) -> None:
        self.override_gpus = override_gpus
        self.override_cpus = 2
        self.override_memory_mb = 4096
        self.override_storage_mb = 10240


class _TestableWorkerNode(WorkerNode):
    """A WorkerNode subclass that returns a canned result instead of
    raising NotImplementedError."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.call_count = 0

    async def _run_trial(self, trial_config: object) -> dict:
        self.call_count += 1
        await asyncio.sleep(0.01)  # simulate work
        return {"reward": 1.0, "status": "success"}


def _make_worker(
    worker_id: str | None = None,
    max_concurrent: int = 2,
    gpus: int = 0,
    gpu_mem: int = 0,
) -> _TestableWorkerNode:
    return _TestableWorkerNode(
        worker_id=worker_id,
        host="localhost",
        port=0,
        capabilities=WorkerCapabilities(
            max_concurrent_trials=max_concurrent,
            available_gpus=gpus,
            gpu_memory_mb=gpu_mem,
            cpu_cores=8,
            memory_mb=32768,
            storage_mb=102400,
        ),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDistributedIntegration:
    """Integration tests for coordinator, workers, and scheduler."""

    async def test_coordinator_worker_lifecycle(self) -> None:
        """Start coordinator, register a worker, submit a trial, and
        verify the trial reaches a terminal state."""
        config = DistributedConfig(
            heartbeat_interval_sec=1.0,
            max_workers=10,
            task_queue_size=100,
            retry_policy=RetryPolicy(max_retries=1, backoff_base=0.1, max_backoff_sec=0.5),
        )
        coord = DistributedCoordinator(config)

        await coord.start()
        try:
            # Register a worker
            worker = _make_worker(worker_id="w-1")
            await worker.connect("ws://localhost:8765")
            wid = await coord.register_worker(worker)
            assert wid == "w-1"

            # Submit a trial
            job_id = await coord.submit_trial(MockTrialConfig())
            assert isinstance(job_id, str) and len(job_id) > 0

            # Check initial status
            status = await coord.get_trial_status(job_id)
            assert isinstance(status, TrialStatus)
            assert status.status in ("queued", "running", "completed")

            # Wait for trial to complete (dispatcher runs in background)
            for _ in range(50):
                status = await coord.get_trial_status(job_id)
                if status.is_terminal:
                    break
                await asyncio.sleep(0.1)

            assert status.is_terminal, f"Trial stuck in {status.status}"
            assert status.status == "completed"
            assert status.result is not None
            assert status.result["reward"] == 1.0
        finally:
            await coord.stop()

    async def test_scheduler_with_multiple_workers(self) -> None:
        """Create several mock workers and verify the scheduler assigns
        trials to the least-loaded worker."""
        scheduler = TaskScheduler(strategy="least_loaded")

        w1 = _make_worker(worker_id="w-1", max_concurrent=2)
        w2 = _make_worker(worker_id="w-2", max_concurrent=2)
        w3 = _make_worker(worker_id="w-3", max_concurrent=2)

        # Connect workers so their status is 'idle'
        for w in (w1, w2, w3):
            await w.connect("ws://localhost:8765")

        workers = [w1, w2, w3]
        trial_cfg = MockTrialConfig()

        # First assignment goes to any idle worker (all equally loaded)
        selected = scheduler.schedule(trial_cfg, workers)
        assert selected is not None
        assert selected.worker_id in ("w-1", "w-2", "w-3")

        # Simulate w1 being busy
        w1._current_trials = 1
        w1._status = "busy"

        # Next assignment should prefer w2 or w3 (less loaded)
        selected2 = scheduler.schedule(trial_cfg, workers)
        assert selected2 is not None
        assert selected2.worker_id in ("w-2", "w-3")

        # Metrics should track assignments
        assert scheduler.metrics.total_scheduled >= 2

    async def test_coordinator_cluster_status(self) -> None:
        """Verify the cluster status aggregation after registering workers
        and submitting trials."""
        config = DistributedConfig(
            heartbeat_interval_sec=1.0,
            max_workers=10,
            task_queue_size=100,
            retry_policy=RetryPolicy(max_retries=0, backoff_base=0.1, max_backoff_sec=0.5),
        )
        coord = DistributedCoordinator(config)
        await coord.start()

        try:
            w1 = _make_worker(worker_id="w-a", max_concurrent=4, gpus=2, gpu_mem=81920)
            w2 = _make_worker(worker_id="w-b", max_concurrent=2, gpus=1, gpu_mem=40960)

            for w in (w1, w2):
                await w.connect("ws://localhost:8765")
                await coord.register_worker(w)

            cluster = await coord.get_cluster_status()
            assert isinstance(cluster, ClusterStatus)
            assert cluster.total_workers == 2
            assert cluster.active_workers == 2
            assert cluster.total_gpu_memory_mb == 81920 + 40960
            assert cluster.available_gpu_memory_mb > 0

            # Submit a trial
            await coord.submit_trial(MockTrialConfig())
            await asyncio.sleep(0.3)

            cluster2 = await coord.get_cluster_status()
            # At least the submitted trial should show up in one category
            total = cluster2.queued_trials + cluster2.running_trials + cluster2.completed_trials + cluster2.failed_trials
            assert total >= 1
        finally:
            await coord.stop()

    async def test_worker_drain_lifecycle(self) -> None:
        """A drained worker stops accepting new trials and transitions
        to offline once running trials finish."""
        worker = _make_worker(worker_id="drain-test", max_concurrent=1)
        await worker.connect("ws://localhost:8765")
        assert worker.status_label == "idle"

        worker.drain()
        assert worker.status_label == "draining"

        # Draining workers cannot execute new trials
        with pytest.raises(RuntimeError, match="draining"):
            await worker.execute_trial(MockTrialConfig())

    async def test_scheduler_round_robin(self) -> None:
        """Round-robin scheduler cycles through eligible workers."""
        scheduler = TaskScheduler(strategy="round_robin")

        w1 = _make_worker(worker_id="rr-1", max_concurrent=10)
        w2 = _make_worker(worker_id="rr-2", max_concurrent=10)
        for w in (w1, w2):
            await w.connect("ws://localhost:8765")

        workers = [w1, w2]
        assignments: list[str] = []
        for _ in range(4):
            s = scheduler.schedule(MockTrialConfig(), workers)
            assert s is not None
            assignments.append(s.worker_id or "")

        # Should alternate between the two workers
        assert "rr-1" in assignments
        assert "rr-2" in assignments

    def test_scheduler_invalid_strategy_raises(self) -> None:
        """An unrecognised strategy raises ValueError."""
        with pytest.raises(ValueError, match="Unknown scheduling strategy"):
            TaskScheduler(strategy="magic")

    async def test_submit_before_start_raises(self) -> None:
        """Submitting a trial before the coordinator is started raises."""
        config = DistributedConfig()
        coord = DistributedCoordinator(config)

        with pytest.raises(RuntimeError, match="not running"):
            await coord.submit_trial(MockTrialConfig())

    async def test_unknown_job_id_raises(self) -> None:
        """Querying a nonexistent job_id raises KeyError."""
        config = DistributedConfig()
        coord = DistributedCoordinator(config)
        await coord.start()
        try:
            with pytest.raises(KeyError, match="Unknown job_id"):
                await coord.get_trial_status("nonexistent-id")
        finally:
            await coord.stop()
