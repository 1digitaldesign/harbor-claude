"""Unit tests for harbor.enterprise.distributed modules."""

import pytest

from harbor.enterprise.distributed.coordinator import (
    ClusterStatus,
    DistributedConfig,
    RetryPolicy,
    TrialStatus,
)
from harbor.enterprise.distributed.scheduler import SchedulerMetrics, TaskScheduler
from harbor.enterprise.distributed.worker import (
    WorkerCapabilities,
    WorkerNode,
    WorkerStatus,
)


@pytest.mark.unit
class TestDistributedConfig:
    """Tests for DistributedConfig and RetryPolicy."""

    def test_distributed_config_defaults(self):
        """Default DistributedConfig has sensible values."""
        config = DistributedConfig()
        assert config.coordinator_host == "localhost"
        assert config.coordinator_port == 8765
        assert config.heartbeat_interval_sec == 30.0
        assert config.max_workers == 100
        assert config.task_queue_size == 10000
        assert isinstance(config.retry_policy, RetryPolicy)

    def test_retry_policy_delay_calculation(self):
        """RetryPolicy computes exponential backoff correctly."""
        policy = RetryPolicy(max_retries=5, backoff_base=2.0, max_backoff_sec=60.0)

        # attempt 0: 2^0 = 1.0
        assert policy.delay_for_attempt(0) == pytest.approx(1.0)
        # attempt 1: 2^1 = 2.0
        assert policy.delay_for_attempt(1) == pytest.approx(2.0)
        # attempt 2: 2^2 = 4.0
        assert policy.delay_for_attempt(2) == pytest.approx(4.0)
        # attempt 10: 2^10 = 1024 -> capped at 60.0
        assert policy.delay_for_attempt(10) == pytest.approx(60.0)


@pytest.mark.unit
class TestTrialStatus:
    """Tests for TrialStatus model."""

    def test_trial_status_terminal_states(self):
        """Check is_terminal for all status values."""
        terminal = ["completed", "failed", "cancelled"]
        non_terminal = ["queued", "running"]

        for status in terminal:
            ts = TrialStatus(job_id="test", status=status)
            assert ts.is_terminal is True, f"Status '{status}' should be terminal"

        for status in non_terminal:
            ts = TrialStatus(job_id="test", status=status)
            assert ts.is_terminal is False, f"Status '{status}' should not be terminal"


@pytest.mark.unit
class TestClusterStatus:
    """Tests for ClusterStatus model."""

    def test_cluster_status_model(self):
        """Create a cluster status with all fields."""
        status = ClusterStatus(
            total_workers=10,
            active_workers=8,
            queued_trials=5,
            running_trials=3,
            completed_trials=100,
            failed_trials=2,
            total_gpu_memory_mb=163840,
            available_gpu_memory_mb=81920,
        )
        assert status.total_workers == 10
        assert status.active_workers == 8
        assert status.queued_trials == 5
        assert status.running_trials == 3


@pytest.mark.unit
class TestWorkerModels:
    """Tests for WorkerCapabilities and WorkerStatus."""

    def test_worker_capabilities_model(self):
        """Create worker capabilities with GPU resources."""
        caps = WorkerCapabilities(
            max_concurrent_trials=4,
            available_gpus=2,
            gpu_memory_mb=81920,
            cpu_cores=32,
            memory_mb=131072,
            storage_mb=512000,
            supported_environments=["docker", "modal"],
        )
        assert caps.max_concurrent_trials == 4
        assert caps.available_gpus == 2
        assert "docker" in caps.supported_environments

    def test_worker_capabilities_defaults(self):
        """Default WorkerCapabilities has sensible defaults."""
        caps = WorkerCapabilities()
        assert caps.max_concurrent_trials == 1
        assert caps.available_gpus == 0
        assert caps.cpu_cores == 1
        assert "docker" in caps.supported_environments

    def test_worker_status_model(self):
        """Create a worker status report."""
        status = WorkerStatus(
            worker_id="worker-01",
            status="busy",
            current_trials=2,
            uptime_sec=3600.0,
        )
        assert status.worker_id == "worker-01"
        assert status.status == "busy"
        assert status.current_trials == 2
        assert status.uptime_sec == 3600.0


@pytest.mark.unit
class TestTaskScheduler:
    """Tests for TaskScheduler."""

    def _make_worker(
        self,
        worker_id: str,
        current_trials: int = 0,
        max_concurrent: int = 4,
        status: str = "idle",
    ) -> WorkerNode:
        """Helper to create a WorkerNode with specified properties."""
        caps = WorkerCapabilities(max_concurrent_trials=max_concurrent)
        node = WorkerNode(
            worker_id=worker_id,
            host="localhost",
            port=8000,
            capabilities=caps,
        )
        node._current_trials = current_trials
        node._status = status
        return node

    def test_scheduler_round_robin(self):
        """Round-robin strategy distributes across workers."""
        scheduler = TaskScheduler(strategy="round_robin")
        workers = [
            self._make_worker("w1"),
            self._make_worker("w2"),
            self._make_worker("w3"),
        ]

        selected_ids = []
        for _ in range(6):
            selected = scheduler.schedule(object(), workers)
            assert selected is not None
            selected_ids.append(selected.worker_id)

        # Should cycle through workers
        assert selected_ids[0] == "w1"
        assert selected_ids[1] == "w2"
        assert selected_ids[2] == "w3"
        assert selected_ids[3] == "w1"

    def test_scheduler_least_loaded(self):
        """Least-loaded strategy picks the worker with fewest active trials."""
        scheduler = TaskScheduler(strategy="least_loaded")
        w1 = self._make_worker("w1", current_trials=3, status="busy")
        w2 = self._make_worker("w2", current_trials=1, status="busy")
        w3 = self._make_worker("w3", current_trials=0)

        selected = scheduler.schedule(object(), [w1, w2, w3])
        assert selected is not None
        assert selected.worker_id == "w3"

    def test_scheduler_no_workers(self):
        """Scheduling with no workers returns None."""
        scheduler = TaskScheduler(strategy="least_loaded")
        selected = scheduler.schedule(object(), [])
        assert selected is None

    def test_scheduler_all_workers_at_capacity(self):
        """Scheduling when all workers are at max capacity returns None."""
        scheduler = TaskScheduler(strategy="least_loaded")
        w1 = self._make_worker("w1", current_trials=4, max_concurrent=4, status="busy")
        w2 = self._make_worker("w2", current_trials=4, max_concurrent=4, status="busy")

        selected = scheduler.schedule(object(), [w1, w2])
        assert selected is None

    def test_scheduler_metrics_tracking(self):
        """Scheduler records assignment and rejection metrics."""
        scheduler = TaskScheduler(strategy="round_robin")
        workers = [self._make_worker("w1")]

        # Successful assignment
        scheduler.schedule(object(), workers)
        assert scheduler.metrics.total_scheduled == 1
        assert scheduler.metrics.total_rejected == 0
        assert "round_robin" in scheduler.metrics.strategy_counts
        assert "w1" in scheduler.metrics.worker_assignment_counts

        # Rejection (no workers)
        scheduler.schedule(object(), [])
        assert scheduler.metrics.total_rejected == 1

    def test_scheduler_invalid_strategy(self):
        """Creating a scheduler with an invalid strategy raises ValueError."""
        with pytest.raises(ValueError, match="Unknown scheduling strategy"):
            TaskScheduler(strategy="nonexistent_strategy")
