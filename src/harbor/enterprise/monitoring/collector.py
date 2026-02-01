"""Metrics collection for the Harbor enterprise monitoring subsystem.

Implements a singleton :class:`MetricsCollector` that accumulates runtime
metrics (trial durations, rewards, GPU utilisation, cache events, etc.) and
exposes them through a typed :class:`MetricsSummary`.
"""

from __future__ import annotations

import statistics
import threading
import time
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class MetricValue(BaseModel):
    """A single recorded metric data-point."""

    name: str
    value: float
    unit: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    tags: dict[str, str] = Field(default_factory=dict)


class MetricsSummary(BaseModel):
    """Aggregated overview of all collected metrics."""

    total_trials: int = 0
    successful_trials: int = 0
    failed_trials: int = 0
    avg_trial_duration_sec: float = 0.0
    avg_reward: float = 0.0
    gpu_utilization_pct: float = 0.0
    cache_hit_rate: float = 0.0
    validation_overhead_ms: float = 0.0
    uptime_sec: float = 0.0


# ---------------------------------------------------------------------------
# Collector (singleton)
# ---------------------------------------------------------------------------


class MetricsCollector:
    """Central hub for recording and querying runtime metrics.

    This class follows the *singleton* pattern: every call to the
    constructor returns the same instance so that metrics recorded in
    different parts of the application are always aggregated in one place.

    To reset the singleton (e.g. in tests), call :meth:`reset`.
    """

    _instance: MetricsCollector | None = None
    _lock = threading.Lock()

    # Threshold (ms) above which a validation overhead is considered high.
    VALIDATION_OVERHEAD_THRESHOLD_MS: float = 100.0

    def __new__(cls) -> MetricsCollector:
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._init_state()
                cls._instance = instance
            return cls._instance

    # -- internal state -------------------------------------------------------

    def _init_state(self) -> None:
        """Initialise (or re-initialise) internal accumulators."""
        self._started_at: float = time.monotonic()

        # Trial metrics
        self._trial_durations: list[float] = []
        self._trial_rewards: list[float] = []
        self._trial_successes: int = 0
        self._trial_failures: int = 0

        # Environment build times
        self._build_times: dict[str, list[float]] = {}

        # GPU utilisation samples  {device_id: [samples]}
        self._gpu_samples: dict[int, list[float]] = {}

        # Cache events
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._cache_evictions: int = 0

        # Validation overhead samples
        self._validation_overheads: list[float] = []
        self._high_overhead_tasks: list[tuple[str, float]] = []

        # Raw metric store keyed by metric name
        self._raw: dict[str, list[MetricValue]] = {}

    @classmethod
    def reset(cls) -> None:
        """Destroy the singleton, causing the next instantiation to start fresh."""
        with cls._lock:
            cls._instance = None

    # -- recording methods ----------------------------------------------------

    def record_trial_duration(self, trial_name: str, duration_sec: float) -> None:
        """Record the wall-clock duration of a trial."""
        self._trial_durations.append(duration_sec)
        self._store(
            MetricValue(
                name="trial.duration",
                value=duration_sec,
                unit="seconds",
                tags={"trial": trial_name},
            )
        )

    def record_trial_result(
        self, trial_name: str, reward: float, success: bool
    ) -> None:
        """Record the outcome of a completed trial."""
        self._trial_rewards.append(reward)
        if success:
            self._trial_successes += 1
        else:
            self._trial_failures += 1
        self._store(
            MetricValue(
                name="trial.result",
                value=reward,
                unit="reward",
                tags={"trial": trial_name, "success": str(success)},
            )
        )

    def record_environment_build_time(
        self, env_name: str, duration_sec: float
    ) -> None:
        """Record how long an environment build took."""
        self._build_times.setdefault(env_name, []).append(duration_sec)
        self._store(
            MetricValue(
                name="environment.build_time",
                value=duration_sec,
                unit="seconds",
                tags={"environment": env_name},
            )
        )

    def record_gpu_utilization(
        self, device_id: int, utilization_pct: float
    ) -> None:
        """Record a GPU utilisation sample (0-100 scale)."""
        self._gpu_samples.setdefault(device_id, []).append(utilization_pct)
        self._store(
            MetricValue(
                name="gpu.utilization",
                value=utilization_pct,
                unit="percent",
                tags={"device_id": str(device_id)},
            )
        )

    def record_cache_event(self, event_type: str) -> None:
        """Record a cache event -- one of ``"hit"``, ``"miss"``, or ``"eviction"``."""
        if event_type == "hit":
            self._cache_hits += 1
        elif event_type == "miss":
            self._cache_misses += 1
        elif event_type == "eviction":
            self._cache_evictions += 1
        self._store(
            MetricValue(
                name="cache.event",
                value=1.0,
                unit="count",
                tags={"type": event_type},
            )
        )

    def record_validation_overhead(
        self, task_name: str, overhead_ms: float
    ) -> None:
        """Record the validation overhead for a task.

        If the overhead exceeds :attr:`VALIDATION_OVERHEAD_THRESHOLD_MS` it
        is flagged as high-overhead for diagnostic purposes.
        """
        self._validation_overheads.append(overhead_ms)
        if overhead_ms > self.VALIDATION_OVERHEAD_THRESHOLD_MS:
            self._high_overhead_tasks.append((task_name, overhead_ms))
        self._store(
            MetricValue(
                name="validation.overhead",
                value=overhead_ms,
                unit="milliseconds",
                tags={"task": task_name},
            )
        )

    # -- query methods --------------------------------------------------------

    def get_metrics(self) -> dict[str, MetricValue]:
        """Return the *latest* recorded value for each metric name."""
        latest: dict[str, MetricValue] = {}
        for name, values in self._raw.items():
            if values:
                latest[name] = values[-1]
        return latest

    def get_metrics_summary(self) -> MetricsSummary:
        """Compute and return an aggregated :class:`MetricsSummary`."""
        total_trials = self._trial_successes + self._trial_failures

        avg_duration = (
            statistics.mean(self._trial_durations) if self._trial_durations else 0.0
        )
        avg_reward = (
            statistics.mean(self._trial_rewards) if self._trial_rewards else 0.0
        )

        # Aggregate GPU utilisation across all devices.
        all_gpu: list[float] = []
        for samples in self._gpu_samples.values():
            all_gpu.extend(samples)
        gpu_util = statistics.mean(all_gpu) if all_gpu else 0.0

        # Cache hit rate
        total_cache_ops = self._cache_hits + self._cache_misses
        cache_hit_rate = self._cache_hits / total_cache_ops if total_cache_ops else 0.0

        avg_overhead = (
            statistics.mean(self._validation_overheads)
            if self._validation_overheads
            else 0.0
        )

        uptime = time.monotonic() - self._started_at

        return MetricsSummary(
            total_trials=total_trials,
            successful_trials=self._trial_successes,
            failed_trials=self._trial_failures,
            avg_trial_duration_sec=round(avg_duration, 4),
            avg_reward=round(avg_reward, 4),
            gpu_utilization_pct=round(gpu_util, 2),
            cache_hit_rate=round(cache_hit_rate, 4),
            validation_overhead_ms=round(avg_overhead, 2),
            uptime_sec=round(uptime, 2),
        )

    def get_high_overhead_tasks(self) -> list[tuple[str, float]]:
        """Return tasks whose validation overhead exceeded the threshold."""
        return list(self._high_overhead_tasks)

    # -- private helpers ------------------------------------------------------

    def _store(self, metric: MetricValue) -> None:
        self._raw.setdefault(metric.name, []).append(metric)
