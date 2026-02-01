"""Integration tests for the enterprise monitoring subsystem.

Tests metrics collection, export to all formats, and health-check degraded
state handling.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from harbor.enterprise.monitoring.collector import MetricsCollector, MetricsSummary
from harbor.enterprise.monitoring.exporter import MetricsExporter
from harbor.enterprise.monitoring.health import HealthChecker, HealthStatus, SystemHealth


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestMonitoringIntegration:
    """Integration tests for the full monitoring pipeline."""

    def setup_method(self) -> None:
        """Reset the MetricsCollector singleton before each test."""
        MetricsCollector.reset()

    def test_full_metrics_collection_workflow(self) -> None:
        """Record trial durations, results, GPU utilisation, cache events,
        and validation overheads, then verify the summary is correct."""
        collector = MetricsCollector()

        # Record trial durations
        collector.record_trial_duration("trial-1", 10.5)
        collector.record_trial_duration("trial-2", 20.0)
        collector.record_trial_duration("trial-3", 15.0)

        # Record trial results
        collector.record_trial_result("trial-1", reward=1.0, success=True)
        collector.record_trial_result("trial-2", reward=0.5, success=True)
        collector.record_trial_result("trial-3", reward=0.0, success=False)

        # Record GPU utilisation
        collector.record_gpu_utilization(0, 80.0)
        collector.record_gpu_utilization(0, 90.0)
        collector.record_gpu_utilization(1, 60.0)

        # Record cache events
        collector.record_cache_event("hit")
        collector.record_cache_event("hit")
        collector.record_cache_event("miss")

        # Record validation overhead
        collector.record_validation_overhead("task-fast", 5.0)
        collector.record_validation_overhead("task-slow", 150.0)

        summary = collector.get_metrics_summary()
        assert isinstance(summary, MetricsSummary)

        # Trial counts
        assert summary.total_trials == 3
        assert summary.successful_trials == 2
        assert summary.failed_trials == 1

        # Averages
        assert summary.avg_trial_duration_sec == pytest.approx(
            (10.5 + 20.0 + 15.0) / 3, abs=0.01
        )
        assert summary.avg_reward == pytest.approx((1.0 + 0.5 + 0.0) / 3, abs=0.01)

        # GPU utilisation
        assert summary.gpu_utilization_pct == pytest.approx(
            (80.0 + 90.0 + 60.0) / 3, abs=0.1
        )

        # Cache hit rate
        assert summary.cache_hit_rate == pytest.approx(2.0 / 3.0, abs=0.01)

        # Validation overhead
        assert summary.validation_overhead_ms == pytest.approx(
            (5.0 + 150.0) / 2, abs=0.1
        )

        # High-overhead tasks
        high = collector.get_high_overhead_tasks()
        assert len(high) == 1
        assert high[0][0] == "task-slow"
        assert high[0][1] == 150.0

        # Uptime should be non-negative (may be 0.0 if test runs very fast)
        assert summary.uptime_sec >= 0.0

    def test_metrics_export_all_formats(self) -> None:
        """Export recorded metrics as Prometheus, JSON, and OpenTelemetry
        and verify each format has expected structure."""
        collector = MetricsCollector()
        collector.record_trial_duration("trial-x", 5.5)
        collector.record_trial_result("trial-x", reward=1.0, success=True)
        collector.record_cache_event("hit")

        metrics = collector.get_metrics()
        assert len(metrics) > 0

        # Prometheus
        prom = MetricsExporter.export_prometheus(metrics)
        assert isinstance(prom, str)
        assert "# TYPE" in prom
        assert "# HELP" in prom
        assert "trial_duration" in prom
        assert "trial_result" in prom
        # Should end with a trailing newline
        assert prom.endswith("\n")

        # JSON
        json_str = MetricsExporter.export_json(metrics)
        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)
        assert "trial.duration" in parsed
        assert "value" in parsed["trial.duration"]
        assert "unit" in parsed["trial.duration"]
        assert "timestamp" in parsed["trial.duration"]

        # OpenTelemetry
        otel = MetricsExporter.export_opentelemetry(metrics)
        assert isinstance(otel, dict)
        assert "resourceMetrics" in otel
        rm = otel["resourceMetrics"]
        assert len(rm) == 1
        assert "scopeMetrics" in rm[0]
        scope_metrics = rm[0]["scopeMetrics"][0]["metrics"]
        assert len(scope_metrics) > 0
        for m in scope_metrics:
            assert "name" in m
            assert "gauge" in m
            assert "dataPoints" in m["gauge"]

    async def test_health_check_degraded_state(self) -> None:
        """When no database_manager or cache_manager is configured, those
        checks report degraded.  Docker and GPU checks may also be
        unhealthy in CI (no daemon / no GPU)."""
        checker = HealthChecker(database_manager=None, cache_manager=None)

        # Individually test degraded paths
        db_status = await checker.check_database()
        assert db_status.status == "degraded"
        assert "No database manager" in db_status.message

        cache_status = await checker.check_cache()
        assert cache_status.status == "degraded"
        assert "No cache manager" in cache_status.message

    async def test_health_check_with_cache_manager(self) -> None:
        """When a cache manager is provided, the cache health check should
        succeed."""
        from harbor.enterprise.cache.manager import CacheConfig, CacheManager

        cm = CacheManager(CacheConfig(backend="memory", max_size_mb=10))
        checker = HealthChecker(cache_manager=cm)

        cache_status = await checker.check_cache()
        assert cache_status.status == "healthy"
        assert "OK" in cache_status.message

    async def test_full_health_check_produces_system_health(self) -> None:
        """full_health_check returns a SystemHealth with all components."""
        checker = HealthChecker()

        # Patch docker and GPU checks to avoid real subprocesses
        with (
            patch.object(
                checker,
                "check_docker",
                return_value=HealthStatus(status="healthy", message="Docker OK"),
            ),
            patch.object(
                checker,
                "check_gpu",
                return_value=HealthStatus(status="degraded", message="No GPU"),
            ),
        ):
            health = await checker.full_health_check()

        assert isinstance(health, SystemHealth)
        assert "docker" in health.components
        assert "gpu" in health.components
        assert "database" in health.components
        assert "cache" in health.components

        # Overall status should be the worst (degraded from GPU or
        # database/cache which are unconfigured)
        assert health.overall_status in ("degraded", "unhealthy")

    def test_metrics_collector_singleton(self) -> None:
        """MetricsCollector follows the singleton pattern."""
        a = MetricsCollector()
        b = MetricsCollector()
        assert a is b

        MetricsCollector.reset()
        c = MetricsCollector()
        assert c is not a

    def test_metrics_get_latest(self) -> None:
        """get_metrics returns the last recorded value per metric name."""
        collector = MetricsCollector()
        collector.record_trial_duration("t1", 5.0)
        collector.record_trial_duration("t2", 10.0)

        latest = collector.get_metrics()
        assert "trial.duration" in latest
        # The latest duration should be 10.0
        assert latest["trial.duration"].value == 10.0
