"""Unit tests for harbor.enterprise.monitoring modules."""

import json

import pytest

from harbor.enterprise.monitoring.collector import (
    MetricsCollector,
    MetricsSummary,
    MetricValue,
)
from harbor.enterprise.monitoring.exporter import MetricsExporter
from harbor.enterprise.monitoring.health import HealthStatus, SystemHealth


@pytest.mark.unit
class TestMetricValue:
    """Tests for MetricValue model."""

    def test_metric_value_creation(self):
        """Create a metric value with all fields."""
        mv = MetricValue(
            name="trial.duration",
            value=45.2,
            unit="seconds",
            tags={"trial": "trial-001", "agent": "claude-code"},
        )
        assert mv.name == "trial.duration"
        assert mv.value == 45.2
        assert mv.unit == "seconds"
        assert mv.tags["trial"] == "trial-001"
        assert mv.timestamp is not None


@pytest.mark.unit
class TestMetricsSummary:
    """Tests for MetricsSummary model."""

    def test_metrics_summary_model(self):
        """Create a metrics summary with all fields."""
        summary = MetricsSummary(
            total_trials=100,
            successful_trials=90,
            failed_trials=10,
            avg_trial_duration_sec=42.5,
            avg_reward=0.85,
            gpu_utilization_pct=75.3,
            cache_hit_rate=0.92,
            validation_overhead_ms=15.0,
            uptime_sec=3600.0,
        )
        assert summary.total_trials == 100
        assert summary.successful_trials == 90
        assert summary.avg_reward == 0.85


@pytest.mark.unit
class TestMetricsCollector:
    """Tests for MetricsCollector singleton."""

    @pytest.fixture(autouse=True)
    def reset_collector(self):
        """Reset the MetricsCollector singleton before each test."""
        MetricsCollector.reset()
        yield
        MetricsCollector.reset()

    def test_metrics_collector_singleton(self):
        """Two instantiations return the same object."""
        c1 = MetricsCollector()
        c2 = MetricsCollector()
        assert c1 is c2

    def test_record_trial_duration(self):
        """Record and retrieve trial duration metrics."""
        collector = MetricsCollector()
        collector.record_trial_duration("trial-A", 10.5)
        collector.record_trial_duration("trial-B", 20.0)

        summary = collector.get_metrics_summary()
        assert summary.avg_trial_duration_sec == pytest.approx(15.25, rel=1e-2)

    def test_record_trial_result(self):
        """Record trial results and verify success/failure tracking."""
        collector = MetricsCollector()
        collector.record_trial_result("t1", reward=1.0, success=True)
        collector.record_trial_result("t2", reward=0.5, success=True)
        collector.record_trial_result("t3", reward=0.0, success=False)

        summary = collector.get_metrics_summary()
        assert summary.total_trials == 3
        assert summary.successful_trials == 2
        assert summary.failed_trials == 1
        assert summary.avg_reward == pytest.approx(0.5, rel=1e-2)

    def test_record_validation_overhead_warning(self):
        """High validation overhead is flagged."""
        collector = MetricsCollector()
        collector.record_validation_overhead("task-slow", 150.0)

        high_overhead = collector.get_high_overhead_tasks()
        assert len(high_overhead) == 1
        assert high_overhead[0][0] == "task-slow"
        assert high_overhead[0][1] == 150.0

    def test_record_validation_overhead_ok(self):
        """Low validation overhead is not flagged."""
        collector = MetricsCollector()
        collector.record_validation_overhead("task-fast", 50.0)

        high_overhead = collector.get_high_overhead_tasks()
        assert len(high_overhead) == 0

    def test_get_metrics_returns_latest(self):
        """get_metrics returns the latest recorded value for each metric."""
        collector = MetricsCollector()
        collector.record_trial_duration("t1", 10.0)
        collector.record_trial_duration("t2", 20.0)

        metrics = collector.get_metrics()
        assert "trial.duration" in metrics
        assert metrics["trial.duration"].value == 20.0

    def test_record_cache_events(self):
        """Cache events are tracked in the summary."""
        collector = MetricsCollector()
        collector.record_cache_event("hit")
        collector.record_cache_event("hit")
        collector.record_cache_event("miss")

        summary = collector.get_metrics_summary()
        assert summary.cache_hit_rate == pytest.approx(2.0 / 3.0, rel=1e-2)


@pytest.mark.unit
class TestMetricsExporter:
    """Tests for MetricsExporter."""

    @pytest.fixture
    def sample_metrics(self):
        """Provide a small set of sample metrics."""
        return {
            "trial.duration": MetricValue(
                name="trial.duration",
                value=42.0,
                unit="seconds",
                tags={"trial": "t1"},
            ),
            "trial.result": MetricValue(
                name="trial.result",
                value=1.0,
                unit="reward",
                tags={"trial": "t1", "success": "True"},
            ),
        }

    def test_metrics_exporter_prometheus(self, sample_metrics):
        """Prometheus export produces valid text exposition."""
        output = MetricsExporter.export_prometheus(sample_metrics)
        assert "# TYPE trial_duration gauge" in output
        assert "trial_duration" in output
        assert "42.0" in output
        # Check label formatting
        assert 'trial="t1"' in output

    def test_metrics_exporter_json(self, sample_metrics):
        """JSON export produces valid JSON."""
        output = MetricsExporter.export_json(sample_metrics)
        parsed = json.loads(output)
        assert "trial.duration" in parsed
        assert parsed["trial.duration"]["value"] == 42.0
        assert parsed["trial.duration"]["unit"] == "seconds"
        assert "timestamp" in parsed["trial.duration"]

    def test_metrics_exporter_opentelemetry(self, sample_metrics):
        """OpenTelemetry export produces valid OTLP structure."""
        output = MetricsExporter.export_opentelemetry(sample_metrics)
        assert "resourceMetrics" in output
        resource_metrics = output["resourceMetrics"]
        assert len(resource_metrics) == 1

        scope_metrics = resource_metrics[0]["scopeMetrics"]
        assert len(scope_metrics) == 1
        assert scope_metrics[0]["scope"]["name"] == "harbor.enterprise.monitoring"

        metrics = scope_metrics[0]["metrics"]
        assert len(metrics) == 2

        # Check first metric structure
        m = metrics[0]
        assert "name" in m
        assert "gauge" in m
        assert "dataPoints" in m["gauge"]
        dp = m["gauge"]["dataPoints"][0]
        assert "asDouble" in dp
        assert "timeUnixNano" in dp
        assert "attributes" in dp


@pytest.mark.unit
class TestHealthModels:
    """Tests for HealthStatus and SystemHealth models."""

    def test_health_status_model(self):
        """Create a health status with all fields."""
        status = HealthStatus(
            status="healthy",
            message="Docker daemon v24.0 reachable",
            latency_ms=5.2,
        )
        assert status.status == "healthy"
        assert "Docker" in status.message
        assert status.latency_ms == 5.2

    def test_system_health_model(self):
        """Create a system health report with component statuses."""
        health = SystemHealth(
            overall_status="degraded",
            components={
                "docker": HealthStatus(status="healthy", message="OK"),
                "gpu": HealthStatus(status="unhealthy", message="Not found"),
                "database": HealthStatus(status="degraded", message="Slow"),
            },
        )
        assert health.overall_status == "degraded"
        assert len(health.components) == 3
        assert health.components["gpu"].status == "unhealthy"
        assert health.timestamp is not None
