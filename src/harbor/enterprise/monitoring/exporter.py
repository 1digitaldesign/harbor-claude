"""Metrics export adapters for Prometheus, JSON, and OpenTelemetry.

Each static method on :class:`MetricsExporter` accepts the dictionary
returned by :meth:`MetricsCollector.get_metrics` and serialises it into the
target format.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from harbor.enterprise.monitoring.collector import MetricValue


class MetricsExporter:
    """Stateless exporter that converts collected metrics into various wire
    formats used by popular observability platforms."""

    # -- Prometheus -----------------------------------------------------------

    @staticmethod
    def export_prometheus(metrics: dict[str, MetricValue]) -> str:
        """Format *metrics* as Prometheus text exposition (v0.0.4).

        Each metric is emitted as a ``# TYPE gauge`` followed by one or more
        sample lines.  Tag dictionaries are mapped to Prometheus label sets.

        Parameters
        ----------
        metrics:
            Mapping of metric names to their latest :class:`MetricValue`.

        Returns
        -------
        str
            Multi-line Prometheus text exposition string ready to be served
            on an HTTP ``/metrics`` endpoint.
        """
        lines: list[str] = []

        for name, mv in metrics.items():
            prom_name = _sanitise_metric_name(name)

            lines.append(f"# HELP {prom_name} {name}")
            lines.append(f"# TYPE {prom_name} gauge")

            label_str = _format_labels(mv.tags)
            lines.append(f"{prom_name}{label_str} {mv.value}")

        # Prometheus expects a trailing newline.
        lines.append("")
        return "\n".join(lines)

    # -- JSON -----------------------------------------------------------------

    @staticmethod
    def export_json(metrics: dict[str, MetricValue]) -> str:
        """Serialise *metrics* as a JSON string.

        The output is a JSON object keyed by metric name.  Each value is a
        dictionary with ``value``, ``unit``, ``timestamp`` (ISO-8601), and
        ``tags``.
        """
        payload: dict[str, Any] = {}
        for name, mv in metrics.items():
            payload[name] = {
                "value": mv.value,
                "unit": mv.unit,
                "timestamp": mv.timestamp.isoformat(),
                "tags": mv.tags,
            }
        return json.dumps(payload, indent=2, default=str)

    # -- OpenTelemetry --------------------------------------------------------

    @staticmethod
    def export_opentelemetry(metrics: dict[str, MetricValue]) -> dict:
        """Convert *metrics* into an OpenTelemetry-compatible dictionary.

        The returned structure follows the OTLP JSON encoding for a
        ``ResourceMetrics`` message (simplified).  It is suitable for
        posting to an OTLP/HTTP receiver or for further transformation
        by the OpenTelemetry SDK.

        Returns
        -------
        dict
            A dictionary conforming to a simplified OTLP ``ExportMetricsServiceRequest``.
        """
        now = datetime.now(timezone.utc)
        otel_metrics: list[dict[str, Any]] = []

        for name, mv in metrics.items():
            data_point: dict[str, Any] = {
                "asDouble": mv.value,
                "timeUnixNano": _to_unix_nano(mv.timestamp),
                "attributes": [
                    {"key": k, "value": {"stringValue": v}}
                    for k, v in mv.tags.items()
                ],
            }

            otel_metrics.append(
                {
                    "name": name,
                    "unit": mv.unit,
                    "gauge": {
                        "dataPoints": [data_point],
                    },
                }
            )

        return {
            "resourceMetrics": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": "harbor"},
                            }
                        ]
                    },
                    "scopeMetrics": [
                        {
                            "scope": {"name": "harbor.enterprise.monitoring"},
                            "metrics": otel_metrics,
                        }
                    ],
                }
            ]
        }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _sanitise_metric_name(name: str) -> str:
    """Convert a dotted metric name to a Prometheus-safe identifier.

    Prometheus metric names may only contain ``[a-zA-Z0-9_:]``.  We replace
    dots and dashes with underscores.
    """
    return name.replace(".", "_").replace("-", "_")


def _format_labels(tags: dict[str, str]) -> str:
    """Build a Prometheus label set string from *tags*.

    Returns an empty string when there are no tags, otherwise a
    ``{key="value",...}`` string.
    """
    if not tags:
        return ""
    parts = [f'{k}="{v}"' for k, v in sorted(tags.items())]
    return "{" + ",".join(parts) + "}"


def _to_unix_nano(dt: datetime) -> int:
    """Convert a :class:`datetime` to Unix nanoseconds."""
    return int(dt.timestamp() * 1_000_000_000)
