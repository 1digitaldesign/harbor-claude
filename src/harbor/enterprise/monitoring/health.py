"""Health-check subsystem for Harbor enterprise deployments.

:class:`HealthChecker` probes critical infrastructure components (Docker,
GPU, database, cache) and aggregates the results into a
:class:`SystemHealth` report.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class HealthStatus(BaseModel):
    """Status of a single infrastructure component."""

    status: str = "healthy"
    """One of ``"healthy"``, ``"degraded"``, or ``"unhealthy"``."""

    message: str = ""
    """Human-readable description of the status."""

    latency_ms: float = 0.0
    """Time taken to perform the health check, in milliseconds."""


class SystemHealth(BaseModel):
    """Aggregate health report for the entire system."""

    overall_status: str = "healthy"
    """Worst status across all components."""

    components: dict[str, HealthStatus] = Field(default_factory=dict)
    """Per-component health statuses."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    """When the health check was performed."""


# ---------------------------------------------------------------------------
# Health checker
# ---------------------------------------------------------------------------

# Status severity ordering used when computing the overall status.
_STATUS_SEVERITY: dict[str, int] = {
    "healthy": 0,
    "degraded": 1,
    "unhealthy": 2,
}


class HealthChecker:
    """Probe infrastructure components and produce a :class:`SystemHealth` report.

    Parameters
    ----------
    database_manager:
        An optional reference to a :class:`DatabaseManager` instance used
        to check database connectivity.
    cache_manager:
        An optional reference to a :class:`CacheManager` instance used
        to check cache backend health.
    """

    def __init__(
        self,
        database_manager: Any | None = None,
        cache_manager: Any | None = None,
    ) -> None:
        self._database_manager = database_manager
        self._cache_manager = cache_manager

    # -- individual checks ----------------------------------------------------

    async def check_docker(self) -> HealthStatus:
        """Verify that the Docker daemon is reachable.

        Uses ``docker info`` as the liveness probe.
        """
        start = time.monotonic()
        try:
            docker_bin = shutil.which("docker")
            if docker_bin is None:
                return HealthStatus(
                    status="unhealthy",
                    message="Docker binary not found on PATH",
                    latency_ms=_elapsed_ms(start),
                )

            proc = await asyncio.create_subprocess_exec(
                docker_bin,
                "info",
                "--format",
                "{{.ServerVersion}}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)

            if proc.returncode == 0:
                version = stdout.decode().strip()
                return HealthStatus(
                    status="healthy",
                    message=f"Docker daemon v{version} reachable",
                    latency_ms=_elapsed_ms(start),
                )
            return HealthStatus(
                status="unhealthy",
                message=f"Docker info failed: {stderr.decode().strip()}",
                latency_ms=_elapsed_ms(start),
            )
        except asyncio.TimeoutError:
            return HealthStatus(
                status="degraded",
                message="Docker info timed out after 10 s",
                latency_ms=_elapsed_ms(start),
            )
        except Exception as exc:
            return HealthStatus(
                status="unhealthy",
                message=f"Docker check error: {exc}",
                latency_ms=_elapsed_ms(start),
            )

    async def check_gpu(self) -> HealthStatus:
        """Detect GPU availability via ``nvidia-smi``.

        Returns *healthy* when at least one GPU is visible, *degraded* when
        ``nvidia-smi`` is present but reports no GPUs, and *unhealthy* when
        the binary is missing.
        """
        start = time.monotonic()
        try:
            nvsmi = shutil.which("nvidia-smi")
            if nvsmi is None:
                return HealthStatus(
                    status="unhealthy",
                    message="nvidia-smi not found; no GPU support detected",
                    latency_ms=_elapsed_ms(start),
                )

            proc = await asyncio.create_subprocess_exec(
                nvsmi,
                "--query-gpu=name,utilization.gpu",
                "--format=csv,noheader",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)

            if proc.returncode == 0:
                output = stdout.decode().strip()
                gpu_count = len(output.splitlines()) if output else 0
                if gpu_count > 0:
                    return HealthStatus(
                        status="healthy",
                        message=f"{gpu_count} GPU(s) detected",
                        latency_ms=_elapsed_ms(start),
                    )
                return HealthStatus(
                    status="degraded",
                    message="nvidia-smi succeeded but reported no GPUs",
                    latency_ms=_elapsed_ms(start),
                )
            return HealthStatus(
                status="unhealthy",
                message=f"nvidia-smi failed: {stderr.decode().strip()}",
                latency_ms=_elapsed_ms(start),
            )
        except asyncio.TimeoutError:
            return HealthStatus(
                status="degraded",
                message="nvidia-smi timed out after 10 s",
                latency_ms=_elapsed_ms(start),
            )
        except Exception as exc:
            return HealthStatus(
                status="unhealthy",
                message=f"GPU check error: {exc}",
                latency_ms=_elapsed_ms(start),
            )

    async def check_database(self) -> HealthStatus:
        """Verify database connectivity.

        When no :attr:`_database_manager` is configured the check is
        skipped with a *degraded* status.
        """
        start = time.monotonic()
        if self._database_manager is None:
            return HealthStatus(
                status="degraded",
                message="No database manager configured; skipping check",
                latency_ms=_elapsed_ms(start),
            )

        try:
            # Attempt a lightweight operation to verify connectivity.
            if hasattr(self._database_manager, "_postgres") and self._database_manager._postgres is not None:
                await self._database_manager._postgres.execute("SELECT 1")
            return HealthStatus(
                status="healthy",
                message="Database connection OK",
                latency_ms=_elapsed_ms(start),
            )
        except Exception as exc:
            return HealthStatus(
                status="unhealthy",
                message=f"Database check failed: {exc}",
                latency_ms=_elapsed_ms(start),
            )

    async def check_cache(self) -> HealthStatus:
        """Verify the cache backend is operational.

        Writes and reads a sentinel value.  When no :attr:`_cache_manager`
        is configured the check is skipped.
        """
        start = time.monotonic()
        if self._cache_manager is None:
            return HealthStatus(
                status="degraded",
                message="No cache manager configured; skipping check",
                latency_ms=_elapsed_ms(start),
            )

        try:
            sentinel_key = "__harbor_health_check__"
            sentinel_value = "ok"
            await self._cache_manager.set(sentinel_key, sentinel_value, ttl_sec=60.0)
            readback = await self._cache_manager.get(sentinel_key)
            await self._cache_manager.invalidate(sentinel_key)

            if readback == sentinel_value:
                return HealthStatus(
                    status="healthy",
                    message="Cache read/write OK",
                    latency_ms=_elapsed_ms(start),
                )
            return HealthStatus(
                status="degraded",
                message="Cache write succeeded but read-back mismatch",
                latency_ms=_elapsed_ms(start),
            )
        except Exception as exc:
            return HealthStatus(
                status="unhealthy",
                message=f"Cache check failed: {exc}",
                latency_ms=_elapsed_ms(start),
            )

    # -- aggregate check ------------------------------------------------------

    async def full_health_check(self) -> SystemHealth:
        """Run all component checks concurrently and return a
        :class:`SystemHealth` report.

        The ``overall_status`` is set to the worst individual component
        status.
        """
        docker_status, gpu_status, db_status, cache_status = await asyncio.gather(
            self.check_docker(),
            self.check_gpu(),
            self.check_database(),
            self.check_cache(),
        )

        components: dict[str, HealthStatus] = {
            "docker": docker_status,
            "gpu": gpu_status,
            "database": db_status,
            "cache": cache_status,
        }

        worst = max(
            components.values(),
            key=lambda s: _STATUS_SEVERITY.get(s.status, 99),
        )

        return SystemHealth(
            overall_status=worst.status,
            components=components,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _elapsed_ms(start: float) -> float:
    """Return milliseconds elapsed since *start* (monotonic clock)."""
    return round((time.monotonic() - start) * 1000, 2)
