"""High-level cache manager for the Harbor enterprise caching layer.

Supports pluggable backends (in-memory, Redis, filesystem) and provides
domain-specific helpers for caching task results and environment builds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, computed_field

from harbor.enterprise.cache.strategies import LRUCache, TTLCache

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration models
# ---------------------------------------------------------------------------


class CacheConfig(BaseModel):
    """Configuration for the :class:`CacheManager`."""

    backend: str = "memory"
    """Cache backend to use.  One of ``"memory"``, ``"redis"``, ``"filesystem"``."""

    max_size_mb: int = 512
    """Maximum cache size in megabytes."""

    default_ttl_sec: float = 3600.0
    """Default time-to-live in seconds for cache entries."""

    eviction_policy: str = "lru"
    """Eviction policy.  Currently ``"lru"`` is supported."""

    filesystem_path: str | None = None
    """Directory used for the ``"filesystem"`` backend."""

    redis_url: str | None = None
    """Connection URL for the ``"redis"`` backend (e.g. ``redis://localhost:6379``)."""


class CacheStats(BaseModel):
    """Runtime statistics exposed by the cache."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    size_bytes: int = 0
    max_size_bytes: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hit_rate(self) -> float:
        """Ratio of cache hits to total accesses (``0.0`` when no accesses)."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total


# ---------------------------------------------------------------------------
# Cache manager
# ---------------------------------------------------------------------------


class CacheManager:
    """Unified caching facade with multiple backend support.

    Parameters
    ----------
    config:
        A :class:`CacheConfig` describing backend type, size limits, and TTL
        defaults.  When ``None``, a default in-memory configuration is used.
    """

    def __init__(self, config: CacheConfig | None = None) -> None:
        self._config = config or CacheConfig()
        self._hits = 0
        self._misses = 0
        self._started_at = time.monotonic()

        max_bytes = self._config.max_size_mb * 1024 * 1024

        # Select the concrete cache implementation based on *backend*.
        if self._config.backend == "memory":
            self._cache: TTLCache | LRUCache = TTLCache(
                max_size_bytes=max_bytes,
                default_ttl_sec=self._config.default_ttl_sec,
            )
        elif self._config.backend == "filesystem":
            # The filesystem backend still keeps an in-memory index but
            # persists values to disk.
            self._cache = TTLCache(
                max_size_bytes=max_bytes,
                default_ttl_sec=self._config.default_ttl_sec,
            )
            self._fs_path = Path(
                self._config.filesystem_path or os.path.join(os.getcwd(), ".harbor_cache")
            )
            self._fs_path.mkdir(parents=True, exist_ok=True)
        elif self._config.backend == "redis":
            # Redis support requires the ``redis`` package.  We keep a
            # local TTLCache as a fallback / L1 layer.
            self._cache = TTLCache(
                max_size_bytes=max_bytes,
                default_ttl_sec=self._config.default_ttl_sec,
            )
            self._redis_client: Any = None
            self._init_redis()
        else:
            raise ValueError(
                f"Unsupported cache backend: {self._config.backend!r}. "
                "Choose from 'memory', 'redis', or 'filesystem'."
            )

    # -- Redis bootstrap ------------------------------------------------------

    def _init_redis(self) -> None:
        """Attempt to initialise the Redis client.

        Falls back gracefully when the ``redis`` package is not installed.
        """
        try:
            import redis  # type: ignore[import-untyped]

            url = self._config.redis_url or "redis://localhost:6379"
            self._redis_client = redis.from_url(url, decode_responses=True)
            logger.info("Redis cache backend connected at %s", url)
        except ImportError:
            logger.warning(
                "The 'redis' package is not installed.  "
                "Falling back to in-memory cache.  "
                "Install it with: pip install redis"
            )
            self._redis_client = None

    # -- key helpers ----------------------------------------------------------

    @staticmethod
    def _make_key(*parts: str) -> str:
        """Build a namespaced cache key from *parts*."""
        return ":".join(parts)

    @staticmethod
    def _estimate_size(value: Any) -> int:
        """Best-effort size estimation for a Python object."""
        try:
            return sys.getsizeof(json.dumps(value, default=str))
        except (TypeError, ValueError):
            return sys.getsizeof(value)

    # -- filesystem helpers ---------------------------------------------------

    def _fs_key_path(self, key: str) -> Path:
        """Return the filesystem path for a given cache key."""
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self._fs_path / digest

    async def _fs_write(self, key: str, value: Any) -> None:
        payload = json.dumps(value, default=str)
        self._fs_key_path(key).write_text(payload, encoding="utf-8")

    async def _fs_read(self, key: str) -> Any | None:
        path = self._fs_key_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    async def _fs_remove(self, key: str) -> None:
        path = self._fs_key_path(key)
        if path.exists():
            path.unlink(missing_ok=True)

    # -- core operations ------------------------------------------------------

    async def get(self, key: str) -> Any | None:
        """Retrieve a cached value by *key*.

        Returns ``None`` on a cache miss (or expiration).
        """
        # Try L1 (in-memory) first.
        value = self._cache.get(key)
        if value is not None:
            self._hits += 1
            return value

        # Check secondary backends.
        if self._config.backend == "filesystem":
            value = await self._fs_read(key)
            if value is not None:
                self._hits += 1
                # Re-populate L1.
                self._cache.set(key, value, size_bytes=self._estimate_size(value))
                return value

        if self._config.backend == "redis" and self._redis_client is not None:
            try:
                raw = self._redis_client.get(f"harbor:{key}")
                if raw is not None:
                    value = json.loads(raw)
                    self._hits += 1
                    self._cache.set(key, value, size_bytes=self._estimate_size(value))
                    return value
            except Exception:
                logger.debug("Redis GET failed for key %s", key, exc_info=True)

        self._misses += 1
        return None

    async def set(self, key: str, value: Any, ttl_sec: float | None = None) -> None:
        """Store *value* under *key* with an optional TTL override."""
        size = self._estimate_size(value)
        effective_ttl = ttl_sec if ttl_sec is not None else self._config.default_ttl_sec

        if isinstance(self._cache, TTLCache):
            self._cache.set(key, value, size_bytes=size, ttl_sec=effective_ttl)
        else:
            self._cache.set(key, value, size_bytes=size)

        # Persist to secondary backend.
        if self._config.backend == "filesystem":
            await self._fs_write(key, value)

        if self._config.backend == "redis" and self._redis_client is not None:
            try:
                payload = json.dumps(value, default=str)
                self._redis_client.setex(
                    f"harbor:{key}",
                    int(effective_ttl),
                    payload,
                )
            except Exception:
                logger.debug("Redis SET failed for key %s", key, exc_info=True)

    async def invalidate(self, key: str) -> None:
        """Remove *key* from every backend layer."""
        self._cache.remove(key)

        if self._config.backend == "filesystem":
            await self._fs_remove(key)

        if self._config.backend == "redis" and self._redis_client is not None:
            try:
                self._redis_client.delete(f"harbor:{key}")
            except Exception:
                logger.debug("Redis DELETE failed for key %s", key, exc_info=True)

    async def clear(self) -> None:
        """Flush all entries from every backend layer."""
        self._cache.clear()

        if self._config.backend == "filesystem" and hasattr(self, "_fs_path"):
            for child in self._fs_path.iterdir():
                if child.is_file():
                    child.unlink(missing_ok=True)

        if self._config.backend == "redis" and self._redis_client is not None:
            try:
                # Only clear harbor-namespaced keys.
                cursor = 0
                while True:
                    cursor, keys = self._redis_client.scan(
                        cursor=cursor, match="harbor:*", count=100
                    )
                    if keys:
                        self._redis_client.delete(*keys)
                    if cursor == 0:
                        break
            except Exception:
                logger.debug("Redis CLEAR failed", exc_info=True)

    def get_stats(self) -> CacheStats:
        """Return point-in-time cache statistics."""
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._cache.eviction_count,
            size_bytes=self._cache.size_bytes,
            max_size_bytes=self._cache.max_size_bytes,
        )

    # -- domain helpers -------------------------------------------------------

    async def cache_task_result(
        self, task_name: str, checksum: str, result: dict
    ) -> None:
        """Cache a task verification result keyed by name and checksum."""
        key = self._make_key("task_result", task_name, checksum)
        await self.set(key, result)

    async def get_cached_task_result(
        self, task_name: str, checksum: str
    ) -> dict | None:
        """Retrieve a previously cached task result."""
        key = self._make_key("task_result", task_name, checksum)
        value = await self.get(key)
        if isinstance(value, dict):
            return value
        return None

    async def cache_environment_build(
        self, env_name: str, checksum: str, image_id: str
    ) -> None:
        """Cache a Docker environment build result (image id)."""
        key = self._make_key("env_build", env_name, checksum)
        await self.set(key, {"image_id": image_id})

    async def get_cached_environment_build(
        self, env_name: str, checksum: str
    ) -> str | None:
        """Retrieve a cached Docker image id for an environment build."""
        key = self._make_key("env_build", env_name, checksum)
        value = await self.get(key)
        if isinstance(value, dict):
            return value.get("image_id")
        return None
