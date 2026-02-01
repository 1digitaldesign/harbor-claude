"""Integration tests for the enterprise caching layer.

Tests the CacheManager full lifecycle (set/get/invalidate/clear), domain
helpers for task results and environment builds, and eviction under memory
pressure.
"""

from __future__ import annotations

import pytest

from harbor.enterprise.cache.manager import CacheConfig, CacheManager, CacheStats


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestCacheIntegration:
    """Integration tests for CacheManager using the in-memory backend."""

    async def test_cache_manager_full_lifecycle(self) -> None:
        """Set, get, invalidate, and clear entries through the manager."""
        config = CacheConfig(backend="memory", max_size_mb=1, default_ttl_sec=300.0)
        cm = CacheManager(config)

        # SET
        await cm.set("key1", {"data": "hello"})
        await cm.set("key2", [1, 2, 3])

        # GET -- hits
        val1 = await cm.get("key1")
        assert val1 == {"data": "hello"}

        val2 = await cm.get("key2")
        assert val2 == [1, 2, 3]

        # GET -- miss
        val3 = await cm.get("nonexistent")
        assert val3 is None

        # INVALIDATE
        await cm.invalidate("key1")
        assert await cm.get("key1") is None

        # key2 should still be there
        assert await cm.get("key2") == [1, 2, 3]

        # CLEAR
        await cm.clear()
        assert await cm.get("key2") is None

    async def test_cache_task_result_workflow(self) -> None:
        """Cache and retrieve a task verification result using the
        domain helper methods."""
        cm = CacheManager(CacheConfig(backend="memory", max_size_mb=10))

        task_name = "my-task"
        checksum = "abc123"
        result = {"reward": 0.85, "passed": True, "details": {"a": 1}}

        # Store
        await cm.cache_task_result(task_name, checksum, result)

        # Retrieve
        cached = await cm.get_cached_task_result(task_name, checksum)
        assert cached is not None
        assert cached["reward"] == 0.85
        assert cached["passed"] is True

        # Different checksum -> miss
        assert await cm.get_cached_task_result(task_name, "xyz789") is None

    async def test_cache_environment_build_workflow(self) -> None:
        """Cache and retrieve a Docker environment build image id."""
        cm = CacheManager(CacheConfig(backend="memory", max_size_mb=10))

        env_name = "swebench-env"
        checksum = "sha256:deadbeef"
        image_id = "harbor-swebench:latest"

        await cm.cache_environment_build(env_name, checksum, image_id)

        cached_image = await cm.get_cached_environment_build(env_name, checksum)
        assert cached_image == image_id

        # Wrong checksum -> miss
        assert await cm.get_cached_environment_build(env_name, "sha256:baad") is None

    async def test_cache_eviction_under_pressure(self) -> None:
        """When the cache exceeds its max size, LRU eviction removes the
        oldest entries."""
        # Very small cache: 256 bytes
        config = CacheConfig(backend="memory", max_size_mb=0)
        cm = CacheManager(config)
        # Override internal cache to a tiny max
        cm._cache._max_size_bytes = 256

        # Insert entries until eviction happens
        for i in range(50):
            await cm.set(f"k-{i}", f"value-{i}" * 10)

        stats = cm.get_stats()
        assert isinstance(stats, CacheStats)
        assert stats.evictions > 0
        assert stats.size_bytes <= 256

    async def test_cache_stats_tracking(self) -> None:
        """CacheStats hit rate and counters reflect actual access patterns."""
        cm = CacheManager(CacheConfig(backend="memory", max_size_mb=10))

        await cm.set("k1", "v1")

        # 2 hits
        await cm.get("k1")
        await cm.get("k1")
        # 1 miss
        await cm.get("missing")

        stats = cm.get_stats()
        assert stats.hits == 2
        assert stats.misses == 1
        assert stats.hit_rate == pytest.approx(2.0 / 3.0)

    async def test_cache_ttl_expiration(self) -> None:
        """Entries with a very short TTL are treated as expired on next access."""
        import time

        cm = CacheManager(CacheConfig(backend="memory", max_size_mb=10, default_ttl_sec=0.01))

        await cm.set("ttl-key", "ttl-val")

        # Immediately after set, it should be readable
        assert await cm.get("ttl-key") == "ttl-val"

        # Wait for TTL to expire
        time.sleep(0.05)

        # After expiration the entry is gone
        assert await cm.get("ttl-key") is None

    async def test_cache_filesystem_backend(self, tmp_path) -> None:
        """Filesystem backend persists entries to disk and reads them back."""
        config = CacheConfig(
            backend="filesystem",
            max_size_mb=10,
            filesystem_path=str(tmp_path / "cache"),
        )
        cm = CacheManager(config)

        await cm.set("fs-key", {"saved": True})

        # Read from memory (L1)
        val = await cm.get("fs-key")
        assert val == {"saved": True}

        # Evict from L1 and read from disk
        cm._cache.remove("fs-key")
        val2 = await cm.get("fs-key")
        assert val2 == {"saved": True}

        # Invalidate removes from both layers
        await cm.invalidate("fs-key")
        cm._cache.remove("fs-key")  # ensure L1 is empty
        assert await cm.get("fs-key") is None

    async def test_cache_clear_filesystem(self, tmp_path) -> None:
        """clear() removes all files from the filesystem backend."""
        config = CacheConfig(
            backend="filesystem",
            max_size_mb=10,
            filesystem_path=str(tmp_path / "cache"),
        )
        cm = CacheManager(config)

        for i in range(5):
            await cm.set(f"fk-{i}", f"fv-{i}")

        await cm.clear()

        for i in range(5):
            assert await cm.get(f"fk-{i}") is None
