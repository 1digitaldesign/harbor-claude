"""Unit tests for harbor.enterprise.cache modules."""

import time

import pytest

from harbor.enterprise.cache.manager import CacheConfig, CacheManager, CacheStats
from harbor.enterprise.cache.strategies import LRUCache, TTLCache


@pytest.mark.unit
class TestLRUCache:
    """Tests for LRUCache."""

    def test_lru_cache_basic_operations(self):
        """Set, get, and remove operations work correctly."""
        cache = LRUCache(max_size_bytes=0)  # unlimited
        cache.set("key1", "value1", size_bytes=10)
        cache.set("key2", "value2", size_bytes=10)

        assert cache.get("key1") == "value1"
        assert cache.get("key2") == "value2"
        assert cache.get("nonexistent") is None

        removed = cache.remove("key1")
        assert removed == "value1"
        assert cache.get("key1") is None

    def test_lru_cache_eviction(self):
        """LRU eviction removes the least-recently-used entry."""
        cache = LRUCache(max_size_bytes=30)
        cache.set("a", "val_a", size_bytes=10)
        cache.set("b", "val_b", size_bytes=10)
        cache.set("c", "val_c", size_bytes=10)

        # Cache is full at 30 bytes. Adding another should evict "a" (LRU).
        cache.set("d", "val_d", size_bytes=10)
        assert cache.get("a") is None
        assert cache.get("b") == "val_b"
        assert cache.get("d") == "val_d"
        assert cache.eviction_count >= 1

    def test_lru_cache_max_size(self):
        """Cache respects the max_size_bytes limit."""
        cache = LRUCache(max_size_bytes=20)
        cache.set("x", "data_x", size_bytes=15)
        assert cache.size_bytes == 15

        # This insertion exceeds the budget and evicts "x"
        cache.set("y", "data_y", size_bytes=15)
        assert cache.get("x") is None
        assert cache.get("y") == "data_y"
        assert cache.size_bytes == 15

    def test_lru_cache_update_existing_key(self):
        """Updating an existing key replaces the old entry."""
        cache = LRUCache(max_size_bytes=0)
        cache.set("k", "old", size_bytes=5)
        cache.set("k", "new", size_bytes=5)
        assert cache.get("k") == "new"
        assert len(cache) == 1

    def test_lru_cache_clear(self):
        """Clear removes all entries."""
        cache = LRUCache(max_size_bytes=0)
        cache.set("a", 1, size_bytes=10)
        cache.set("b", 2, size_bytes=10)
        cache.clear()
        assert len(cache) == 0
        assert cache.size_bytes == 0


@pytest.mark.unit
class TestTTLCache:
    """Tests for TTLCache."""

    def test_ttl_cache_expiration(self):
        """Entries expire after their TTL."""
        cache = TTLCache(max_size_bytes=0, default_ttl_sec=0.05)
        cache.set("ephemeral", "data", size_bytes=10)
        assert cache.get("ephemeral") == "data"

        # Wait for expiration
        time.sleep(0.1)
        assert cache.get("ephemeral") is None

    def test_ttl_cache_not_expired(self):
        """Entries are accessible before their TTL expires."""
        cache = TTLCache(max_size_bytes=0, default_ttl_sec=10.0)
        cache.set("persistent", "data", size_bytes=10)
        assert cache.get("persistent") == "data"

    def test_ttl_cache_per_entry_ttl(self):
        """Per-entry TTL overrides the default."""
        cache = TTLCache(max_size_bytes=0, default_ttl_sec=10.0)
        cache.set("short_lived", "data", size_bytes=10, ttl_sec=0.05)
        assert cache.get("short_lived") == "data"

        time.sleep(0.1)
        assert cache.get("short_lived") is None

    def test_ttl_cache_evict_expired(self):
        """evict_expired eagerly removes all expired entries."""
        cache = TTLCache(max_size_bytes=0, default_ttl_sec=0.05)
        cache.set("a", 1, size_bytes=10)
        cache.set("b", 2, size_bytes=10)

        time.sleep(0.1)
        removed = cache.evict_expired()
        assert removed == 2
        assert len(cache) == 0


@pytest.mark.unit
class TestCacheConfig:
    """Tests for CacheConfig model."""

    def test_cache_config_defaults(self):
        """CacheConfig has correct default values."""
        config = CacheConfig()
        assert config.backend == "memory"
        assert config.max_size_mb == 512
        assert config.default_ttl_sec == 3600.0
        assert config.eviction_policy == "lru"
        assert config.filesystem_path is None
        assert config.redis_url is None


@pytest.mark.unit
class TestCacheStats:
    """Tests for CacheStats model."""

    def test_cache_stats_hit_rate(self):
        """Hit rate is computed correctly from hits and misses."""
        stats = CacheStats(hits=75, misses=25)
        assert stats.hit_rate == pytest.approx(0.75)

    def test_cache_stats_zero_requests(self):
        """Hit rate is 0.0 when there are no accesses."""
        stats = CacheStats(hits=0, misses=0)
        assert stats.hit_rate == 0.0


@pytest.mark.unit
class TestCacheManager:
    """Tests for CacheManager."""

    @pytest.fixture
    def manager(self):
        """Create a memory-backed CacheManager."""
        return CacheManager(CacheConfig(backend="memory", max_size_mb=1))

    def test_cache_manager_memory_backend(self, manager):
        """Manager initialises with a memory backend without errors."""
        stats = manager.get_stats()
        assert stats.hits == 0
        assert stats.misses == 0

    async def test_cache_manager_set_get(self, manager):
        """Set and get operations work through the manager."""
        await manager.set("test_key", {"answer": 42})
        result = await manager.get("test_key")
        assert result == {"answer": 42}

        stats = manager.get_stats()
        assert stats.hits == 1

    async def test_cache_manager_invalidate(self, manager):
        """Invalidate removes a key from the cache."""
        await manager.set("to_remove", "value")
        await manager.invalidate("to_remove")
        result = await manager.get("to_remove")
        assert result is None

    async def test_cache_manager_clear(self, manager):
        """Clear removes all entries from the cache."""
        await manager.set("k1", "v1")
        await manager.set("k2", "v2")
        await manager.clear()

        assert await manager.get("k1") is None
        assert await manager.get("k2") is None

    async def test_cache_task_result(self, manager):
        """Cache and retrieve a task result using domain helpers."""
        result = {"reward": 0.95, "success": True}
        await manager.cache_task_result("task-1", "abc123", result)
        cached = await manager.get_cached_task_result("task-1", "abc123")
        assert cached == result

    async def test_cache_environment_build(self, manager):
        """Cache and retrieve an environment build image ID."""
        await manager.cache_environment_build("env-test", "sha256:abc", "img-001")
        image_id = await manager.get_cached_environment_build("env-test", "sha256:abc")
        assert image_id == "img-001"

    async def test_cache_manager_miss_counted(self, manager):
        """Cache miss is counted in stats."""
        result = await manager.get("nonexistent_key")
        assert result is None
        stats = manager.get_stats()
        assert stats.misses == 1
