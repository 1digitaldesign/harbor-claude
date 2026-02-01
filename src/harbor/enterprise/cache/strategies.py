"""Cache eviction strategies for the Harbor enterprise caching layer.

Provides LRU (Least Recently Used) and TTL (Time-To-Live) cache
implementations backed by standard library data structures.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _CacheEntry:
    """Internal representation of a cached item."""

    value: Any
    size_bytes: int = 0
    created_at: float = field(default_factory=time.monotonic)
    ttl_sec: float | None = None


class LRUCache:
    """Least-Recently-Used cache backed by :class:`collections.OrderedDict`.

    Items that have not been accessed recently are evicted first when the
    cache reaches its maximum size.

    Parameters
    ----------
    max_size_bytes:
        Maximum total size (in bytes) the cache is allowed to occupy.
        A value of ``0`` means unlimited.
    """

    def __init__(self, max_size_bytes: int = 0) -> None:
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._max_size_bytes = max_size_bytes
        self._current_size_bytes = 0
        self._eviction_count = 0

    # -- public helpers -------------------------------------------------------

    @property
    def size_bytes(self) -> int:
        """Return the current total size in bytes of all cached entries."""
        return self._current_size_bytes

    @property
    def eviction_count(self) -> int:
        """Return the cumulative number of evictions performed."""
        return self._eviction_count

    @property
    def max_size_bytes(self) -> int:
        return self._max_size_bytes

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: str) -> bool:
        return key in self._store

    # -- core operations ------------------------------------------------------

    def get(self, key: str) -> Any | None:
        """Retrieve a value from the cache.

        Moves the accessed key to the *end* of the ordered dict so that
        it becomes the most-recently-used entry.

        Returns ``None`` when the key is not present.
        """
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key].value

    def set(self, key: str, value: Any, size_bytes: int = 0) -> None:
        """Insert or update *key* with *value*.

        If the key already exists its size contribution is updated.  After
        insertion the cache is trimmed (via :meth:`evict`) until it fits
        within *max_size_bytes*.
        """
        if key in self._store:
            old_entry = self._store.pop(key)
            self._current_size_bytes -= old_entry.size_bytes

        entry = _CacheEntry(value=value, size_bytes=size_bytes)
        self._store[key] = entry
        self._store.move_to_end(key)
        self._current_size_bytes += size_bytes

        # Evict until we are within budget (skip when unlimited).
        while self._max_size_bytes > 0 and self._current_size_bytes > self._max_size_bytes:
            evicted = self.evict()
            if evicted is None:
                break

    def remove(self, key: str) -> Any | None:
        """Remove *key* from the cache.  Returns the value or ``None``."""
        if key not in self._store:
            return None
        entry = self._store.pop(key)
        self._current_size_bytes -= entry.size_bytes
        return entry.value

    def evict(self) -> tuple[str, Any] | None:
        """Evict the *least-recently-used* entry.

        Returns a ``(key, value)`` tuple for the evicted item, or ``None``
        when the cache is empty.
        """
        if not self._store:
            return None
        key, entry = self._store.popitem(last=False)
        self._current_size_bytes -= entry.size_bytes
        self._eviction_count += 1
        return key, entry.value

    def clear(self) -> None:
        """Remove every entry from the cache."""
        self._store.clear()
        self._current_size_bytes = 0


class TTLCache(LRUCache):
    """LRU cache extended with per-entry Time-To-Live expiration.

    Entries that exceed their TTL are treated as absent and removed lazily
    on the next access.

    Parameters
    ----------
    max_size_bytes:
        Maximum total cached data size.
    default_ttl_sec:
        Default time-to-live applied when a specific TTL is not supplied
        to :meth:`set`.  ``None`` means entries never expire by default.
    """

    def __init__(
        self,
        max_size_bytes: int = 0,
        default_ttl_sec: float | None = None,
    ) -> None:
        super().__init__(max_size_bytes=max_size_bytes)
        self._default_ttl_sec = default_ttl_sec

    # -- TTL helpers ----------------------------------------------------------

    def is_expired(self, key: str) -> bool:
        """Return ``True`` when *key* exists but has exceeded its TTL."""
        if key not in self._store:
            return False
        entry = self._store[key]
        if entry.ttl_sec is None:
            return False
        return (time.monotonic() - entry.created_at) > entry.ttl_sec

    # -- overrides ------------------------------------------------------------

    def get(self, key: str) -> Any | None:
        """Retrieve a cached value, returning ``None`` for expired entries."""
        if self.is_expired(key):
            self.remove(key)
            return None
        return super().get(key)

    def set(
        self,
        key: str,
        value: Any,
        size_bytes: int = 0,
        ttl_sec: float | None = None,
    ) -> None:
        """Insert or update *key* with optional per-entry TTL.

        When *ttl_sec* is ``None`` the instance-level ``default_ttl_sec`` is
        used.
        """
        effective_ttl = ttl_sec if ttl_sec is not None else self._default_ttl_sec

        # Delegate size-management to the parent.
        super().set(key, value, size_bytes=size_bytes)

        # Patch the entry with TTL metadata *after* insertion so that the
        # parent's eviction bookkeeping is not bypassed.
        if key in self._store:
            self._store[key].ttl_sec = effective_ttl
            self._store[key].created_at = time.monotonic()

    def evict_expired(self) -> int:
        """Eagerly remove all expired entries.

        Returns the number of entries removed.
        """
        expired_keys = [k for k in self._store if self.is_expired(k)]
        for k in expired_keys:
            self.remove(k)
        return len(expired_keys)
