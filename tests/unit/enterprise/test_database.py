"""Unit tests for harbor.enterprise.database modules."""

import pytest

from harbor.enterprise.database.manager import (
    DatabaseConfig,
    DatabaseManager,
    PostgresConfig,
    QdrantConfig,
)
from harbor.enterprise.database.qdrant_client import SearchResult


@pytest.mark.unit
class TestSearchResult:
    """Tests for SearchResult model."""

    def test_search_result_model(self):
        """Create a search result with all fields."""
        result = SearchResult(
            id="point-001",
            score=0.95,
            payload={"task_name": "swe-bench-1", "reward": 1.0},
        )
        assert result.id == "point-001"
        assert result.score == 0.95
        assert result.payload["task_name"] == "swe-bench-1"

    def test_search_result_empty_payload(self):
        """Search result with default empty payload."""
        result = SearchResult(id="p1", score=0.5)
        assert result.payload == {}


@pytest.mark.unit
class TestDatabaseConfigs:
    """Tests for database configuration models."""

    def test_qdrant_config_defaults(self):
        """QdrantConfig has correct default values."""
        config = QdrantConfig()
        assert config.url == "localhost"
        assert config.port == 6333
        assert config.api_key is None

    def test_postgres_config_defaults(self):
        """PostgresConfig has correct default values."""
        config = PostgresConfig()
        assert config.host == "localhost"
        assert config.port == 5432
        assert config.database == "harbor"
        assert config.user == "harbor"
        assert config.password == ""

    def test_database_config_disabled_by_default(self):
        """DatabaseConfig is disabled by default."""
        config = DatabaseConfig()
        assert config.enabled is False
        assert isinstance(config.qdrant, QdrantConfig)
        assert isinstance(config.postgres, PostgresConfig)


@pytest.mark.unit
class TestDatabaseManager:
    """Tests for DatabaseManager."""

    def test_database_manager_not_enabled(self):
        """DatabaseManager without enabled config skips operations."""
        manager = DatabaseManager()
        assert manager.is_initialized is False

    async def test_database_manager_initialize_disabled(self):
        """Initialize with disabled config does not set up backends."""
        manager = DatabaseManager()
        config = DatabaseConfig(enabled=False)
        await manager.initialize(config)

        # Should not be initialized since enabled=False
        assert manager.is_initialized is False
        assert manager._postgres is None
        assert manager._qdrant is None

    async def test_database_manager_store_trial_disabled(self):
        """Storing a trial when not enabled is a no-op."""
        manager = DatabaseManager()
        # This should not raise
        await manager.store_trial(
            {"task_name": "test", "reward": 1.0}, embeddings=[0.1, 0.2]
        )

    async def test_database_manager_query_similar_disabled(self):
        """Querying similar trials when not enabled returns empty list."""
        manager = DatabaseManager()
        results = await manager.query_similar_trials([0.1, 0.2, 0.3])
        assert results == []

    async def test_database_manager_get_analytics_disabled(self):
        """Get analytics when not enabled returns zeroed result."""
        manager = DatabaseManager()
        analytics = await manager.get_analytics({"task_name": "test"})
        assert analytics["total_trials"] == 0
        assert "note" in analytics or "error" not in analytics

    async def test_database_manager_shutdown_idempotent(self):
        """Shutdown when not initialized is safe."""
        manager = DatabaseManager()
        await manager.shutdown()
        assert manager.is_initialized is False
