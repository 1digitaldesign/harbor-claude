"""Unified database manager wrapping Qdrant and PostgreSQL backends.

:class:`DatabaseManager` provides a single entry point for persisting
trial data (relational) and embeddings (vector) while keeping each
backend independent and optional.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from harbor.enterprise.database.postgres_client import PostgresIntegration
from harbor.enterprise.database.qdrant_client import QdrantIntegration, SearchResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration models
# ---------------------------------------------------------------------------


class QdrantConfig(BaseModel):
    """Connection parameters for Qdrant."""

    url: str = "localhost"
    port: int = 6333
    api_key: str | None = None


class PostgresConfig(BaseModel):
    """Connection parameters for PostgreSQL."""

    host: str = "localhost"
    port: int = 5432
    database: str = "harbor"
    user: str = "harbor"
    password: str = ""


class DatabaseConfig(BaseModel):
    """Top-level database configuration."""

    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    postgres: PostgresConfig = Field(default_factory=PostgresConfig)
    enabled: bool = False
    """When ``False`` the manager will skip all database operations silently."""


# ---------------------------------------------------------------------------
# Database manager
# ---------------------------------------------------------------------------


class DatabaseManager:
    """Facade that orchestrates both relational and vector storage.

    Usage::

        mgr = DatabaseManager()
        await mgr.initialize(DatabaseConfig(enabled=True))
        await mgr.store_trial(trial_result, embeddings=[0.1, 0.2, ...])
        similar = await mgr.query_similar_trials(task_embedding)
        await mgr.shutdown()
    """

    def __init__(self) -> None:
        self._config: DatabaseConfig | None = None
        self._postgres: PostgresIntegration | None = None
        self._qdrant: QdrantIntegration | None = None
        self._initialized = False

    # -- lifecycle ------------------------------------------------------------

    async def initialize(self, config: DatabaseConfig) -> None:
        """Connect to configured database backends and run migrations.

        Parameters
        ----------
        config:
            A :class:`DatabaseConfig` describing which backends are enabled
            and how to reach them.
        """
        self._config = config

        if not config.enabled:
            logger.info("Database integration is disabled; skipping initialization")
            return

        # -- PostgreSQL -------------------------------------------------------
        try:
            pg = PostgresIntegration(
                host=config.postgres.host,
                port=config.postgres.port,
                database=config.postgres.database,
                user=config.postgres.user,
                password=config.postgres.password,
            )
            await pg.connect()
            await pg.migrate()
            self._postgres = pg
            logger.info("PostgreSQL backend initialized")
        except ImportError:
            logger.warning(
                "asyncpg is not installed -- PostgreSQL backend unavailable.  "
                "Install with:  pip install asyncpg"
            )
        except ConnectionError as exc:
            logger.warning("Could not connect to PostgreSQL: %s", exc)

        # -- Qdrant -----------------------------------------------------------
        try:
            qd = QdrantIntegration(
                url=config.qdrant.url,
                port=config.qdrant.port,
                api_key=config.qdrant.api_key,
            )
            await qd.connect()
            self._qdrant = qd
            logger.info("Qdrant backend initialized")
        except ImportError:
            logger.warning(
                "qdrant-client is not installed -- Qdrant backend unavailable.  "
                "Install with:  pip install qdrant-client"
            )
        except ConnectionError as exc:
            logger.warning("Could not connect to Qdrant: %s", exc)

        self._initialized = True

    async def shutdown(self) -> None:
        """Gracefully close all database connections."""
        if self._postgres is not None:
            await self._postgres.disconnect()
            self._postgres = None
        if self._qdrant is not None:
            await self._qdrant.disconnect()
            self._qdrant = None
        self._initialized = False
        logger.info("DatabaseManager shut down")

    # -- helpers --------------------------------------------------------------

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def _check_enabled(self) -> bool:
        """Return ``True`` when the manager is configured and enabled."""
        if self._config is None or not self._config.enabled:
            return False
        return self._initialized

    # -- high-level operations ------------------------------------------------

    async def store_trial(
        self,
        trial_result: dict[str, Any],
        embeddings: list[float] | None = None,
    ) -> None:
        """Persist a trial result to PostgreSQL and, optionally, its
        embedding to Qdrant.

        Parameters
        ----------
        trial_result:
            Dictionary containing at least ``task_name``, ``trial_name``,
            ``agent_name``, ``reward``, ``success``, ``duration_sec``.
        embeddings:
            Optional embedding vector for the trial.  When supplied the
            vector is stored in the ``harbor_rewards`` Qdrant collection.
        """
        if not self._check_enabled():
            return

        # Relational storage
        if self._postgres is not None:
            try:
                await self._postgres.store_trial_result(trial_result)
            except Exception:
                logger.warning(
                    "Failed to store trial result in PostgreSQL", exc_info=True
                )

        # Vector storage
        if self._qdrant is not None and embeddings is not None:
            trial_id = trial_result.get("trial_name", "unknown")
            try:
                await self._qdrant.store_reward_embedding(
                    trial_id=trial_id,
                    reward_vector=embeddings,
                    metadata=trial_result,
                )
            except Exception:
                logger.warning(
                    "Failed to store trial embedding in Qdrant", exc_info=True
                )

    async def query_similar_trials(
        self,
        task_embedding: list[float],
        limit: int = 10,
    ) -> list[SearchResult]:
        """Find trials whose task embeddings are closest to *task_embedding*.

        Returns an empty list when Qdrant is unavailable.
        """
        if not self._check_enabled() or self._qdrant is None:
            return []
        try:
            return await self._qdrant.find_similar_tasks(
                query_embedding=task_embedding, limit=limit
            )
        except Exception:
            logger.warning("Qdrant similarity search failed", exc_info=True)
            return []

    async def get_analytics(self, filters: dict[str, Any]) -> dict[str, Any]:
        """Compute basic analytics over stored trial data.

        Parameters
        ----------
        filters:
            Supported keys:

            - ``task_name`` (str | None) -- restrict to a specific task.
            - ``limit`` (int) -- maximum rows to consider (default 1000).

        Returns
        -------
        dict
            Summary statistics including ``total_trials``,
            ``success_rate``, ``avg_reward``, and ``avg_duration_sec``.
        """
        if not self._check_enabled() or self._postgres is None:
            return {
                "total_trials": 0,
                "success_rate": 0.0,
                "avg_reward": 0.0,
                "avg_duration_sec": 0.0,
                "note": "Database not available",
            }

        task_name = filters.get("task_name")
        limit = filters.get("limit", 1000)

        try:
            rows = await self._postgres.get_trial_results(
                task_name=task_name, limit=limit
            )
        except Exception:
            logger.warning("Failed to fetch trial results for analytics", exc_info=True)
            return {
                "total_trials": 0,
                "success_rate": 0.0,
                "avg_reward": 0.0,
                "avg_duration_sec": 0.0,
                "error": "Query failed",
            }

        if not rows:
            return {
                "total_trials": 0,
                "success_rate": 0.0,
                "avg_reward": 0.0,
                "avg_duration_sec": 0.0,
            }

        total = len(rows)
        successes = sum(1 for r in rows if r.get("success"))
        rewards = [r["reward"] for r in rows if r.get("reward") is not None]
        durations = [r["duration_sec"] for r in rows if r.get("duration_sec") is not None]

        return {
            "total_trials": total,
            "success_rate": round(successes / total, 4) if total else 0.0,
            "avg_reward": round(sum(rewards) / len(rewards), 4) if rewards else 0.0,
            "avg_duration_sec": (
                round(sum(durations) / len(durations), 4) if durations else 0.0
            ),
        }
