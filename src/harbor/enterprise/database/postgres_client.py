"""PostgreSQL integration for Harbor enterprise.

:class:`PostgresIntegration` wraps the ``asyncpg`` library and provides
typed helpers for storing / querying trial results and validation history.

The module degrades gracefully when ``asyncpg`` is not installed, raising
a clear :class:`ImportError` at connection time.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Schema version managed by this module.  Bump when migration SQL changes.
_SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# DDL executed during migrate()
# ---------------------------------------------------------------------------

_MIGRATION_SQL = """
-- Harbor enterprise schema v{version}

CREATE TABLE IF NOT EXISTS harbor_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

INSERT INTO harbor_meta (key, value)
VALUES ('schema_version', '{version}')
ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;

CREATE TABLE IF NOT EXISTS trial_results (
    id              SERIAL PRIMARY KEY,
    task_name       TEXT,
    trial_name      TEXT,
    agent_name      TEXT,
    reward          DOUBLE PRECISION,
    success         BOOLEAN,
    duration_sec    DOUBLE PRECISION,
    metadata        JSONB DEFAULT '{{}}',
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_trial_results_task
    ON trial_results (task_name);
CREATE INDEX IF NOT EXISTS idx_trial_results_created
    ON trial_results (created_at);

CREATE TABLE IF NOT EXISTS validation_results (
    id              SERIAL PRIMARY KEY,
    task_name       TEXT NOT NULL,
    validation_data JSONB DEFAULT '{{}}',
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_validation_results_task
    ON validation_results (task_name);
""".format(version=_SCHEMA_VERSION)


# ---------------------------------------------------------------------------
# PostgreSQL integration
# ---------------------------------------------------------------------------


class PostgresIntegration:
    """Async PostgreSQL client for the Harbor enterprise data layer.

    Parameters
    ----------
    host:
        Database server hostname.
    port:
        Database server port.
    database:
        Database name to connect to.
    user:
        PostgreSQL user.
    password:
        PostgreSQL password.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        database: str = "harbor",
        user: str = "harbor",
        password: str = "",
    ) -> None:
        self._host = host
        self._port = port
        self._database = database
        self._user = user
        self._password = password
        self._pool: Any = None  # asyncpg.Pool when connected

    # -- lifecycle ------------------------------------------------------------

    async def connect(self) -> None:
        """Create a connection pool to the PostgreSQL server.

        Raises
        ------
        ImportError
            When ``asyncpg`` is not installed.
        ConnectionError
            When the database cannot be reached.
        """
        try:
            import asyncpg  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "The 'asyncpg' package is required for PostgreSQL integration.  "
                "Install it with:  pip install asyncpg"
            ) from exc

        try:
            self._pool = await asyncpg.create_pool(
                host=self._host,
                port=self._port,
                database=self._database,
                user=self._user,
                password=self._password,
                min_size=2,
                max_size=10,
            )
            logger.info(
                "Connected to PostgreSQL at %s:%s/%s",
                self._host,
                self._port,
                self._database,
            )
        except Exception as exc:
            self._pool = None
            raise ConnectionError(
                f"Could not connect to PostgreSQL at "
                f"{self._host}:{self._port}/{self._database}: {exc}"
            ) from exc

    async def disconnect(self) -> None:
        """Close the connection pool."""
        if self._pool is not None:
            try:
                await self._pool.close()
            except Exception:
                logger.debug("Error closing PostgreSQL pool", exc_info=True)
            finally:
                self._pool = None
            logger.info("Disconnected from PostgreSQL")

    # -- helpers --------------------------------------------------------------

    def _require_pool(self) -> Any:
        """Return the active pool or raise."""
        if self._pool is None:
            raise RuntimeError(
                "PostgresIntegration is not connected.  "
                "Call 'await connect()' first."
            )
        return self._pool

    # -- generic query --------------------------------------------------------

    async def execute(
        self, query: str, params: tuple[Any, ...] | None = None
    ) -> list[dict[str, Any]]:
        """Execute an arbitrary SQL query and return rows as dicts.

        Parameters
        ----------
        query:
            SQL string.  Use ``$1``, ``$2``, ... for parameter placeholders
            (asyncpg uses the PostgreSQL native parameter syntax).
        params:
            Positional parameters to bind into the query.

        Returns
        -------
        list[dict]
            Each row as an ``{column: value}`` dictionary.
        """
        pool = self._require_pool()
        async with pool.acquire() as conn:
            if params:
                rows = await conn.fetch(query, *params)
            else:
                rows = await conn.fetch(query)
            return [dict(r) for r in rows]

    # -- trial results --------------------------------------------------------

    async def store_trial_result(self, trial_result: dict[str, Any]) -> None:
        """Persist a trial result row.

        Expected keys in *trial_result*: ``task_name``, ``trial_name``,
        ``agent_name``, ``reward``, ``success``, ``duration_sec``.  Any
        additional keys are stored in the ``metadata`` JSONB column.
        """
        pool = self._require_pool()
        known_keys = {
            "task_name",
            "trial_name",
            "agent_name",
            "reward",
            "success",
            "duration_sec",
        }
        metadata = {k: v for k, v in trial_result.items() if k not in known_keys}

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO trial_results
                    (task_name, trial_name, agent_name, reward, success, duration_sec, metadata)
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                """,
                trial_result.get("task_name"),
                trial_result.get("trial_name"),
                trial_result.get("agent_name"),
                trial_result.get("reward"),
                trial_result.get("success"),
                trial_result.get("duration_sec"),
                json.dumps(metadata, default=str),
            )

    async def get_trial_results(
        self,
        task_name: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve trial result rows, optionally filtered by task name.

        Parameters
        ----------
        task_name:
            When provided, only trials for this task are returned.
        limit:
            Maximum number of rows to return (newest first).
        """
        pool = self._require_pool()
        async with pool.acquire() as conn:
            if task_name is not None:
                rows = await conn.fetch(
                    """
                    SELECT * FROM trial_results
                    WHERE task_name = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    task_name,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT * FROM trial_results
                    ORDER BY created_at DESC
                    LIMIT $1
                    """,
                    limit,
                )
            return [dict(r) for r in rows]

    # -- validation results ---------------------------------------------------

    async def store_validation_result(
        self, task_name: str, validation_data: dict[str, Any]
    ) -> None:
        """Persist a validation / verification result for a task."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO validation_results (task_name, validation_data)
                VALUES ($1, $2::jsonb)
                """,
                task_name,
                json.dumps(validation_data, default=str),
            )

    async def get_validation_history(
        self, task_name: str
    ) -> list[dict[str, Any]]:
        """Return all validation results for *task_name*, newest first."""
        pool = self._require_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM validation_results
                WHERE task_name = $1
                ORDER BY created_at DESC
                """,
                task_name,
            )
            return [dict(r) for r in rows]

    # -- schema management ----------------------------------------------------

    async def get_schema_version(self) -> str:
        """Return the current schema version from the ``harbor_meta`` table.

        Returns ``"0.0.0"`` when the meta table does not yet exist.
        """
        pool = self._require_pool()
        async with pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    "SELECT value FROM harbor_meta WHERE key = 'schema_version'"
                )
                if row is not None:
                    return row["value"]
            except Exception:
                # Table likely does not exist yet.
                pass
            return "0.0.0"

    async def migrate(self) -> None:
        """Apply database migrations.

        Currently runs the full DDL idempotently (``CREATE ... IF NOT EXISTS``).
        """
        pool = self._require_pool()
        async with pool.acquire() as conn:
            await conn.execute(_MIGRATION_SQL)
        logger.info("Database migrated to schema version %s", _SCHEMA_VERSION)
