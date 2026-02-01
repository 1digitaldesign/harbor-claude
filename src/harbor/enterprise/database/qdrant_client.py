"""Qdrant vector-database integration for Harbor enterprise.

:class:`QdrantIntegration` wraps the ``qdrant-client`` library and
provides domain-specific helpers for storing and querying task embeddings,
reward vectors, and general-purpose vector search.

The module degrades gracefully when ``qdrant-client`` is not installed,
raising a clear :class:`ImportError` at connection time rather than at
import time.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class SearchResult(BaseModel):
    """A single result returned by a vector similarity search."""

    id: str
    score: float
    payload: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Qdrant integration
# ---------------------------------------------------------------------------


class QdrantIntegration:
    """Async facade around the Qdrant vector database.

    Parameters
    ----------
    url:
        Hostname or URL of the Qdrant server.
    port:
        gRPC/REST port for the Qdrant server.
    api_key:
        Optional API key for authenticated clusters.
    """

    def __init__(
        self,
        url: str = "localhost",
        port: int = 6333,
        api_key: str | None = None,
    ) -> None:
        self._url = url
        self._port = port
        self._api_key = api_key
        self._client: Any = None  # qdrant_client.QdrantClient when connected

    # -- lifecycle ------------------------------------------------------------

    async def connect(self) -> None:
        """Establish a connection to the Qdrant server.

        Raises
        ------
        ImportError
            When the ``qdrant-client`` package is not installed.
        ConnectionError
            When the server cannot be reached.
        """
        try:
            from qdrant_client import QdrantClient  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "The 'qdrant-client' package is required for Qdrant integration.  "
                "Install it with:  pip install qdrant-client"
            ) from exc

        try:
            self._client = QdrantClient(
                url=self._url,
                port=self._port,
                api_key=self._api_key,
                prefer_grpc=False,
            )
            # Perform a quick connectivity check.
            self._client.get_collections()
            logger.info(
                "Connected to Qdrant at %s:%s", self._url, self._port
            )
        except Exception as exc:
            self._client = None
            raise ConnectionError(
                f"Could not connect to Qdrant at {self._url}:{self._port}: {exc}"
            ) from exc

    async def disconnect(self) -> None:
        """Close the Qdrant client connection."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                logger.debug("Error closing Qdrant client", exc_info=True)
            finally:
                self._client = None
            logger.info("Disconnected from Qdrant")

    # -- helpers --------------------------------------------------------------

    def _require_client(self) -> Any:
        """Return the active client or raise."""
        if self._client is None:
            raise RuntimeError(
                "QdrantIntegration is not connected.  Call 'await connect()' first."
            )
        return self._client

    # -- collection management ------------------------------------------------

    async def create_collection(
        self,
        name: str,
        vector_size: int,
        distance: str = "cosine",
    ) -> None:
        """Create a new Qdrant collection if it does not already exist.

        Parameters
        ----------
        name:
            Collection name.
        vector_size:
            Dimensionality of the vectors to be stored.
        distance:
            Distance metric -- one of ``"cosine"``, ``"euclid"``, or ``"dot"``.
        """
        client = self._require_client()
        try:
            from qdrant_client.models import Distance, VectorParams  # type: ignore[import-untyped]

            distance_map: dict[str, Any] = {
                "cosine": Distance.COSINE,
                "euclid": Distance.EUCLID,
                "dot": Distance.DOT,
            }
            dist_enum = distance_map.get(distance.lower())
            if dist_enum is None:
                raise ValueError(
                    f"Unsupported distance metric: {distance!r}.  "
                    f"Choose from {list(distance_map)}"
                )

            # Only create if not already present.
            existing = {c.name for c in client.get_collections().collections}
            if name in existing:
                logger.debug("Collection %r already exists, skipping creation", name)
                return

            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=vector_size, distance=dist_enum),
            )
            logger.info("Created Qdrant collection %r (dim=%d, dist=%s)", name, vector_size, distance)
        except ImportError as exc:
            raise ImportError(
                "qdrant-client models could not be imported.  "
                "Ensure 'qdrant-client' is installed."
            ) from exc

    # -- CRUD operations ------------------------------------------------------

    async def store_embedding(
        self,
        collection: str,
        id: str,
        vector: list[float],
        payload: dict[str, Any],
    ) -> None:
        """Upsert a single embedding into *collection*.

        Parameters
        ----------
        collection:
            Target collection name.
        id:
            Unique identifier for the point.
        vector:
            The embedding vector.
        payload:
            Arbitrary metadata stored alongside the vector.
        """
        client = self._require_client()
        try:
            from qdrant_client.models import PointStruct  # type: ignore[import-untyped]

            client.upsert(
                collection_name=collection,
                points=[PointStruct(id=id, vector=vector, payload=payload)],
            )
        except ImportError as exc:
            raise ImportError(
                "qdrant-client models could not be imported."
            ) from exc

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 10,
    ) -> list[SearchResult]:
        """Perform a nearest-neighbour search.

        Parameters
        ----------
        collection:
            Collection to search in.
        query_vector:
            The query embedding.
        limit:
            Maximum number of results to return.

        Returns
        -------
        list[SearchResult]
            Matching points ordered by descending similarity score.
        """
        client = self._require_client()
        raw_results = client.search(
            collection_name=collection,
            query_vector=query_vector,
            limit=limit,
        )
        return [
            SearchResult(
                id=str(r.id),
                score=r.score,
                payload=r.payload or {},
            )
            for r in raw_results
        ]

    # -- domain helpers -------------------------------------------------------

    async def store_task_embedding(
        self,
        task_name: str,
        embedding: list[float],
        metadata: dict[str, Any],
    ) -> None:
        """Store an embedding for a benchmark task.

        The point is stored in the ``harbor_tasks`` collection.
        """
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"task:{task_name}"))
        payload = {**metadata, "task_name": task_name}
        await self.store_embedding(
            collection="harbor_tasks",
            id=point_id,
            vector=embedding,
            payload=payload,
        )

    async def find_similar_tasks(
        self,
        query_embedding: list[float],
        limit: int = 5,
    ) -> list[SearchResult]:
        """Find tasks whose embeddings are most similar to *query_embedding*."""
        return await self.search(
            collection="harbor_tasks",
            query_vector=query_embedding,
            limit=limit,
        )

    async def store_reward_embedding(
        self,
        trial_id: str,
        reward_vector: list[float],
        metadata: dict[str, Any],
    ) -> None:
        """Store a reward-space embedding for a completed trial.

        The point is stored in the ``harbor_rewards`` collection.
        """
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"reward:{trial_id}"))
        payload = {**metadata, "trial_id": trial_id}
        await self.store_embedding(
            collection="harbor_rewards",
            id=point_id,
            vector=reward_vector,
            payload=payload,
        )
