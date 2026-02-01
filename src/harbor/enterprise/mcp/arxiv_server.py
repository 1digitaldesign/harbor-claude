"""
ArXiv MCP (Model Context Protocol) server for Harbor.

Provides a server that exposes arXiv paper fetching, searching, and downloading
capabilities through the Model Context Protocol interface.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ArxivMCPConfig(BaseModel):
    """Configuration for the ArXiv MCP server."""

    host: str = "localhost"
    port: int = 8766
    cache_dir: str = "/tmp/arxiv_cache"
    max_cache_size_mb: int = 1024
    rate_limit_per_sec: float = 3.0
    download_timeout_sec: float = 60.0


class MCPRequest(BaseModel):
    """A Model Context Protocol request."""

    method: str
    params: dict[str, Any]
    id: str | None = None


class MCPError(BaseModel):
    """An error returned in an MCP response."""

    code: int
    message: str


class MCPResponse(BaseModel):
    """A Model Context Protocol response."""

    result: Any | None = None
    error: MCPError | None = None
    id: str | None = None


class PaperMetadata(BaseModel):
    """Metadata for an arXiv paper."""

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    published: str
    updated: str
    categories: list[str]
    pdf_url: str
    doi: str | None = None


class ArxivMCPServer:
    """
    Model Context Protocol server for arXiv paper access.

    Exposes arXiv paper fetching, searching, and downloading capabilities
    through a structured request/response protocol. Implements rate limiting
    and caching per arXiv API guidelines.
    """

    METHOD_MAP: dict[str, str] = {
        "arxiv.fetch_paper": "_handle_fetch_paper",
        "arxiv.download_paper": "_handle_download_paper",
        "arxiv.search_papers": "_handle_search_papers",
        "arxiv.get_abstract": "_handle_get_abstract",
    }

    def __init__(self, config: ArxivMCPConfig) -> None:
        self.config = config
        self._server: asyncio.AbstractServer | None = None
        self._running = False
        self._fetcher: Any | None = None
        self._cache_dir = Path(config.cache_dir)

    async def start(self) -> None:
        """Start the MCP server and begin accepting connections."""
        from harbor.enterprise.mcp.paper_fetcher import PaperFetcher

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._fetcher = PaperFetcher(
            cache_dir=self._cache_dir,
            rate_limit_per_sec=self.config.rate_limit_per_sec,
            download_timeout_sec=self.config.download_timeout_sec,
        )
        self._server = await asyncio.start_server(
            self._connection_handler,
            self.config.host,
            self.config.port,
        )
        self._running = True
        logger.info(
            "ArXiv MCP server started on %s:%d",
            self.config.host,
            self.config.port,
        )

    async def stop(self) -> None:
        """Stop the MCP server and release resources."""
        self._running = False
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        logger.info("ArXiv MCP server stopped")

    async def _connection_handler(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handle an individual client connection."""
        try:
            while self._running:
                data = await reader.readline()
                if not data:
                    break
                try:
                    raw = json.loads(data.decode("utf-8"))
                    request = MCPRequest(**raw)
                    response = await self.handle_request(request)
                except json.JSONDecodeError:
                    response = MCPResponse(
                        error=MCPError(code=-32700, message="Parse error"),
                    )
                except Exception as exc:
                    response = MCPResponse(
                        error=MCPError(code=-32603, message=str(exc)),
                    )
                writer.write(
                    (response.model_dump_json() + "\n").encode("utf-8")
                )
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def handle_request(self, request: MCPRequest) -> MCPResponse:
        """
        Route an MCP request to the appropriate handler.

        Args:
            request: The incoming MCP request.

        Returns:
            An MCPResponse with either a result or an error.
        """
        handler_name = self.METHOD_MAP.get(request.method)
        if handler_name is None:
            return MCPResponse(
                error=MCPError(
                    code=-32601,
                    message=f"Method not found: {request.method}",
                ),
                id=request.id,
            )

        handler = getattr(self, handler_name)
        try:
            result = await handler(request.params)
            return MCPResponse(result=result, id=request.id)
        except Exception as exc:
            logger.exception("Error handling request %s", request.method)
            return MCPResponse(
                error=MCPError(code=-32000, message=str(exc)),
                id=request.id,
            )

    async def _handle_fetch_paper(self, params: dict[str, Any]) -> dict:
        """Handle arxiv.fetch_paper requests."""
        arxiv_id = params.get("arxiv_id")
        if not arxiv_id:
            raise ValueError("Missing required parameter: arxiv_id")
        metadata = await self.fetch_paper(arxiv_id)
        return metadata.model_dump()

    async def _handle_download_paper(self, params: dict[str, Any]) -> dict:
        """Handle arxiv.download_paper requests."""
        arxiv_id = params.get("arxiv_id")
        target_dir = params.get("target_dir", str(self._cache_dir))
        if not arxiv_id:
            raise ValueError("Missing required parameter: arxiv_id")
        path = await self.download_paper(arxiv_id, Path(target_dir))
        return {"path": str(path), "arxiv_id": arxiv_id}

    async def _handle_search_papers(self, params: dict[str, Any]) -> list:
        """Handle arxiv.search_papers requests."""
        query = params.get("query")
        max_results = params.get("max_results", 10)
        if not query:
            raise ValueError("Missing required parameter: query")
        results = await self.search_papers(query, max_results=max_results)
        return [r.model_dump() for r in results]

    async def _handle_get_abstract(self, params: dict[str, Any]) -> dict:
        """Handle arxiv.get_abstract requests."""
        arxiv_id = params.get("arxiv_id")
        if not arxiv_id:
            raise ValueError("Missing required parameter: arxiv_id")
        abstract = await self.get_paper_abstract(arxiv_id)
        return {"arxiv_id": arxiv_id, "abstract": abstract}

    async def fetch_paper(self, arxiv_id: str) -> PaperMetadata:
        """
        Fetch paper metadata from the arXiv API.

        Args:
            arxiv_id: The arXiv paper identifier (e.g. "2301.07041").

        Returns:
            PaperMetadata with the paper's full metadata.

        Raises:
            RuntimeError: If the server has not been started.
            ValueError: If the paper cannot be found.
        """
        if self._fetcher is None:
            raise RuntimeError(
                "Server not started. Call start() before fetching papers."
            )
        return await self._fetcher.fetch_metadata(arxiv_id)

    async def download_paper(
        self, arxiv_id: str, target_dir: Path
    ) -> Path:
        """
        Download a paper's PDF from arXiv.

        Args:
            arxiv_id: The arXiv paper identifier.
            target_dir: Directory to save the PDF to.

        Returns:
            Path to the downloaded PDF file.

        Raises:
            RuntimeError: If the server has not been started.
        """
        if self._fetcher is None:
            raise RuntimeError(
                "Server not started. Call start() before downloading papers."
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{arxiv_id.replace('/', '_')}.pdf"
        return await self._fetcher.download_pdf(arxiv_id, target_path)

    async def search_papers(
        self, query: str, max_results: int = 10
    ) -> list[PaperMetadata]:
        """
        Search arXiv for papers matching a query.

        Args:
            query: The search query string.
            max_results: Maximum number of results to return.

        Returns:
            List of PaperMetadata for matching papers.

        Raises:
            RuntimeError: If the server has not been started.
        """
        if self._fetcher is None:
            raise RuntimeError(
                "Server not started. Call start() before searching papers."
            )

        try:
            from urllib.parse import quote

            import urllib.request

            url = (
                f"http://export.arxiv.org/api/query?"
                f"search_query=all:{quote(query)}"
                f"&start=0&max_results={max_results}"
            )

            await self._fetcher._rate_limit()

            loop = asyncio.get_event_loop()
            response_text = await loop.run_in_executor(
                None, self._sync_url_fetch, url
            )

            return self._parse_search_results(response_text)
        except ImportError:
            logger.warning("urllib not available for search")
            return []

    def _sync_url_fetch(self, url: str) -> str:
        """Synchronous URL fetch for use with run_in_executor."""
        import urllib.request

        with urllib.request.urlopen(url, timeout=30) as resp:
            return resp.read().decode("utf-8")

    def _parse_search_results(self, xml_content: str) -> list[PaperMetadata]:
        """Parse arXiv Atom XML search results into PaperMetadata list."""
        import xml.etree.ElementTree as ET

        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }

        results: list[PaperMetadata] = []
        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError:
            logger.error("Failed to parse arXiv search XML response")
            return results

        for entry in root.findall("atom:entry", ns):
            try:
                paper = self._entry_to_metadata(entry, ns)
                if paper is not None:
                    results.append(paper)
            except Exception:
                logger.debug("Skipping malformed entry in search results")
                continue

        return results

    def _entry_to_metadata(self, entry: Any, ns: dict) -> PaperMetadata | None:
        """Convert an Atom XML entry element to PaperMetadata."""
        import xml.etree.ElementTree as ET

        id_elem = entry.find("atom:id", ns)
        title_elem = entry.find("atom:title", ns)
        summary_elem = entry.find("atom:summary", ns)
        published_elem = entry.find("atom:published", ns)
        updated_elem = entry.find("atom:updated", ns)

        if id_elem is None or title_elem is None or summary_elem is None:
            return None

        raw_id = id_elem.text or ""
        arxiv_id = raw_id.split("/abs/")[-1] if "/abs/" in raw_id else raw_id

        authors = []
        for author in entry.findall("atom:author", ns):
            name_elem = author.find("atom:name", ns)
            if name_elem is not None and name_elem.text:
                authors.append(name_elem.text.strip())

        categories = []
        for cat in entry.findall("atom:category", ns):
            term = cat.get("term")
            if term:
                categories.append(term)

        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            if link.get("title") == "pdf":
                pdf_url = link.get("href", "")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        doi_elem = entry.find("arxiv:doi", ns)
        doi = doi_elem.text if doi_elem is not None else None

        title_text = (title_elem.text or "").strip().replace("\n", " ")
        abstract_text = (summary_elem.text or "").strip().replace("\n", " ")

        return PaperMetadata(
            arxiv_id=arxiv_id,
            title=title_text,
            authors=authors,
            abstract=abstract_text,
            published=(published_elem.text or "") if published_elem is not None else "",
            updated=(updated_elem.text or "") if updated_elem is not None else "",
            categories=categories,
            pdf_url=pdf_url,
            doi=doi,
        )

    async def get_paper_abstract(self, arxiv_id: str) -> str:
        """
        Get just the abstract for a paper.

        Args:
            arxiv_id: The arXiv paper identifier.

        Returns:
            The paper's abstract text.

        Raises:
            RuntimeError: If the server has not been started.
        """
        metadata = await self.fetch_paper(arxiv_id)
        return metadata.abstract
