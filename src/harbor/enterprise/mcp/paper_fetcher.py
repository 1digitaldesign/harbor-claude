"""
Paper fetcher for arXiv papers.

Handles fetching metadata and downloading PDFs from the arXiv API with
rate limiting and local caching to comply with arXiv API guidelines.
"""

from __future__ import annotations

import asyncio
import logging
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class PaperFetcher:
    """
    Fetches paper metadata and PDFs from arXiv.

    Implements rate limiting (max 3 requests/sec per arXiv API guidelines)
    and local file caching to avoid redundant downloads.
    """

    ARXIV_API_BASE = "http://export.arxiv.org/api/query"
    ARXIV_PDF_BASE = "https://arxiv.org/pdf"

    ATOM_NS = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    def __init__(
        self,
        cache_dir: Path | None = None,
        rate_limit_per_sec: float = 3.0,
        download_timeout_sec: float = 60.0,
    ) -> None:
        self._cache_dir = cache_dir or Path("/tmp/arxiv_cache")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._min_request_interval = 1.0 / rate_limit_per_sec
        self._download_timeout = download_timeout_sec
        self._last_request_time: float = 0.0
        self._rate_lock = asyncio.Lock()
        self._metadata_cache: dict[str, Any] = {}

    async def _rate_limit(self) -> None:
        """Enforce rate limiting between requests to the arXiv API."""
        async with self._rate_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self._min_request_interval:
                await asyncio.sleep(self._min_request_interval - elapsed)
            self._last_request_time = time.monotonic()

    def _sync_url_fetch(self, url: str, timeout: float = 30.0) -> bytes:
        """Synchronous URL fetch for use with run_in_executor."""
        import urllib.request

        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read()

    async def fetch_metadata(self, arxiv_id: str) -> Any:
        """
        Fetch paper metadata from the arXiv API.

        Args:
            arxiv_id: The arXiv paper identifier (e.g. "2301.07041").

        Returns:
            PaperMetadata with the paper's metadata.

        Raises:
            ValueError: If the paper cannot be found or the response is invalid.
        """
        from harbor.enterprise.mcp.arxiv_server import PaperMetadata

        if arxiv_id in self._metadata_cache:
            logger.debug("Cache hit for metadata: %s", arxiv_id)
            return self._metadata_cache[arxiv_id]

        url = f"{self.ARXIV_API_BASE}?id_list={arxiv_id}"

        await self._rate_limit()

        loop = asyncio.get_event_loop()
        try:
            response_bytes = await loop.run_in_executor(
                None, self._sync_url_fetch, url
            )
        except Exception as exc:
            raise ValueError(
                f"Failed to fetch metadata for {arxiv_id}: {exc}"
            ) from exc

        xml_content = response_bytes.decode("utf-8")
        metadata = self._parse_arxiv_xml(xml_content)

        self._metadata_cache[arxiv_id] = metadata
        return metadata

    async def download_pdf(self, arxiv_id: str, target_path: Path) -> Path:
        """
        Download a paper's PDF from arXiv.

        If the file already exists at the target path and has a non-zero size,
        the cached version is returned without re-downloading.

        Args:
            arxiv_id: The arXiv paper identifier.
            target_path: Full path where the PDF should be saved.

        Returns:
            Path to the downloaded PDF file.

        Raises:
            ValueError: If the download fails.
        """
        if target_path.exists() and target_path.stat().st_size > 0:
            logger.debug("Cache hit for PDF: %s -> %s", arxiv_id, target_path)
            return target_path

        pdf_url = f"{self.ARXIV_PDF_BASE}/{arxiv_id}"

        await self._rate_limit()

        loop = asyncio.get_event_loop()
        try:
            pdf_bytes = await loop.run_in_executor(
                None, self._sync_url_fetch, pdf_url, self._download_timeout
            )
        except Exception as exc:
            raise ValueError(
                f"Failed to download PDF for {arxiv_id}: {exc}"
            ) from exc

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(pdf_bytes)

        logger.info(
            "Downloaded PDF for %s (%d bytes) -> %s",
            arxiv_id,
            len(pdf_bytes),
            target_path,
        )
        return target_path

    async def batch_fetch(self, arxiv_ids: list[str]) -> list[Any]:
        """
        Fetch metadata for multiple papers.

        Papers are fetched sequentially respecting arXiv rate limits.
        Errors for individual papers are logged and skipped.

        Args:
            arxiv_ids: List of arXiv paper identifiers.

        Returns:
            List of PaperMetadata for successfully fetched papers.
        """
        results = []
        for arxiv_id in arxiv_ids:
            try:
                metadata = await self.fetch_metadata(arxiv_id)
                results.append(metadata)
            except Exception:
                logger.warning(
                    "Failed to fetch metadata for %s, skipping", arxiv_id
                )
                continue
        return results

    def _parse_arxiv_xml(self, xml_content: str) -> Any:
        """
        Parse arXiv Atom XML response into PaperMetadata.

        The arXiv API returns Atom XML with entries containing paper metadata.
        This method parses the first entry in the response.

        Args:
            xml_content: Raw XML string from the arXiv API.

        Returns:
            PaperMetadata parsed from the XML.

        Raises:
            ValueError: If the XML cannot be parsed or contains no entries.
        """
        from harbor.enterprise.mcp.arxiv_server import PaperMetadata

        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError as exc:
            raise ValueError(f"Failed to parse arXiv XML: {exc}") from exc

        entries = root.findall("atom:entry", self.ATOM_NS)
        if not entries:
            raise ValueError("No entries found in arXiv API response")

        entry = entries[0]

        id_elem = entry.find("atom:id", self.ATOM_NS)
        title_elem = entry.find("atom:title", self.ATOM_NS)
        summary_elem = entry.find("atom:summary", self.ATOM_NS)
        published_elem = entry.find("atom:published", self.ATOM_NS)
        updated_elem = entry.find("atom:updated", self.ATOM_NS)

        if id_elem is None or title_elem is None:
            raise ValueError("Entry missing required fields (id or title)")

        raw_id = id_elem.text or ""
        arxiv_id = raw_id.split("/abs/")[-1] if "/abs/" in raw_id else raw_id

        # Parse authors
        authors: list[str] = []
        for author in entry.findall("atom:author", self.ATOM_NS):
            name_elem = author.find("atom:name", self.ATOM_NS)
            if name_elem is not None and name_elem.text:
                authors.append(name_elem.text.strip())

        # Parse categories
        categories: list[str] = []
        for cat in entry.findall("atom:category", self.ATOM_NS):
            term = cat.get("term")
            if term:
                categories.append(term)

        # Find PDF link
        pdf_url = ""
        for link in entry.findall("atom:link", self.ATOM_NS):
            if link.get("title") == "pdf":
                pdf_url = link.get("href", "")
                break
        if not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        # Check for DOI
        doi_elem = entry.find("arxiv:doi", self.ATOM_NS)
        doi = doi_elem.text if doi_elem is not None else None

        title_text = (title_elem.text or "").strip().replace("\n", " ")
        abstract_text = ""
        if summary_elem is not None and summary_elem.text:
            abstract_text = summary_elem.text.strip().replace("\n", " ")

        published_text = ""
        if published_elem is not None and published_elem.text:
            published_text = published_elem.text.strip()

        updated_text = ""
        if updated_elem is not None and updated_elem.text:
            updated_text = updated_elem.text.strip()

        return PaperMetadata(
            arxiv_id=arxiv_id,
            title=title_text,
            authors=authors,
            abstract=abstract_text,
            published=published_text,
            updated=updated_text,
            categories=categories,
            pdf_url=pdf_url,
            doi=doi,
        )
