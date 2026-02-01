"""Unit tests for harbor.enterprise.mcp modules."""

import pytest

from harbor.enterprise.mcp.arxiv_server import (
    ArxivMCPConfig,
    MCPError,
    MCPRequest,
    MCPResponse,
    PaperMetadata,
)
from harbor.enterprise.mcp.docker_integration import (
    ArxivDockerIntegration,
    DownloadSpec,
    DownloadValidation,
)


@pytest.mark.unit
class TestArxivMCPConfig:
    """Tests for ArxivMCPConfig model."""

    def test_arxiv_config_defaults(self):
        """ArxivMCPConfig has correct default values."""
        config = ArxivMCPConfig()
        assert config.host == "localhost"
        assert config.port == 8766
        assert config.cache_dir == "/tmp/arxiv_cache"
        assert config.max_cache_size_mb == 1024
        assert config.rate_limit_per_sec == 3.0
        assert config.download_timeout_sec == 60.0


@pytest.mark.unit
class TestMCPModels:
    """Tests for MCP request/response models."""

    def test_mcp_request_model(self):
        """Create an MCP request with parameters."""
        request = MCPRequest(
            method="arxiv.fetch_paper",
            params={"arxiv_id": "2301.07041"},
            id="req-001",
        )
        assert request.method == "arxiv.fetch_paper"
        assert request.params["arxiv_id"] == "2301.07041"
        assert request.id == "req-001"

    def test_mcp_response_success(self):
        """Create a successful MCP response."""
        response = MCPResponse(
            result={"title": "Test Paper", "authors": ["Author A"]},
            id="req-001",
        )
        assert response.result is not None
        assert response.error is None
        assert response.id == "req-001"

    def test_mcp_response_error(self):
        """Create an error MCP response."""
        response = MCPResponse(
            error=MCPError(code=-32601, message="Method not found"),
            id="req-002",
        )
        assert response.result is None
        assert response.error is not None
        assert response.error.code == -32601
        assert response.error.message == "Method not found"


@pytest.mark.unit
class TestPaperMetadata:
    """Tests for PaperMetadata model."""

    def test_paper_metadata_model(self):
        """Create paper metadata with all fields."""
        paper = PaperMetadata(
            arxiv_id="2301.07041",
            title="Attention Is All You Need",
            authors=["Ashish Vaswani", "Noam Shazeer"],
            abstract="The dominant sequence transduction models...",
            published="2017-06-12T17:57:34Z",
            updated="2017-12-06T03:54:57Z",
            categories=["cs.CL", "cs.LG"],
            pdf_url="https://arxiv.org/pdf/2301.07041",
            doi="10.5555/3295222.3295349",
        )
        assert paper.arxiv_id == "2301.07041"
        assert len(paper.authors) == 2
        assert len(paper.categories) == 2
        assert paper.doi is not None

    def test_paper_metadata_no_doi(self):
        """Create paper metadata without a DOI (optional field)."""
        paper = PaperMetadata(
            arxiv_id="2301.07041",
            title="Test Paper",
            authors=["Author"],
            abstract="Abstract text",
            published="2023-01-01",
            updated="2023-01-01",
            categories=["cs.AI"],
            pdf_url="https://arxiv.org/pdf/2301.07041",
        )
        assert paper.doi is None


@pytest.mark.unit
class TestDownloadModels:
    """Tests for DownloadSpec and DownloadValidation models."""

    def test_download_spec_model(self):
        """Create a download spec for an arXiv paper."""
        spec = DownloadSpec(
            type="arxiv",
            identifier="2301.07041",
            target_path="/workspace/papers/paper.pdf",
            description="Attention paper",
            required=True,
        )
        assert spec.type == "arxiv"
        assert spec.identifier == "2301.07041"
        assert spec.required is True

    def test_download_validation_model(self):
        """Create a download validation result."""
        validation = DownloadValidation(
            spec={"type": "arxiv", "identifier": "2301.07041"},
            success=True,
            file_path="/workspace/papers/paper.pdf",
            file_size_bytes=1234567,
        )
        assert validation.success is True
        assert validation.file_size_bytes == 1234567
        assert validation.error is None

    def test_download_validation_failure(self):
        """Create a failed download validation."""
        validation = DownloadValidation(
            spec={"type": "arxiv", "identifier": "0000.00000"},
            success=False,
            file_path="/workspace/papers/missing.pdf",
            error="File not found",
        )
        assert validation.success is False
        assert validation.error == "File not found"


@pytest.mark.unit
class TestArxivDockerIntegration:
    """Tests for ArxivDockerIntegration."""

    def test_dockerfile_snippet_generation(self):
        """Generate a Dockerfile snippet for arXiv paper downloads."""
        integration = ArxivDockerIntegration()
        downloads = [
            DownloadSpec(
                type="arxiv",
                identifier="2301.07041",
                target_path="/papers/attention.pdf",
                description="Attention paper",
                required=True,
            ),
        ]

        snippet = integration.generate_dockerfile_snippet(downloads)
        assert "RUN" in snippet
        assert "curl" in snippet
        assert "2301.07041" in snippet
        assert "/papers/attention.pdf" in snippet
        assert "mkdir -p /papers" in snippet

    def test_dockerfile_snippet_empty(self):
        """Empty downloads list produces a comment-only snippet."""
        integration = ArxivDockerIntegration()
        snippet = integration.generate_dockerfile_snippet([])
        assert "No arXiv papers" in snippet

    def test_dockerfile_snippet_optional_download(self):
        """Optional downloads use '|| true' in the curl command."""
        integration = ArxivDockerIntegration()
        downloads = [
            DownloadSpec(
                type="arxiv",
                identifier="2301.07041",
                target_path="/papers/optional.pdf",
                description="Optional paper",
                required=False,
            ),
        ]
        snippet = integration.generate_dockerfile_snippet(downloads)
        assert "|| true" in snippet

    def test_setup_script_generation(self):
        """Generate a bash setup script for arXiv downloads."""
        integration = ArxivDockerIntegration()
        downloads = [
            DownloadSpec(
                type="arxiv",
                identifier="2301.07041",
                target_path="/papers/paper.pdf",
                description="Test paper",
                required=True,
            ),
        ]

        script = integration.generate_setup_script(downloads)
        assert script.startswith("#!/usr/bin/env bash")
        assert "set -euo pipefail" in script
        assert "curl" in script
        assert "2301.07041" in script
        assert "DOWNLOAD_ERRORS" in script
        assert "exit 0" in script or "exit 1" in script

    def test_setup_script_empty(self):
        """Empty downloads list produces a no-op script."""
        integration = ArxivDockerIntegration()
        script = integration.generate_setup_script([])
        assert "No arXiv papers" in script
        assert "exit 0" in script

    def test_setup_script_non_arxiv_skipped(self):
        """Non-arXiv downloads are skipped in the setup script."""
        integration = ArxivDockerIntegration()
        downloads = [
            DownloadSpec(
                type="github",
                identifier="https://github.com/example/repo",
                target_path="/workspace/repo",
                description="GitHub repo",
            ),
        ]
        script = integration.generate_setup_script(downloads)
        assert "No arXiv papers" in script
