"""Unit tests for harbor.enterprise.reference.loader."""

import time

import pytest
import yaml
from pydantic import ValidationError

from harbor.enterprise.reference.loader import ReferenceLoader


@pytest.mark.unit
class TestLoadRequirements:
    """Tests for ReferenceLoader.load_requirements."""

    def test_load_requirements_valid_yaml(self, tmp_path):
        """Write a valid requirements YAML and load it successfully."""
        data = {
            "version": "1.0",
            "persona": "You are a senior architect.",
            "traceability": [
                {
                    "id": "REQ-001",
                    "description": "Implement user login",
                    "source": "Authentication",
                    "verification_method": "test",
                    "acceptance_criteria": ["Login works"],
                    "priority": "must_have",
                    "weight": 1.0,
                },
            ],
            "success_criteria": [],
            "functional_constraints": [],
        }
        yaml_path = tmp_path / "requirements.yaml"
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")

        result = ReferenceLoader.load_requirements(yaml_path)
        assert result.version == "1.0"
        assert result.persona == "You are a senior architect."
        assert len(result.traceability) == 1
        assert result.traceability[0].id == "REQ-001"

    def test_load_requirements_invalid_yaml(self, tmp_path):
        """Loading malformed YAML should raise a yaml.YAMLError."""
        yaml_path = tmp_path / "requirements.yaml"
        yaml_path.write_text("{{{{invalid: yaml: !!!!", encoding="utf-8")

        with pytest.raises(yaml.YAMLError):
            ReferenceLoader.load_requirements(yaml_path)

    def test_load_requirements_missing_file(self, tmp_path):
        """Loading from a nonexistent path should raise FileNotFoundError."""
        missing_path = tmp_path / "nonexistent.yaml"

        with pytest.raises(FileNotFoundError):
            ReferenceLoader.load_requirements(missing_path)


@pytest.mark.unit
class TestLoadSpecSheet:
    """Tests for ReferenceLoader.load_spec_sheet."""

    def _make_spec_sheet_data(self):
        """Helper to create a valid spec-sheet dict."""
        return {
            "version": "1.0",
            "technical_specifications": {
                "hardware": {
                    "gpu_required": False,
                    "min_memory_mb": 2048,
                    "min_storage_mb": 5120,
                },
                "software": {
                    "python_version": "3.12",
                    "required_packages": ["pydantic"],
                },
                "firmware": {
                    "cuda_version": None,
                },
            },
            "downloads": [],
            "rubrics": [],
            "feature_constraints": [],
        }

    def test_load_spec_sheet_valid(self, tmp_path):
        """Write a valid spec-sheet YAML and load it."""
        data = self._make_spec_sheet_data()
        yaml_path = tmp_path / "spec-sheet.yaml"
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")

        result = ReferenceLoader.load_spec_sheet(yaml_path)
        assert result.version == "1.0"
        assert result.technical_specifications.hardware.min_memory_mb == 2048

    def test_load_spec_sheet_invalid(self, tmp_path):
        """Loading a YAML that doesn't conform to the schema should raise."""
        data = {"version": "1.0"}  # Missing technical_specifications
        yaml_path = tmp_path / "spec-sheet.yaml"
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")

        with pytest.raises(ValidationError):
            ReferenceLoader.load_spec_sheet(yaml_path)


@pytest.mark.unit
class TestLoadReferenceFiles:
    """Tests for ReferenceLoader.load_reference_files."""

    def _write_requirements(self, ref_dir):
        """Write a minimal valid requirements.yaml into ref_dir/reference/."""
        data = {
            "version": "1.0",
            "persona": "Tester",
            "traceability": [],
        }
        ref_dir.mkdir(parents=True, exist_ok=True)
        (ref_dir / "requirements.yaml").write_text(
            yaml.dump(data), encoding="utf-8"
        )

    def _write_spec_sheet(self, ref_dir):
        """Write a minimal valid spec-sheet.yaml into ref_dir/reference/."""
        data = {
            "version": "1.0",
            "technical_specifications": {
                "hardware": {"min_memory_mb": 512, "min_storage_mb": 1024},
                "software": {},
                "firmware": {},
            },
        }
        ref_dir.mkdir(parents=True, exist_ok=True)
        (ref_dir / "spec-sheet.yaml").write_text(
            yaml.dump(data), encoding="utf-8"
        )

    def test_load_reference_files_both_exist(self, tmp_path):
        """Load reference files when both requirements and spec-sheet exist."""
        ref_dir = tmp_path / "reference"
        self._write_requirements(ref_dir)
        self._write_spec_sheet(ref_dir)

        result = ReferenceLoader.load_reference_files(tmp_path)
        assert result.requirements is not None
        assert result.spec_sheet is not None

    def test_load_reference_files_only_requirements(self, tmp_path):
        """Load reference files when only requirements exists."""
        ref_dir = tmp_path / "reference"
        self._write_requirements(ref_dir)

        result = ReferenceLoader.load_reference_files(tmp_path)
        assert result.requirements is not None
        assert result.spec_sheet is None

    def test_load_reference_files_only_spec_sheet(self, tmp_path):
        """Load reference files when only spec-sheet exists."""
        ref_dir = tmp_path / "reference"
        self._write_spec_sheet(ref_dir)

        result = ReferenceLoader.load_reference_files(tmp_path)
        assert result.requirements is None
        assert result.spec_sheet is not None

    def test_load_reference_files_empty_dir(self, tmp_path):
        """Load reference files from a directory with no reference files."""
        result = ReferenceLoader.load_reference_files(tmp_path)
        assert result.requirements is None
        assert result.spec_sheet is None

    def test_load_performance_under_100ms(self, tmp_path):
        """Verify loading a simple reference file completes in under 100ms."""
        ref_dir = tmp_path / "reference"
        self._write_requirements(ref_dir)
        self._write_spec_sheet(ref_dir)

        start = time.monotonic()
        ReferenceLoader.load_reference_files(tmp_path)
        elapsed_ms = (time.monotonic() - start) * 1000.0

        assert elapsed_ms < 100.0, f"Loading took {elapsed_ms:.1f}ms, expected < 100ms"
