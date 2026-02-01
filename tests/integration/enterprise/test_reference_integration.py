"""Integration tests for the complete enterprise reference file workflow.

Tests the full lifecycle from YAML loading through validation and weighted
reward computation, exercising the reference models, loader, and validator
together.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from harbor.enterprise.reference.loader import ReferenceLoader
from harbor.enterprise.reference.models import (
    EquivalenceResult,
    ReferenceFiles,
    RequirementsMatrix,
    SpecSheet,
)
from harbor.enterprise.reference.validator import ReferenceValidator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_REQUIREMENTS = {
    "version": "1.0",
    "persona": "You are a backend engineer building a REST API.",
    "traceability": [
        {
            "id": "REQ-001",
            "description": "Implement user registration endpoint",
            "source": "User Registration",
            "verification_method": "test",
            "acceptance_criteria": [
                "POST /register returns 201 on valid input",
                "Duplicate email returns 409",
            ],
            "priority": "must_have",
            "weight": 1.0,
        },
        {
            "id": "REQ-002",
            "description": "Implement login endpoint",
            "source": "User Login",
            "verification_method": "test",
            "acceptance_criteria": [
                "POST /login returns a JWT token on valid credentials",
            ],
            "priority": "must_have",
            "weight": 0.9,
        },
    ],
    "success_criteria": [
        {
            "id": "SC-001",
            "category": "functional",
            "description": "All endpoints respond correctly",
            "metric": "test_pass_rate",
            "threshold": 1.0,
            "weight": 1.0,
        }
    ],
    "functional_constraints": [
        {
            "id": "FC-001",
            "description": "Passwords must be hashed with bcrypt",
            "type": "behavior",
            "validation_rule": "password_hash.startswith('$2b$')",
        }
    ],
}

SAMPLE_SPEC_SHEET = {
    "version": "1.0",
    "technical_specifications": {
        "hardware": {
            "gpu_required": False,
            "gpu_type": None,
            "min_memory_mb": 2048,
            "min_storage_mb": 10240,
            "tensor_cores": False,
        },
        "software": {
            "python_version": "3.12",
            "docker_version": "24.0",
            "required_packages": ["fastapi>=0.100.0", "uvicorn>=0.23.0"],
            "os_requirements": ["ubuntu:24.04"],
        },
        "firmware": {
            "cuda_version": None,
            "rocm_version": None,
            "driver_requirements": [],
        },
    },
    "downloads": [],
    "rubrics": [
        {
            "id": "RUB-001",
            "category": "traceability",
            "name": "Requirements Coverage",
            "description": "How well the implementation covers requirements",
            "dimensions": [
                {
                    "name": "completeness",
                    "weight": 0.4,
                    "scoring_criteria": {
                        "0": "No requirements implemented",
                        "0.5": "Some requirements implemented",
                        "1.0": "All requirements implemented",
                    },
                },
                {
                    "name": "correctness",
                    "weight": 0.6,
                    "scoring_criteria": {
                        "0": "Incorrect",
                        "0.5": "Partially correct",
                        "1.0": "Fully correct",
                    },
                },
            ],
        },
        {
            "id": "RUB-002",
            "category": "success_criteria",
            "name": "Success Metrics",
            "description": "Measures achievement of success criteria",
            "dimensions": [
                {
                    "name": "threshold_met",
                    "weight": 1.0,
                    "scoring_criteria": {
                        "0": "Below threshold",
                        "0.5": "Near threshold",
                        "1.0": "At or above threshold",
                    },
                }
            ],
        },
        {
            "id": "RUB-003",
            "category": "functional_specs",
            "name": "Functional Compliance",
            "description": "Measures compliance with functional specs",
            "dimensions": [
                {
                    "name": "spec_compliance",
                    "weight": 1.0,
                    "scoring_criteria": {
                        "0": "Non-compliant",
                        "0.5": "Partially compliant",
                        "1.0": "Fully compliant",
                    },
                }
            ],
        },
    ],
    "feature_constraints": [],
}

SAMPLE_INSTRUCTION = """\
# API Server Task

## User Registration

Implement a user registration endpoint at POST /register.

## User Login

Implement a login endpoint at POST /login.

## Requirements

- All passwords must be hashed with bcrypt
- Endpoints must return correct HTTP status codes
"""


def _write_yaml(path: Path, data: dict) -> None:
    """Write a dict as YAML to the given path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, default_flow_style=False)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestReferenceIntegration:
    """Integration tests exercising the full reference file workflow."""

    def test_load_and_validate_requirements(self, tmp_path: Path) -> None:
        """Create a realistic requirements.yaml, load it, and validate
        traceability against a sample instruction.md."""
        req_path = tmp_path / "requirements.yaml"
        _write_yaml(req_path, SAMPLE_REQUIREMENTS)

        model = ReferenceLoader.load_requirements(req_path)

        assert isinstance(model, RequirementsMatrix)
        assert model.version == "1.0"
        assert len(model.traceability) == 2
        assert model.traceability[0].id == "REQ-001"
        assert model.traceability[1].priority == "must_have"
        assert len(model.success_criteria) == 1
        assert len(model.functional_constraints) == 1

        # Validate traceability against sample instruction
        issues = ReferenceValidator.validate_traceability(model, SAMPLE_INSTRUCTION)
        assert len(issues) == 0, (
            f"Expected no traceability issues, got: "
            f"{[i.message for i in issues]}"
        )

    def test_load_and_validate_spec_sheet(self, tmp_path: Path) -> None:
        """Create a spec-sheet.yaml, load it, and validate rubric
        completeness."""
        spec_path = tmp_path / "spec-sheet.yaml"
        _write_yaml(spec_path, SAMPLE_SPEC_SHEET)

        model = ReferenceLoader.load_spec_sheet(spec_path)

        assert isinstance(model, SpecSheet)
        assert model.version == "1.0"
        assert model.technical_specifications.hardware.min_memory_mb == 2048
        assert len(model.rubrics) == 3

        # All three base categories should be covered
        issues = ReferenceValidator.validate_rubric_completeness(model)
        assert len(issues) == 0, (
            f"Expected no rubric completeness issues, got: "
            f"{[i.message for i in issues]}"
        )

    def test_end_to_end_reference_validation(self, tmp_path: Path) -> None:
        """Create both YAML files, load, validate, and compute weighted
        rewards end-to-end."""
        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()
        _write_yaml(ref_dir / "requirements.yaml", SAMPLE_REQUIREMENTS)
        _write_yaml(ref_dir / "spec-sheet.yaml", SAMPLE_SPEC_SHEET)

        ref_files = ReferenceLoader.load_reference_files(tmp_path)

        assert ref_files.requirements is not None
        assert ref_files.spec_sheet is not None

        # Validate traceability
        issues = ReferenceValidator.validate_traceability(
            ref_files.requirements, SAMPLE_INSTRUCTION
        )
        assert len(issues) == 0

        # Validate rubric completeness
        rubric_issues = ReferenceValidator.validate_rubric_completeness(
            ref_files.spec_sheet
        )
        assert len(rubric_issues) == 0

        # Compute weighted rewards with perfect scores
        perfect_rewards = {
            "RUB-001.completeness": 1.0,
            "RUB-001.correctness": 1.0,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.spec_compliance": 1.0,
        }
        result = ReferenceValidator.compute_weighted_reward(
            ref_files, perfect_rewards
        )

        assert result["weighted_score"] == pytest.approx(1.0)
        assert result["total_dimensions"] == 4
        assert result["matched_dimensions"] == 4
        assert result["traceability_score"] == pytest.approx(1.0)
        assert result["success_criteria_score"] == pytest.approx(1.0)
        assert result["functional_specs_score"] == pytest.approx(1.0)

    def test_reference_files_with_task_structure(self, tmp_path: Path) -> None:
        """Create a full task directory structure containing reference files
        and verify that the loader discovers and loads them correctly."""
        task_dir = tmp_path / "my_task"
        task_dir.mkdir()

        # Instruction
        (task_dir / "instruction.md").write_text(SAMPLE_INSTRUCTION)

        # Environment with reference files
        env_dir = task_dir / "environment"
        env_dir.mkdir()
        ref_dir = env_dir / "reference"
        ref_dir.mkdir()
        _write_yaml(ref_dir / "requirements.yaml", SAMPLE_REQUIREMENTS)
        _write_yaml(ref_dir / "spec-sheet.yaml", SAMPLE_SPEC_SHEET)

        # Tests directory
        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text("#!/bin/bash\necho 1.0 > /logs/verifier/reward.txt\n")

        # Load from the environment directory
        ref_files = ReferenceLoader.load_reference_files(env_dir)

        assert ref_files.requirements is not None
        assert ref_files.spec_sheet is not None
        assert len(ref_files.requirements.traceability) == 2
        assert len(ref_files.spec_sheet.rubrics) == 3

    def test_functional_equivalence_computation(self, tmp_path: Path) -> None:
        """Test the full pipeline from YAML to equivalence result."""
        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()
        _write_yaml(ref_dir / "requirements.yaml", SAMPLE_REQUIREMENTS)
        _write_yaml(ref_dir / "spec-sheet.yaml", SAMPLE_SPEC_SHEET)

        ref_files = ReferenceLoader.load_reference_files(tmp_path)
        assert ref_files.spec_sheet is not None

        # Perfect reward data
        perfect_rewards = {
            "RUB-001.completeness": 1.0,
            "RUB-001.correctness": 1.0,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.spec_compliance": 1.0,
        }
        eq_result = ReferenceValidator.validate_functional_equivalence(
            ref_files, perfect_rewards
        )

        assert isinstance(eq_result, EquivalenceResult)
        assert eq_result.is_equivalent is True
        assert eq_result.score == pytest.approx(1.0)
        assert "traceability" in eq_result.breakdown
        assert "success_criteria" in eq_result.breakdown
        assert "functional_specs" in eq_result.breakdown

        # Partial reward data (some zeros)
        partial_rewards = {
            "RUB-001.completeness": 0.5,
            "RUB-001.correctness": 0.8,
            "RUB-002.threshold_met": 0.6,
            # RUB-003.spec_compliance is missing -> defaults to 0.0
        }
        eq_partial = ReferenceValidator.validate_functional_equivalence(
            ref_files, partial_rewards
        )

        assert isinstance(eq_partial, EquivalenceResult)
        assert eq_partial.is_equivalent is False
        assert eq_partial.score < 1.0
        assert eq_partial.breakdown["traceability"] < 1.0

        # No spec sheet -> trivially equivalent
        empty_ref = ReferenceFiles(requirements=ref_files.requirements, spec_sheet=None)
        eq_trivial = ReferenceValidator.validate_functional_equivalence(
            empty_ref, {}
        )
        assert eq_trivial.is_equivalent is True
        assert eq_trivial.score == pytest.approx(1.0)
