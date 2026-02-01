"""Golden file tests for enterprise reference models and reward computation.

Each test loads known-good golden YAML/JSON files and verifies that the
models, validators, and reward computations produce deterministic,
expected results.  These tests do not need external services and are
marked as unit tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harbor.enterprise.reference.loader import ReferenceLoader
from harbor.enterprise.reference.models import (
    EquivalenceResult,
    ReferenceFiles,
    RequirementsMatrix,
    SpecSheet,
)
from harbor.enterprise.reference.validator import ReferenceValidator

# Path to the golden data directory relative to this test file.
GOLDEN_DIR = Path(__file__).parent / "golden_data"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_golden_json(name: str) -> dict:
    path = GOLDEN_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def _golden_ref_files() -> ReferenceFiles:
    """Load both golden YAML files into a ReferenceFiles wrapper."""
    req = ReferenceLoader.load_requirements(GOLDEN_DIR / "requirements_valid.yaml")
    spec = ReferenceLoader.load_spec_sheet(GOLDEN_DIR / "spec_sheet_valid.yaml")
    return ReferenceFiles(requirements=req, spec_sheet=spec)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGoldenReference:
    """Golden file tests comparing outputs against known-good data."""

    def test_requirements_yaml_loads_to_golden_model(self) -> None:
        """Load the golden requirements.yaml and verify the model structure."""
        model = ReferenceLoader.load_requirements(
            GOLDEN_DIR / "requirements_valid.yaml"
        )

        assert isinstance(model, RequirementsMatrix)
        assert model.version == "1.0"
        assert model.persona.startswith("You are a senior software architect")

        # Traceability
        assert len(model.traceability) == 2
        req1 = model.traceability[0]
        assert req1.id == "REQ-001"
        assert req1.description == "Implement user authentication system"
        assert req1.source == "Authentication Requirements"
        assert req1.verification_method == "test"
        assert len(req1.acceptance_criteria) == 3
        assert req1.priority == "must_have"
        assert req1.weight == 1.0

        req2 = model.traceability[1]
        assert req2.id == "REQ-002"
        assert req2.priority == "should_have"
        assert req2.weight == 0.8

        # Success criteria
        assert len(model.success_criteria) == 2
        sc1 = model.success_criteria[0]
        assert sc1.id == "SC-001"
        assert sc1.category == "functional"
        assert sc1.threshold == 1.0

        sc2 = model.success_criteria[1]
        assert sc2.id == "SC-002"
        assert sc2.category == "performance"
        assert sc2.threshold == 200.0

        # Functional constraints
        assert len(model.functional_constraints) == 1
        fc = model.functional_constraints[0]
        assert fc.id == "FC-001"
        assert fc.type == "behavior"

    def test_spec_sheet_yaml_loads_to_golden_model(self) -> None:
        """Load the golden spec-sheet.yaml and verify the model structure."""
        model = ReferenceLoader.load_spec_sheet(
            GOLDEN_DIR / "spec_sheet_valid.yaml"
        )

        assert isinstance(model, SpecSheet)
        assert model.version == "1.0"

        # Hardware
        hw = model.technical_specifications.hardware
        assert hw.gpu_required is False
        assert hw.min_memory_mb == 2048
        assert hw.min_storage_mb == 10240
        assert hw.tensor_cores is False

        # Software
        sw = model.technical_specifications.software
        assert sw.python_version == "3.12"
        assert sw.docker_version == "24.0"
        assert len(sw.required_packages) == 3
        assert "fastapi>=0.100.0" in sw.required_packages

        # Firmware
        fw = model.technical_specifications.firmware
        assert fw.cuda_version is None
        assert fw.rocm_version is None

        # Downloads
        assert len(model.downloads) == 1
        dl = model.downloads[0]
        assert dl.type == "arxiv"
        assert dl.identifier == "2301.07041"
        assert dl.required is False

        # Rubrics
        assert len(model.rubrics) == 3
        categories = {r.category for r in model.rubrics}
        assert categories == {"traceability", "success_criteria", "functional_specs"}

        rub1 = model.rubrics[0]
        assert rub1.id == "RUB-001"
        assert len(rub1.dimensions) == 2
        assert rub1.dimensions[0].name == "completeness"
        assert rub1.dimensions[0].weight == 0.4
        assert rub1.dimensions[1].name == "correctness"
        assert rub1.dimensions[1].weight == 0.6

        # Feature constraints
        assert len(model.feature_constraints) == 2
        feat2 = model.feature_constraints[1]
        assert feat2.id == "FEAT-002"
        assert feat2.dependencies == ["FEAT-001"]

    def test_perfect_reward_golden_output(self) -> None:
        """Verify that perfect reward computation matches the golden JSON."""
        golden = _load_golden_json("reward_perfect.json")
        ref_files = _golden_ref_files()

        perfect_rewards = {
            "RUB-001.completeness": 1.0,
            "RUB-001.correctness": 1.0,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.spec_compliance": 1.0,
        }
        result = ReferenceValidator.compute_weighted_reward(ref_files, perfect_rewards)

        assert result["weighted_score"] == pytest.approx(golden["weighted_score"])
        assert result["total_dimensions"] == golden["total_dimensions"]
        assert result["matched_dimensions"] == golden["matched_dimensions"]
        assert result["traceability_score"] == pytest.approx(golden["traceability_score"])
        assert result["success_criteria_score"] == pytest.approx(golden["success_criteria_score"])
        assert result["functional_specs_score"] == pytest.approx(golden["functional_specs_score"])

    def test_partial_reward_golden_output(self) -> None:
        """Verify that partial reward computation matches the golden JSON."""
        golden = _load_golden_json("reward_partial.json")
        ref_files = _golden_ref_files()

        # Build partial rewards that produce the golden output.
        # RUB-001 traceability: completeness(w=0.4) + correctness(w=0.6) = 0.8
        #   -> need: 0.4*c + 0.6*r = 0.8*(0.4+0.6) => solve for target 0.8
        #   -> c=0.5, r=1.0 => 0.4*0.5 + 0.6*1.0 = 0.2 + 0.6 = 0.8
        # RUB-002 success_criteria: threshold_met(w=1.0) = 0.7
        # RUB-003 functional_specs: spec_compliance(w=1.0) = 0.75
        # Total: 3 matched out of 4 dimensions (one missing => defaults to 0)
        # weighted_score: total_weight = 0.4+0.6+1.0+1.0 = 3.0
        #   weighted_sum = 0.4*0.5 + 0.6*1.0 + 1.0*0.7 + 1.0*0.75
        #                = 0.2 + 0.6 + 0.7 + 0.75 = 2.25
        #   weighted_score = 2.25 / 3.0 = 0.75
        partial_rewards = {
            "RUB-001.completeness": 0.5,
            "RUB-001.correctness": 1.0,
            "RUB-002.threshold_met": 0.7,
            "RUB-003.spec_compliance": 0.75,
        }
        result = ReferenceValidator.compute_weighted_reward(ref_files, partial_rewards)

        assert result["weighted_score"] == pytest.approx(golden["weighted_score"])
        assert result["total_dimensions"] == golden["total_dimensions"]
        assert result["matched_dimensions"] == golden["matched_dimensions"]
        assert result["traceability_score"] == pytest.approx(golden["traceability_score"])
        assert result["success_criteria_score"] == pytest.approx(golden["success_criteria_score"])
        assert result["functional_specs_score"] == pytest.approx(golden["functional_specs_score"])

    def test_rubric_weighted_computation_deterministic(self) -> None:
        """Running the same reward computation twice produces identical
        results, confirming determinism."""
        ref_files = _golden_ref_files()
        rewards = {
            "RUB-001.completeness": 0.7,
            "RUB-001.correctness": 0.9,
            "RUB-002.threshold_met": 0.85,
            "RUB-003.spec_compliance": 0.6,
        }

        result1 = ReferenceValidator.compute_weighted_reward(ref_files, rewards)
        result2 = ReferenceValidator.compute_weighted_reward(ref_files, rewards)

        assert result1 == result2

    def test_functional_equivalence_golden(self) -> None:
        """Verify that equivalence computation with perfect rewards produces
        is_equivalent=True and score=1.0."""
        ref_files = _golden_ref_files()

        perfect = {
            "RUB-001.completeness": 1.0,
            "RUB-001.correctness": 1.0,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.spec_compliance": 1.0,
        }
        eq = ReferenceValidator.validate_functional_equivalence(ref_files, perfect)

        assert isinstance(eq, EquivalenceResult)
        assert eq.is_equivalent is True
        assert eq.score == pytest.approx(1.0)
        assert eq.breakdown["traceability"] == pytest.approx(1.0)
        assert eq.breakdown["success_criteria"] == pytest.approx(1.0)
        assert eq.breakdown["functional_specs"] == pytest.approx(1.0)

        # Zero rewards -> not equivalent
        eq_zero = ReferenceValidator.validate_functional_equivalence(ref_files, {})
        assert eq_zero.is_equivalent is False
        assert eq_zero.score == pytest.approx(0.0)

    def test_iron_triangle_golden_task(self, tmp_path: Path) -> None:
        """Create a golden task directory and verify the Iron Triangle
        validator produces the expected result structure."""
        from harbor.enterprise.oracle.iron_triangle import IronTriangleValidator

        task_dir = tmp_path / "golden_task"
        task_dir.mkdir()

        (task_dir / "instruction.md").write_text(
            "# Golden Task\n\n"
            "## Authentication Requirements\n\n"
            "Implement user authentication system.\n"
            "- Create `auth.py` with login and register functions\n"
            "- Create `models.py` with User model\n\n"
            "## Performance Requirements\n\n"
            "Implement rate limiting.\n"
        )

        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text(
            "#!/bin/bash\n"
            "python -c \"import auth; import models\"\n"
            "echo 1.0 > /logs/verifier/reward.txt\n"
        )

        solution_dir = task_dir / "solution"
        solution_dir.mkdir()
        (solution_dir / "auth.py").write_text("def login(): ...\ndef register(): ...\n")
        (solution_dir / "models.py").write_text("class User: ...\n")

        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert result.overall_score > 0.0
        assert result.overall_score <= 1.0
        assert result.instruction_test_coverage >= 0.0
        assert result.solution_test_alignment >= 0.0
        assert result.instruction_solution_alignment >= 0.0

    def test_rubric_completeness_golden_spec_sheet(self) -> None:
        """The golden spec-sheet covers all three base rubric categories."""
        spec = ReferenceLoader.load_spec_sheet(GOLDEN_DIR / "spec_sheet_valid.yaml")
        issues = ReferenceValidator.validate_rubric_completeness(spec)
        assert len(issues) == 0

    def test_traceability_golden_requirements_against_instruction(self) -> None:
        """The golden requirements trace to headings present in a matching
        instruction document."""
        req = ReferenceLoader.load_requirements(
            GOLDEN_DIR / "requirements_valid.yaml"
        )

        instruction = (
            "# Service Specification\n\n"
            "## Authentication Requirements\n\n"
            "This section describes the authentication system.\n\n"
            "## Performance Requirements\n\n"
            "This section describes rate limiting and latency targets.\n"
        )

        issues = ReferenceValidator.validate_traceability(req, instruction)
        assert len(issues) == 0
