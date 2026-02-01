"""Unit tests for harbor.enterprise.reference.validator."""

import pytest

from harbor.enterprise.reference.models import (
    EquivalenceResult,
    ReferenceFiles,
    RequirementsMatrix,
    Rubric,
    RubricDimension,
    SpecSheet,
    TechnicalSpecs,
    HardwareSpec,
    SoftwareSpec,
    FirmwareSpec,
    TraceabilityEntry,
)
from harbor.enterprise.reference.validator import ReferenceValidator


def _make_spec_sheet(rubrics=None):
    """Helper to create a SpecSheet with the given rubrics."""
    return SpecSheet(
        version="1.0",
        technical_specifications=TechnicalSpecs(
            hardware=HardwareSpec(min_memory_mb=512, min_storage_mb=1024),
            software=SoftwareSpec(),
            firmware=FirmwareSpec(),
        ),
        rubrics=rubrics or [],
    )


@pytest.mark.unit
class TestValidateTraceability:
    """Tests for ReferenceValidator.validate_traceability."""

    def test_validate_traceability_all_sources_found(self):
        """All traceability sources found in the instruction text."""
        requirements = RequirementsMatrix(
            persona="You are a developer.",
            traceability=[
                TraceabilityEntry(
                    id="REQ-001",
                    description="Auth system",
                    source="Authentication",
                    verification_method="test",
                    acceptance_criteria=["Login works"],
                    priority="must_have",
                ),
                TraceabilityEntry(
                    id="REQ-002",
                    description="Logging system",
                    source="Logging",
                    verification_method="inspection",
                    acceptance_criteria=["Logs are present"],
                    priority="should_have",
                ),
            ],
        )
        instruction = "# Authentication\nSetup auth.\n# Logging\nAdd logs."

        issues = ReferenceValidator.validate_traceability(requirements, instruction)
        assert len(issues) == 0

    def test_validate_traceability_missing_source(self):
        """Traceability source not found in instruction text generates an error."""
        requirements = RequirementsMatrix(
            persona="You are a developer.",
            traceability=[
                TraceabilityEntry(
                    id="REQ-001",
                    description="Auth system",
                    source="Nonexistent Section",
                    verification_method="test",
                    acceptance_criteria=["criterion"],
                    priority="must_have",
                ),
            ],
        )
        instruction = "# Introduction\nThis is the introduction."

        issues = ReferenceValidator.validate_traceability(requirements, instruction)
        assert len(issues) == 1
        assert issues[0].severity == "error"
        assert "REQ-001" in issues[0].source


@pytest.mark.unit
class TestValidateRubricCompleteness:
    """Tests for ReferenceValidator.validate_rubric_completeness."""

    def test_validate_rubric_completeness_all_categories(self):
        """Spec sheet covers all three base rubric categories."""
        spec = _make_spec_sheet(
            rubrics=[
                Rubric(
                    id="R1",
                    category="traceability",
                    name="Trace",
                    description="Trace rubric",
                ),
                Rubric(
                    id="R2",
                    category="success_criteria",
                    name="Success",
                    description="Success rubric",
                ),
                Rubric(
                    id="R3",
                    category="functional_specs",
                    name="Func",
                    description="Functional rubric",
                ),
            ]
        )
        issues = ReferenceValidator.validate_rubric_completeness(spec)
        assert len(issues) == 0

    def test_validate_rubric_completeness_missing_category(self):
        """Spec sheet missing a rubric category generates a warning."""
        spec = _make_spec_sheet(
            rubrics=[
                Rubric(
                    id="R1",
                    category="traceability",
                    name="Trace",
                    description="Trace rubric",
                ),
            ]
        )
        issues = ReferenceValidator.validate_rubric_completeness(spec)
        assert len(issues) == 2  # Missing success_criteria and functional_specs
        assert all(i.severity == "warning" for i in issues)


@pytest.mark.unit
class TestFunctionalEquivalence:
    """Tests for ReferenceValidator.validate_functional_equivalence."""

    def test_functional_equivalence_perfect_score(self):
        """Perfect scores across all dimensions yield equivalence."""
        spec = _make_spec_sheet(
            rubrics=[
                Rubric(
                    id="R1",
                    category="traceability",
                    name="Trace",
                    description="d",
                    dimensions=[
                        RubricDimension(
                            name="correctness",
                            weight=1.0,
                            scoring_criteria={"0": "No", "1.0": "Yes"},
                        ),
                    ],
                ),
                Rubric(
                    id="R2",
                    category="success_criteria",
                    name="Success",
                    description="d",
                    dimensions=[
                        RubricDimension(
                            name="accuracy",
                            weight=1.0,
                            scoring_criteria={"0": "No", "1.0": "Yes"},
                        ),
                    ],
                ),
                Rubric(
                    id="R3",
                    category="functional_specs",
                    name="Func",
                    description="d",
                    dimensions=[
                        RubricDimension(
                            name="completeness",
                            weight=1.0,
                            scoring_criteria={"0": "No", "1.0": "Yes"},
                        ),
                    ],
                ),
            ]
        )
        ref = ReferenceFiles(spec_sheet=spec)
        reward_data = {
            "R1.correctness": 1.0,
            "R2.accuracy": 1.0,
            "R3.completeness": 1.0,
        }

        result = ReferenceValidator.validate_functional_equivalence(ref, reward_data)
        assert result.score == pytest.approx(1.0)
        assert result.is_equivalent is True

    def test_functional_equivalence_partial_score(self):
        """Partial scores yield non-equivalent result."""
        spec = _make_spec_sheet(
            rubrics=[
                Rubric(
                    id="R1",
                    category="traceability",
                    name="Trace",
                    description="d",
                    dimensions=[
                        RubricDimension(
                            name="correctness",
                            weight=1.0,
                            scoring_criteria={"0": "No", "1.0": "Yes"},
                        ),
                    ],
                ),
            ]
        )
        ref = ReferenceFiles(spec_sheet=spec)
        reward_data = {"R1.correctness": 0.5}

        result = ReferenceValidator.validate_functional_equivalence(ref, reward_data)
        assert result.score < 1.0
        assert result.is_equivalent is False

    def test_functional_equivalence_no_rubrics(self):
        """No rubrics defined means trivially equivalent."""
        ref = ReferenceFiles(spec_sheet=_make_spec_sheet(rubrics=[]))
        result = ReferenceValidator.validate_functional_equivalence(ref, {})
        assert result.score == 1.0
        assert result.is_equivalent is True


@pytest.mark.unit
class TestComputeWeightedReward:
    """Tests for ReferenceValidator.compute_weighted_reward."""

    def test_compute_weighted_reward_with_rubrics(self):
        """Compute weighted reward with rubric dimensions and raw scores."""
        spec = _make_spec_sheet(
            rubrics=[
                Rubric(
                    id="R1",
                    category="traceability",
                    name="Trace",
                    description="d",
                    dimensions=[
                        RubricDimension(
                            name="dim_a",
                            weight=2.0,
                            scoring_criteria={"0": "No", "1.0": "Yes"},
                        ),
                        RubricDimension(
                            name="dim_b",
                            weight=1.0,
                            scoring_criteria={"0": "No", "1.0": "Yes"},
                        ),
                    ],
                ),
            ]
        )
        ref = ReferenceFiles(spec_sheet=spec)
        raw_rewards = {"R1.dim_a": 1.0, "R1.dim_b": 0.5}

        result = ReferenceValidator.compute_weighted_reward(ref, raw_rewards)
        # weighted_score = (1.0*2.0 + 0.5*1.0) / (2.0+1.0) = 2.5/3.0
        expected = 2.5 / 3.0
        assert result["weighted_score"] == pytest.approx(expected, rel=1e-4)
        assert result["total_dimensions"] == 2
        assert result["matched_dimensions"] == 2

    def test_compute_weighted_reward_no_rubrics(self):
        """No rubrics returns zero weighted score."""
        ref = ReferenceFiles(spec_sheet=_make_spec_sheet(rubrics=[]))
        result = ReferenceValidator.compute_weighted_reward(ref, {})
        assert result["weighted_score"] == 0.0
        assert result["total_dimensions"] == 0
        assert result["matched_dimensions"] == 0

    def test_compute_weighted_reward_no_spec_sheet(self):
        """No spec sheet returns zero weighted score."""
        ref = ReferenceFiles()
        result = ReferenceValidator.compute_weighted_reward(ref, {})
        assert result["weighted_score"] == 0.0
