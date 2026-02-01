"""Pydantic v2 models for enterprise reference files.

Defines the data models for requirements traceability matrices,
spec-sheet specifications, rubric-based evaluation, and reference
file wrappers used in advanced Harbor benchmark tasks.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Requirements Matrix models
# ---------------------------------------------------------------------------


class TraceabilityEntry(BaseModel):
    """A single requirement traceability entry linking a requirement to its
    source in the task instruction and defining how it is verified."""

    id: str = Field(..., description="Unique requirement ID, e.g. 'REQ-001'")
    description: str = Field(..., description="Human-readable requirement description")
    source: str = Field(
        ...,
        description="Section or heading in instruction.md that this requirement traces to",
    )
    verification_method: Literal["test", "inspection", "analysis", "demonstration"] = (
        Field(..., description="How this requirement is verified")
    )
    acceptance_criteria: list[str] = Field(
        ..., description="Concrete criteria that must be met"
    )
    priority: Literal["must_have", "should_have", "could_have", "wont_have"] = Field(
        ..., description="MoSCoW priority classification"
    )
    weight: float = Field(
        default=1.0,
        description="Weight used for weighted reward computation",
    )


class SuccessCriterion(BaseModel):
    """A measurable success criterion with a numeric threshold."""

    id: str = Field(..., description="Unique criterion ID, e.g. 'SC-001'")
    category: str = Field(
        ...,
        description="Category such as 'functional', 'performance', or 'security'",
    )
    description: str
    metric: str = Field(..., description="Name of the metric to measure")
    threshold: float = Field(..., description="Minimum acceptable value for the metric")
    weight: float = Field(
        default=1.0,
        description="Weight used for weighted reward computation",
    )


class FunctionalConstraint(BaseModel):
    """A constraint on the functional behaviour of the solution."""

    id: str = Field(..., description="Unique constraint ID, e.g. 'FC-001'")
    description: str
    type: Literal["input", "output", "behavior", "interface"] = Field(
        ..., description="Kind of functional constraint"
    )
    validation_rule: str = Field(
        ..., description="Rule or expression used to validate this constraint"
    )


class RequirementsMatrix(BaseModel):
    """Top-level model loaded from ``requirements.yaml``."""

    version: str = "1.0"
    persona: str = Field(
        ...,
        description="System persona prompt, e.g. 'You are a senior software architect...'",
    )
    traceability: list[TraceabilityEntry] = Field(
        default_factory=list,
        description="Ordered list of traceability entries",
    )
    success_criteria: list[SuccessCriterion] = Field(
        default_factory=list,
        description="Measurable success criteria",
    )
    functional_constraints: list[FunctionalConstraint] = Field(
        default_factory=list,
        description="Functional constraints on the solution",
    )


# ---------------------------------------------------------------------------
# Spec-Sheet models
# ---------------------------------------------------------------------------


class HardwareSpec(BaseModel):
    """Hardware requirements for running the task."""

    gpu_required: bool = False
    gpu_type: list[str] | None = None
    min_memory_mb: int = Field(..., description="Minimum RAM in megabytes")
    min_storage_mb: int = Field(..., description="Minimum disk storage in megabytes")
    tensor_cores: bool = False


class SoftwareSpec(BaseModel):
    """Software / runtime dependencies."""

    python_version: str | None = None
    docker_version: str | None = None
    required_packages: list[str] = Field(default_factory=list)
    os_requirements: list[str] = Field(default_factory=list)


class FirmwareSpec(BaseModel):
    """GPU driver and firmware requirements."""

    cuda_version: str | None = None
    rocm_version: str | None = None
    driver_requirements: list[str] = Field(default_factory=list)


class TechnicalSpecs(BaseModel):
    """Aggregated technical specifications."""

    hardware: HardwareSpec
    software: SoftwareSpec
    firmware: FirmwareSpec


class DownloadSpec(BaseModel):
    """A resource that must be downloaded into the environment before the task
    starts (e.g. an arXiv paper or a GitHub repository)."""

    type: Literal["arxiv", "github", "url"] = Field(
        ..., description="Kind of download source"
    )
    identifier: str = Field(
        ...,
        description="Source identifier, e.g. '2301.07041' for arXiv or a full URL",
    )
    target_path: str = Field(
        ..., description="Absolute path inside the container where the resource is placed"
    )
    description: str
    required: bool = True


class RubricDimension(BaseModel):
    """A single dimension inside a rubric, with weighted scoring criteria."""

    name: str
    weight: float = Field(..., description="Weight of this dimension within the rubric")
    scoring_criteria: dict[str, str] = Field(
        ...,
        description=(
            "Mapping from score (as string) to human-readable criterion, "
            "e.g. {'0': 'Not met', '0.5': 'Partially met', '1.0': 'Fully met'}"
        ),
    )


class Rubric(BaseModel):
    """A rubric used to evaluate a specific category of the solution."""

    id: str = Field(..., description="Unique rubric ID, e.g. 'RUB-001'")
    category: Literal["traceability", "success_criteria", "functional_specs"] = Field(
        ..., description="Which base evaluation category this rubric belongs to"
    )
    name: str
    description: str
    dimensions: list[RubricDimension] = Field(
        default_factory=list,
        description="Dimensions that comprise this rubric",
    )


class FeatureConstraint(BaseModel):
    """A constraint on a specific feature of the solution."""

    id: str = Field(..., description="Unique constraint ID")
    feature: str = Field(..., description="Name of the feature being constrained")
    constraint_type: Literal["required", "optional", "excluded"] = Field(
        ..., description="Whether the feature is required, optional, or excluded"
    )
    description: str
    dependencies: list[str] = Field(
        default_factory=list,
        description="IDs of other features this one depends on",
    )


class SpecSheet(BaseModel):
    """Top-level model loaded from ``spec-sheet.yaml``."""

    version: str = "1.0"
    technical_specifications: TechnicalSpecs
    downloads: list[DownloadSpec] = Field(default_factory=list)
    rubrics: list[Rubric] = Field(default_factory=list)
    feature_constraints: list[FeatureConstraint] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Wrapper that combines both reference files
# ---------------------------------------------------------------------------


class ReferenceFiles(BaseModel):
    """Container that holds both optional reference files for a task."""

    requirements: RequirementsMatrix | None = None
    spec_sheet: SpecSheet | None = None


# ---------------------------------------------------------------------------
# Validation helper models (used by the validator module)
# ---------------------------------------------------------------------------


class ValidationIssue(BaseModel):
    """A single validation issue found during reference file validation."""

    severity: Literal["error", "warning", "info"] = Field(
        ..., description="Severity level of the issue"
    )
    message: str = Field(..., description="Human-readable description of the issue")
    source: str = Field(
        ..., description="Identifier of the element that caused the issue"
    )


class EquivalenceResult(BaseModel):
    """Result of a functional equivalence check across rubric categories."""

    score: float = Field(
        ..., description="Overall weighted equivalence score in [0, 1]"
    )
    breakdown: dict[str, float] = Field(
        ..., description="Per-category scores keyed by category name"
    )
    is_equivalent: bool = Field(
        ...,
        description="True when score >= 0.999999, indicating functional equivalence",
    )
    details: list[str] = Field(
        default_factory=list,
        description="Human-readable detail messages about the equivalence check",
    )
