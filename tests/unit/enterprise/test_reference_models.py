"""Unit tests for harbor.enterprise.reference.models."""

import pytest
from pydantic import ValidationError

from harbor.enterprise.reference.models import (
    DownloadSpec,
    EquivalenceResult,
    FeatureConstraint,
    FirmwareSpec,
    FunctionalConstraint,
    HardwareSpec,
    ReferenceFiles,
    RequirementsMatrix,
    Rubric,
    RubricDimension,
    SoftwareSpec,
    SpecSheet,
    SuccessCriterion,
    TechnicalSpecs,
    TraceabilityEntry,
    ValidationIssue,
)


@pytest.mark.unit
class TestTraceabilityEntry:
    """Tests for TraceabilityEntry model."""

    def test_traceability_entry_creation(self):
        """Create a valid traceability entry with all required fields."""
        entry = TraceabilityEntry(
            id="REQ-001",
            description="System must support user authentication",
            source="Authentication Requirements",
            verification_method="test",
            acceptance_criteria=["Users can log in", "Passwords are hashed"],
            priority="must_have",
            weight=2.0,
        )
        assert entry.id == "REQ-001"
        assert entry.description == "System must support user authentication"
        assert entry.source == "Authentication Requirements"
        assert entry.verification_method == "test"
        assert len(entry.acceptance_criteria) == 2
        assert entry.priority == "must_have"
        assert entry.weight == 2.0

    def test_traceability_entry_priority_validation(self):
        """Test that only valid MoSCoW priorities are accepted."""
        valid_priorities = ["must_have", "should_have", "could_have", "wont_have"]
        for priority in valid_priorities:
            entry = TraceabilityEntry(
                id="REQ-001",
                description="Test requirement",
                source="Test Source",
                verification_method="test",
                acceptance_criteria=["criterion"],
                priority=priority,
            )
            assert entry.priority == priority

        with pytest.raises(ValidationError):
            TraceabilityEntry(
                id="REQ-001",
                description="Test requirement",
                source="Test Source",
                verification_method="test",
                acceptance_criteria=["criterion"],
                priority="invalid_priority",
            )

    def test_traceability_entry_verification_methods(self):
        """Test that all valid verification methods are accepted."""
        valid_methods = ["test", "inspection", "analysis", "demonstration"]
        for method in valid_methods:
            entry = TraceabilityEntry(
                id="REQ-001",
                description="Test requirement",
                source="Test Source",
                verification_method=method,
                acceptance_criteria=["criterion"],
                priority="must_have",
            )
            assert entry.verification_method == method

        with pytest.raises(ValidationError):
            TraceabilityEntry(
                id="REQ-001",
                description="Test requirement",
                source="Test Source",
                verification_method="invalid_method",
                acceptance_criteria=["criterion"],
                priority="must_have",
            )

    def test_traceability_entry_default_weight(self):
        """Ensure default weight is 1.0."""
        entry = TraceabilityEntry(
            id="REQ-001",
            description="Test",
            source="Source",
            verification_method="test",
            acceptance_criteria=["ok"],
            priority="must_have",
        )
        assert entry.weight == 1.0


@pytest.mark.unit
class TestSuccessCriterion:
    """Tests for SuccessCriterion model."""

    def test_success_criterion_creation(self):
        """Create a valid success criterion."""
        sc = SuccessCriterion(
            id="SC-001",
            category="performance",
            description="Response time under 200ms",
            metric="p99_latency_ms",
            threshold=200.0,
            weight=1.5,
        )
        assert sc.id == "SC-001"
        assert sc.category == "performance"
        assert sc.metric == "p99_latency_ms"
        assert sc.threshold == 200.0
        assert sc.weight == 1.5

    def test_success_criterion_default_weight(self):
        """Ensure default weight is 1.0."""
        sc = SuccessCriterion(
            id="SC-001",
            category="functional",
            description="Test criterion",
            metric="accuracy",
            threshold=0.95,
        )
        assert sc.weight == 1.0


@pytest.mark.unit
class TestFunctionalConstraint:
    """Tests for FunctionalConstraint model."""

    def test_functional_constraint_types(self):
        """Test all valid constraint types are accepted."""
        valid_types = ["input", "output", "behavior", "interface"]
        for ctype in valid_types:
            fc = FunctionalConstraint(
                id="FC-001",
                description=f"Constraint of type {ctype}",
                type=ctype,
                validation_rule="len(data) > 0",
            )
            assert fc.type == ctype

        with pytest.raises(ValidationError):
            FunctionalConstraint(
                id="FC-001",
                description="Invalid constraint",
                type="invalid_type",
                validation_rule="rule",
            )


@pytest.mark.unit
class TestRequirementsMatrix:
    """Tests for RequirementsMatrix model."""

    def test_requirements_matrix_full(self):
        """Create a complete requirements matrix with all sections."""
        matrix = RequirementsMatrix(
            version="1.0",
            persona="You are a senior software architect.",
            traceability=[
                TraceabilityEntry(
                    id="REQ-001",
                    description="Auth requirement",
                    source="Auth Section",
                    verification_method="test",
                    acceptance_criteria=["Login works"],
                    priority="must_have",
                ),
                TraceabilityEntry(
                    id="REQ-002",
                    description="Logging requirement",
                    source="Logging Section",
                    verification_method="inspection",
                    acceptance_criteria=["Logs are written"],
                    priority="should_have",
                ),
            ],
            success_criteria=[
                SuccessCriterion(
                    id="SC-001",
                    category="functional",
                    description="All tests pass",
                    metric="test_pass_rate",
                    threshold=1.0,
                ),
            ],
            functional_constraints=[
                FunctionalConstraint(
                    id="FC-001",
                    description="Input validation",
                    type="input",
                    validation_rule="isinstance(data, dict)",
                ),
            ],
        )
        assert matrix.version == "1.0"
        assert len(matrix.traceability) == 2
        assert len(matrix.success_criteria) == 1
        assert len(matrix.functional_constraints) == 1

    def test_requirements_matrix_defaults(self):
        """Create a minimal requirements matrix using defaults."""
        matrix = RequirementsMatrix(persona="You are a developer.")
        assert matrix.version == "1.0"
        assert matrix.traceability == []
        assert matrix.success_criteria == []
        assert matrix.functional_constraints == []


@pytest.mark.unit
class TestSpecSheetModels:
    """Tests for spec-sheet related models."""

    def test_hardware_spec_defaults(self):
        """Test HardwareSpec default values."""
        hw = HardwareSpec(min_memory_mb=4096, min_storage_mb=10240)
        assert hw.gpu_required is False
        assert hw.gpu_type is None
        assert hw.min_memory_mb == 4096
        assert hw.min_storage_mb == 10240
        assert hw.tensor_cores is False

    def test_software_spec_creation(self):
        """Create a SoftwareSpec with packages."""
        sw = SoftwareSpec(
            python_version="3.12",
            docker_version="24.0",
            required_packages=["numpy", "torch"],
            os_requirements=["ubuntu:22.04"],
        )
        assert sw.python_version == "3.12"
        assert len(sw.required_packages) == 2
        assert "torch" in sw.required_packages

    def test_firmware_spec_cuda(self):
        """Create a FirmwareSpec with CUDA requirements."""
        fw = FirmwareSpec(
            cuda_version="12.2",
            driver_requirements=["nvidia-driver >= 535"],
        )
        assert fw.cuda_version == "12.2"
        assert fw.rocm_version is None
        assert len(fw.driver_requirements) == 1

    def test_download_spec_arxiv(self):
        """Create an arXiv download spec."""
        ds = DownloadSpec(
            type="arxiv",
            identifier="2301.07041",
            target_path="/workspace/paper.pdf",
            description="Attention Is All You Need",
            required=True,
        )
        assert ds.type == "arxiv"
        assert ds.identifier == "2301.07041"
        assert ds.required is True


@pytest.mark.unit
class TestRubric:
    """Tests for Rubric and RubricDimension models."""

    def test_rubric_with_dimensions(self):
        """Create a rubric with multiple scoring dimensions."""
        rubric = Rubric(
            id="RUB-001",
            category="traceability",
            name="Code Quality Rubric",
            description="Evaluates code quality across dimensions",
            dimensions=[
                RubricDimension(
                    name="correctness",
                    weight=0.5,
                    scoring_criteria={
                        "0": "Not met",
                        "0.5": "Partially met",
                        "1.0": "Fully met",
                    },
                ),
                RubricDimension(
                    name="style",
                    weight=0.3,
                    scoring_criteria={"0": "Poor", "1.0": "Good"},
                ),
            ],
        )
        assert rubric.id == "RUB-001"
        assert rubric.category == "traceability"
        assert len(rubric.dimensions) == 2
        assert rubric.dimensions[0].name == "correctness"
        assert rubric.dimensions[0].weight == 0.5

    def test_rubric_scoring_criteria(self):
        """Verify rubric scoring criteria structure."""
        dim = RubricDimension(
            name="accuracy",
            weight=1.0,
            scoring_criteria={
                "0": "No accuracy",
                "0.25": "Low accuracy",
                "0.5": "Medium accuracy",
                "0.75": "High accuracy",
                "1.0": "Perfect accuracy",
            },
        )
        assert len(dim.scoring_criteria) == 5
        assert dim.scoring_criteria["1.0"] == "Perfect accuracy"


@pytest.mark.unit
class TestFeatureConstraint:
    """Tests for FeatureConstraint model."""

    def test_feature_constraint_creation(self):
        """Create a feature constraint with dependencies."""
        fc = FeatureConstraint(
            id="FEAT-001",
            feature="dark_mode",
            constraint_type="required",
            description="Dark mode must be supported",
            dependencies=["FEAT-002", "FEAT-003"],
        )
        assert fc.id == "FEAT-001"
        assert fc.constraint_type == "required"
        assert len(fc.dependencies) == 2


@pytest.mark.unit
class TestSpecSheet:
    """Tests for SpecSheet model."""

    def test_spec_sheet_full(self):
        """Create a complete spec sheet with all sections."""
        spec = SpecSheet(
            version="1.0",
            technical_specifications=TechnicalSpecs(
                hardware=HardwareSpec(
                    gpu_required=True,
                    gpu_type=["A100"],
                    min_memory_mb=16384,
                    min_storage_mb=51200,
                    tensor_cores=True,
                ),
                software=SoftwareSpec(
                    python_version="3.12",
                    required_packages=["torch"],
                ),
                firmware=FirmwareSpec(cuda_version="12.2"),
            ),
            downloads=[
                DownloadSpec(
                    type="arxiv",
                    identifier="2301.07041",
                    target_path="/papers/attention.pdf",
                    description="Attention paper",
                ),
            ],
            rubrics=[
                Rubric(
                    id="RUB-001",
                    category="traceability",
                    name="Trace rubric",
                    description="Test rubric",
                ),
            ],
            feature_constraints=[
                FeatureConstraint(
                    id="FEAT-001",
                    feature="caching",
                    constraint_type="optional",
                    description="Caching is optional",
                ),
            ],
        )
        assert spec.version == "1.0"
        assert spec.technical_specifications.hardware.gpu_required is True
        assert len(spec.downloads) == 1
        assert len(spec.rubrics) == 1
        assert len(spec.feature_constraints) == 1


@pytest.mark.unit
class TestReferenceFiles:
    """Tests for ReferenceFiles model."""

    def test_reference_files_both_present(self):
        """Create ReferenceFiles with both requirements and spec sheet."""
        ref = ReferenceFiles(
            requirements=RequirementsMatrix(persona="Developer persona"),
            spec_sheet=SpecSheet(
                technical_specifications=TechnicalSpecs(
                    hardware=HardwareSpec(min_memory_mb=1024, min_storage_mb=2048),
                    software=SoftwareSpec(),
                    firmware=FirmwareSpec(),
                ),
            ),
        )
        assert ref.requirements is not None
        assert ref.spec_sheet is not None

    def test_reference_files_only_requirements(self):
        """Create ReferenceFiles with only requirements."""
        ref = ReferenceFiles(
            requirements=RequirementsMatrix(persona="Architect persona"),
        )
        assert ref.requirements is not None
        assert ref.spec_sheet is None

    def test_reference_files_only_spec_sheet(self):
        """Create ReferenceFiles with only spec sheet."""
        ref = ReferenceFiles(
            spec_sheet=SpecSheet(
                technical_specifications=TechnicalSpecs(
                    hardware=HardwareSpec(min_memory_mb=512, min_storage_mb=1024),
                    software=SoftwareSpec(),
                    firmware=FirmwareSpec(),
                ),
            ),
        )
        assert ref.requirements is None
        assert ref.spec_sheet is not None

    def test_reference_files_empty(self):
        """Create ReferenceFiles with no files."""
        ref = ReferenceFiles()
        assert ref.requirements is None
        assert ref.spec_sheet is None


@pytest.mark.unit
class TestValidationModels:
    """Tests for ValidationIssue and EquivalenceResult models."""

    def test_validation_issue_creation(self):
        """Create a validation issue with all fields."""
        issue = ValidationIssue(
            severity="error",
            message="Missing traceability source",
            source="REQ-001",
        )
        assert issue.severity == "error"
        assert issue.message == "Missing traceability source"
        assert issue.source == "REQ-001"

    def test_equivalence_result_perfect_score(self):
        """Create a perfect equivalence result."""
        result = EquivalenceResult(
            score=1.0,
            breakdown={"traceability": 1.0, "success_criteria": 1.0, "functional_specs": 1.0},
            is_equivalent=True,
            details=["All categories fully met"],
        )
        assert result.score == 1.0
        assert result.is_equivalent is True
        assert len(result.breakdown) == 3

    def test_equivalence_result_imperfect(self):
        """Create a partial equivalence result."""
        result = EquivalenceResult(
            score=0.75,
            breakdown={"traceability": 1.0, "success_criteria": 0.5, "functional_specs": 0.75},
            is_equivalent=False,
            details=["success_criteria partially met"],
        )
        assert result.score == 0.75
        assert result.is_equivalent is False
        assert result.breakdown["success_criteria"] == 0.5
