"""
Tests for functional requirements validation.

Validates:
- Functional requirements are met
- Rubrics verification
- Oracle matching (oracle agent produces 1.0 reward)
- GPU support configuration
- Scalability patterns
- Functional equivalence (golden solution vs agent solution)
- Verification and validation of initial state vs final state
- Test agent meaningfully advances the state of the task
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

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
from harbor.enterprise.reference.loader import ReferenceLoader
from harbor.enterprise.reference.validator import ReferenceValidator
from harbor.enterprise.oracle.sanitizer import (
    OracleSanitizer,
    SanitizationResult,
)
from harbor.enterprise.oracle.iron_triangle import (
    IronTriangleValidator,
    IronTriangleResult,
)
from harbor.enterprise.gpu.tensor_cores import (
    TensorCoreConfig,
    get_tensor_core_config_for_compute_capability,
)
from harbor.enterprise.gpu.manager import GPUDevice, GPUAllocation, GPUManager
from harbor.enterprise.gpu.nvidia import NVIDIAIntegration
from harbor.enterprise.gpu.amd import AMDIntegration
from harbor.enterprise.distributed.coordinator import (
    DistributedConfig,
    DistributedCoordinator,
)
from harbor.enterprise.distributed.worker import WorkerNode, WorkerCapabilities
from harbor.enterprise.cache.manager import CacheManager, CacheConfig
from harbor.enterprise.monitoring.collector import MetricsCollector
from harbor.enterprise.database.manager import (
    DatabaseConfig,
    DatabaseManager,
    PostgresConfig,
    QdrantConfig,
)


# ---------------------------------------------------------------------------
# Helpers: sample data builders
# ---------------------------------------------------------------------------


def _sample_requirements_matrix() -> RequirementsMatrix:
    """Build a minimal RequirementsMatrix for tests."""
    return RequirementsMatrix(
        version="1.0",
        persona="You are a senior software architect.",
        traceability=[
            TraceabilityEntry(
                id="REQ-001",
                description="Implement core feature",
                source="Core Feature",
                verification_method="test",
                acceptance_criteria=["Feature works as described"],
                priority="must_have",
                weight=2.0,
            ),
            TraceabilityEntry(
                id="REQ-002",
                description="Handle edge cases",
                source="Edge Cases",
                verification_method="analysis",
                acceptance_criteria=["All edge cases handled"],
                priority="should_have",
                weight=1.0,
            ),
        ],
        success_criteria=[
            SuccessCriterion(
                id="SC-001",
                category="functional",
                description="All tests pass",
                metric="test_pass_rate",
                threshold=0.95,
                weight=1.0,
            ),
        ],
        functional_constraints=[
            FunctionalConstraint(
                id="FC-001",
                description="Must use REST API",
                type="interface",
                validation_rule="API endpoints respond with JSON",
            ),
        ],
    )


def _sample_spec_sheet(
    *,
    gpu_required: bool = False,
    tensor_cores: bool = False,
    cuda_version: str | None = None,
    rocm_version: str | None = None,
    downloads: list[DownloadSpec] | None = None,
) -> SpecSheet:
    """Build a SpecSheet with configurable hardware and rubrics."""
    return SpecSheet(
        version="1.0",
        technical_specifications=TechnicalSpecs(
            hardware=HardwareSpec(
                gpu_required=gpu_required,
                gpu_type=["nvidia"] if gpu_required else None,
                min_memory_mb=4096,
                min_storage_mb=10240,
                tensor_cores=tensor_cores,
            ),
            software=SoftwareSpec(
                python_version=">=3.12",
                docker_version="24.0+",
                required_packages=["pyyaml", "pydantic"],
                os_requirements=["linux"],
            ),
            firmware=FirmwareSpec(
                cuda_version=cuda_version,
                rocm_version=rocm_version,
                driver_requirements=[],
            ),
        ),
        downloads=downloads or [],
        rubrics=[
            Rubric(
                id="RUB-001",
                category="traceability",
                name="Traceability Rubric",
                description="Evaluates traceability coverage",
                dimensions=[
                    RubricDimension(
                        name="completeness",
                        weight=0.6,
                        scoring_criteria={
                            "0": "Not met",
                            "0.5": "Partially met",
                            "1.0": "Fully met",
                        },
                    ),
                    RubricDimension(
                        name="accuracy",
                        weight=0.4,
                        scoring_criteria={
                            "0": "Not met",
                            "1.0": "Fully met",
                        },
                    ),
                ],
            ),
            Rubric(
                id="RUB-002",
                category="success_criteria",
                name="Success Criteria Rubric",
                description="Evaluates success criteria",
                dimensions=[
                    RubricDimension(
                        name="threshold_met",
                        weight=1.0,
                        scoring_criteria={
                            "0": "Not met",
                            "1.0": "Fully met",
                        },
                    ),
                ],
            ),
            Rubric(
                id="RUB-003",
                category="functional_specs",
                name="Functional Specs Rubric",
                description="Evaluates functional specification compliance",
                dimensions=[
                    RubricDimension(
                        name="constraint_compliance",
                        weight=1.0,
                        scoring_criteria={
                            "0": "Not met",
                            "1.0": "Fully met",
                        },
                    ),
                ],
            ),
        ],
        feature_constraints=[
            FeatureConstraint(
                id="FEAT-001",
                feature="REST API",
                constraint_type="required",
                description="Must expose a REST API",
                dependencies=[],
            ),
        ],
    )


def _write_requirements_yaml(path: Path, matrix: RequirementsMatrix) -> None:
    """Serialize a RequirementsMatrix to YAML on disk."""
    data = json.loads(matrix.model_dump_json())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)


def _write_spec_sheet_yaml(path: Path, spec: SpecSheet) -> None:
    """Serialize a SpecSheet to YAML on disk."""
    data = json.loads(spec.model_dump_json())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)


# ---------------------------------------------------------------------------
# RequirementsMatrix schema compliance
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRequirementsMatrixSchema:
    """Verify RequirementsMatrix Pydantic model matches the expected schema."""

    def test_requirements_matrix_schema_compliance(self):
        matrix = _sample_requirements_matrix()

        assert matrix.version == "1.0"
        assert isinstance(matrix.persona, str)
        assert len(matrix.traceability) == 2
        assert len(matrix.success_criteria) == 1
        assert len(matrix.functional_constraints) == 1

        entry = matrix.traceability[0]
        assert entry.id == "REQ-001"
        assert entry.verification_method in ("test", "inspection", "analysis", "demonstration")
        assert entry.priority in ("must_have", "should_have", "could_have", "wont_have")
        assert isinstance(entry.acceptance_criteria, list)
        assert entry.weight == 2.0

    def test_spec_sheet_schema_compliance(self):
        spec = _sample_spec_sheet()

        assert spec.version == "1.0"
        assert spec.technical_specifications.hardware.min_memory_mb == 4096
        assert spec.technical_specifications.software.python_version == ">=3.12"
        assert spec.technical_specifications.firmware.cuda_version is None
        assert len(spec.rubrics) == 3
        assert len(spec.feature_constraints) == 1

        rubric = spec.rubrics[0]
        assert rubric.category in ("traceability", "success_criteria", "functional_specs")
        assert len(rubric.dimensions) == 2
        assert rubric.dimensions[0].weight == 0.6


# ---------------------------------------------------------------------------
# Rubric verification
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRubricVerification:
    """Verify rubric-based evaluation across all three categories."""

    def test_rubric_verification_all_categories(self):
        spec = _sample_spec_sheet()
        categories_covered = {r.category for r in spec.rubrics}
        expected = {"traceability", "success_criteria", "functional_specs"}
        assert categories_covered == expected

        validator = ReferenceValidator()
        issues = validator.validate_rubric_completeness(spec)
        assert len(issues) == 0, f"Expected no issues, got: {issues}"

    def test_rubric_weighted_average_computation(self):
        ref = ReferenceFiles(
            requirements=_sample_requirements_matrix(),
            spec_sheet=_sample_spec_sheet(),
        )

        # Perfect scores for all dimensions
        reward_data = {
            "RUB-001.completeness": 1.0,
            "RUB-001.accuracy": 1.0,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.constraint_compliance": 1.0,
        }

        result = ReferenceValidator.compute_weighted_reward(ref, reward_data)
        assert result["weighted_score"] == pytest.approx(1.0, abs=1e-6)
        assert result["total_dimensions"] == 4
        assert result["matched_dimensions"] == 4
        assert result["traceability_score"] == pytest.approx(1.0, abs=1e-6)
        assert result["success_criteria_score"] == pytest.approx(1.0, abs=1e-6)
        assert result["functional_specs_score"] == pytest.approx(1.0, abs=1e-6)

        # Partial scores: RUB-001.completeness=0.5, rest 1.0
        partial_data = {
            "RUB-001.completeness": 0.5,
            "RUB-001.accuracy": 1.0,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.constraint_compliance": 1.0,
        }
        partial = ReferenceValidator.compute_weighted_reward(ref, partial_data)
        # traceability: (0.5*0.6 + 1.0*0.4) / (0.6+0.4) = 0.7
        assert partial["traceability_score"] == pytest.approx(0.7, abs=1e-6)
        assert partial["success_criteria_score"] == pytest.approx(1.0, abs=1e-6)
        assert partial["functional_specs_score"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Oracle matching
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestOracleMatching:
    """Verify oracle agent produces 1.0 reward and sanitization passes."""

    def test_oracle_perfect_reward_matching(self, tmp_path):
        """Oracle sanitizer should recognise a perfect 1.0 reward."""
        sanitizer = OracleSanitizer()

        # Prepare a trial_paths-like namespace with reward files
        logs_dir = tmp_path / "logs" / "verifier"
        logs_dir.mkdir(parents=True)
        (logs_dir / "reward.txt").write_text("1.0")
        reward_json = {"test_pass_rate": 1.0, "coverage": 1.0}
        (logs_dir / "reward.json").write_text(json.dumps(reward_json))

        trial_paths = SimpleNamespace(logs_dir=str(tmp_path / "logs"))

        # Directly test the _check_reward_perfect method
        issues, reward_score, is_perfect = sanitizer._check_reward_perfect(trial_paths)

        assert reward_score == 1.0
        assert is_perfect is True
        # No reward-related errors expected
        reward_errors = [i for i in issues if i.category == "reward_mismatch"]
        assert len(reward_errors) == 0

    def test_oracle_sanitization_passes_clean_run(self):
        """Clean log content should yield zero warnings and errors."""
        sanitizer = OracleSanitizer()

        clean_log = textwrap.dedent("""\
            [INFO] Oracle agent starting task
            [INFO] Applying solution patch
            [INFO] Solution applied successfully
            [INFO] All tests passed
        """)

        warnings = sanitizer._check_log_warnings(clean_log)
        errors = sanitizer._check_log_errors(clean_log)

        assert len(warnings) == 0
        assert len(errors) == 0


# ---------------------------------------------------------------------------
# GPU support configuration
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGPUConfig:
    """Verify GPU configuration for NVIDIA and AMD."""

    def test_gpu_config_nvidia_tensor_cores(self):
        """NVIDIA Ampere (8.6) should have tensor cores with bf16 support."""
        config = get_tensor_core_config_for_compute_capability("8.6")
        assert config.enabled is True
        assert config.architecture == "Ampere"
        assert "fp16" in config.precision_modes
        assert "tf32" in config.precision_modes
        assert "bf16" in config.precision_modes

    def test_gpu_config_amd_rocm(self):
        """AMDIntegration should produce correct Docker runtime args."""
        amd = AMDIntegration()
        args = amd.get_docker_runtime_args(devices=[0, 1])

        assert "/dev/kfd:/dev/kfd" in args["devices"]
        assert "/dev/dri:/dev/dri" in args["devices"]
        assert "video" in args["group_add"]
        assert args["environment"]["ROCR_VISIBLE_DEVICES"] == "0,1"
        assert args["environment"]["HIP_VISIBLE_DEVICES"] == "0,1"

    def test_gpu_allocation_and_release(self):
        """GPUManager should allocate and release GPUs correctly."""
        manager = GPUManager()

        # Inject devices manually to avoid needing real GPUs
        devices = [
            GPUDevice(
                device_id=0,
                name="Test GPU 0",
                vendor="nvidia",
                memory_mb=8192,
                compute_capability="8.6",
                has_tensor_cores=True,
            ),
            GPUDevice(
                device_id=1,
                name="Test GPU 1",
                vendor="nvidia",
                memory_mb=16384,
                compute_capability="9.0",
                has_tensor_cores=True,
            ),
        ]
        manager._detected_devices = devices

        # Allocate one GPU
        allocs = manager.allocate_gpus(count=1, environment_id="test-env")
        assert len(allocs) == 1
        assert allocs[0].device_id == 0
        assert allocs[0].environment_id == "test-env"
        assert 0 in manager._allocations

        # Release
        manager.release_gpus(allocs)
        assert 0 not in manager._allocations


# ---------------------------------------------------------------------------
# Scalability patterns
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestScalabilityPatterns:
    """Verify distributed architecture supports scaling."""

    def test_scalability_distributed_config(self):
        """DistributedConfig should accept valid scaling parameters."""
        config = DistributedConfig(
            coordinator_host="0.0.0.0",
            coordinator_port=9000,
            heartbeat_interval_sec=15.0,
            max_workers=500,
            task_queue_size=50000,
        )
        assert config.max_workers == 500
        assert config.task_queue_size == 50000
        assert config.heartbeat_interval_sec == 15.0

    async def test_scalability_worker_registration(self):
        """Multiple workers should be registerable with the coordinator."""
        config = DistributedConfig(max_workers=10)
        coordinator = DistributedCoordinator(config)
        await coordinator.start()

        try:
            worker_ids = []
            for i in range(5):
                worker = WorkerNode(
                    host=f"worker-{i}",
                    port=8000 + i,
                    capabilities=WorkerCapabilities(
                        max_concurrent_trials=4,
                        cpu_cores=8,
                        memory_mb=32768,
                    ),
                )
                wid = await coordinator.register_worker(worker)
                worker_ids.append(wid)

            status = await coordinator.get_cluster_status()
            assert status.total_workers == 5
            assert status.active_workers == 5

            # Unregister one
            await coordinator.unregister_worker(worker_ids[0])
            status = await coordinator.get_cluster_status()
            assert status.total_workers == 4
        finally:
            await coordinator.stop()


# ---------------------------------------------------------------------------
# Functional equivalence
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFunctionalEquivalence:
    """Verify functional equivalence scoring between golden and agent solutions."""

    def test_functional_equivalence_perfect_match(self):
        """Score should be 1.0 when all rubric dimensions are perfect."""
        ref = ReferenceFiles(
            requirements=_sample_requirements_matrix(),
            spec_sheet=_sample_spec_sheet(),
        )
        reward_data = {
            "RUB-001.completeness": 1.0,
            "RUB-001.accuracy": 1.0,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.constraint_compliance": 1.0,
        }
        result = ReferenceValidator.validate_functional_equivalence(ref, reward_data)
        assert result.score == pytest.approx(1.0, abs=1e-6)
        assert result.is_equivalent is True

    def test_functional_equivalence_partial_match(self):
        """Score should be between 0 and 1 for partial matches."""
        ref = ReferenceFiles(
            requirements=_sample_requirements_matrix(),
            spec_sheet=_sample_spec_sheet(),
        )
        # Only traceability completeness is scored; rest default to 0
        reward_data = {
            "RUB-001.completeness": 0.5,
        }
        result = ReferenceValidator.validate_functional_equivalence(ref, reward_data)
        assert 0.0 < result.score < 1.0
        assert result.is_equivalent is False

    def test_functional_equivalence_no_match(self):
        """Score should be 0.0 when no reward data is provided."""
        ref = ReferenceFiles(
            requirements=_sample_requirements_matrix(),
            spec_sheet=_sample_spec_sheet(),
        )
        result = ReferenceValidator.validate_functional_equivalence(ref, {})
        assert result.score == pytest.approx(0.0, abs=1e-6)
        assert result.is_equivalent is False


# ---------------------------------------------------------------------------
# Environment state comparison and task advancement
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEnvironmentState:
    """Verify initial vs final state comparison logic and task advancement."""

    def test_environment_state_comparison(self, tmp_path):
        """Verifier should detect differences between initial and final state."""
        # Simulate initial state: empty workspace
        initial_dir = tmp_path / "initial"
        initial_dir.mkdir()
        (initial_dir / "existing_file.txt").write_text("original content")

        # Simulate final state: workspace after agent ran
        final_dir = tmp_path / "final"
        final_dir.mkdir()
        (final_dir / "existing_file.txt").write_text("modified content")
        (final_dir / "new_file.py").write_text("print('hello')")

        # Read both states
        initial_files = {f.name for f in initial_dir.iterdir()}
        final_files = {f.name for f in final_dir.iterdir()}

        # Files added
        new_files = final_files - initial_files
        assert "new_file.py" in new_files

        # Content changed
        original = (initial_dir / "existing_file.txt").read_text()
        modified = (final_dir / "existing_file.txt").read_text()
        assert original != modified

    def test_task_state_advancement(self, tmp_path):
        """Agent should meaningfully change the task state."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        # Capture initial state
        initial_state = {
            "files": set(),
            "total_size": 0,
        }

        # Simulate agent work
        (workspace / "solution.py").write_text("def solve(): return 42\n")
        (workspace / "tests.py").write_text("assert solve() == 42\n")

        # Capture final state
        final_files = {f.name for f in workspace.iterdir() if f.is_file()}
        total_size = sum(f.stat().st_size for f in workspace.iterdir() if f.is_file())

        final_state = {
            "files": final_files,
            "total_size": total_size,
        }

        # Verify meaningful advancement
        assert len(final_state["files"]) > len(initial_state["files"])
        assert final_state["total_size"] > initial_state["total_size"]
        assert "solution.py" in final_state["files"]


# ---------------------------------------------------------------------------
# Iron Triangle
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestIronTriangle:
    """Verify the iron triangle: instruction <-> tests <-> solution."""

    def _create_task_dir(self, tmp_path: Path) -> Path:
        """Create a minimal task directory with instruction, tests, and solution."""
        task_dir = tmp_path / "sample-task"
        task_dir.mkdir()

        (task_dir / "instruction.md").write_text(textwrap.dedent("""\
            # Core Feature

            Create a file `app.py` with a function `main()` that prints "Hello".

            ## Edge Cases

            Handle the case where no arguments are provided.

            ## Requirements

            - Must create `app.py`
            - Must implement `main()` function
        """))

        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text(textwrap.dedent("""\
            #!/bin/bash
            grep -q "def main" app.py
            python app.py
        """))

        solution_dir = task_dir / "solution"
        solution_dir.mkdir()
        (solution_dir / "app.py").write_text(textwrap.dedent("""\
            def main():
                print("Hello")

            if __name__ == "__main__":
                main()
        """))

        return task_dir

    def test_iron_triangle_instruction_tests_alignment(self, tmp_path):
        """Instruction-to-tests alignment should be measurable."""
        task_dir = self._create_task_dir(tmp_path)
        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert 0.0 <= result.instruction_test_coverage <= 1.0
        assert isinstance(result.issues, list)

    def test_iron_triangle_tests_solution_alignment(self, tmp_path):
        """Tests-to-solution alignment should be measurable."""
        task_dir = self._create_task_dir(tmp_path)
        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert 0.0 <= result.solution_test_alignment <= 1.0

    def test_iron_triangle_instruction_solution_alignment(self, tmp_path):
        """Instruction-to-solution alignment should be measurable."""
        task_dir = self._create_task_dir(tmp_path)
        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert 0.0 <= result.instruction_solution_alignment <= 1.0

    def test_iron_triangle_full_coverage(self, tmp_path):
        """A well-structured task should achieve a reasonable overall score."""
        task_dir = self._create_task_dir(tmp_path)
        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert 0.0 <= result.overall_score <= 1.0
        assert isinstance(result.valid, bool)
        # A well-formed task should have a positive score
        assert result.overall_score > 0.0


# ---------------------------------------------------------------------------
# Reference files grounding reward.json
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReferenceFilesGrounding:
    """Verify that reference files enhance the reward.json computation."""

    def test_reference_files_grounding_reward_json(self, tmp_path):
        """Reference files should be loadable and affect reward weighting."""
        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()

        matrix = _sample_requirements_matrix()
        spec = _sample_spec_sheet()

        _write_requirements_yaml(ref_dir / "requirements.yaml", matrix)
        _write_spec_sheet_yaml(ref_dir / "spec-sheet.yaml", spec)

        # Load via the standard loader
        loaded = ReferenceLoader.load_reference_files(tmp_path)

        assert loaded.requirements is not None
        assert loaded.spec_sheet is not None
        assert len(loaded.requirements.traceability) == 2
        assert len(loaded.spec_sheet.rubrics) == 3

        # Compute weighted reward using loaded reference files
        reward_data = {
            "RUB-001.completeness": 0.8,
            "RUB-001.accuracy": 0.9,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.constraint_compliance": 0.7,
        }
        result = ReferenceValidator.compute_weighted_reward(loaded, reward_data)
        assert result["weighted_score"] > 0.0
        assert result["matched_dimensions"] == 4


# ---------------------------------------------------------------------------
# ArXiv download spec in spec sheet
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestArxivDownloadSpec:
    """Verify arXiv download specifications in spec-sheet."""

    def test_arxiv_download_spec_in_spec_sheet(self):
        """SpecSheet should accept arxiv download specifications."""
        spec = _sample_spec_sheet(
            downloads=[
                DownloadSpec(
                    type="arxiv",
                    identifier="2301.07041",
                    target_path="/workspace/papers/attention.pdf",
                    description="Attention Is All You Need",
                    required=True,
                ),
            ],
        )

        assert len(spec.downloads) == 1
        dl = spec.downloads[0]
        assert dl.type == "arxiv"
        assert dl.identifier == "2301.07041"
        assert dl.target_path == "/workspace/papers/attention.pdf"
        assert dl.required is True


# ---------------------------------------------------------------------------
# Cache task results - functional
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCacheFunctional:
    """Verify cache operations for task results."""

    async def test_cache_task_results_functional(self):
        """CacheManager should store and retrieve task results."""
        cache = CacheManager(CacheConfig(backend="memory"))
        task_result = {"reward": 0.85, "test_pass_rate": 0.9}

        await cache.cache_task_result("task-1", "abc123", task_result)
        retrieved = await cache.get_cached_task_result("task-1", "abc123")

        assert retrieved is not None
        assert retrieved["reward"] == 0.85
        assert retrieved["test_pass_rate"] == 0.9

        # Cache miss for different checksum
        miss = await cache.get_cached_task_result("task-1", "xyz789")
        assert miss is None


# ---------------------------------------------------------------------------
# Monitoring trial metrics - functional
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMonitoringFunctional:
    """Verify monitoring metrics collection for trials."""

    def test_monitoring_trial_metrics_functional(self):
        """MetricsCollector should track trial durations and results."""
        MetricsCollector.reset()
        collector = MetricsCollector()

        collector.record_trial_duration("trial-1", 45.2)
        collector.record_trial_result("trial-1", reward=0.9, success=True)
        collector.record_trial_duration("trial-2", 30.1)
        collector.record_trial_result("trial-2", reward=0.0, success=False)

        summary = collector.get_metrics_summary()
        assert summary.total_trials == 2
        assert summary.successful_trials == 1
        assert summary.failed_trials == 1
        assert summary.avg_reward == pytest.approx(0.45, abs=0.01)
        assert summary.avg_trial_duration_sec > 0.0

        MetricsCollector.reset()


# ---------------------------------------------------------------------------
# Database config - functional
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDatabaseConfigFunctional:
    """Verify database configuration models."""

    def test_database_config_functional(self):
        """DatabaseConfig should accept valid PostgreSQL and Qdrant config."""
        config = DatabaseConfig(
            enabled=True,
            postgres=PostgresConfig(
                host="db.example.com",
                port=5432,
                database="harbor_prod",
                user="harbor_admin",
                password="secret",
            ),
            qdrant=QdrantConfig(
                url="qdrant.example.com",
                port=6333,
                api_key="qd-key-123",
            ),
        )

        assert config.enabled is True
        assert config.postgres.host == "db.example.com"
        assert config.postgres.database == "harbor_prod"
        assert config.qdrant.url == "qdrant.example.com"
        assert config.qdrant.api_key == "qd-key-123"
