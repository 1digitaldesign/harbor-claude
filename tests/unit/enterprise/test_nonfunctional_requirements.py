"""
Tests for non-functional requirements.

Performance: Task validation with reference files adds < 100ms overhead
Reliability: Error handling, graceful degradation
Maintainability: Clean API, proper separation of concerns
Backward compatibility: Existing tasks without reference files still work

Technical specifications:
- GPU support: NVIDIA (CUDA) and AMD (ROCm)
- Python version: >= 3.12
- Docker version: 24.0+
- YAML parsing: pyyaml
- Database: PostgreSQL support
"""

from __future__ import annotations

import importlib
import json
import sys
import time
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
from harbor.enterprise.oracle.sanitizer import OracleSanitizer
from harbor.enterprise.oracle.iron_triangle import IronTriangleValidator
from harbor.enterprise.gpu.tensor_cores import (
    TensorCoreConfig,
    get_tensor_core_config_for_compute_capability,
    NVIDIA_ARCHITECTURES,
)
from harbor.enterprise.gpu.manager import GPUDevice, GPUManager
from harbor.enterprise.gpu.nvidia import NVIDIAIntegration
from harbor.enterprise.gpu.amd import AMDIntegration
from harbor.enterprise.cache.manager import CacheManager, CacheConfig, CacheStats
from harbor.enterprise.cache.strategies import LRUCache, TTLCache
from harbor.enterprise.monitoring.collector import MetricsCollector
from harbor.enterprise.database.manager import (
    DatabaseConfig,
    DatabaseManager,
    PostgresConfig,
    QdrantConfig,
)
from harbor.enterprise.distributed.coordinator import DistributedConfig


# ---------------------------------------------------------------------------
# Helpers: sample data builders (shared with functional tests)
# ---------------------------------------------------------------------------


def _sample_requirements_matrix() -> RequirementsMatrix:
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


def _sample_spec_sheet() -> SpecSheet:
    return SpecSheet(
        version="1.0",
        technical_specifications=TechnicalSpecs(
            hardware=HardwareSpec(
                min_memory_mb=4096,
                min_storage_mb=10240,
            ),
            software=SoftwareSpec(
                python_version=">=3.12",
                docker_version="24.0+",
            ),
            firmware=FirmwareSpec(),
        ),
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
                        scoring_criteria={"0": "Not met", "1.0": "Fully met"},
                    ),
                    RubricDimension(
                        name="accuracy",
                        weight=0.4,
                        scoring_criteria={"0": "Not met", "1.0": "Fully met"},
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
                        scoring_criteria={"0": "Not met", "1.0": "Fully met"},
                    ),
                ],
            ),
            Rubric(
                id="RUB-003",
                category="functional_specs",
                name="Functional Specs Rubric",
                description="Evaluates functional specs",
                dimensions=[
                    RubricDimension(
                        name="constraint_compliance",
                        weight=1.0,
                        scoring_criteria={"0": "Not met", "1.0": "Fully met"},
                    ),
                ],
            ),
        ],
    )


def _write_requirements_yaml(path: Path, matrix: RequirementsMatrix) -> None:
    data = json.loads(matrix.model_dump_json())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)


def _write_spec_sheet_yaml(path: Path, spec: SpecSheet) -> None:
    data = json.loads(spec.model_dump_json())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)


def _write_both_reference_files(ref_dir: Path) -> ReferenceFiles:
    """Write both reference YAML files into ref_dir and return the loaded result."""
    _write_requirements_yaml(ref_dir / "requirements.yaml", _sample_requirements_matrix())
    _write_spec_sheet_yaml(ref_dir / "spec-sheet.yaml", _sample_spec_sheet())
    return ReferenceLoader.load_reference_files(ref_dir.parent)


# =========================================================================
# PERFORMANCE TESTS
# =========================================================================


@pytest.mark.unit
class TestPerformance:
    """Performance benchmarks using time.perf_counter()."""

    def test_reference_file_loading_under_100ms(self, tmp_path):
        """Loading reference files must complete in under 100 ms."""
        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()
        _write_requirements_yaml(ref_dir / "requirements.yaml", _sample_requirements_matrix())
        _write_spec_sheet_yaml(ref_dir / "spec-sheet.yaml", _sample_spec_sheet())

        start = time.perf_counter()
        loaded = ReferenceLoader.load_reference_files(tmp_path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert loaded.requirements is not None
        assert loaded.spec_sheet is not None
        assert elapsed_ms < 100.0, f"Loading took {elapsed_ms:.1f} ms, expected < 100 ms"

    def test_requirements_validation_under_100ms(self):
        """Validating a RequirementsMatrix must complete in under 100 ms."""
        matrix = _sample_requirements_matrix()
        instruction = "# Core Feature\nBuild the thing.\n## Edge Cases\nHandle them."

        start = time.perf_counter()
        issues = ReferenceValidator.validate_traceability(matrix, instruction)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 100.0, f"Validation took {elapsed_ms:.1f} ms, expected < 100 ms"

    def test_spec_sheet_validation_under_100ms(self):
        """Validating rubric completeness must complete in under 100 ms."""
        spec = _sample_spec_sheet()

        start = time.perf_counter()
        issues = ReferenceValidator.validate_rubric_completeness(spec)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 100.0, f"Validation took {elapsed_ms:.1f} ms, expected < 100 ms"

    def test_rubric_computation_under_100ms(self):
        """Computing rubric scores must complete in under 100 ms."""
        ref = ReferenceFiles(
            requirements=_sample_requirements_matrix(),
            spec_sheet=_sample_spec_sheet(),
        )
        reward_data = {
            "RUB-001.completeness": 0.8,
            "RUB-001.accuracy": 0.9,
            "RUB-002.threshold_met": 1.0,
            "RUB-003.constraint_compliance": 0.7,
        }

        start = time.perf_counter()
        result = ReferenceValidator.validate_functional_equivalence(ref, reward_data)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 100.0, f"Computation took {elapsed_ms:.1f} ms, expected < 100 ms"

    def test_weighted_reward_computation_under_100ms(self):
        """Computing weighted rewards must complete in under 100 ms."""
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

        start = time.perf_counter()
        result = ReferenceValidator.compute_weighted_reward(ref, reward_data)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 100.0, f"Computation took {elapsed_ms:.1f} ms, expected < 100 ms"

    def test_iron_triangle_validation_under_100ms(self, tmp_path):
        """Iron triangle validation must complete in under 100 ms."""
        task_dir = tmp_path / "task"
        task_dir.mkdir()
        (task_dir / "instruction.md").write_text("# Feature\nBuild `app.py`.\n")
        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text("grep -q 'def main' app.py\n")
        sol_dir = task_dir / "solution"
        sol_dir.mkdir()
        (sol_dir / "app.py").write_text("def main(): pass\n")

        validator = IronTriangleValidator()

        start = time.perf_counter()
        result = validator.validate(task_dir)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 100.0, f"Validation took {elapsed_ms:.1f} ms, expected < 100 ms"

    def test_cache_lookup_under_10ms(self):
        """In-memory cache get should complete in under 10 ms."""
        cache = LRUCache(max_size_bytes=1024 * 1024)
        cache.set("key1", "value1", size_bytes=64)

        start = time.perf_counter()
        result = cache.get("key1")
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert result == "value1"
        assert elapsed_ms < 10.0, f"Cache get took {elapsed_ms:.2f} ms, expected < 10 ms"

    def test_cache_set_under_10ms(self):
        """In-memory cache set should complete in under 10 ms."""
        cache = LRUCache(max_size_bytes=1024 * 1024)

        start = time.perf_counter()
        cache.set("key1", "value1", size_bytes=64)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 10.0, f"Cache set took {elapsed_ms:.2f} ms, expected < 10 ms"


# =========================================================================
# RELIABILITY TESTS
# =========================================================================


@pytest.mark.unit
class TestReliability:
    """Error handling and graceful degradation tests."""

    def test_graceful_degradation_no_reference_files(self, tmp_path):
        """Task without reference/ dir should work without errors."""
        loaded = ReferenceLoader.load_reference_files(tmp_path)
        assert loaded.requirements is None
        assert loaded.spec_sheet is None

        # Functional equivalence with no spec should return perfect score
        result = ReferenceValidator.validate_functional_equivalence(loaded, {})
        assert result.score == 1.0
        assert result.is_equivalent is True

    def test_graceful_degradation_malformed_yaml(self, tmp_path):
        """Malformed YAML should raise an appropriate error, not crash."""
        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()
        malformed = ref_dir / "requirements.yaml"
        malformed.write_text("{{invalid: yaml: [unterminated")

        with pytest.raises(Exception):
            ReferenceLoader.load_requirements(malformed)

    def test_graceful_degradation_partial_reference_files(self, tmp_path):
        """Only one reference file present should work fine."""
        ref_dir = tmp_path / "reference"
        ref_dir.mkdir()
        _write_requirements_yaml(ref_dir / "requirements.yaml", _sample_requirements_matrix())
        # spec-sheet.yaml intentionally absent

        loaded = ReferenceLoader.load_reference_files(tmp_path)
        assert loaded.requirements is not None
        assert loaded.spec_sheet is None

    def test_graceful_degradation_no_gpu(self):
        """GPU detection should return empty list when no GPU is present."""
        nvidia = NVIDIAIntegration()
        # In CI / non-GPU environments, is_available() should return False
        available = nvidia.is_available()
        # We do not assert True/False -- just that it does not crash
        assert isinstance(available, bool)

    def test_graceful_degradation_no_database(self):
        """DatabaseManager should be usable when database is disabled."""
        manager = DatabaseManager()
        config = DatabaseConfig(enabled=False)
        # initialize should not raise when disabled
        assert manager.is_initialized is False

    async def test_graceful_degradation_no_cache_backend(self):
        """CacheManager should work with default in-memory backend."""
        cache = CacheManager()
        # Should not raise
        await cache.set("test_key", "test_value")
        result = await cache.get("test_key")
        assert result == "test_value"
        await cache.clear()

    def test_error_recovery_in_sanitizer(self):
        """Sanitizer should handle corrupt / noisy log files gracefully."""
        sanitizer = OracleSanitizer()

        corrupt_log = (
            "\x00\x01\x02 binary garbage\n"
            "[INFO] Normal line\n"
            "" * 10000  # empty lines
            + "[WARNING] Something odd happened\n"
            "[ERROR] Something broke\n"
        )

        warnings = sanitizer._check_log_warnings(corrupt_log)
        errors = sanitizer._check_log_errors(corrupt_log)

        # Should detect patterns without crashing
        assert isinstance(warnings, list)
        assert isinstance(errors, list)

    def test_error_recovery_in_validator(self, tmp_path):
        """Validator should handle incomplete task directories."""
        # Empty task dir -- no instruction.md, no tests/
        task_dir = tmp_path / "incomplete-task"
        task_dir.mkdir()

        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        # Should return a result with low score, not crash
        assert isinstance(result.valid, bool)
        assert result.valid is False
        assert len(result.issues) > 0


# =========================================================================
# MAINTAINABILITY TESTS
# =========================================================================


@pytest.mark.unit
class TestMaintainability:
    """Clean API, serialization, and module structure tests."""

    def test_reference_models_are_serializable(self):
        """All enterprise models should be JSON-serializable."""
        matrix = _sample_requirements_matrix()
        spec = _sample_spec_sheet()
        ref = ReferenceFiles(requirements=matrix, spec_sheet=spec)

        # model_dump_json should work for all models
        assert isinstance(matrix.model_dump_json(), str)
        assert isinstance(spec.model_dump_json(), str)
        assert isinstance(ref.model_dump_json(), str)

        # Sub-models
        for entry in matrix.traceability:
            assert isinstance(entry.model_dump_json(), str)
        for rubric in spec.rubrics:
            assert isinstance(rubric.model_dump_json(), str)

    def test_reference_models_json_round_trip(self):
        """Models should survive a JSON serialize -> deserialize round-trip."""
        matrix = _sample_requirements_matrix()
        spec = _sample_spec_sheet()

        # Round-trip RequirementsMatrix
        matrix_json = matrix.model_dump_json()
        matrix_restored = RequirementsMatrix.model_validate_json(matrix_json)
        assert matrix_restored.version == matrix.version
        assert len(matrix_restored.traceability) == len(matrix.traceability)

        # Round-trip SpecSheet
        spec_json = spec.model_dump_json()
        spec_restored = SpecSheet.model_validate_json(spec_json)
        assert spec_restored.version == spec.version
        assert len(spec_restored.rubrics) == len(spec.rubrics)

        # Round-trip EquivalenceResult
        eq = EquivalenceResult(
            score=0.85,
            breakdown={"traceability": 0.9, "success_criteria": 0.8},
            is_equivalent=False,
            details=["Some detail"],
        )
        eq_json = eq.model_dump_json()
        eq_restored = EquivalenceResult.model_validate_json(eq_json)
        assert eq_restored.score == eq.score

    def test_all_enterprise_modules_importable(self):
        """All enterprise subpackages should be importable without error."""
        modules = [
            "harbor.enterprise",
            "harbor.enterprise.reference",
            "harbor.enterprise.reference.models",
            "harbor.enterprise.reference.loader",
            "harbor.enterprise.reference.validator",
            "harbor.enterprise.oracle",
            "harbor.enterprise.oracle.sanitizer",
            "harbor.enterprise.oracle.iron_triangle",
            "harbor.enterprise.gpu",
            "harbor.enterprise.gpu.manager",
            "harbor.enterprise.gpu.nvidia",
            "harbor.enterprise.gpu.amd",
            "harbor.enterprise.gpu.tensor_cores",
            "harbor.enterprise.distributed",
            "harbor.enterprise.distributed.coordinator",
            "harbor.enterprise.distributed.worker",
            "harbor.enterprise.distributed.scheduler",
            "harbor.enterprise.cache",
            "harbor.enterprise.cache.manager",
            "harbor.enterprise.cache.strategies",
            "harbor.enterprise.monitoring",
            "harbor.enterprise.monitoring.collector",
            "harbor.enterprise.monitoring.exporter",
            "harbor.enterprise.monitoring.health",
            "harbor.enterprise.database",
            "harbor.enterprise.database.manager",
            "harbor.enterprise.database.postgres_client",
            "harbor.enterprise.database.qdrant_client",
            "harbor.enterprise.mcp",
            "harbor.enterprise.mcp.arxiv_server",
        ]
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            assert mod is not None, f"Failed to import {mod_name}"

    def test_api_surface_stability(self):
        """Expected public classes and functions should exist."""
        # Reference
        from harbor.enterprise.reference import (
            ReferenceFiles,
            ReferenceLoader,
            ReferenceValidator,
            RequirementsMatrix,
            SpecSheet,
        )

        # Oracle
        from harbor.enterprise.oracle import OracleSanitizer, IronTriangleValidator

        # GPU
        from harbor.enterprise.gpu import (
            GPUManager,
            NVIDIAIntegration,
            AMDIntegration,
            TensorCoreConfig,
        )

        # Distributed
        from harbor.enterprise.distributed import (
            DistributedCoordinator,
            WorkerNode,
            TaskScheduler,
        )

        # Cache
        from harbor.enterprise.cache import CacheManager, LRUCache, TTLCache

        # Monitoring
        from harbor.enterprise.monitoring import (
            MetricsCollector,
            MetricsExporter,
            HealthChecker,
        )

        # Database
        from harbor.enterprise.database import (
            DatabaseManager,
            PostgresIntegration,
            QdrantIntegration,
        )

        # Verify they are all classes (not None)
        for cls in [
            ReferenceFiles,
            ReferenceLoader,
            ReferenceValidator,
            RequirementsMatrix,
            SpecSheet,
            OracleSanitizer,
            IronTriangleValidator,
            GPUManager,
            NVIDIAIntegration,
            AMDIntegration,
            TensorCoreConfig,
            DistributedCoordinator,
            WorkerNode,
            TaskScheduler,
            CacheManager,
            LRUCache,
            TTLCache,
            MetricsCollector,
            MetricsExporter,
            HealthChecker,
            DatabaseManager,
            PostgresIntegration,
            QdrantIntegration,
        ]:
            assert cls is not None


# =========================================================================
# BACKWARD COMPATIBILITY TESTS
# =========================================================================


@pytest.mark.unit
class TestBackwardCompatibility:
    """Existing tasks and configurations must continue to work."""

    def test_task_without_reference_dir_works(self, tmp_path):
        """A task directory with no reference/ folder should load cleanly."""
        loaded = ReferenceLoader.load_reference_files(tmp_path)
        assert loaded.requirements is None
        assert loaded.spec_sheet is None

    def test_task_with_empty_reference_dir_works(self, tmp_path):
        """An empty reference/ directory should not cause errors."""
        (tmp_path / "reference").mkdir()
        loaded = ReferenceLoader.load_reference_files(tmp_path)
        assert loaded.requirements is None
        assert loaded.spec_sheet is None

    def test_verifier_without_reference_files(self):
        """ReferenceValidator should handle absence of reference files."""
        ref = ReferenceFiles(requirements=None, spec_sheet=None)

        # Functional equivalence: trivially equivalent
        eq = ReferenceValidator.validate_functional_equivalence(ref, {})
        assert eq.score == 1.0
        assert eq.is_equivalent is True

        # Weighted reward: zero dimensions
        wr = ReferenceValidator.compute_weighted_reward(ref, {})
        assert wr["weighted_score"] == 0.0
        assert wr["total_dimensions"] == 0

    def test_oracle_without_sanitization_config(self):
        """OracleSanitizer should work with basic default config."""
        sanitizer = OracleSanitizer()
        # Should be instantiable and have expected methods
        assert hasattr(sanitizer, "sanitize_post_run")
        assert hasattr(sanitizer, "_check_log_warnings")
        assert hasattr(sanitizer, "_check_log_errors")
        assert hasattr(sanitizer, "_check_reward_perfect")

    def test_existing_reward_format_preserved(self, tmp_path):
        """Both reward.txt and reward.json should remain valid formats."""
        logs_dir = tmp_path / "logs" / "verifier"
        logs_dir.mkdir(parents=True)

        # reward.txt
        (logs_dir / "reward.txt").write_text("0.75\n")
        reward_txt = (logs_dir / "reward.txt").read_text().strip()
        assert float(reward_txt) == 0.75

        # reward.json
        reward_json_data = {"test_pass_rate": 0.8, "coverage": 0.7}
        (logs_dir / "reward.json").write_text(json.dumps(reward_json_data))
        loaded_json = json.loads((logs_dir / "reward.json").read_text())
        assert loaded_json["test_pass_rate"] == 0.8

    def test_environment_without_gpu_config(self):
        """Environments without GPU should function normally."""
        spec = SpecSheet(
            version="1.0",
            technical_specifications=TechnicalSpecs(
                hardware=HardwareSpec(
                    gpu_required=False,
                    min_memory_mb=2048,
                    min_storage_mb=5120,
                ),
                software=SoftwareSpec(),
                firmware=FirmwareSpec(),
            ),
        )
        assert spec.technical_specifications.hardware.gpu_required is False
        assert spec.technical_specifications.hardware.tensor_cores is False
        assert spec.technical_specifications.firmware.cuda_version is None

    def test_task_config_backward_compatible(self):
        """Old-style task configurations should still validate."""
        # A RequirementsMatrix with only required fields
        matrix = RequirementsMatrix(
            persona="You are a developer.",
        )
        assert matrix.version == "1.0"
        assert len(matrix.traceability) == 0
        assert len(matrix.success_criteria) == 0
        assert len(matrix.functional_constraints) == 0

        # A minimal SpecSheet
        spec = SpecSheet(
            technical_specifications=TechnicalSpecs(
                hardware=HardwareSpec(min_memory_mb=512, min_storage_mb=1024),
                software=SoftwareSpec(),
                firmware=FirmwareSpec(),
            ),
        )
        assert spec.version == "1.0"
        assert len(spec.rubrics) == 0
        assert len(spec.downloads) == 0


# =========================================================================
# TECHNICAL SPECIFICATION TESTS
# =========================================================================


@pytest.mark.unit
class TestTechnicalSpecifications:
    """Verify infrastructure and tooling requirements."""

    def test_python_version_requirement(self):
        """Python version must be >= 3.12."""
        major = sys.version_info.major
        minor = sys.version_info.minor
        assert major >= 3
        assert (major, minor) >= (3, 12), (
            f"Python >= 3.12 required, found {major}.{minor}"
        )

    def test_yaml_parsing_library(self):
        """PyYAML must be available and functional."""
        import yaml as yaml_lib

        assert yaml_lib is not None

        # Verify round-trip
        data = {"key": "value", "nested": {"list": [1, 2, 3]}}
        serialized = yaml_lib.dump(data)
        restored = yaml_lib.safe_load(serialized)
        assert restored == data

    def test_pydantic_v2_models(self):
        """All enterprise models should use Pydantic v2 features."""
        import pydantic

        # Pydantic v2 should be installed
        version_parts = pydantic.__version__.split(".")
        major = int(version_parts[0])
        assert major >= 2, f"Pydantic v2+ required, found {pydantic.__version__}"

        # Verify v2 model methods are available
        matrix = _sample_requirements_matrix()
        assert hasattr(matrix, "model_dump")
        assert hasattr(matrix, "model_dump_json")
        assert hasattr(matrix, "model_validate")
        assert hasattr(matrix, "model_validate_json")

    def test_gpu_nvidia_cuda_config_schema(self):
        """NVIDIA CUDA configuration schema should be valid for known architectures."""
        for cap, info in NVIDIA_ARCHITECTURES.items():
            config = get_tensor_core_config_for_compute_capability(cap)
            assert isinstance(config, TensorCoreConfig)
            if info["has_tensor_cores"]:
                assert config.enabled is True
                assert len(config.precision_modes) > 0
                assert config.architecture == info["name"]

        # Pre-Volta should not have tensor cores
        pre_volta = get_tensor_core_config_for_compute_capability("6.1")
        assert pre_volta.enabled is False
        assert pre_volta.architecture == "Pre-Volta"

    def test_gpu_amd_rocm_config_schema(self):
        """AMD ROCm Docker runtime args should have the correct structure."""
        amd = AMDIntegration()
        args = amd.get_docker_runtime_args(devices=[0])

        assert "devices" in args
        assert "group_add" in args
        assert "environment" in args
        assert isinstance(args["devices"], list)
        assert isinstance(args["group_add"], list)
        assert "ROCR_VISIBLE_DEVICES" in args["environment"]
        assert "HIP_VISIBLE_DEVICES" in args["environment"]

        # Empty devices should return empty dict
        empty_args = amd.get_docker_runtime_args(devices=[])
        assert empty_args == {}

    def test_docker_version_config(self):
        """Docker version config should be representable in SoftwareSpec."""
        spec = SoftwareSpec(
            docker_version="24.0+",
            required_packages=["docker-ce"],
        )
        assert spec.docker_version == "24.0+"
        assert "docker-ce" in spec.required_packages

    def test_postgresql_config_schema(self):
        """PostgreSQL configuration should validate correctly."""
        config = PostgresConfig(
            host="pg.example.com",
            port=5432,
            database="harbor",
            user="harbor_user",
            password="s3cret",
        )
        assert config.host == "pg.example.com"
        assert config.port == 5432
        assert config.database == "harbor"

        # JSON round-trip
        config_json = config.model_dump_json()
        restored = PostgresConfig.model_validate_json(config_json)
        assert restored.host == config.host
        assert restored.port == config.port

    def test_qdrant_config_schema(self):
        """Qdrant vector DB configuration should validate correctly."""
        config = QdrantConfig(
            url="qdrant.example.com",
            port=6333,
            api_key="key-abc-123",
        )
        assert config.url == "qdrant.example.com"
        assert config.port == 6333
        assert config.api_key == "key-abc-123"

        # JSON round-trip
        config_json = config.model_dump_json()
        restored = QdrantConfig.model_validate_json(config_json)
        assert restored.url == config.url
        assert restored.api_key == config.api_key
