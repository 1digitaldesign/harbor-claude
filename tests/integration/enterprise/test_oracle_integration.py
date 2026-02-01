"""Integration tests for the Oracle agent sanitizer and Iron Triangle validator.

Tests exercise the OracleSanitizer with mocked environments and the
IronTriangleValidator with realistic on-disk task structures.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.enterprise.oracle.iron_triangle import (
    IronTriangleResult,
    IronTriangleValidator,
)
from harbor.enterprise.oracle.sanitizer import (
    OracleSanitizer,
    SanitizationResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CLEAN_LOG = """\
[INFO] Oracle agent started
[INFO] Applying solution from solution/main.py
[INFO] Running verification tests
[INFO] All tests passed
[INFO] Oracle agent completed
"""

WARNING_LOG = """\
[INFO] Oracle agent started
[WARN] Deprecation: use_legacy_api is deprecated
[INFO] Applying solution
[WARNING] Possible network timeout detected
[INFO] Tests passed
"""

ERROR_LOG = """\
[INFO] Oracle agent started
[ERROR] Failed to apply solution patch
Traceback (most recent call last):
  File "apply.py", line 42, in apply_patch
    raise RuntimeError("patch conflict")
RuntimeError: patch conflict
[INFO] Oracle agent aborted
"""

PERMISSION_LOG = """\
[INFO] Oracle agent started
[INFO] Attempting to write to /opt/restricted
Permission denied: /opt/restricted/output.txt
EACCES when accessing configuration directory
[INFO] Oracle agent completed with errors
"""


def _mock_env(log_content: str | None = None, exit_code: str = "0") -> AsyncMock:
    """Create a mock environment whose exec() returns canned file contents."""
    env = AsyncMock()

    async def fake_exec(cmd: str) -> str | None:
        if "oracle.txt" in cmd and log_content is not None:
            return log_content
        if "exit_code" in cmd:
            return exit_code
        if "ls -la" in cmd:
            return ""  # no residual files
        return ""

    env.exec = AsyncMock(side_effect=fake_exec)
    return env


def _trial_paths(logs_dir: str = "/logs") -> SimpleNamespace:
    return SimpleNamespace(logs_dir=logs_dir)


# ---------------------------------------------------------------------------
# OracleSanitizer tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestOracleSanitizerIntegration:
    """Integration tests for OracleSanitizer with mocked environments."""

    async def test_oracle_sanitizer_clean_run(self, tmp_path: Path) -> None:
        """A clean oracle log with no warnings or errors should pass
        sanitization (apart from possibly missing reward files)."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=CLEAN_LOG)
        paths = _trial_paths(str(tmp_path / "logs"))

        # Create reward files so the reward check also passes
        verifier_dir = tmp_path / "logs" / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.txt").write_text("1.0")
        (verifier_dir / "reward.json").write_text('{"metric_a": 1.0, "metric_b": 1.0}')

        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert isinstance(result, SanitizationResult)
        assert result.passed is True
        assert result.errors_count == 0
        assert result.reward_score == 1.0
        assert result.is_perfect_score is True

    async def test_oracle_sanitizer_with_warnings(self) -> None:
        """An oracle log with WARNING/WARN/Deprecation lines should be
        detected and reported as warnings."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=WARNING_LOG)
        paths = _trial_paths("/nonexistent")

        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert isinstance(result, SanitizationResult)
        assert result.warnings_count >= 2  # at least WARN + WARNING
        # Warnings with matching patterns
        warning_cats = [i.category for i in result.issues if i.severity == "warning"]
        assert "log_warning" in warning_cats

    async def test_oracle_sanitizer_with_errors(self) -> None:
        """An oracle log with ERROR/Traceback lines should cause sanitization
        to fail."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=ERROR_LOG)
        paths = _trial_paths("/nonexistent")

        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert isinstance(result, SanitizationResult)
        assert result.passed is False
        assert result.errors_count >= 1
        error_cats = [i.category for i in result.issues if i.severity == "error"]
        assert "log_error" in error_cats

    async def test_oracle_sanitizer_permission_errors(self) -> None:
        """Permission denied and EACCES patterns are detected as errors."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=PERMISSION_LOG)
        paths = _trial_paths("/nonexistent")

        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert result.passed is False
        permission_issues = [
            i for i in result.issues if i.category == "permission_error"
        ]
        assert len(permission_issues) >= 1


# ---------------------------------------------------------------------------
# IronTriangleValidator tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestIronTriangleIntegration:
    """Integration tests for the Iron Triangle validator with on-disk tasks."""

    def test_iron_triangle_complete_task(self, tmp_path: Path) -> None:
        """A fully aligned task with instruction, tests, and solution
        should produce a valid iron triangle result."""
        task_dir = tmp_path / "complete_task"
        task_dir.mkdir()

        # instruction.md
        (task_dir / "instruction.md").write_text(
            "# Build a Calculator\n\n"
            "Create a file `calculator.py` with the following:\n\n"
            "- Implement `add(a, b)` that returns the sum\n"
            "- Implement `subtract(a, b)` that returns the difference\n"
            "- Ensure all functions handle integer inputs\n"
        )

        # tests/
        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text(
            "#!/bin/bash\n"
            "python -c \"from calculator import add, subtract; "
            "assert add(2,3)==5; assert subtract(5,3)==2\"\n"
            "echo 1.0 > /logs/verifier/reward.txt\n"
        )

        # solution/
        solution_dir = task_dir / "solution"
        solution_dir.mkdir()
        (solution_dir / "calculator.py").write_text(
            "def add(a, b):\n    return a + b\n\n"
            "def subtract(a, b):\n    return a - b\n"
        )

        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert isinstance(result, IronTriangleResult)
        assert result.overall_score > 0.0
        assert result.instruction_test_coverage >= 0.0
        assert result.solution_test_alignment >= 0.0
        assert result.instruction_solution_alignment >= 0.0

    def test_iron_triangle_broken_alignment(self, tmp_path: Path) -> None:
        """A task with misaligned components (instruction mentions files
        not present in tests or solution) should report issues."""
        task_dir = tmp_path / "broken_task"
        task_dir.mkdir()

        # instruction.md references many files that won't exist
        (task_dir / "instruction.md").write_text(
            "# Complex Service\n\n"
            "Create the following files:\n"
            "- `server.py` - main application server\n"
            "- `database.py` - database connection layer\n"
            "- `auth.py` - authentication module\n"
            "- `config.yaml` - configuration file\n"
        )

        # tests/ - empty directory with no assertions
        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text("#!/bin/bash\necho 0.0 > /logs/verifier/reward.txt\n")

        # solution/ - only has one of the four referenced files
        solution_dir = task_dir / "solution"
        solution_dir.mkdir()
        (solution_dir / "server.py").write_text("# stub\n")

        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert isinstance(result, IronTriangleResult)
        # Should have issues about missing coverage
        assert len(result.issues) > 0

        # The instruction references files not in solution
        gap_types = {i.type for i in result.issues}
        assert "instruction_gap" in gap_types or "untested_requirement" in gap_types or "solution_gap" in gap_types

    def test_iron_triangle_no_instruction(self, tmp_path: Path) -> None:
        """A task with no instruction.md should flag an error."""
        task_dir = tmp_path / "no_instruction"
        task_dir.mkdir()

        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text("#!/bin/bash\nexit 0\n")

        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert result.valid is False
        error_types = [i.type for i in result.issues if i.severity == "error"]
        assert "instruction_gap" in error_types

    def test_iron_triangle_no_tests(self, tmp_path: Path) -> None:
        """A task with no tests/ directory should flag an error."""
        task_dir = tmp_path / "no_tests"
        task_dir.mkdir()

        (task_dir / "instruction.md").write_text("# Do something\n\nCreate `app.py`.\n")

        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert result.valid is False
        error_types = [i.type for i in result.issues if i.severity == "error"]
        assert "missing_test" in error_types

    def test_iron_triangle_no_solution_partial_credit(self, tmp_path: Path) -> None:
        """A task without a solution/ directory gets partial credit (0.5)
        for the solution-related scores."""
        task_dir = tmp_path / "no_solution"
        task_dir.mkdir()

        (task_dir / "instruction.md").write_text(
            "# Simple\n\n- Create `hello.py` that prints hello\n"
        )

        tests_dir = task_dir / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text(
            "#!/bin/bash\npython hello.py | grep hello\n"
        )

        validator = IronTriangleValidator()
        result = validator.validate(task_dir)

        assert result.solution_test_alignment == pytest.approx(0.5)
        assert result.instruction_solution_alignment == pytest.approx(0.5)
