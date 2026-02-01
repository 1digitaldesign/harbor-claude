"""Golden file tests for the Oracle agent sanitizer.

Verifies that sanitization of known log patterns produces deterministic,
expected results.  These tests do not need external services and are
marked as unit tests.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.enterprise.oracle.sanitizer import (
    OracleSanitizer,
    SanitizationResult,
)


# ---------------------------------------------------------------------------
# Golden log content
# ---------------------------------------------------------------------------

GOLDEN_CLEAN_LOG = """\
[2025-01-15 10:00:00] [INFO] Oracle agent v2.1 started
[2025-01-15 10:00:01] [INFO] Loading solution from /task/solution/
[2025-01-15 10:00:02] [INFO] Applying patch set 1/1
[2025-01-15 10:00:03] [INFO] Running test suite
[2025-01-15 10:00:05] [INFO] Test suite completed: 12/12 passed
[2025-01-15 10:00:05] [INFO] Writing reward to /logs/verifier/reward.txt
[2025-01-15 10:00:05] [INFO] Oracle agent completed successfully
"""

GOLDEN_WARNING_LOG = """\
[2025-01-15 10:00:00] [INFO] Oracle agent v2.1 started
[2025-01-15 10:00:01] [WARN] Config file not found, using defaults
[2025-01-15 10:00:02] [INFO] Applying solution
[2025-01-15 10:00:03] [WARNING] Deprecated API call detected in solution
[2025-01-15 10:00:04] [INFO] Deprecation notice: legacy_mode will be removed in v3.0
[2025-01-15 10:00:05] [INFO] Tests completed: 12/12 passed
[2025-01-15 10:00:05] [INFO] Oracle agent completed
"""

GOLDEN_ERROR_LOG = """\
[2025-01-15 10:00:00] [INFO] Oracle agent v2.1 started
[2025-01-15 10:00:01] [INFO] Loading solution
[2025-01-15 10:00:02] [ERROR] Solution file not found: /task/solution/main.py
[2025-01-15 10:00:02] [INFO] Attempting fallback
Traceback (most recent call last):
  File "/opt/harbor/oracle.py", line 99, in run
    self._apply_solution()
FileNotFoundError: /task/solution/main.py
[2025-01-15 10:00:03] [INFO] Oracle agent FAILED
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_env(log_content: str | None, exit_code: str = "0") -> AsyncMock:
    """Create a mock environment that returns canned file contents."""
    env = AsyncMock()

    async def fake_exec(cmd: str) -> str | None:
        if "oracle.txt" in cmd and log_content is not None:
            return log_content
        if "exit_code" in cmd:
            return exit_code
        if "ls -la" in cmd:
            return ""
        return ""

    env.exec = AsyncMock(side_effect=fake_exec)
    return env


def _trial_paths(logs_dir: str) -> SimpleNamespace:
    return SimpleNamespace(logs_dir=logs_dir)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGoldenOracle:
    """Golden file tests for Oracle sanitizer outputs."""

    async def test_oracle_clean_log_golden(self, tmp_path: Path) -> None:
        """A completely clean log with a perfect reward produces a passing
        result with zero warnings and zero errors."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=GOLDEN_CLEAN_LOG)
        logs_dir = tmp_path / "logs"
        verifier_dir = logs_dir / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.txt").write_text("1.0")
        (verifier_dir / "reward.json").write_text('{"accuracy": 1.0, "coverage": 1.0}')

        paths = _trial_paths(str(logs_dir))
        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert isinstance(result, SanitizationResult)
        assert result.passed is True
        assert result.errors_count == 0
        assert result.warnings_count == 0
        assert result.reward_score == 1.0
        assert result.is_perfect_score is True
        assert len(result.issues) == 0

    async def test_oracle_warning_log_golden(self, tmp_path: Path) -> None:
        """Known warning patterns (WARN, WARNING, Deprecation) are detected
        and reported with the correct severity and category."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=GOLDEN_WARNING_LOG)
        logs_dir = tmp_path / "logs"
        verifier_dir = logs_dir / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.txt").write_text("1.0")
        (verifier_dir / "reward.json").write_text('{"metric": 1.0}')

        paths = _trial_paths(str(logs_dir))
        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert isinstance(result, SanitizationResult)
        # Should pass (warnings are not fatal)
        assert result.passed is True
        assert result.errors_count == 0
        # Should detect at least 3 warnings: WARN, WARNING, Deprecation
        assert result.warnings_count >= 3

        warning_issues = [i for i in result.issues if i.severity == "warning"]
        assert len(warning_issues) >= 3

        # All warning issues should have the log_warning category
        warning_cats = {i.category for i in warning_issues}
        assert "log_warning" in warning_cats

        # Each warning should have a line number
        for issue in warning_issues:
            if issue.category == "log_warning":
                assert issue.line_number is not None
                assert issue.line_number > 0

    async def test_oracle_error_log_golden(self, tmp_path: Path) -> None:
        """Known error patterns (ERROR, Traceback, FileNotFoundError) are
        detected and cause sanitization to fail."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=GOLDEN_ERROR_LOG)
        logs_dir = tmp_path / "logs"
        verifier_dir = logs_dir / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.txt").write_text("0.0")

        paths = _trial_paths(str(logs_dir))
        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert isinstance(result, SanitizationResult)
        assert result.passed is False
        assert result.errors_count >= 1

        error_issues = [i for i in result.issues if i.severity == "error"]
        assert len(error_issues) >= 1

        # Should detect ERROR and/or Traceback patterns
        error_cats = {i.category for i in error_issues}
        assert "log_error" in error_cats or "reward_mismatch" in error_cats

    async def test_oracle_perfect_reward_golden(self, tmp_path: Path) -> None:
        """When reward.txt contains 1.0 and reward.json has all-1.0 values
        the sanitizer reports a perfect score."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=GOLDEN_CLEAN_LOG)
        logs_dir = tmp_path / "logs"
        verifier_dir = logs_dir / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.txt").write_text("1.0")
        (verifier_dir / "reward.json").write_text(
            '{"task_completion": 1.0, "code_quality": 1.0, "test_pass_rate": 1.0}'
        )

        paths = _trial_paths(str(logs_dir))
        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert result.reward_score == 1.0
        assert result.is_perfect_score is True
        assert result.passed is True

        # No reward_mismatch issues
        reward_issues = [
            i for i in result.issues if i.category == "reward_mismatch"
        ]
        assert len(reward_issues) == 0

    async def test_oracle_imperfect_reward_golden(self, tmp_path: Path) -> None:
        """When reward.txt is less than 1.0 the sanitizer flags a
        reward_mismatch error because the Oracle is expected to get 1.0."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=GOLDEN_CLEAN_LOG)
        logs_dir = tmp_path / "logs"
        verifier_dir = logs_dir / "verifier"
        verifier_dir.mkdir(parents=True)
        (verifier_dir / "reward.txt").write_text("0.8")

        paths = _trial_paths(str(logs_dir))
        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        assert result.reward_score == 0.8
        assert result.is_perfect_score is False
        assert result.passed is False

        reward_issues = [
            i for i in result.issues if i.category == "reward_mismatch"
        ]
        assert len(reward_issues) >= 1

    async def test_oracle_non_zero_exit_code_golden(self) -> None:
        """A non-zero exit code is detected as an error."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=GOLDEN_CLEAN_LOG, exit_code="1")
        paths = _trial_paths("/nonexistent")

        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        exit_issues = [i for i in result.issues if i.category == "exit_code"]
        assert len(exit_issues) == 1
        assert exit_issues[0].severity == "error"

    async def test_oracle_missing_log_golden(self) -> None:
        """When the oracle log cannot be read, a warning is emitted."""
        sanitizer = OracleSanitizer()
        env = _mock_env(log_content=None)
        paths = _trial_paths("/nonexistent")

        result = await sanitizer.sanitize_post_run(env, paths, task=None)

        log_issues = [
            i for i in result.issues
            if "oracle.txt" in i.message.lower() or "log" in i.message.lower()
        ]
        assert len(log_issues) >= 1
