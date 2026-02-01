"""Unit tests for harbor.enterprise.oracle.sanitizer."""

import json
from pathlib import Path

import pytest

from harbor.enterprise.oracle.sanitizer import (
    OracleSanitizer,
    SanitizationIssue,
    SanitizationResult,
)


@pytest.mark.unit
class TestSanitizationModels:
    """Tests for sanitization data models."""

    def test_sanitization_issue_model(self):
        """Create a sanitization issue with all fields."""
        issue = SanitizationIssue(
            severity="error",
            category="log_error",
            message="ERROR: Traceback found in oracle log",
            line_number=42,
            context="Traceback (most recent call last):",
        )
        assert issue.severity == "error"
        assert issue.category == "log_error"
        assert issue.line_number == 42
        assert "Traceback" in issue.context

    def test_sanitization_result_passed(self):
        """Create a passed sanitization result."""
        result = SanitizationResult(
            passed=True,
            issues=[],
            warnings_count=0,
            errors_count=0,
            reward_score=1.0,
            is_perfect_score=True,
        )
        assert result.passed is True
        assert result.is_perfect_score is True
        assert result.reward_score == 1.0
        assert len(result.issues) == 0

    def test_sanitization_result_failed(self):
        """Create a failed sanitization result with issues."""
        result = SanitizationResult(
            passed=False,
            issues=[
                SanitizationIssue(
                    severity="error",
                    category="reward_mismatch",
                    message="Reward is 0.5, expected 1.0",
                ),
            ],
            warnings_count=0,
            errors_count=1,
            reward_score=0.5,
            is_perfect_score=False,
        )
        assert result.passed is False
        assert result.errors_count == 1
        assert result.reward_score == 0.5


@pytest.mark.unit
class TestOracleSanitizerLogChecks:
    """Tests for OracleSanitizer log scanning methods."""

    @pytest.fixture
    def sanitizer(self):
        return OracleSanitizer()

    def test_check_log_warnings_found(self, sanitizer):
        """Detect warning patterns in log content."""
        log = "Starting oracle run\nWARNING: Deprecated API used\nDone"
        issues = sanitizer._check_log_warnings(log)
        assert len(issues) >= 1
        assert any(i.category == "log_warning" for i in issues)
        assert any("Deprecated" in i.message for i in issues)

    def test_check_log_warnings_clean(self, sanitizer):
        """No warnings detected in clean log."""
        log = "Starting oracle run\nAll tasks completed\nDone"
        issues = sanitizer._check_log_warnings(log)
        assert len(issues) == 0

    def test_check_log_errors_found(self, sanitizer):
        """Detect error patterns in log content."""
        log = "Starting oracle\nERROR: File not found\nTraceback:\n  File main.py"
        issues = sanitizer._check_log_errors(log)
        assert len(issues) >= 1
        assert any(i.severity == "error" for i in issues)

    def test_check_log_errors_clean(self, sanitizer):
        """No errors detected in clean log."""
        log = "Starting oracle run\nAll tests passed\nDone"
        issues = sanitizer._check_log_errors(log)
        assert len(issues) == 0

    def test_check_log_permission_errors(self, sanitizer):
        """Detect permission error patterns in log content."""
        log = "Permission denied: /etc/shadow\nEACCES on file open"
        issues = sanitizer._check_log_errors(log)
        assert any(i.category == "permission_error" for i in issues)

    def test_check_log_segfault(self, sanitizer):
        """Detect segfault patterns in log content."""
        log = "Program output\nSegmentation fault (core dumped)\nAborted"
        issues = sanitizer._check_log_errors(log)
        assert any("Segfault" in i.message or "core dump" in i.message for i in issues)


@pytest.mark.unit
class TestOracleSanitizerRewardChecks:
    """Tests for OracleSanitizer reward file checking."""

    @pytest.fixture
    def sanitizer(self):
        return OracleSanitizer()

    def _make_trial_paths(self, tmp_path):
        """Create a mock trial_paths object with a logs_dir."""
        logs_dir = tmp_path / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        verifier_dir = logs_dir / "verifier"
        verifier_dir.mkdir(parents=True, exist_ok=True)

        class TrialPaths:
            pass

        tp = TrialPaths()
        tp.logs_dir = str(logs_dir)
        return tp, verifier_dir

    def test_check_reward_perfect_txt(self, sanitizer, tmp_path):
        """Perfect reward.txt score (1.0) produces no errors."""
        trial_paths, verifier_dir = self._make_trial_paths(tmp_path)
        (verifier_dir / "reward.txt").write_text("1.0")

        issues, score, is_perfect = sanitizer._check_reward_perfect(trial_paths)
        assert score == 1.0
        assert is_perfect is True
        # Only reward-related issues should be checked (no errors for 1.0)
        reward_errors = [i for i in issues if i.category == "reward_mismatch" and i.severity == "error"]
        # Should have no mismatch errors for 1.0 score
        assert not any("expected 1.0" in i.message for i in reward_errors if "score is" in i.message)

    def test_check_reward_imperfect_txt(self, sanitizer, tmp_path):
        """Imperfect reward.txt score generates an error."""
        trial_paths, verifier_dir = self._make_trial_paths(tmp_path)
        (verifier_dir / "reward.txt").write_text("0.75")

        issues, score, is_perfect = sanitizer._check_reward_perfect(trial_paths)
        assert score == 0.75
        assert is_perfect is False
        assert any(
            i.severity == "error" and "expected 1.0" in i.message
            for i in issues
        )

    def test_check_reward_perfect_json(self, sanitizer, tmp_path):
        """Perfect reward.json with all 1.0 values produces no extra errors."""
        trial_paths, verifier_dir = self._make_trial_paths(tmp_path)
        reward_data = {"metric_a": 1.0, "metric_b": 1.0}
        (verifier_dir / "reward.json").write_text(json.dumps(reward_data))
        # Also write reward.txt for the score check
        (verifier_dir / "reward.txt").write_text("1.0")

        issues, score, is_perfect = sanitizer._check_reward_perfect(trial_paths)
        assert score == 1.0
        assert is_perfect is True
        # No metric-level mismatch errors
        metric_errors = [
            i for i in issues
            if i.category == "reward_mismatch" and "metric" in i.message.lower()
        ]
        assert len(metric_errors) == 0

    def test_check_reward_imperfect_json(self, sanitizer, tmp_path):
        """Imperfect reward.json with non-1.0 values generates errors."""
        trial_paths, verifier_dir = self._make_trial_paths(tmp_path)
        reward_data = {"metric_a": 1.0, "metric_b": 0.5}
        (verifier_dir / "reward.json").write_text(json.dumps(reward_data))
        # Also write reward.txt
        (verifier_dir / "reward.txt").write_text("1.0")

        issues, score, is_perfect = sanitizer._check_reward_perfect(trial_paths)
        # Should have an error about metric_b not being 1.0
        metric_errors = [
            i for i in issues
            if "metric_b" in i.message and i.category == "reward_mismatch"
        ]
        assert len(metric_errors) >= 1

    def test_check_reward_missing_files(self, sanitizer, tmp_path):
        """Missing reward files generate an error."""
        trial_paths, _ = self._make_trial_paths(tmp_path)
        # Don't create any reward files

        issues, score, is_perfect = sanitizer._check_reward_perfect(trial_paths)
        assert score is None
        assert is_perfect is False
        assert any("No reward file" in i.message for i in issues)
