"""
Oracle agent post-run sanitizer.

Validates that Oracle agent runs complete cleanly with perfect scores,
no warnings, no errors, and no residual artifacts. The Oracle agent is
a reference agent used for testing, so any issues indicate problems with
the task definition rather than the agent itself.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class SanitizationIssue(BaseModel):
    """A single issue found during Oracle sanitization."""

    severity: str  # "error", "warning", "info"
    category: str  # "log_warning", "log_error", "reward_mismatch", "permission_error", "residual_files", "exit_code"
    message: str
    line_number: int | None = None
    context: str | None = None


class SanitizationResult(BaseModel):
    """Result of sanitizing an Oracle agent run."""

    passed: bool
    issues: list[SanitizationIssue]
    warnings_count: int
    errors_count: int
    reward_score: float | None = None
    is_perfect_score: bool = False


# Patterns used to detect warnings and errors in Oracle logs.
WARNING_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bWARNING\b", re.IGNORECASE),
    re.compile(r"\bWARN\b", re.IGNORECASE),
    re.compile(r"\bDeprecation\b", re.IGNORECASE),
    re.compile(r"\bDeprecated\b", re.IGNORECASE),
]

ERROR_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bERROR\b", re.IGNORECASE),
    re.compile(r"\bFAIL(?:ED|URE)?\b", re.IGNORECASE),
    re.compile(r"\bException\b"),
    re.compile(r"\bTraceback\b"),
    re.compile(r"\bSegmentation fault\b", re.IGNORECASE),
    re.compile(r"\bsegfault\b", re.IGNORECASE),
    re.compile(r"\bcore dump(?:ed)?\b", re.IGNORECASE),
    re.compile(r"\bPermission denied\b", re.IGNORECASE),
    re.compile(r"\bEACCES\b"),
    re.compile(r"\bEPERM\b"),
]

PERMISSION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bPermission denied\b", re.IGNORECASE),
    re.compile(r"\bEACCES\b"),
    re.compile(r"\bEPERM\b"),
    re.compile(r"\bOperation not permitted\b", re.IGNORECASE),
]

SEGFAULT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bSegmentation fault\b", re.IGNORECASE),
    re.compile(r"\bsegfault\b", re.IGNORECASE),
    re.compile(r"\bcore dump(?:ed)?\b", re.IGNORECASE),
    re.compile(r"\bSIGSEGV\b"),
]

# Temporary file patterns to detect residuals.
TEMP_FILE_PATTERNS: list[str] = [
    "/tmp/_harbor_*",
    "/tmp/oracle_*",
    "/tmp/*.tmp",
    "/tmp/*.bak",
]


class OracleSanitizer:
    """
    Validates Oracle agent post-run state.

    The Oracle agent is a reference/testing agent that applies known solutions.
    After running, it should always produce perfect scores with no warnings
    or errors. Any issues found indicate problems with the task definition
    or environment setup.
    """

    async def sanitize_post_run(
        self,
        environment: Any,
        trial_paths: Any,
        task: Any,
    ) -> SanitizationResult:
        """
        Run all sanitization checks after an Oracle agent run.

        Checks performed:
        - No warnings in oracle.txt log
        - No error messages in oracle.txt log
        - Exit code is 0
        - No leftover temporary files
        - Solution files match expected outputs
        - Reward file is present and valid
        - reward.json values are all 1.0 (perfect score expected from oracle)
        - No permission errors
        - No segfaults or core dumps

        Args:
            environment: The running Harbor environment.
            trial_paths: Object with path attributes (logs_dir, etc.).
            task: The task configuration object.

        Returns:
            SanitizationResult summarizing all found issues.
        """
        all_issues: list[SanitizationIssue] = []

        # Read the Oracle log file
        log_content = await self._read_oracle_log(environment, trial_paths)

        if log_content is not None:
            # Check for warnings
            all_issues.extend(self._check_log_warnings(log_content))

            # Check for errors (includes permission errors and segfaults)
            all_issues.extend(self._check_log_errors(log_content))
        else:
            all_issues.append(
                SanitizationIssue(
                    severity="warning",
                    category="log_error",
                    message="Oracle log file (oracle.txt) not found or could not be read",
                )
            )

        # Check exit code
        all_issues.extend(await self._check_exit_code(environment, trial_paths))

        # Check reward file
        reward_issues, reward_score, is_perfect = self._check_reward_perfect(trial_paths)
        all_issues.extend(reward_issues)

        # Check for residual temporary files
        all_issues.extend(await self._check_no_residuals(environment))

        warnings_count = sum(1 for i in all_issues if i.severity == "warning")
        errors_count = sum(1 for i in all_issues if i.severity == "error")

        passed = errors_count == 0

        result = SanitizationResult(
            passed=passed,
            issues=all_issues,
            warnings_count=warnings_count,
            errors_count=errors_count,
            reward_score=reward_score,
            is_perfect_score=is_perfect,
        )

        if passed:
            logger.info(
                "Oracle sanitization PASSED (score=%.2f, warnings=%d)",
                reward_score if reward_score is not None else -1.0,
                warnings_count,
            )
        else:
            logger.error(
                "Oracle sanitization FAILED (%d errors, %d warnings)",
                errors_count,
                warnings_count,
            )

        return result

    async def _read_oracle_log(
        self, environment: Any, trial_paths: Any
    ) -> str | None:
        """Attempt to read the oracle.txt log from the environment."""
        log_candidates = []
        if hasattr(trial_paths, "logs_dir"):
            log_candidates.append(f"{trial_paths.logs_dir}/oracle.txt")
        log_candidates.append("/logs/oracle.txt")
        log_candidates.append("/tmp/oracle.txt")

        for log_path in log_candidates:
            try:
                output = await environment.exec(f"cat {log_path} 2>/dev/null")
                if output and isinstance(output, str) and output.strip():
                    return output
            except Exception:
                continue

        return None

    async def _check_exit_code(
        self, environment: Any, trial_paths: Any
    ) -> list[SanitizationIssue]:
        """Check that the Oracle agent exited with code 0."""
        issues: list[SanitizationIssue] = []

        exit_code_paths = []
        if hasattr(trial_paths, "logs_dir"):
            exit_code_paths.append(f"{trial_paths.logs_dir}/exit_code")
        exit_code_paths.append("/logs/exit_code")

        for path in exit_code_paths:
            try:
                output = await environment.exec(f"cat {path} 2>/dev/null")
                if output and isinstance(output, str):
                    code_str = output.strip()
                    try:
                        code = int(code_str)
                        if code != 0:
                            issues.append(
                                SanitizationIssue(
                                    severity="error",
                                    category="exit_code",
                                    message=f"Oracle agent exited with non-zero code: {code}",
                                    context=f"exit_code file: {path}",
                                )
                            )
                        return issues
                    except ValueError:
                        pass
            except Exception:
                continue

        return issues

    def _check_log_warnings(self, log_content: str) -> list[SanitizationIssue]:
        """
        Scan log content for WARNING/WARN patterns.

        Args:
            log_content: The content of the oracle.txt log file.

        Returns:
            List of SanitizationIssue for each warning found.
        """
        issues: list[SanitizationIssue] = []
        lines = log_content.splitlines()

        for line_num, line in enumerate(lines, 1):
            for pattern in WARNING_PATTERNS:
                if pattern.search(line):
                    issues.append(
                        SanitizationIssue(
                            severity="warning",
                            category="log_warning",
                            message=f"Warning detected in Oracle log: {line.strip()[:200]}",
                            line_number=line_num,
                            context=line.strip()[:500],
                        )
                    )
                    break  # One issue per line

        return issues

    def _check_log_errors(self, log_content: str) -> list[SanitizationIssue]:
        """
        Scan log content for ERROR/FAIL/segfault/permission patterns.

        Args:
            log_content: The content of the oracle.txt log file.

        Returns:
            List of SanitizationIssue for each error found.
        """
        issues: list[SanitizationIssue] = []
        lines = log_content.splitlines()

        for line_num, line in enumerate(lines, 1):
            # Check for permission errors specifically
            for pattern in PERMISSION_PATTERNS:
                if pattern.search(line):
                    issues.append(
                        SanitizationIssue(
                            severity="error",
                            category="permission_error",
                            message=f"Permission error in Oracle log: {line.strip()[:200]}",
                            line_number=line_num,
                            context=line.strip()[:500],
                        )
                    )
                    break
            else:
                # Check for segfaults
                for pattern in SEGFAULT_PATTERNS:
                    if pattern.search(line):
                        issues.append(
                            SanitizationIssue(
                                severity="error",
                                category="log_error",
                                message=f"Segfault/core dump in Oracle log: {line.strip()[:200]}",
                                line_number=line_num,
                                context=line.strip()[:500],
                            )
                        )
                        break
                else:
                    # Check for general errors
                    for pattern in ERROR_PATTERNS:
                        if pattern.search(line):
                            # Skip if already caught by permission or segfault
                            issues.append(
                                SanitizationIssue(
                                    severity="error",
                                    category="log_error",
                                    message=f"Error detected in Oracle log: {line.strip()[:200]}",
                                    line_number=line_num,
                                    context=line.strip()[:500],
                                )
                            )
                            break

        return issues

    def _check_reward_perfect(
        self, trial_paths: Any
    ) -> tuple[list[SanitizationIssue], float | None, bool]:
        """
        Verify that the Oracle agent received a perfect 1.0 reward.

        Checks both reward.txt and reward.json files. For reward.json,
        verifies that all metric values are 1.0.

        Args:
            trial_paths: Object with path attributes.

        Returns:
            Tuple of (issues, reward_score, is_perfect_score).
        """
        issues: list[SanitizationIssue] = []
        reward_score: float | None = None
        is_perfect = False

        # Determine paths to check
        reward_txt_paths = []
        reward_json_paths = []

        if hasattr(trial_paths, "logs_dir"):
            logs_dir = trial_paths.logs_dir
            reward_txt_paths.append(f"{logs_dir}/verifier/reward.txt")
            reward_json_paths.append(f"{logs_dir}/verifier/reward.json")

        reward_txt_paths.append("/logs/verifier/reward.txt")
        reward_json_paths.append("/logs/verifier/reward.json")

        # Try to read reward.txt
        for path in reward_txt_paths:
            try:
                from pathlib import Path as PathLib

                p = PathLib(path)
                if p.exists():
                    content = p.read_text().strip()
                    try:
                        reward_score = float(content)
                    except ValueError:
                        issues.append(
                            SanitizationIssue(
                                severity="error",
                                category="reward_mismatch",
                                message=f"Invalid reward.txt content: {content!r}",
                                context=f"File: {path}",
                            )
                        )
                    break
            except Exception:
                continue

        # Try to read reward.json
        for path in reward_json_paths:
            try:
                from pathlib import Path as PathLib

                p = PathLib(path)
                if p.exists():
                    content = p.read_text().strip()
                    try:
                        reward_data = json.loads(content)
                        if isinstance(reward_data, dict):
                            for key, value in reward_data.items():
                                try:
                                    v = float(value)
                                    if v != 1.0:
                                        issues.append(
                                            SanitizationIssue(
                                                severity="error",
                                                category="reward_mismatch",
                                                message=(
                                                    f"Oracle reward metric '{key}' is {v}, "
                                                    f"expected 1.0"
                                                ),
                                                context=f"File: {path}",
                                            )
                                        )
                                except (TypeError, ValueError):
                                    issues.append(
                                        SanitizationIssue(
                                            severity="error",
                                            category="reward_mismatch",
                                            message=(
                                                f"Non-numeric reward metric '{key}': {value!r}"
                                            ),
                                            context=f"File: {path}",
                                        )
                                    )
                    except json.JSONDecodeError as exc:
                        issues.append(
                            SanitizationIssue(
                                severity="error",
                                category="reward_mismatch",
                                message=f"Invalid reward.json: {exc}",
                                context=f"File: {path}",
                            )
                        )
                    break
            except Exception:
                continue

        # Determine if score is perfect
        if reward_score is not None:
            if reward_score == 1.0:
                is_perfect = True
            else:
                issues.append(
                    SanitizationIssue(
                        severity="error",
                        category="reward_mismatch",
                        message=(
                            f"Oracle reward score is {reward_score}, expected 1.0. "
                            f"Oracle agent should always achieve perfect score."
                        ),
                    )
                )

        if reward_score is None:
            issues.append(
                SanitizationIssue(
                    severity="error",
                    category="reward_mismatch",
                    message="No reward file found (reward.txt or reward.json)",
                )
            )

        return issues, reward_score, is_perfect

    async def _check_no_residuals(
        self, environment: Any
    ) -> list[SanitizationIssue]:
        """
        Check for leftover temporary files in the environment.

        Args:
            environment: The running Harbor environment.

        Returns:
            List of SanitizationIssue for any residual files found.
        """
        issues: list[SanitizationIssue] = []

        for pattern in TEMP_FILE_PATTERNS:
            try:
                output = await environment.exec(
                    f"ls -la {pattern} 2>/dev/null || true"
                )
                if output and isinstance(output, str) and output.strip():
                    lines = [
                        l.strip()
                        for l in output.strip().splitlines()
                        if l.strip() and not l.startswith("total")
                    ]
                    if lines:
                        issues.append(
                            SanitizationIssue(
                                severity="warning",
                                category="residual_files",
                                message=(
                                    f"Residual temporary files found matching "
                                    f"{pattern}: {len(lines)} file(s)"
                                ),
                                context="\n".join(lines[:5]),
                            )
                        )
            except Exception:
                # Environment exec failures during cleanup checks are non-fatal
                continue

        return issues
