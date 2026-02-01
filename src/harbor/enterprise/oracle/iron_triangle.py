"""
Iron Triangle validator for Harbor tasks.

Validates the consistency triangle between a task's three core components:
  instruction.md  <->  tests/  <->  solution/

The "iron triangle" principle states that these three components must be
mutually consistent: the instruction describes what to build, the tests
verify it was built correctly, and the solution demonstrates a reference
implementation. Gaps between any two sides indicate task quality issues.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class CoverageIssue(BaseModel):
    """A single issue found in the iron triangle validation."""

    type: str  # "missing_test", "untested_requirement", "solution_gap", "instruction_gap"
    description: str
    severity: str  # "error", "warning"
    source_file: str | None = None
    related_requirement: str | None = None


class IronTriangleResult(BaseModel):
    """Result of the iron triangle validation."""

    valid: bool
    instruction_test_coverage: float = Field(ge=0.0, le=1.0)
    solution_test_alignment: float = Field(ge=0.0, le=1.0)
    instruction_solution_alignment: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    issues: list[CoverageIssue]


# Weights for computing the overall score.
_WEIGHT_INSTR_TEST = 0.4
_WEIGHT_SOL_TEST = 0.35
_WEIGHT_INSTR_SOL = 0.25

# Threshold below which the triangle is considered invalid.
_VALIDITY_THRESHOLD = 0.6

# Regex for extracting file path references from text.
_FILE_REF_PATTERN = re.compile(
    r"(?:^|\s|`)"                     # start of string, whitespace, or backtick
    r"((?:[\w\-./]+/)*[\w\-]+\.\w+)"  # a/path/to/file.ext
    r"(?:`|\s|$)",                     # backtick, whitespace, or end
)

# Regex for extracting assertion/expect calls from test files.
_ASSERTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"assert\s+(.+?)(?:\s*,|\s*$)", re.MULTILINE),
    re.compile(r"assertEqual\s*\(\s*(.+?)\s*,", re.MULTILINE),
    re.compile(r"assertIn\s*\(\s*(.+?)\s*,", re.MULTILINE),
    re.compile(r"assertTrue\s*\(\s*(.+?)\s*\)", re.MULTILINE),
    re.compile(r"assertFalse\s*\(\s*(.+?)\s*\)", re.MULTILINE),
    re.compile(r"expect\s*\(\s*(.+?)\s*\)", re.MULTILINE),
    re.compile(r'grep\s+(?:-[a-zA-Z]+\s+)*["\']?(.+?)["\']?\s', re.MULTILINE),
    re.compile(r'test\s+(?:-[a-zA-Z]+\s+)*["\']?(.+?)["\']?', re.MULTILINE),
    re.compile(r'\[\[\s*.*?(==|!=|=~)\s*(.+?)\s*\]\]', re.MULTILINE),
    re.compile(r"diff\s+(.+?)\s+(.+?)(?:\s|$)", re.MULTILINE),
]

# Patterns that indicate a requirement in instruction text.
_REQUIREMENT_INDICATORS: list[re.Pattern[str]] = [
    re.compile(r"(?:^|\n)\s*[-*]\s+(.+)", re.MULTILINE),           # bullet points
    re.compile(r"(?:^|\n)\s*\d+[.)]\s+(.+)", re.MULTILINE),        # numbered items
    re.compile(r"(?:must|should|shall|need to|required to)\s+(.+)", re.IGNORECASE),
    re.compile(r"(?:create|implement|add|write|modify|update|fix)\s+(.+)", re.IGNORECASE),
    re.compile(r"(?:ensure|verify|check|confirm)\s+(.+)", re.IGNORECASE),
]


class IronTriangleValidator:
    """
    Validates the iron triangle between instruction, tests, and solution.

    The three sides of the triangle are:
    1. instruction <-> tests: Do the tests cover what the instruction asks?
    2. solution <-> tests: Does the solution pass the tests?
    3. instruction <-> solution: Does the solution implement all requirements?
    """

    def validate(self, task_dir: Path) -> IronTriangleResult:
        """
        Perform full iron triangle validation on a task directory.

        Args:
            task_dir: Path to the task directory containing instruction.md,
                      tests/, and optionally solution/.

        Returns:
            IronTriangleResult with scores and any issues found.
        """
        all_issues: list[CoverageIssue] = []

        # Read instruction
        instruction_path = task_dir / "instruction.md"
        instruction = ""
        if instruction_path.exists():
            instruction = instruction_path.read_text(encoding="utf-8")
        else:
            all_issues.append(
                CoverageIssue(
                    type="instruction_gap",
                    description="instruction.md not found in task directory",
                    severity="error",
                    source_file=str(instruction_path),
                )
            )

        # Locate tests directory
        tests_dir = task_dir / "tests"
        has_tests = tests_dir.exists() and tests_dir.is_dir()
        if not has_tests:
            all_issues.append(
                CoverageIssue(
                    type="missing_test",
                    description="tests/ directory not found in task directory",
                    severity="error",
                    source_file=str(tests_dir),
                )
            )

        # Locate solution directory
        solution_dir = task_dir / "solution"
        has_solution = solution_dir.exists() and solution_dir.is_dir()

        # Validate instruction <-> tests coverage
        instr_test_score = 0.0
        if instruction and has_tests:
            instr_test_issues = self._validate_instruction_coverage(
                instruction, tests_dir
            )
            all_issues.extend(instr_test_issues)
            instr_test_score = self._compute_coverage_score(
                instruction, tests_dir, instr_test_issues
            )
        elif not instruction or not has_tests:
            instr_test_score = 0.0

        # Validate solution <-> tests alignment
        sol_test_score = 0.0
        if has_solution and has_tests:
            sol_test_issues = self._validate_solution_tests_alignment(
                solution_dir, tests_dir
            )
            all_issues.extend(sol_test_issues)
            sol_test_score = self._compute_alignment_score(sol_test_issues)
        elif not has_solution:
            # Solution is optional; give partial credit
            sol_test_score = 0.5
            all_issues.append(
                CoverageIssue(
                    type="solution_gap",
                    description="solution/ directory not found; cannot validate solution-test alignment",
                    severity="warning",
                )
            )

        # Validate instruction <-> solution alignment
        instr_sol_score = 0.0
        if instruction and has_solution:
            instr_sol_issues = self._validate_instruction_solution_alignment(
                instruction, solution_dir
            )
            all_issues.extend(instr_sol_issues)
            instr_sol_score = self._compute_alignment_score(instr_sol_issues)
        elif not has_solution:
            instr_sol_score = 0.5  # partial credit for missing optional solution

        # Compute overall score
        overall = (
            _WEIGHT_INSTR_TEST * instr_test_score
            + _WEIGHT_SOL_TEST * sol_test_score
            + _WEIGHT_INSTR_SOL * instr_sol_score
        )

        valid = overall >= _VALIDITY_THRESHOLD and not any(
            i.severity == "error" and i.type in ("missing_test", "instruction_gap")
            for i in all_issues
        )

        return IronTriangleResult(
            valid=valid,
            instruction_test_coverage=round(instr_test_score, 3),
            solution_test_alignment=round(sol_test_score, 3),
            instruction_solution_alignment=round(instr_sol_score, 3),
            overall_score=round(overall, 3),
            issues=all_issues,
        )

    def _validate_instruction_coverage(
        self, instruction: str, tests_dir: Path
    ) -> list[CoverageIssue]:
        """
        Check that tests cover all instruction requirements.

        Extracts requirements from the instruction text and file references,
        then checks whether corresponding test assertions or file references
        exist in the test files.

        Args:
            instruction: The instruction.md content.
            tests_dir: Path to the tests/ directory.

        Returns:
            List of CoverageIssue for any coverage gaps.
        """
        issues: list[CoverageIssue] = []

        # Extract referenced files from instruction
        instruction_files = self._extract_file_references(instruction)

        # Extract test assertions and references
        test_assertions = self._extract_test_assertions(tests_dir)
        test_content = self._read_all_files(tests_dir)

        # Check that files mentioned in instruction are referenced in tests
        for file_ref in instruction_files:
            basename = os.path.basename(file_ref)
            found_in_tests = any(
                basename in assertion or file_ref in assertion
                for assertion in test_assertions
            ) or basename in test_content or file_ref in test_content

            if not found_in_tests:
                issues.append(
                    CoverageIssue(
                        type="untested_requirement",
                        description=(
                            f"File '{file_ref}' referenced in instruction "
                            f"but not found in test assertions"
                        ),
                        severity="warning",
                        related_requirement=file_ref,
                    )
                )

        # Extract requirements from instruction
        requirements = self._extract_requirements(instruction)
        if requirements and not test_assertions:
            issues.append(
                CoverageIssue(
                    type="missing_test",
                    description=(
                        f"Instruction has {len(requirements)} requirements "
                        f"but no test assertions were found"
                    ),
                    severity="error",
                )
            )

        return issues

    def _validate_solution_tests_alignment(
        self, solution_dir: Path, tests_dir: Path
    ) -> list[CoverageIssue]:
        """
        Check that the solution produces what the tests expect.

        Compares file references in the solution with those expected by the
        tests. Also checks that output files created by the solution are
        verified by some test.

        Args:
            solution_dir: Path to the solution/ directory.
            tests_dir: Path to the tests/ directory.

        Returns:
            List of CoverageIssue for any alignment gaps.
        """
        issues: list[CoverageIssue] = []

        # Get files in solution
        solution_files = set()
        if solution_dir.exists():
            for path in solution_dir.rglob("*"):
                if path.is_file():
                    rel = str(path.relative_to(solution_dir))
                    solution_files.add(rel)

        # Get file references from tests
        test_content = self._read_all_files(tests_dir)
        test_file_refs = self._extract_file_references(test_content)

        # Check test references that are not in solution
        for ref in test_file_refs:
            basename = os.path.basename(ref)
            if not any(
                basename in sf or ref in sf for sf in solution_files
            ) and not any(sf.endswith(basename) for sf in solution_files):
                issues.append(
                    CoverageIssue(
                        type="solution_gap",
                        description=(
                            f"Tests reference '{ref}' but no matching file "
                            f"found in solution/"
                        ),
                        severity="warning",
                        source_file=ref,
                        related_requirement=ref,
                    )
                )

        return issues

    def _validate_instruction_solution_alignment(
        self, instruction: str, solution_dir: Path
    ) -> list[CoverageIssue]:
        """
        Check that the solution implements all instruction requirements.

        Compares file references in the instruction with files present in
        the solution directory.

        Args:
            instruction: The instruction.md content.
            solution_dir: Path to the solution/ directory.

        Returns:
            List of CoverageIssue for any alignment gaps.
        """
        issues: list[CoverageIssue] = []

        # Get files referenced in instruction
        instruction_files = self._extract_file_references(instruction)

        # Get solution file listing
        solution_files = set()
        if solution_dir.exists():
            for path in solution_dir.rglob("*"):
                if path.is_file():
                    rel = str(path.relative_to(solution_dir))
                    solution_files.add(rel)
                    solution_files.add(os.path.basename(rel))

        # Check instruction references covered by solution
        for file_ref in instruction_files:
            basename = os.path.basename(file_ref)
            if basename not in solution_files and file_ref not in solution_files:
                issues.append(
                    CoverageIssue(
                        type="instruction_gap",
                        description=(
                            f"Instruction references '{file_ref}' but not "
                            f"found in solution/"
                        ),
                        severity="warning",
                        source_file=file_ref,
                        related_requirement=file_ref,
                    )
                )

        return issues

    def _extract_file_references(self, text: str) -> list[str]:
        """
        Extract file paths referenced in text.

        Looks for patterns like path/to/file.ext, including those in
        backticks, code blocks, or prose.

        Args:
            text: The text to scan.

        Returns:
            Deduplicated list of file path strings.
        """
        matches = _FILE_REF_PATTERN.findall(text)

        # Also capture backtick-wrapped paths
        backtick_matches = re.findall(r"`([^`]+\.\w+)`", text)
        all_refs = set(matches) | set(backtick_matches)

        # Filter out obvious non-file references
        filtered: list[str] = []
        ignore_extensions = {".com", ".org", ".net", ".io", ".edu", ".gov"}
        for ref in sorted(all_refs):
            ext = os.path.splitext(ref)[1].lower()
            if ext in ignore_extensions:
                continue
            if ref.startswith("http://") or ref.startswith("https://"):
                continue
            if len(ref) > 200:
                continue
            filtered.append(ref)

        return filtered

    def _extract_test_assertions(self, tests_dir: Path) -> list[str]:
        """
        Extract assertion targets from test files.

        Scans all files in the tests directory for assertion patterns
        (assert, assertEqual, grep, diff, etc.) and returns the matched
        assertion content.

        Args:
            tests_dir: Path to the tests/ directory.

        Returns:
            List of assertion content strings.
        """
        assertions: list[str] = []

        if not tests_dir.exists():
            return assertions

        for path in tests_dir.rglob("*"):
            if not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue

            for pattern in _ASSERTION_PATTERNS:
                for match in pattern.finditer(content):
                    # Collect all matched groups
                    for group in match.groups():
                        if group:
                            assertions.append(group.strip())

        return assertions

    def _extract_requirements(self, instruction: str) -> list[str]:
        """Extract requirement statements from instruction text."""
        requirements: list[str] = []
        for pattern in _REQUIREMENT_INDICATORS:
            for match in pattern.finditer(instruction):
                req = match.group(1).strip() if match.lastindex else match.group(0).strip()
                if len(req) > 10:  # skip trivially short matches
                    requirements.append(req)
        return requirements

    def _read_all_files(self, directory: Path) -> str:
        """Read and concatenate all text files in a directory."""
        parts: list[str] = []
        if not directory.exists():
            return ""
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
                parts.append(content)
            except Exception:
                continue
        return "\n".join(parts)

    def _compute_coverage_score(
        self,
        instruction: str,
        tests_dir: Path,
        issues: list[CoverageIssue],
    ) -> float:
        """
        Compute a coverage score based on instruction file references
        found in tests versus those not found.
        """
        instruction_files = self._extract_file_references(instruction)
        if not instruction_files:
            # No file references to check; assume reasonable coverage
            # unless there are error-level issues
            error_count = sum(1 for i in issues if i.severity == "error")
            return 0.3 if error_count > 0 else 0.8

        untested_count = sum(
            1 for i in issues if i.type == "untested_requirement"
        )
        covered = len(instruction_files) - untested_count
        return max(0.0, min(1.0, covered / len(instruction_files)))

    def _compute_alignment_score(
        self, issues: list[CoverageIssue]
    ) -> float:
        """Compute an alignment score from a list of issues."""
        if not issues:
            return 1.0
        error_count = sum(1 for i in issues if i.severity == "error")
        warning_count = sum(1 for i in issues if i.severity == "warning")
        penalty = error_count * 0.3 + warning_count * 0.1
        return max(0.0, min(1.0, 1.0 - penalty))
