"""Unit tests for harbor.enterprise.oracle.iron_triangle."""

import pytest

from harbor.enterprise.oracle.iron_triangle import (
    CoverageIssue,
    IronTriangleResult,
    IronTriangleValidator,
)


@pytest.mark.unit
class TestCoverageIssue:
    """Tests for CoverageIssue model."""

    def test_coverage_issue_model(self):
        """Create a coverage issue with all fields."""
        issue = CoverageIssue(
            type="missing_test",
            description="tests/ directory not found",
            severity="error",
            source_file="tests/test_main.py",
            related_requirement="REQ-001",
        )
        assert issue.type == "missing_test"
        assert issue.severity == "error"
        assert issue.source_file == "tests/test_main.py"
        assert issue.related_requirement == "REQ-001"


@pytest.mark.unit
class TestIronTriangleResult:
    """Tests for IronTriangleResult model."""

    def test_iron_triangle_result_valid(self):
        """Create a valid iron triangle result with passing scores."""
        result = IronTriangleResult(
            valid=True,
            instruction_test_coverage=0.9,
            solution_test_alignment=0.85,
            instruction_solution_alignment=0.8,
            overall_score=0.86,
            issues=[],
        )
        assert result.valid is True
        assert result.overall_score == 0.86
        assert result.instruction_test_coverage == 0.9

    def test_iron_triangle_result_invalid(self):
        """Create an invalid iron triangle result with issues."""
        result = IronTriangleResult(
            valid=False,
            instruction_test_coverage=0.3,
            solution_test_alignment=0.2,
            instruction_solution_alignment=0.1,
            overall_score=0.22,
            issues=[
                CoverageIssue(
                    type="missing_test",
                    description="No tests found",
                    severity="error",
                ),
            ],
        )
        assert result.valid is False
        assert result.overall_score < 0.6
        assert len(result.issues) == 1


@pytest.mark.unit
class TestIronTriangleFileExtraction:
    """Tests for file reference and test assertion extraction."""

    @pytest.fixture
    def validator(self):
        return IronTriangleValidator()

    def test_extract_file_references(self, validator):
        """Extract file path references from text."""
        text = """
        You need to modify `src/main.py` and create `utils/helper.py`.
        The config is in config/settings.json and tests in test_main.py.
        """
        refs = validator._extract_file_references(text)
        assert any("main.py" in r for r in refs)
        assert any("helper.py" in r for r in refs)
        assert any("settings.json" in r for r in refs)

    def test_extract_file_references_no_urls(self, validator):
        """URLs are filtered out from file references."""
        text = """
        Visit https://example.com/page.html for docs.
        Modify src/app.py instead.
        """
        refs = validator._extract_file_references(text)
        # Should not include URLs
        assert not any("example.com" in r for r in refs)
        # Should include regular file paths
        assert any("app.py" in r for r in refs)

    def test_extract_test_assertions(self, validator, tmp_path):
        """Extract assertion targets from test files."""
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_main.sh").write_text(
            '#!/bin/bash\nassert "output" == "expected"\n'
            'grep "success" /logs/output.txt\n'
            'diff expected.txt actual.txt\n',
            encoding="utf-8",
        )

        assertions = validator._extract_test_assertions(tests_dir)
        assert len(assertions) > 0

    def test_extract_test_assertions_empty_dir(self, validator, tmp_path):
        """Empty tests directory returns no assertions."""
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()

        assertions = validator._extract_test_assertions(tests_dir)
        assert assertions == []


@pytest.mark.unit
class TestIronTriangleValidation:
    """Tests for full iron triangle validation."""

    @pytest.fixture
    def validator(self):
        return IronTriangleValidator()

    def test_validate_with_complete_task(self, validator, tmp_path):
        """Validate a task with all three components present."""
        # Create instruction
        instruction = tmp_path / "instruction.md"
        instruction.write_text(
            "# Task\n\n"
            "You must create `src/app.py` that implements the main logic.\n"
            "- Implement the main function\n"
            "- Add error handling\n",
            encoding="utf-8",
        )

        # Create tests
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text(
            '#!/bin/bash\n'
            'test -f /workspace/src/app.py\n'
            'grep "def main" /workspace/src/app.py\n',
            encoding="utf-8",
        )

        # Create solution
        solution_dir = tmp_path / "solution"
        solution_dir.mkdir()
        src_dir = solution_dir / "src"
        src_dir.mkdir()
        (src_dir / "app.py").write_text(
            "def main():\n    print('Hello')\n",
            encoding="utf-8",
        )

        result = validator.validate(tmp_path)
        assert isinstance(result, IronTriangleResult)
        assert result.overall_score >= 0.0
        assert result.overall_score <= 1.0

    def test_validate_with_missing_tests(self, validator, tmp_path):
        """Validate a task missing the tests directory."""
        instruction = tmp_path / "instruction.md"
        instruction.write_text(
            "# Task\nImplement the solution.\n",
            encoding="utf-8",
        )

        result = validator.validate(tmp_path)
        assert result.valid is False
        assert any(i.type == "missing_test" for i in result.issues)

    def test_validate_with_missing_solution(self, validator, tmp_path):
        """Validate a task missing the solution directory (optional)."""
        instruction = tmp_path / "instruction.md"
        instruction.write_text(
            "# Task\nImplement `src/main.py`.\n",
            encoding="utf-8",
        )
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text(
            '#!/bin/bash\ntest -f /workspace/src/main.py\n',
            encoding="utf-8",
        )

        result = validator.validate(tmp_path)
        # Missing solution is a warning, not an error
        assert any(i.type == "solution_gap" for i in result.issues)
        # solution_test_alignment gets partial credit (0.5)
        assert result.solution_test_alignment == pytest.approx(0.5)

    def test_validate_with_missing_instruction(self, validator, tmp_path):
        """Validate a task missing instruction.md."""
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")

        result = validator.validate(tmp_path)
        assert result.valid is False
        assert any(i.type == "instruction_gap" for i in result.issues)

    def test_validate_empty_task_dir(self, validator, tmp_path):
        """Validate a completely empty task directory."""
        result = validator.validate(tmp_path)
        assert result.valid is False
        assert any(i.type == "instruction_gap" for i in result.issues)
        assert any(i.type == "missing_test" for i in result.issues)
