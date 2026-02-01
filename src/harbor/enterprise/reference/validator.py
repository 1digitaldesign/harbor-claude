"""Validation utilities for enterprise reference files.

Provides :class:`ReferenceValidator` which checks the internal consistency
of requirements matrices and spec-sheets, verifies traceability against
instruction text, and computes weighted reward scores.
"""

from __future__ import annotations

import logging
import re

from harbor.enterprise.reference.models import (
    EquivalenceResult,
    ReferenceFiles,
    RequirementsMatrix,
    SpecSheet,
    ValidationIssue,
)

logger = logging.getLogger(__name__)

_EQUIVALENCE_THRESHOLD = 0.999999

_BASE_RUBRIC_CATEGORIES = frozenset(
    {"traceability", "success_criteria", "functional_specs"}
)


class ReferenceValidator:
    """Validates enterprise reference files and computes weighted rewards."""

    # ------------------------------------------------------------------
    # Traceability validation
    # ------------------------------------------------------------------

    @staticmethod
    def validate_traceability(
        requirements: RequirementsMatrix,
        instruction_text: str,
    ) -> list[ValidationIssue]:
        """Check that each traceability entry's ``source`` field references
        something present in the instruction text.

        A *source* is considered present when it appears as a substring of
        the instruction text (case-insensitive) **or** when it matches a
        Markdown heading (``# <source>``, ``## <source>``, etc.).

        Parameters
        ----------
        requirements:
            The validated requirements matrix.
        instruction_text:
            The full text content of ``instruction.md``.

        Returns
        -------
        list[ValidationIssue]
            Any issues found.  An empty list means all sources matched.
        """
        issues: list[ValidationIssue] = []

        # Pre-extract Markdown headings for fast lookup.
        headings = {
            h.strip().lower()
            for h in re.findall(r"^#{1,6}\s+(.+)$", instruction_text, re.MULTILINE)
        }
        instruction_lower = instruction_text.lower()

        for entry in requirements.traceability:
            source_lower = entry.source.strip().lower()
            if source_lower not in instruction_lower and source_lower not in headings:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        message=(
                            f"Traceability source '{entry.source}' for "
                            f"{entry.id} not found in instruction.md"
                        ),
                        source=entry.id,
                    )
                )

        if not issues:
            logger.debug(
                "All %d traceability sources validated against instruction text",
                len(requirements.traceability),
            )

        return issues

    # ------------------------------------------------------------------
    # Rubric completeness validation
    # ------------------------------------------------------------------

    @staticmethod
    def validate_rubric_completeness(
        spec_sheet: SpecSheet,
    ) -> list[ValidationIssue]:
        """Check that the spec-sheet's rubrics cover all three base
        categories: ``traceability``, ``success_criteria``, and
        ``functional_specs``.

        Parameters
        ----------
        spec_sheet:
            The validated spec-sheet.

        Returns
        -------
        list[ValidationIssue]
            Warnings for each missing category.
        """
        issues: list[ValidationIssue] = []
        covered = {r.category for r in spec_sheet.rubrics}
        missing = _BASE_RUBRIC_CATEGORIES - covered

        for cat in sorted(missing):
            issues.append(
                ValidationIssue(
                    severity="warning",
                    message=f"No rubric covers the '{cat}' category",
                    source="spec_sheet.rubrics",
                )
            )

        if not missing:
            logger.debug("All base rubric categories are covered")

        return issues

    # ------------------------------------------------------------------
    # Functional equivalence
    # ------------------------------------------------------------------

    @staticmethod
    def validate_functional_equivalence(
        reference_files: ReferenceFiles,
        reward_data: dict,
    ) -> EquivalenceResult:
        """Compute a weighted equivalence score across the three rubric
        categories (``traceability``, ``success_criteria``,
        ``functional_specs``).

        For each rubric the method looks up per-dimension scores in
        *reward_data* keyed by ``<rubric_id>.<dimension_name>`` (falling
        back to 0.0 if absent) and computes a weighted average within the
        rubric.  Rubric scores are then averaged per category, and the
        final score is the mean of the per-category scores.

        Parameters
        ----------
        reference_files:
            The loaded reference files.  If the spec-sheet is ``None`` or
            contains no rubrics, a perfect score is returned.
        reward_data:
            Mapping of metric keys to numeric scores (float-like).

        Returns
        -------
        EquivalenceResult
            Aggregate and per-category scores plus equivalence flag.
        """
        spec = reference_files.spec_sheet
        if spec is None or not spec.rubrics:
            return EquivalenceResult(
                score=1.0,
                breakdown={},
                is_equivalent=True,
                details=["No rubrics defined; trivially equivalent."],
            )

        # Collect per-rubric weighted scores, grouped by category.
        category_scores: dict[str, list[float]] = {}
        details: list[str] = []

        for rubric in spec.rubrics:
            if not rubric.dimensions:
                details.append(
                    f"Rubric {rubric.id} has no dimensions; skipped."
                )
                continue

            total_weight = 0.0
            weighted_sum = 0.0
            for dim in rubric.dimensions:
                key = f"{rubric.id}.{dim.name}"
                raw_score = float(reward_data.get(key, 0.0))
                weighted_sum += raw_score * dim.weight
                total_weight += dim.weight

            rubric_score = weighted_sum / total_weight if total_weight > 0 else 0.0
            category_scores.setdefault(rubric.category, []).append(rubric_score)
            details.append(
                f"Rubric {rubric.id} ({rubric.category}): {rubric_score:.6f}"
            )

        # Per-category average.
        breakdown: dict[str, float] = {}
        for cat in _BASE_RUBRIC_CATEGORIES:
            scores = category_scores.get(cat, [])
            breakdown[cat] = sum(scores) / len(scores) if scores else 0.0

        # Overall score is the mean of category scores that are present.
        active_categories = [v for v in breakdown.values() if v > 0.0 or True]
        overall = (
            sum(active_categories) / len(active_categories)
            if active_categories
            else 0.0
        )

        return EquivalenceResult(
            score=overall,
            breakdown=breakdown,
            is_equivalent=overall >= _EQUIVALENCE_THRESHOLD,
            details=details,
        )

    # ------------------------------------------------------------------
    # Weighted reward computation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_weighted_reward(
        reference_files: ReferenceFiles,
        raw_rewards: dict,
    ) -> dict[str, float | int]:
        """Compute weighted average rewards using rubric dimension weights.

        The method iterates over every rubric and its dimensions, looks up
        the raw score in *raw_rewards* via the key
        ``<rubric_id>.<dimension_name>``, and produces:

        * ``"weighted_score"`` -- overall weighted average across all
          dimensions of all rubrics.
        * ``"<category>_score"`` -- per-category weighted average for each
          of the three base categories.
        * ``"total_dimensions"`` -- count of dimensions considered.
        * ``"matched_dimensions"`` -- count of dimensions found in
          *raw_rewards*.

        Parameters
        ----------
        reference_files:
            The loaded reference files.
        raw_rewards:
            Mapping of ``<rubric_id>.<dimension_name>`` to numeric scores.

        Returns
        -------
        dict[str, float | int]
            Computed reward metrics.
        """
        spec = reference_files.spec_sheet
        if spec is None or not spec.rubrics:
            return {
                "weighted_score": 0.0,
                "total_dimensions": 0,
                "matched_dimensions": 0,
            }

        total_weight = 0.0
        weighted_sum = 0.0
        total_dimensions = 0
        matched_dimensions = 0

        category_weight: dict[str, float] = {}
        category_sum: dict[str, float] = {}

        for rubric in spec.rubrics:
            for dim in rubric.dimensions:
                total_dimensions += 1
                key = f"{rubric.id}.{dim.name}"
                if key in raw_rewards:
                    matched_dimensions += 1
                    score = float(raw_rewards[key])
                else:
                    score = 0.0

                weighted_sum += score * dim.weight
                total_weight += dim.weight

                category_weight[rubric.category] = (
                    category_weight.get(rubric.category, 0.0) + dim.weight
                )
                category_sum[rubric.category] = (
                    category_sum.get(rubric.category, 0.0) + score * dim.weight
                )

        result: dict[str, float | int] = {
            "weighted_score": weighted_sum / total_weight if total_weight > 0 else 0.0,
            "total_dimensions": total_dimensions,
            "matched_dimensions": matched_dimensions,
        }

        for cat in _BASE_RUBRIC_CATEGORIES:
            cat_w = category_weight.get(cat, 0.0)
            result[f"{cat}_score"] = (
                category_sum.get(cat, 0.0) / cat_w if cat_w > 0 else 0.0
            )

        return result
