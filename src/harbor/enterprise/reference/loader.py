"""Loader utilities for enterprise reference files.

Provides :class:`ReferenceLoader` which reads YAML-based requirements
matrices and spec-sheets from disk, validates them through Pydantic,
and emits timing warnings when loading is slow.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import yaml

from harbor.enterprise.reference.models import (
    ReferenceFiles,
    RequirementsMatrix,
    SpecSheet,
)

logger = logging.getLogger(__name__)

_SLOW_LOAD_THRESHOLD_MS = 100.0


class ReferenceLoader:
    """Static helper for loading and validating reference YAML files."""

    @staticmethod
    def load_requirements(path: Path) -> RequirementsMatrix:
        """Load and validate a ``requirements.yaml`` file.

        Parameters
        ----------
        path:
            Absolute or relative path to the requirements YAML file.

        Returns
        -------
        RequirementsMatrix
            Validated requirements matrix model.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        yaml.YAMLError
            If the file contains invalid YAML.
        pydantic.ValidationError
            If the YAML content does not conform to the schema.
        """
        start = time.monotonic()
        raw = _read_yaml(path)
        model = RequirementsMatrix.model_validate(raw)
        elapsed_ms = (time.monotonic() - start) * 1000.0
        if elapsed_ms > _SLOW_LOAD_THRESHOLD_MS:
            logger.warning(
                "Loading requirements.yaml took %.1f ms (threshold: %.0f ms)",
                elapsed_ms,
                _SLOW_LOAD_THRESHOLD_MS,
            )
        logger.debug(
            "Loaded requirements.yaml (%d traceability entries) in %.1f ms",
            len(model.traceability),
            elapsed_ms,
        )
        return model

    @staticmethod
    def load_spec_sheet(path: Path) -> SpecSheet:
        """Load and validate a ``spec-sheet.yaml`` file.

        Parameters
        ----------
        path:
            Absolute or relative path to the spec-sheet YAML file.

        Returns
        -------
        SpecSheet
            Validated spec-sheet model.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        yaml.YAMLError
            If the file contains invalid YAML.
        pydantic.ValidationError
            If the YAML content does not conform to the schema.
        """
        start = time.monotonic()
        raw = _read_yaml(path)
        model = SpecSheet.model_validate(raw)
        elapsed_ms = (time.monotonic() - start) * 1000.0
        if elapsed_ms > _SLOW_LOAD_THRESHOLD_MS:
            logger.warning(
                "Loading spec-sheet.yaml took %.1f ms (threshold: %.0f ms)",
                elapsed_ms,
                _SLOW_LOAD_THRESHOLD_MS,
            )
        logger.debug(
            "Loaded spec-sheet.yaml (%d rubrics, %d downloads) in %.1f ms",
            len(model.rubrics),
            len(model.downloads),
            elapsed_ms,
        )
        return model

    @staticmethod
    def load_reference_files(env_dir: Path) -> ReferenceFiles:
        """Discover and load reference files from a task environment directory.

        Looks for ``env_dir/reference/requirements.yaml`` and
        ``env_dir/reference/spec-sheet.yaml``.  Each file is loaded only if
        it exists; missing files result in ``None`` for that field.

        Parameters
        ----------
        env_dir:
            Root directory of the task environment (typically the task
            directory that contains an ``environment/`` sub-directory).

        Returns
        -------
        ReferenceFiles
            Wrapper containing whichever reference files were found.
        """
        start = time.monotonic()

        ref_dir = env_dir / "reference"
        requirements: RequirementsMatrix | None = None
        spec_sheet: SpecSheet | None = None

        req_path = ref_dir / "requirements.yaml"
        if req_path.is_file():
            requirements = ReferenceLoader.load_requirements(req_path)

        spec_path = ref_dir / "spec-sheet.yaml"
        if spec_path.is_file():
            spec_sheet = ReferenceLoader.load_spec_sheet(spec_path)

        elapsed_ms = (time.monotonic() - start) * 1000.0
        if elapsed_ms > _SLOW_LOAD_THRESHOLD_MS:
            logger.warning(
                "Loading all reference files took %.1f ms (threshold: %.0f ms)",
                elapsed_ms,
                _SLOW_LOAD_THRESHOLD_MS,
            )

        found = []
        if requirements is not None:
            found.append("requirements.yaml")
        if spec_sheet is not None:
            found.append("spec-sheet.yaml")

        logger.debug(
            "Reference file discovery in %s: found [%s] in %.1f ms",
            ref_dir,
            ", ".join(found) if found else "none",
            elapsed_ms,
        )

        return ReferenceFiles(requirements=requirements, spec_sheet=spec_sheet)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict:
    """Read a YAML file and return its contents as a dictionary.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    yaml.YAMLError
        If the file is not valid YAML.
    ValueError
        If the top-level YAML element is not a mapping.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Reference file not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a YAML mapping at the top level of {path}, "
            f"got {type(data).__name__}"
        )

    return data
