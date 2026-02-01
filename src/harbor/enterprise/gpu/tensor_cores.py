"""Tensor core configuration and NVIDIA architecture mapping.

Provides configuration models and utilities for detecting and configuring
tensor core capabilities across NVIDIA GPU architectures.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TensorCoreConfig(BaseModel):
    """Configuration describing tensor core capabilities of a GPU."""

    enabled: bool = False
    precision_modes: list[str] = Field(default_factory=list)
    max_tensor_operations_per_sec: float | None = None
    architecture: str = "Unknown"


# Mapping of NVIDIA compute capability ranges to architecture details.
# Each entry contains:
#   - "name": architecture name
#   - "precision_modes": supported tensor core precision modes
#   - "has_tensor_cores": whether the architecture supports tensor cores
NVIDIA_ARCHITECTURES: dict[str, dict] = {
    # Volta (compute capability 7.0 - 7.2)
    "7.0": {
        "name": "Volta",
        "precision_modes": ["fp16"],
        "has_tensor_cores": True,
    },
    "7.2": {
        "name": "Volta",
        "precision_modes": ["fp16"],
        "has_tensor_cores": True,
    },
    # Turing (compute capability 7.5)
    "7.5": {
        "name": "Turing",
        "precision_modes": ["fp16", "int8"],
        "has_tensor_cores": True,
    },
    # Ampere (compute capability 8.0 - 8.9)
    "8.0": {
        "name": "Ampere",
        "precision_modes": ["fp16", "tf32", "bf16", "int8"],
        "has_tensor_cores": True,
    },
    "8.6": {
        "name": "Ampere",
        "precision_modes": ["fp16", "tf32", "bf16", "int8"],
        "has_tensor_cores": True,
    },
    "8.7": {
        "name": "Ampere",
        "precision_modes": ["fp16", "tf32", "bf16", "int8"],
        "has_tensor_cores": True,
    },
    "8.9": {
        "name": "Ada Lovelace",
        "precision_modes": ["fp16", "tf32", "bf16", "fp8", "int8"],
        "has_tensor_cores": True,
    },
    # Hopper (compute capability 9.0)
    "9.0": {
        "name": "Hopper",
        "precision_modes": ["fp16", "tf32", "bf16", "fp8", "int8"],
        "has_tensor_cores": True,
    },
}

# Sorted list of known compute capability thresholds for range-based lookup
_SORTED_CAPABILITIES = sorted(NVIDIA_ARCHITECTURES.keys(), key=lambda x: float(x))


def _find_closest_architecture(major: int, minor: int) -> dict | None:
    """Find the closest matching architecture for a given compute capability.

    Uses the highest known compute capability that does not exceed the
    provided value. Returns None if the compute capability is below
    all known architectures.
    """
    target = float(f"{major}.{minor}")
    best_match: str | None = None

    for cap in _SORTED_CAPABILITIES:
        if float(cap) <= target:
            best_match = cap
        else:
            break

    if best_match is not None:
        return NVIDIA_ARCHITECTURES[best_match]
    return None


def get_tensor_core_config_for_compute_capability(
    compute_capability: str,
) -> TensorCoreConfig:
    """Determine tensor core configuration based on NVIDIA compute capability.

    Args:
        compute_capability: Compute capability string (e.g. "7.0", "8.6").

    Returns:
        TensorCoreConfig with appropriate settings for the architecture.
        If the compute capability is below 7.0, tensor cores are disabled.
        If parsing fails, returns a disabled configuration.
    """
    try:
        parts = compute_capability.strip().split(".")
        if len(parts) != 2:
            return TensorCoreConfig(enabled=False, architecture="Unknown")

        major = int(parts[0])
        minor = int(parts[1])
    except (ValueError, IndexError):
        return TensorCoreConfig(enabled=False, architecture="Unknown")

    # Tensor cores were introduced with Volta (compute capability 7.0)
    if major < 7:
        return TensorCoreConfig(
            enabled=False,
            precision_modes=[],
            architecture="Pre-Volta",
        )

    # Look up exact match first
    cap_str = f"{major}.{minor}"
    if cap_str in NVIDIA_ARCHITECTURES:
        arch_info = NVIDIA_ARCHITECTURES[cap_str]
    else:
        # Fall back to range-based lookup
        arch_info = _find_closest_architecture(major, minor)

    if arch_info is None:
        return TensorCoreConfig(enabled=False, architecture="Unknown")

    return TensorCoreConfig(
        enabled=arch_info["has_tensor_cores"],
        precision_modes=list(arch_info["precision_modes"]),
        architecture=arch_info["name"],
    )
