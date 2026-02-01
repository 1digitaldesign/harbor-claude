"""GPU manager for detecting, allocating, and releasing GPU resources.

Provides a unified interface for managing GPU devices across NVIDIA and AMD
hardware, including allocation tracking and tensor core configuration.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from harbor.enterprise.gpu.tensor_cores import (
    TensorCoreConfig,
    get_tensor_core_config_for_compute_capability,
)

logger = logging.getLogger(__name__)


class GPUDevice(BaseModel):
    """Represents a detected GPU device with its hardware capabilities."""

    device_id: int
    name: str
    vendor: str = Field(description="GPU vendor: 'nvidia' or 'amd'")
    memory_mb: int
    compute_capability: str | None = Field(
        default=None, description="NVIDIA compute capability (e.g. '8.6')"
    )
    has_tensor_cores: bool = False
    driver_version: str | None = None
    cuda_version: str | None = Field(
        default=None, description="CUDA toolkit version (NVIDIA only)"
    )
    rocm_version: str | None = Field(
        default=None, description="ROCm version (AMD only)"
    )


class GPUAllocation(BaseModel):
    """Represents an allocated GPU assigned to a specific environment."""

    device_id: int
    device: GPUDevice
    allocated_memory_mb: int
    environment_id: str


class GPUManager:
    """Manages GPU detection, allocation, and release across vendors.

    Coordinates between NVIDIA and AMD integrations to provide a unified
    GPU resource management interface.
    """

    def __init__(self) -> None:
        self._allocations: dict[int, GPUAllocation] = {}
        self._detected_devices: list[GPUDevice] | None = None

    def detect_gpus(self) -> list[GPUDevice]:
        """Detect all available GPUs from supported vendors.

        Queries both NVIDIA (via nvidia-smi) and AMD (via rocm-smi) tooling
        and returns a combined list of detected GPU devices.

        Returns:
            List of detected GPUDevice instances.
        """
        # Lazy imports to avoid circular dependencies and allow independent
        # usage of individual vendor modules.
        from harbor.enterprise.gpu.amd import AMDIntegration
        from harbor.enterprise.gpu.nvidia import NVIDIAIntegration

        devices: list[GPUDevice] = []

        # Detect NVIDIA GPUs
        nvidia = NVIDIAIntegration()
        if nvidia.is_available():
            try:
                nvidia_devices = nvidia.detect_devices()
                devices.extend(nvidia_devices)
                logger.info("Detected %d NVIDIA GPU(s)", len(nvidia_devices))
            except Exception:
                logger.warning("Failed to detect NVIDIA GPUs", exc_info=True)
        else:
            logger.debug("NVIDIA drivers not available")

        # Detect AMD GPUs
        amd = AMDIntegration()
        if amd.is_available():
            try:
                amd_devices = amd.detect_devices()
                # Offset device IDs to avoid collisions with NVIDIA devices
                offset = len(devices)
                for device in amd_devices:
                    device.device_id = device.device_id + offset
                devices.extend(amd_devices)
                logger.info("Detected %d AMD GPU(s)", len(amd_devices))
            except Exception:
                logger.warning("Failed to detect AMD GPUs", exc_info=True)
        else:
            logger.debug("AMD ROCm drivers not available")

        self._detected_devices = devices
        return devices

    def get_gpu_info(self, device_id: int) -> GPUDevice:
        """Get detailed information for a specific GPU by device ID.

        Args:
            device_id: The integer ID of the GPU device.

        Returns:
            GPUDevice with full hardware details.

        Raises:
            ValueError: If no GPU with the given device_id is found.
        """
        if self._detected_devices is None:
            self.detect_gpus()

        assert self._detected_devices is not None
        for device in self._detected_devices:
            if device.device_id == device_id:
                return device

        raise ValueError(
            f"GPU device with id {device_id} not found. "
            f"Available device IDs: "
            f"{[d.device_id for d in self._detected_devices]}"
        )

    def allocate_gpus(
        self,
        count: int,
        gpu_types: list[str] | None = None,
        environment_id: str = "",
    ) -> list[GPUAllocation]:
        """Allocate one or more GPUs for use by an environment.

        Args:
            count: Number of GPUs to allocate.
            gpu_types: Optional list of acceptable GPU vendor types
                (e.g. ["nvidia", "amd"]). If None, any vendor is accepted.
            environment_id: Identifier for the environment requesting GPUs.

        Returns:
            List of GPUAllocation objects for the allocated devices.

        Raises:
            RuntimeError: If not enough free GPUs are available.
        """
        if self._detected_devices is None:
            self.detect_gpus()

        assert self._detected_devices is not None

        # Find available (unallocated) devices matching criteria
        available: list[GPUDevice] = []
        for device in self._detected_devices:
            if device.device_id in self._allocations:
                continue
            if gpu_types is not None and device.vendor not in gpu_types:
                continue
            available.append(device)

        if len(available) < count:
            type_filter = f" of type(s) {gpu_types}" if gpu_types else ""
            raise RuntimeError(
                f"Requested {count} GPU(s){type_filter}, "
                f"but only {len(available)} available. "
                f"Currently allocated: {len(self._allocations)}"
            )

        allocations: list[GPUAllocation] = []
        for device in available[:count]:
            allocation = GPUAllocation(
                device_id=device.device_id,
                device=device,
                allocated_memory_mb=device.memory_mb,
                environment_id=environment_id,
            )
            self._allocations[device.device_id] = allocation
            allocations.append(allocation)
            logger.info(
                "Allocated GPU %d (%s) to environment '%s'",
                device.device_id,
                device.name,
                environment_id,
            )

        return allocations

    def release_gpus(self, allocations: list[GPUAllocation]) -> None:
        """Release previously allocated GPUs.

        Args:
            allocations: List of GPUAllocation objects to release.
        """
        for allocation in allocations:
            if allocation.device_id in self._allocations:
                del self._allocations[allocation.device_id]
                logger.info(
                    "Released GPU %d (%s) from environment '%s'",
                    allocation.device_id,
                    allocation.device.name,
                    allocation.environment_id,
                )
            else:
                logger.warning(
                    "Attempted to release GPU %d which is not currently allocated",
                    allocation.device_id,
                )

    def get_tensor_core_config(self, device: GPUDevice) -> TensorCoreConfig | None:
        """Get tensor core configuration for a GPU device.

        Args:
            device: The GPUDevice to query tensor core support for.

        Returns:
            TensorCoreConfig if the device supports tensor cores (NVIDIA with
            compute capability >= 7.0), or None if not applicable.
        """
        if device.vendor != "nvidia":
            logger.debug(
                "Tensor core config not available for %s device '%s'",
                device.vendor,
                device.name,
            )
            return None

        if device.compute_capability is None:
            logger.debug(
                "No compute capability reported for device '%s'", device.name
            )
            return None

        config = get_tensor_core_config_for_compute_capability(
            device.compute_capability
        )

        if not config.enabled:
            logger.debug(
                "Device '%s' (compute %s) does not support tensor cores",
                device.name,
                device.compute_capability,
            )
            return None

        return config

    def get_docker_runtime_args(
        self, allocations: list[GPUAllocation]
    ) -> dict[str, Any]:
        """Get Docker runtime arguments for allocated GPUs.

        Generates the appropriate Docker runtime flags based on the vendor
        of the allocated GPUs. Assumes all allocations are from the same vendor.

        Args:
            allocations: List of GPU allocations to generate args for.

        Returns:
            Dictionary of Docker runtime arguments.

        Raises:
            ValueError: If allocations span multiple vendors.
        """
        if not allocations:
            return {}

        from harbor.enterprise.gpu.amd import AMDIntegration
        from harbor.enterprise.gpu.nvidia import NVIDIAIntegration

        vendors = {a.device.vendor for a in allocations}
        if len(vendors) > 1:
            raise ValueError(
                f"Mixed GPU vendors in allocations: {vendors}. "
                "Docker runtime args must be generated per vendor."
            )

        vendor = vendors.pop()
        device_ids = [a.device_id for a in allocations]

        if vendor == "nvidia":
            nvidia = NVIDIAIntegration()
            return nvidia.get_docker_runtime_args(device_ids)
        elif vendor == "amd":
            amd = AMDIntegration()
            return amd.get_docker_runtime_args(device_ids)
        else:
            logger.warning("Unknown GPU vendor '%s', no Docker args generated", vendor)
            return {}
