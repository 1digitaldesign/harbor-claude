"""Integration tests for GPU management, detection, and Docker runtime args.

All GPU-related tests are mocked -- no real GPU hardware is required.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from harbor.enterprise.gpu.amd import AMDIntegration
from harbor.enterprise.gpu.manager import GPUAllocation, GPUDevice, GPUManager
from harbor.enterprise.gpu.nvidia import NVIDIAIntegration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_nvidia_device(device_id: int = 0, name: str = "NVIDIA A100") -> GPUDevice:
    return GPUDevice(
        device_id=device_id,
        name=name,
        vendor="nvidia",
        memory_mb=40960,
        compute_capability="8.0",
        has_tensor_cores=True,
        driver_version="535.54.03",
        cuda_version="12.2",
    )


def _make_amd_device(device_id: int = 0, name: str = "AMD Instinct MI210") -> GPUDevice:
    return GPUDevice(
        device_id=device_id,
        name=name,
        vendor="amd",
        memory_mb=65536,
        compute_capability=None,
        has_tensor_cores=False,
        driver_version=None,
        cuda_version=None,
        rocm_version="5.7.0",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestGPUIntegration:
    """Integration tests for GPU management with mocked hardware."""

    def test_gpu_manager_detection_graceful(self) -> None:
        """GPUManager.detect_gpus returns an empty list when neither
        nvidia-smi nor rocm-smi is available, without raising."""
        manager = GPUManager()

        with (
            patch.object(NVIDIAIntegration, "is_available", return_value=False),
            patch.object(AMDIntegration, "is_available", return_value=False),
        ):
            devices = manager.detect_gpus()

        assert isinstance(devices, list)
        assert len(devices) == 0

    def test_nvidia_not_available_graceful(self) -> None:
        """NVIDIAIntegration.is_available returns False without raising
        when nvidia-smi is not on PATH."""
        nvidia = NVIDIAIntegration()

        with patch("shutil.which", return_value=None):
            assert nvidia.is_available() is False

    def test_amd_not_available_graceful(self) -> None:
        """AMDIntegration.is_available returns False without raising when
        rocm-smi is not on PATH."""
        amd = AMDIntegration()

        with patch("shutil.which", return_value=None):
            assert amd.is_available() is False

    def test_docker_runtime_args_nvidia(self) -> None:
        """Docker runtime args for NVIDIA GPUs include the nvidia runtime
        and device request."""
        nvidia = NVIDIAIntegration()
        args = nvidia.get_docker_runtime_args([0, 1])

        assert args["runtime"] == "nvidia"
        assert "NVIDIA_VISIBLE_DEVICES" in args["environment"]
        assert args["environment"]["NVIDIA_VISIBLE_DEVICES"] == "0,1"
        assert len(args["device_requests"]) == 1
        assert args["device_requests"][0]["driver"] == "nvidia"
        assert args["device_requests"][0]["device_ids"] == ["0", "1"]
        assert ["gpu"] in args["device_requests"][0]["capabilities"]

    def test_docker_runtime_args_amd(self) -> None:
        """Docker runtime args for AMD GPUs include /dev/kfd and /dev/dri
        device mappings and the render group."""
        amd = AMDIntegration()
        args = amd.get_docker_runtime_args([0, 1])

        assert "/dev/kfd:/dev/kfd" in args["devices"]
        assert "/dev/dri:/dev/dri" in args["devices"]
        assert "video" in args["group_add"]
        assert "render" in args["group_add"]
        assert "ROCR_VISIBLE_DEVICES" in args["environment"]
        assert args["environment"]["ROCR_VISIBLE_DEVICES"] == "0,1"
        assert args["environment"]["HIP_VISIBLE_DEVICES"] == "0,1"

    def test_gpu_manager_allocate_and_release(self) -> None:
        """GPUManager can allocate and release GPUs from its detected pool."""
        manager = GPUManager()

        # Manually inject detected devices
        device = _make_nvidia_device(device_id=0)
        manager._detected_devices = [device]

        allocations = manager.allocate_gpus(count=1, environment_id="env-1")
        assert len(allocations) == 1
        assert allocations[0].device_id == 0
        assert allocations[0].environment_id == "env-1"

        # Cannot allocate a second one (only 1 device)
        with pytest.raises(RuntimeError, match="Requested 1 GPU"):
            manager.allocate_gpus(count=1, environment_id="env-2")

        # Release and re-allocate
        manager.release_gpus(allocations)
        new_allocations = manager.allocate_gpus(count=1, environment_id="env-3")
        assert len(new_allocations) == 1

    def test_gpu_manager_docker_args_via_allocations(self) -> None:
        """GPUManager.get_docker_runtime_args delegates to the vendor
        integration based on device vendor."""
        manager = GPUManager()

        nvidia_device = _make_nvidia_device(device_id=0)
        manager._detected_devices = [nvidia_device]
        allocations = manager.allocate_gpus(count=1, environment_id="env-a")

        args = manager.get_docker_runtime_args(allocations)
        assert args["runtime"] == "nvidia"

    def test_gpu_manager_empty_allocations_returns_empty_dict(self) -> None:
        """Docker runtime args for an empty allocation list is empty."""
        manager = GPUManager()
        assert manager.get_docker_runtime_args([]) == {}

    def test_gpu_manager_mixed_vendor_raises(self) -> None:
        """Docker runtime args raise when allocations span multiple vendors."""
        manager = GPUManager()

        nvidia_alloc = GPUAllocation(
            device_id=0,
            device=_make_nvidia_device(device_id=0),
            allocated_memory_mb=40960,
            environment_id="env",
        )
        amd_alloc = GPUAllocation(
            device_id=1,
            device=_make_amd_device(device_id=1),
            allocated_memory_mb=65536,
            environment_id="env",
        )

        with pytest.raises(ValueError, match="Mixed GPU vendors"):
            manager.get_docker_runtime_args([nvidia_alloc, amd_alloc])
