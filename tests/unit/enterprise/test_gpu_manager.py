"""Unit tests for harbor.enterprise.gpu modules."""

from unittest.mock import MagicMock, patch

import pytest

from harbor.enterprise.gpu.manager import GPUAllocation, GPUDevice, GPUManager
from harbor.enterprise.gpu.tensor_cores import (
    NVIDIA_ARCHITECTURES,
    TensorCoreConfig,
    get_tensor_core_config_for_compute_capability,
)


@pytest.mark.unit
class TestGPUDevice:
    """Tests for GPUDevice model."""

    def test_gpu_device_nvidia(self):
        """Create an NVIDIA GPU device."""
        device = GPUDevice(
            device_id=0,
            name="NVIDIA A100",
            vendor="nvidia",
            memory_mb=81920,
            compute_capability="8.0",
            has_tensor_cores=True,
            driver_version="535.86.10",
            cuda_version="12.2",
        )
        assert device.device_id == 0
        assert device.vendor == "nvidia"
        assert device.has_tensor_cores is True
        assert device.cuda_version == "12.2"
        assert device.rocm_version is None

    def test_gpu_device_amd(self):
        """Create an AMD GPU device."""
        device = GPUDevice(
            device_id=0,
            name="AMD Instinct MI250",
            vendor="amd",
            memory_mb=65536,
            compute_capability=None,
            has_tensor_cores=False,
            rocm_version="5.7.0",
        )
        assert device.vendor == "amd"
        assert device.compute_capability is None
        assert device.has_tensor_cores is False
        assert device.rocm_version == "5.7.0"
        assert device.cuda_version is None


@pytest.mark.unit
class TestGPUAllocation:
    """Tests for GPUAllocation model."""

    def test_gpu_allocation_model(self):
        """Create a GPU allocation."""
        device = GPUDevice(
            device_id=0,
            name="NVIDIA A100",
            vendor="nvidia",
            memory_mb=81920,
        )
        allocation = GPUAllocation(
            device_id=0,
            device=device,
            allocated_memory_mb=81920,
            environment_id="env-test-001",
        )
        assert allocation.device_id == 0
        assert allocation.device.name == "NVIDIA A100"
        assert allocation.allocated_memory_mb == 81920
        assert allocation.environment_id == "env-test-001"


@pytest.mark.unit
class TestTensorCoreConfig:
    """Tests for TensorCoreConfig and related functions."""

    def test_tensor_core_config_volta(self):
        """Volta architecture (compute 7.0) has tensor cores with fp16."""
        config = get_tensor_core_config_for_compute_capability("7.0")
        assert config.enabled is True
        assert config.architecture == "Volta"
        assert "fp16" in config.precision_modes

    def test_tensor_core_config_ampere(self):
        """Ampere architecture (compute 8.0) has extended precision modes."""
        config = get_tensor_core_config_for_compute_capability("8.0")
        assert config.enabled is True
        assert config.architecture == "Ampere"
        assert "fp16" in config.precision_modes
        assert "tf32" in config.precision_modes
        assert "bf16" in config.precision_modes

    def test_tensor_core_config_hopper(self):
        """Hopper architecture (compute 9.0) has all precision modes."""
        config = get_tensor_core_config_for_compute_capability("9.0")
        assert config.enabled is True
        assert config.architecture == "Hopper"
        assert "fp8" in config.precision_modes

    def test_tensor_core_config_pre_volta(self):
        """Pre-Volta architectures (< 7.0) have tensor cores disabled."""
        config = get_tensor_core_config_for_compute_capability("6.1")
        assert config.enabled is False
        assert config.architecture == "Pre-Volta"
        assert config.precision_modes == []

    def test_get_tensor_core_for_capability_exact(self):
        """Exact match for known compute capability."""
        config = get_tensor_core_config_for_compute_capability("8.6")
        assert config.enabled is True
        assert config.architecture == "Ampere"

    def test_get_tensor_core_for_capability_range(self):
        """Range-based lookup for compute capability between known values."""
        # 8.1 is not an exact match, but falls between 8.0 and 8.6
        config = get_tensor_core_config_for_compute_capability("8.1")
        assert config.enabled is True
        assert config.architecture == "Ampere"

    def test_nvidia_architectures_mapping(self):
        """Verify the NVIDIA architectures dict has expected entries."""
        assert "7.0" in NVIDIA_ARCHITECTURES  # Volta
        assert "8.0" in NVIDIA_ARCHITECTURES  # Ampere
        assert "9.0" in NVIDIA_ARCHITECTURES  # Hopper
        for cap, info in NVIDIA_ARCHITECTURES.items():
            assert "name" in info
            assert "precision_modes" in info
            assert "has_tensor_cores" in info

    def test_tensor_core_config_invalid_capability(self):
        """Invalid compute capability string returns disabled config."""
        config = get_tensor_core_config_for_compute_capability("invalid")
        assert config.enabled is False

    def test_tensor_core_config_malformed_capability(self):
        """Malformed compute capability returns disabled config."""
        config = get_tensor_core_config_for_compute_capability("8")
        assert config.enabled is False


@pytest.mark.unit
class TestGPUManager:
    """Tests for GPUManager."""

    def test_gpu_manager_no_gpus_available(self):
        """GPUManager returns empty list when no GPUs are detected."""
        manager = GPUManager()

        with patch(
            "harbor.enterprise.gpu.nvidia.NVIDIAIntegration.is_available",
            return_value=False,
        ), patch(
            "harbor.enterprise.gpu.amd.AMDIntegration.is_available",
            return_value=False,
        ):
            devices = manager.detect_gpus()

        assert devices == []

    def test_gpu_manager_allocate_release(self):
        """Allocate and release GPUs through the manager."""
        manager = GPUManager()

        # Manually inject detected devices to bypass subprocess detection
        device_a = GPUDevice(
            device_id=0,
            name="GPU-A",
            vendor="nvidia",
            memory_mb=16384,
            compute_capability="8.0",
            has_tensor_cores=True,
        )
        device_b = GPUDevice(
            device_id=1,
            name="GPU-B",
            vendor="nvidia",
            memory_mb=16384,
            compute_capability="8.0",
            has_tensor_cores=True,
        )
        manager._detected_devices = [device_a, device_b]

        # Allocate 1 GPU
        allocations = manager.allocate_gpus(count=1, environment_id="env-1")
        assert len(allocations) == 1
        assert allocations[0].device_id == 0

        # Allocate another GPU
        allocations2 = manager.allocate_gpus(count=1, environment_id="env-2")
        assert len(allocations2) == 1
        assert allocations2[0].device_id == 1

        # Trying to allocate another should fail
        with pytest.raises(RuntimeError, match="only 0 available"):
            manager.allocate_gpus(count=1, environment_id="env-3")

        # Release first allocation
        manager.release_gpus(allocations)

        # Now we can allocate again
        allocations3 = manager.allocate_gpus(count=1, environment_id="env-3")
        assert len(allocations3) == 1
        assert allocations3[0].device_id == 0

    def test_gpu_manager_tensor_core_config(self):
        """Get tensor core config for an NVIDIA device via manager."""
        manager = GPUManager()
        device = GPUDevice(
            device_id=0,
            name="NVIDIA A100",
            vendor="nvidia",
            memory_mb=81920,
            compute_capability="8.0",
            has_tensor_cores=True,
        )
        config = manager.get_tensor_core_config(device)
        assert config is not None
        assert config.enabled is True
        assert config.architecture == "Ampere"

    def test_gpu_manager_tensor_core_config_amd(self):
        """AMD devices return None for tensor core config."""
        manager = GPUManager()
        device = GPUDevice(
            device_id=0,
            name="AMD MI250",
            vendor="amd",
            memory_mb=65536,
        )
        config = manager.get_tensor_core_config(device)
        assert config is None
