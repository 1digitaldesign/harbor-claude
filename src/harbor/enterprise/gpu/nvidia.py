"""NVIDIA GPU integration via nvidia-smi.

Provides detection of NVIDIA GPUs, CUDA version querying, tensor core
support checks, and Docker runtime configuration for GPU passthrough.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Any

from harbor.enterprise.gpu.tensor_cores import (
    TensorCoreConfig,
    get_tensor_core_config_for_compute_capability,
)

logger = logging.getLogger(__name__)


class NVIDIAIntegration:
    """Interface to NVIDIA GPU hardware via the nvidia-smi command-line tool."""

    _NVIDIA_SMI = "nvidia-smi"

    # Fields queried from nvidia-smi in CSV format
    _QUERY_FIELDS = (
        "index,"
        "name,"
        "memory.total,"
        "compute_cap,"
        "driver_version"
    )

    def is_available(self) -> bool:
        """Check whether NVIDIA drivers and nvidia-smi are available.

        Returns:
            True if nvidia-smi is found on PATH and executes successfully.
        """
        if shutil.which(self._NVIDIA_SMI) is None:
            return False

        try:
            result = subprocess.run(
                [self._NVIDIA_SMI, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            logger.debug("nvidia-smi check failed", exc_info=True)
            return False

    def detect_devices(self) -> list:
        """Detect all NVIDIA GPUs using nvidia-smi.

        Queries nvidia-smi for device index, name, total memory,
        compute capability, and driver version.

        Returns:
            List of GPUDevice instances for detected NVIDIA GPUs.

        Raises:
            RuntimeError: If nvidia-smi execution fails.
        """
        try:
            result = subprocess.run(
                [
                    self._NVIDIA_SMI,
                    f"--query-gpu={self._QUERY_FIELDS}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "nvidia-smi not found. Ensure NVIDIA drivers are installed."
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("nvidia-smi timed out while querying GPU devices.")
        except OSError as exc:
            raise RuntimeError(f"Failed to execute nvidia-smi: {exc}")

        if result.returncode != 0:
            raise RuntimeError(
                f"nvidia-smi exited with code {result.returncode}: "
                f"{result.stderr.strip()}"
            )

        cuda_version = self.get_cuda_version()
        return self._parse_nvidia_smi_output(result.stdout, cuda_version=cuda_version)

    def get_cuda_version(self) -> str | None:
        """Get the CUDA toolkit version reported by nvidia-smi.

        Returns:
            CUDA version string (e.g. "12.2") or None if unavailable.
        """
        try:
            result = subprocess.run(
                [self._NVIDIA_SMI, "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode != 0:
                return None
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return None

        # nvidia-smi also supports querying CUDA version via a different path.
        # Parse it from the main nvidia-smi output header.
        try:
            header_result = subprocess.run(
                [self._NVIDIA_SMI],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if header_result.returncode == 0:
                for line in header_result.stdout.splitlines():
                    if "CUDA Version" in line:
                        # Line format: "| NVIDIA-SMI xxx.xx  Driver Version: xxx.xx  CUDA Version: xx.x |"
                        parts = line.split("CUDA Version:")
                        if len(parts) >= 2:
                            version_str = parts[1].strip().rstrip("|").strip()
                            return version_str
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            pass

        return None

    def get_tensor_core_support(self, device) -> TensorCoreConfig:
        """Check tensor core support for a given GPU device.

        Tensor cores are available on NVIDIA GPUs with compute capability
        7.0 and above (Volta architecture and newer).

        Args:
            device: A GPUDevice instance to check.

        Returns:
            TensorCoreConfig describing the device's tensor core capabilities.
        """
        if device.compute_capability is None:
            return TensorCoreConfig(enabled=False, architecture="Unknown")

        return get_tensor_core_config_for_compute_capability(
            device.compute_capability
        )

    def get_docker_runtime_args(self, devices: list[int]) -> dict[str, Any]:
        """Generate Docker runtime arguments for NVIDIA GPU passthrough.

        Args:
            devices: List of GPU device IDs to make available in the container.

        Returns:
            Dictionary containing Docker runtime configuration keys:
            - runtime: "nvidia"
            - environment: NVIDIA_VISIBLE_DEVICES setting
            - device_requests: Docker device request specification
        """
        if not devices:
            return {}

        device_str = ",".join(str(d) for d in devices)

        return {
            "runtime": "nvidia",
            "environment": {
                "NVIDIA_VISIBLE_DEVICES": device_str,
                "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
            },
            "device_requests": [
                {
                    "driver": "nvidia",
                    "device_ids": [str(d) for d in devices],
                    "capabilities": [["gpu"]],
                }
            ],
        }

    def _parse_nvidia_smi_output(
        self,
        output: str,
        cuda_version: str | None = None,
    ) -> list:
        """Parse CSV output from nvidia-smi into GPUDevice objects.

        Expected CSV columns (no header, no units):
            index, name, memory.total, compute_cap, driver_version

        Args:
            output: Raw stdout from nvidia-smi CSV query.
            cuda_version: CUDA version string to attach to each device.

        Returns:
            List of GPUDevice instances parsed from the output.
        """
        from harbor.enterprise.gpu.manager import GPUDevice

        devices: list[GPUDevice] = []

        for line in output.strip().splitlines():
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                logger.warning(
                    "Skipping malformed nvidia-smi output line: %s", line
                )
                continue

            try:
                device_id = int(parts[0])
            except ValueError:
                logger.warning("Invalid device index '%s', skipping", parts[0])
                continue

            name = parts[1]

            try:
                memory_mb = int(float(parts[2]))
            except ValueError:
                logger.warning(
                    "Invalid memory value '%s' for device %d, defaulting to 0",
                    parts[2],
                    device_id,
                )
                memory_mb = 0

            compute_capability = parts[3] if parts[3] not in ("[N/A]", "N/A", "") else None

            driver_version = parts[4] if parts[4] not in ("[N/A]", "N/A", "") else None

            # Determine tensor core support from compute capability
            has_tensor_cores = False
            if compute_capability is not None:
                try:
                    major = int(compute_capability.split(".")[0])
                    has_tensor_cores = major >= 7
                except (ValueError, IndexError):
                    pass

            device = GPUDevice(
                device_id=device_id,
                name=name,
                vendor="nvidia",
                memory_mb=memory_mb,
                compute_capability=compute_capability,
                has_tensor_cores=has_tensor_cores,
                driver_version=driver_version,
                cuda_version=cuda_version,
                rocm_version=None,
            )
            devices.append(device)

        return devices
