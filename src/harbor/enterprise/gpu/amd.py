"""AMD GPU integration via ROCm tooling.

Provides detection of AMD GPUs, ROCm version querying, and Docker runtime
configuration for GPU passthrough on AMD hardware.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Any

logger = logging.getLogger(__name__)


class AMDIntegration:
    """Interface to AMD GPU hardware via the rocm-smi command-line tool."""

    _ROCM_SMI = "rocm-smi"

    def is_available(self) -> bool:
        """Check whether AMD ROCm drivers and rocm-smi are available.

        Returns:
            True if rocm-smi is found on PATH and executes successfully.
        """
        if shutil.which(self._ROCM_SMI) is None:
            return False

        try:
            result = subprocess.run(
                [self._ROCM_SMI, "--showid"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            logger.debug("rocm-smi check failed", exc_info=True)
            return False

    def detect_devices(self) -> list:
        """Detect all AMD GPUs using rocm-smi.

        Queries rocm-smi for device information including name, memory,
        and hardware identifiers.

        Returns:
            List of GPUDevice instances for detected AMD GPUs.

        Raises:
            RuntimeError: If rocm-smi execution fails.
        """
        try:
            result = subprocess.run(
                [self._ROCM_SMI, "--showproductname", "--showmeminfo", "vram", "--csv"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "rocm-smi not found. Ensure AMD ROCm drivers are installed."
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("rocm-smi timed out while querying GPU devices.")
        except OSError as exc:
            raise RuntimeError(f"Failed to execute rocm-smi: {exc}")

        if result.returncode != 0:
            # Some versions of rocm-smi do not support --csv. Fall back to
            # the standard text output parser.
            logger.debug(
                "rocm-smi CSV mode failed (code %d), falling back to text mode",
                result.returncode,
            )
            return self._detect_devices_text_mode()

        rocm_version = self.get_rocm_version()
        return self._parse_rocm_smi_output(result.stdout, rocm_version=rocm_version)

    def _detect_devices_text_mode(self) -> list:
        """Fallback detection using rocm-smi plain text output.

        Parses the default rocm-smi table output when CSV mode is not
        supported by the installed version.

        Returns:
            List of GPUDevice instances.

        Raises:
            RuntimeError: If rocm-smi execution fails.
        """
        from harbor.enterprise.gpu.manager import GPUDevice

        try:
            result = subprocess.run(
                [self._ROCM_SMI, "--showproductname"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            raise RuntimeError(f"Failed to execute rocm-smi: {exc}")

        if result.returncode != 0:
            raise RuntimeError(
                f"rocm-smi exited with code {result.returncode}: "
                f"{result.stderr.strip()}"
            )

        rocm_version = self.get_rocm_version()
        devices: list[GPUDevice] = []
        device_id = 0

        for line in result.stdout.splitlines():
            line = line.strip()
            # rocm-smi product name lines typically contain "GPU[N]" or "card" references
            if not line or line.startswith("=") or line.startswith("-"):
                continue

            # Try to extract GPU name from lines like "GPU[0] : Card series: Radeon ..."
            if "GPU[" in line or "Card series" in line:
                name = "AMD GPU"
                if ":" in line:
                    name_part = line.split(":", 1)[-1].strip()
                    if name_part:
                        name = name_part

                device = GPUDevice(
                    device_id=device_id,
                    name=name,
                    vendor="amd",
                    memory_mb=0,  # Not available in this output mode
                    compute_capability=None,
                    has_tensor_cores=False,
                    driver_version=None,
                    cuda_version=None,
                    rocm_version=rocm_version,
                )
                devices.append(device)
                device_id += 1

        return devices

    def get_rocm_version(self) -> str | None:
        """Get the installed ROCm version.

        Attempts to read the ROCm version from the system or via rocm-smi.

        Returns:
            ROCm version string (e.g. "5.7.0") or None if unavailable.
        """
        # Try reading from the ROCm version file first
        try:
            with open("/opt/rocm/.info/version", "r") as f:
                version = f.read().strip()
                if version:
                    return version
        except (FileNotFoundError, PermissionError, OSError):
            pass

        # Fall back to rocm-smi --version or similar
        try:
            result = subprocess.run(
                [self._ROCM_SMI, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip().splitlines()[0]
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            pass

        return None

    def get_docker_runtime_args(self, devices: list[int]) -> dict[str, Any]:
        """Generate Docker runtime arguments for AMD GPU passthrough.

        AMD GPUs are exposed to Docker containers through the /dev/kfd
        and /dev/dri device files, along with appropriate group permissions.

        Args:
            devices: List of GPU device IDs to make available in the container.

        Returns:
            Dictionary containing Docker runtime configuration keys:
            - devices: List of host device paths to map into the container
            - group_add: Required group for GPU access
            - environment: ROCm device visibility settings
        """
        if not devices:
            return {}

        device_str = ",".join(str(d) for d in devices)

        # AMD GPUs require access to /dev/kfd (kernel fusion driver) and
        # /dev/dri (direct rendering infrastructure) device nodes.
        device_mappings = [
            "/dev/kfd:/dev/kfd",
            "/dev/dri:/dev/dri",
        ]

        # Map specific render nodes if available
        for dev_id in devices:
            render_node = f"/dev/dri/renderD{128 + dev_id}"
            device_mappings.append(f"{render_node}:{render_node}")

        return {
            "devices": device_mappings,
            "group_add": ["video", "render"],
            "environment": {
                "ROCR_VISIBLE_DEVICES": device_str,
                "HIP_VISIBLE_DEVICES": device_str,
            },
            "security_opt": ["seccomp=unconfined"],
        }

    def _parse_rocm_smi_output(
        self,
        output: str,
        rocm_version: str | None = None,
    ) -> list:
        """Parse CSV output from rocm-smi into GPUDevice objects.

        The CSV format varies across rocm-smi versions. This parser handles
        common column layouts and extracts device index, name, and memory
        information where available.

        Args:
            output: Raw stdout from rocm-smi CSV query.
            rocm_version: ROCm version string to attach to each device.

        Returns:
            List of GPUDevice instances parsed from the output.
        """
        from harbor.enterprise.gpu.manager import GPUDevice

        devices: list[GPUDevice] = []
        lines = output.strip().splitlines()

        if not lines:
            return devices

        # First line is typically the CSV header
        header_line = lines[0].lower()
        headers = [h.strip() for h in header_line.split(",")]

        # Build a column index map
        col_map: dict[str, int] = {}
        for i, header in enumerate(headers):
            col_map[header] = i

        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]

            # Extract device ID
            device_id = 0
            for key in ("device", "gpu", "gpu_id", "card"):
                if key in col_map and col_map[key] < len(parts):
                    try:
                        device_id = int(parts[col_map[key]])
                    except ValueError:
                        pass
                    break

            # Extract device name
            name = "AMD GPU"
            for key in ("card series", "name", "product name", "card_series"):
                if key in col_map and col_map[key] < len(parts):
                    candidate = parts[col_map[key]]
                    if candidate and candidate not in ("N/A", "[N/A]", ""):
                        name = candidate
                    break

            # Extract VRAM (memory) in MB
            memory_mb = 0
            for key in ("vram total", "vram_total", "memory", "total memory"):
                if key in col_map and col_map[key] < len(parts):
                    try:
                        # rocm-smi may report in bytes or MB depending on version
                        mem_val = float(parts[col_map[key]])
                        if mem_val > 1_000_000:
                            # Likely in bytes, convert to MB
                            memory_mb = int(mem_val / (1024 * 1024))
                        else:
                            memory_mb = int(mem_val)
                    except ValueError:
                        pass
                    break

            device = GPUDevice(
                device_id=device_id,
                name=name,
                vendor="amd",
                memory_mb=memory_mb,
                compute_capability=None,
                has_tensor_cores=False,
                driver_version=None,
                cuda_version=None,
                rocm_version=rocm_version,
            )
            devices.append(device)

        return devices
