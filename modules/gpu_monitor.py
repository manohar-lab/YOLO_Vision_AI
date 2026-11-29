"""
Real-time GPU and VRAM Telemetry Monitor
Uses PyTorch and NVML to fetch actual hardware stats for NVIDIA GPUs (RTX 3050).
Gracefully falls back to CPU telemetry when CUDA is unavailable.
"""

import os
import warnings
import torch
from typing import Dict, Any, Optional

# Suppress harmless pynvml deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.cuda")

# Try importing nvidia_ml_py or pynvml
_NVML_AVAILABLE = False
try:
    import nvidia_ml_py as pynvml
    pynvml.nvmlInit()
    _NVML_AVAILABLE = True
except Exception:
    try:
        import pynvml
        pynvml.nvmlInit()
        _NVML_AVAILABLE = True
    except Exception:
        _NVML_AVAILABLE = False


class GPUMonitor:
    def __init__(self, device_index: int = 0):
        self.device_index = device_index
        self.cuda_available = torch.cuda.is_available()
        self.nvml_initialized = _NVML_AVAILABLE
        self.handle = None

        if self.cuda_available and self.nvml_initialized:
            try:
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            except Exception:
                self.nvml_initialized = False

    @staticmethod
    def get_optimal_device() -> str:
        """Returns 'cuda:0' if an NVIDIA GPU is ready, otherwise 'cpu'."""
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"

    def get_telemetry(self) -> Dict[str, Any]:
        """
        Retrieves real-time GPU statistics.
        Returns authentic readings without fake or hardcoded values.
        """
        telemetry = {
            "cuda_available": self.cuda_available,
            "device": "cpu",
            "gpu_name": "CPU",
            "vram_total_mb": 0.0,
            "vram_used_mb": 0.0,
            "vram_free_mb": 0.0,
            "vram_util_pct": 0.0,
            "gpu_util_pct": 0,
            "temperature_c": None,
            "torch_allocated_mb": 0.0,
            "torch_reserved_mb": 0.0,
        }

        if not self.cuda_available:
            return telemetry

        telemetry["device"] = f"cuda:{self.device_index}"
        try:
            telemetry["gpu_name"] = torch.cuda.get_device_name(self.device_index)
            # PyTorch internal memory trackers
            telemetry["torch_allocated_mb"] = round(torch.cuda.memory_allocated(self.device_index) / (1024 ** 2), 1)
            telemetry["torch_reserved_mb"] = round(torch.cuda.memory_reserved(self.device_index) / (1024 ** 2), 1)
        except Exception:
            pass

        # Hardware-level queries via NVML
        if self.nvml_initialized and self.handle is not None:
            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
                telemetry["vram_total_mb"] = round(mem_info.total / (1024 ** 2), 1)
                telemetry["vram_used_mb"] = round(mem_info.used / (1024 ** 2), 1)
                telemetry["vram_free_mb"] = round(mem_info.free / (1024 ** 2), 1)
                if mem_info.total > 0:
                    telemetry["vram_util_pct"] = round((mem_info.used / mem_info.total) * 100, 1)

                util_rates = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                telemetry["gpu_util_pct"] = int(util_rates.gpu)

                temp = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
                telemetry["temperature_c"] = int(temp)
            except Exception:
                # Fallback to PyTorch device properties if NVML query fails
                try:
                    props = torch.cuda.get_device_properties(self.device_index)
                    total_mb = round(props.total_memory / (1024 ** 2), 1)
                    telemetry["vram_total_mb"] = total_mb
                    telemetry["vram_used_mb"] = telemetry["torch_reserved_mb"]
                    telemetry["vram_free_mb"] = max(0.0, total_mb - telemetry["torch_reserved_mb"])
                except Exception:
                    pass

        return telemetry

    def format_telemetry_string(self) -> str:
        """Returns a compact status line for video overlay or console."""
        info = self.get_telemetry()
        if not info["cuda_available"]:
            return "Device: CPU"
        
        gpu_name = info["gpu_name"]
        vram_used = info["vram_used_mb"]
        vram_total = info["vram_total_mb"]
        util = info["gpu_util_pct"]
        temp = f"{info['temperature_c']}C" if info['temperature_c'] is not None else "N/A"
        return f"{gpu_name} | VRAM: {vram_used:.0f}/{vram_total:.0f}MB ({info['vram_util_pct']}%) | GPU: {util}% | {temp}"

    def __del__(self):
        # We keep nvml active during runtime, but can safely close on GC
        pass
