"""GPU/CPU memory management, deterministic seeding, and latency/VRAM tracking."""

from __future__ import annotations

import gc
import random
import time
from typing import Optional

import numpy as np


def get_device() -> str:
    """Return 'cuda' if a CUDA GPU is available, otherwise 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def flush_gpu() -> None:
    """Release Python references and reclaim cached CUDA memory safely."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


class VRAMTracker:
    """Context manager that measures wall-clock latency and peak CUDA VRAM (in GB)."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or get_device()
        self.latency_sec: float = 0.0
        self.peak_vram_gb: float = 0.0
        self._start_time: float = 0.0
        self._track_cuda: bool = False

    def __enter__(self) -> "VRAMTracker":
        try:
            import torch

            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                self._track_cuda = True
        except ImportError:
            self._track_cuda = False
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._track_cuda:
            import torch

            torch.cuda.synchronize()
            self.peak_vram_gb = round(
                torch.cuda.max_memory_allocated() / (1024**3), 4
            )
        self.latency_sec = round(time.perf_counter() - self._start_time, 4)
