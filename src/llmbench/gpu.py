"""GPU introspection: peak VRAM sampling (NVML) + GPU/CPU placement (/api/ps).

Everything here degrades gracefully: on a host without an NVIDIA GPU (or without
the container toolkit passthrough) the helpers return None rather than raising,
so the harness still runs CPU-only.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from .client import get as _get

try:  # nvidia-ml-py exposes the `pynvml` module
    import pynvml

    _HAS_NVML = True
except Exception:  # pragma: no cover - absence is a valid runtime state
    _HAS_NVML = False


def nvml_available() -> bool:
    if not _HAS_NVML:
        return False
    try:
        pynvml.nvmlInit()
        pynvml.nvmlShutdown()
        return True
    except Exception:
        return False


class VramSampler:
    """Context manager that polls used VRAM in a thread and records the peak (MiB).

    Usage:
        with VramSampler() as s:
            ... run inference ...
        peak = s.peak_mib  # float or None if no GPU
    """

    def __init__(self, index: int = 0, interval: float = 0.1) -> None:
        self.index = index
        self.interval = interval
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._enabled = _HAS_NVML

    def _poll(self) -> None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            peak = 0
            while not self._stop.is_set():
                used = pynvml.nvmlDeviceGetMemoryInfo(handle).used
                peak = max(peak, used)
                time.sleep(self.interval)
            self.peak_mib = peak / (1024 * 1024)
        except Exception:
            self.peak_mib = None
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def __enter__(self) -> "VramSampler":
        if self._enabled:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)


def _gpu_split_str(size: int | None, size_vram: int | None) -> str | None:
    """Human-readable GPU/CPU split from /api/ps byte counts."""
    if not size or size_vram is None:
        return None
    if size_vram >= size:
        return "100% GPU"
    if size_vram <= 0:
        return "100% CPU"
    pct = size_vram / size * 100
    return f"{pct:.0f}% GPU / {100 - pct:.0f}% CPU"


def model_placement(client: Any, model: str) -> str | None:
    """Where a currently-loaded model lives (GPU vs partially offloaded to CPU).

    Reads /api/ps via the Ollama client. Returns None if unavailable or the model
    is not currently resident.
    """
    try:
        resp = client.ps()
    except Exception:
        return None
    for m in _get(resp, "models", []) or []:
        name = _get(m, "model") or _get(m, "name")
        if name == model:
            return _gpu_split_str(_get(m, "size"), _get(m, "size_vram"))
    return None
