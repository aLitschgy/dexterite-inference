# SPDX-License-Identifier: AGPL-3.0-only
"""Pick the fastest available compute device, the CPU only as a last resort.

``DEXTERITE_DEVICE`` forces a choice: a PyTorch device (``cuda``, ``cuda:1``, ``xpu``, ``mps``,
``cpu``) for import and evaluation steps, and it also restricts ONNX Runtime to the matching
execution provider (``cpu`` keeps ONNX Runtime on the CPU).

The inference service needs no GPU: its runtime image ships the CPU build of ONNX Runtime, so
the guard selects the CPU there.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

# Best first. TensorRT is left out: it compiles engines at start-up, slow for one-off runs.
ONNX_PROVIDERS = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
)
_PROVIDER_FOR_DEVICE = {
    "cuda": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


def requested_device() -> str | None:
    value = os.environ.get("DEXTERITE_DEVICE", "").strip().lower()
    return value or None


def torch_device() -> str:
    """``cuda``, then ``xpu`` (Intel), then ``mps`` (Apple), then ``cpu``."""
    import torch

    forced = requested_device()
    if forced:
        return forced
    if torch.cuda.is_available():  # also true for ROCm builds
        device = "cuda"
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        device = "xpu"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    if device == "cpu":
        log.warning("No GPU found for PyTorch, running on the CPU")
    else:
        log.info("PyTorch device: %s", device)
    return device


def onnx_providers(available: list[str] | None = None) -> list[str]:
    """ONNX Runtime providers to try, best first, among those this build offers."""
    if available is None:
        import onnxruntime as ort

        available = ort.get_available_providers()
    providers = [p for p in ONNX_PROVIDERS if p in available]
    forced = requested_device()
    if forced:
        wanted = _PROVIDER_FOR_DEVICE.get(forced.split(":")[0])
        if wanted:
            providers = [p for p in providers if p in (wanted, "CPUExecutionProvider")]
    return providers or ["CPUExecutionProvider"]
