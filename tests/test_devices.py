# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import pytest

from dexterite_inference.devices import onnx_providers


def test_providers_best_first_cpu_last() -> None:
    available = ["CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"]
    assert onnx_providers(available) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert onnx_providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
    assert onnx_providers([]) == ["CPUExecutionProvider"]


def test_forced_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEXTERITE_DEVICE", "cpu")
    available = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert onnx_providers(available) == ["CPUExecutionProvider"]
