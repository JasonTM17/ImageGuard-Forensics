"""LivePortrait torch modules — vendored from KlingAIResearch/LivePortrait (MIT),
src/modules/{util,dense_motion,warping_network,spade_generator}.py at main
(commit fetched 2026-12-04). Only classes needed by warping_module +
spade_generator are kept, verbatim. Reason for vendoring: ONNX Runtime CUDA
GridSample supports 4-D only; LivePortrait's dense motion warps a 5-D feature
volume (1x32x16x64x64), so the fused warping_spade.onnx falls back to CPU
(~11.9 s/frame measured). PyTorch F.grid_sample handles 5-D on CUDA natively.

Torch modules are loaded lazily so the torch-free 4D-ONNX runtime
(``ort_4d_engine``) remains importable on Python 3.14 ``.venv`` without torch.
"""

from __future__ import annotations

from typing import Any

__all__ = ["DenseMotionNetwork", "SPADEDecoder", "WarpingNetwork"]

_LAZY = {
    "DenseMotionNetwork": (".dense_motion", "DenseMotionNetwork"),
    "SPADEDecoder": (".spade_generator", "SPADEDecoder"),
    "WarpingNetwork": (".warping_network", "WarpingNetwork"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0], __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals().keys(), *__all__})
