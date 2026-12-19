"""W6 (12/2026): HUD tag hiển thị EP thật — smoke test dây `_live_preview_tag`.

Gọi unbound method với fake self (chỉ cần các attr method dùng) để kiểm chứng
wiring end-to-end mà không dựng cả dialog Qt. Bằng chứng đo webcam 18/12/2026:
CPU gen ~461–655 ms vs CUDA ~35–61 ms → nhãn CPU phải LOUD, không được im lặng.
"""

from __future__ import annotations

import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog


class _FakeChk:
    def __init__(self, value: bool) -> None:
        self._value = value

    def isChecked(self) -> bool:
        return self._value


class _FakeSelf:
    """Đủ attr cho `_live_preview_tag`: chk_live_swap, _live_rt_engine_info,
    _live_neural_lock, _live_neural_meta."""

    def __init__(
        self,
        meta: dict,
        *,
        engine: str | None = "hyperswap",
        coercion: str = "fast_mode",
        swap_on: bool = True,
    ) -> None:
        self.chk_live_swap = _FakeChk(swap_on)
        self._live_rt_engine_info = (
            {"effective": engine, "coercion": coercion} if engine else {}
        )
        self._live_neural_lock = threading.Lock()
        self._live_neural_meta = meta


def _tag(fake: _FakeSelf) -> str:
    return LiveDemoStudioDialog._live_preview_tag(fake)  # type: ignore[arg-type]


def test_tag_shows_cuda_when_gpu_active() -> None:
    fake = _FakeSelf({
        "providers": {
            "hyperswap": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "arcface": ["CUDAExecutionProvider"],
        }
    })
    assert _tag(fake) == "FACE-SWAP LIVE · hyperswap fast · CUDA"


def test_tag_cpu_fallback_is_loud() -> None:
    fake = _FakeSelf(
        {"providers": {"hyperswap": ["CPUExecutionProvider"]}}, coercion=""
    )
    tag = _tag(fake)
    assert "CPU" in tag
    assert "CHẬM" in tag  # cảnh báo rõ, không im lặng như log warning


def test_tag_no_meta_no_guess() -> None:
    assert _tag(_FakeSelf({})) == "FACE-SWAP LIVE · hyperswap fast"


def test_tag_swap_off_is_raw_camera() -> None:
    assert _tag(_FakeSelf({}, swap_on=False)) == "RAW CAMERA"


def test_tag_tensorrt() -> None:
    fake = _FakeSelf(
        {"providers": {"hyperswap": ["TensorrtExecutionProvider", "CUDAExecutionProvider"]}},
        coercion="",
    )
    assert _tag(fake).endswith("· TensorRT")


def test_tag_no_engine_info() -> None:
    fake = _FakeSelf({}, engine=None)
    assert _tag(fake) == "FACE-SWAP LIVE"
