"""RealtimeFaceSwapper (``evaluation.realtime_swap``) — 03/12.

Pipeline đầy đủ ~5,4 s/frame (InSwapper boost 2) hay ~1,5 s (HyperSwap) trên
CPU 720p; module này ~0,5 s (~2 fps) nhờ HyperSwap-256 + cache mask ngữ nghĩa
+ bỏ TPS/2DFAN/micrograin (đo cho thấy các bước đó KHÔNG giúp khớp nguồn).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation import realtime_swap as mod
from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper, RealtimeStats

REPO = Path(__file__).resolve().parents[1]
_MODELS = (REPO / "models/hyperswap_1a_256.onnx").is_file() and (
    REPO / "models/w600k_r50.onnx"
).is_file()
_ASSETS = (REPO / "data/camera_demo/dev0/camera_orig_f00.png").is_file() and (
    REPO / "data/deepfake-coc-pilot/case-04.png"
).is_file()


def test_stats_records_and_fps() -> None:
    st = RealtimeStats()
    assert st.fps == 0.0
    for _ in range(30):
        st.record(500.0)
    assert st.swaps == 30
    assert st.avg_swap_ms == pytest.approx(500.0)
    assert st.fps == pytest.approx(2.0)
    st.record(1000.0)
    assert len(st.times) == 30  # cửa sổ trượt


def test_missing_model_raises(monkeypatch) -> None:
    monkeypatch.setattr(mod, "hyperswap_available", lambda: False)
    with pytest.raises(ValueError, match="download_neural_swap"):
        RealtimeFaceSwapper(np.zeros((64, 64, 3), np.uint8))


def test_detect_downscales_and_restores_coordinates(monkeypatch) -> None:
    """YuNet chạy trên frame 640px; bbox/mốc phải scale về toạ độ ảnh gốc."""
    big = np.zeros((1080, 1920, 3), np.uint8)

    class _FakeDet:
        def __call__(self, img, max_side=1280):
            assert max(img.shape[:2]) <= 640
            return (10, 20, 100, 120), 0.9, np.array([[20.0, 30.0]] * 5)

    monkeypatch.setattr(mod, "detect_primary_face_details", _FakeDet())
    bbox, _conf, pts = RealtimeFaceSwapper._detect(big)
    s = 640 / 1920
    assert bbox[0] == pytest.approx(10 / s, abs=1)
    assert bbox[2] == pytest.approx(100 / s, abs=1)
    assert pts[0][0] == pytest.approx(20 / s, abs=1)


def test_no_face_returns_none_not_raise() -> None:
    sw = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    sw._filter = mod.OneEuroLandmarkFilter()
    sw._mask_cache = None
    sw._frames_since_mask = 0
    sw._prev_pts = None
    sw.stats = RealtimeStats()
    sw._lock = __import__("threading").Lock()
    sw._embedding = np.zeros((1, 512), np.float32)
    sw._mask_every = 4
    sw._jump_frac = 0.08
    sw._detect = lambda _f: None  # type: ignore[method-assign]
    out, meta = sw.swap(np.zeros((64, 64, 3), np.uint8))
    assert out is None and meta["face"] is False


@pytest.mark.skipif(
    not (_MODELS and _ASSETS), reason="models / live capture not installed"
)
def test_realtime_is_fast_and_keeps_identity() -> None:
    """Model thật: < 1,2 s/frame (so với 5,4 s), cos_src >= 0,60, nền gần như không đổi."""
    import time

    donor = cv2.imread(str(REPO / "data/deepfake-coc-pilot/case-04.png"))
    orig = cv2.imread(str(REPO / "data/camera_demo/dev0/camera_orig_f00.png"))
    rt = RealtimeFaceSwapper(donor)
    rt.swap(orig)  # warm-up
    ts = []
    out = None
    for _ in range(4):
        t = time.perf_counter()
        out, meta = rt.swap(orig)
        ts.append((time.perf_counter() - t) * 1000)
    assert out is not None and meta["face"] is True
    assert float(np.median(ts)) < 1200.0, f"realtime quá chậm {np.median(ts):.0f} ms"
    from imageguard.evaluation.swap_goals import measure_identity

    m = measure_identity(out, donor, orig)
    assert m["cos_src"] is not None and m["cos_src"] > 0.60
    d = np.abs(orig.astype(np.int16) - out.astype(np.int16)).mean(axis=2)
    # chỉ vùng mặt đổi: < 25% khung hình thay đổi
    assert float((d > 4).mean()) < 0.25


@pytest.mark.skipif(
    not (_MODELS and _ASSETS)
    or not (REPO / "data/captures/camera_dev0_20261124T133733Z_bd08a084.png").is_file(),
    reason="models / dev0 capture not installed",
)
def test_realtime_returns_maskf_and_preserves_glasses_rim() -> None:
    """RealtimeFaceSwapper phải trả maskf đúng cỡ khung + giữ vành kính trên dev0."""
    donor = cv2.imread(str(REPO / "data/deepfake-coc-pilot/case-04.png"))
    dev0 = cv2.imread(
        str(REPO / "data/captures/camera_dev0_20261124T133733Z_bd08a084.png")
    )
    rt = RealtimeFaceSwapper(donor)
    out, meta = rt.swap(dev0)
    assert out is not None and meta["face"] is True
    assert isinstance(meta.get("maskf"), np.ndarray)
    assert meta["maskf"].shape == dev0.shape[:2]
    assert meta.get("glasses_rim") is True
