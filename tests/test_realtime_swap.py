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


# ---------------------------------------------------------------------------
# W1 (12/2026) — additive: cổng khung + tracker IoU + temporal + căn chỉnh có
# cổng, chạy hoàn toàn synthetic (monkeypatch generator, không cần model).
# ---------------------------------------------------------------------------


def _build_synth_swapper(pts: np.ndarray, bbox: tuple[int, int, int, int]):
    """Dựng RealtimeFaceSwapper bằng __new__ + fake detect (không cần model)."""
    import threading as _threading

    sw = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    sw._filter = mod.OneEuroLandmarkFilter()
    sw._mask_cache = None
    sw._frames_since_mask = 0
    sw._prev_pts = None
    sw.stats = RealtimeStats()
    sw._lock = _threading.Lock()
    sw._embedding = np.zeros((1, 512), np.float32)
    sw._mask_every = 4
    sw._jump_frac = 0.08
    sw.alignment_gate = True
    sw._tracker = mod.IouFaceTracker()
    sw._temporal = mod.TemporalSwapState(min_cutoff=1.4, beta=0.05)
    sw._prev_good_mat = None
    sw._reuse_streak = 0
    sw._prev_mask_full = None
    sw._prev_bbox = None
    sw._detect = lambda _f: (bbox, 0.95, np.asarray(pts, np.float32))  # type: ignore[method-assign]
    return sw


def _tpl_pts5(cx: float, cy: float, scale: float) -> np.ndarray:
    """5 mốc đúng tỉ lệ template arcface_128 → sai số tái chiếu ≈ 0."""
    from imageguard.evaluation.neural_swap import ARC128_DST

    tpl = ARC128_DST.astype(np.float64)
    return ((tpl - tpl.mean(axis=0)) * scale + np.array([cx, cy])).astype(np.float32)


def _stub_no_semantics(monkeypatch) -> None:
    """Cố định nhánh mặt nạ ngữ nghĩa để test xác định trên mọi môi trường.

    Máy có BiSeNet thật: khung đen tổng hợp cho mask gần rỗng → ``frame_gate``
    đo ``occlusion ≈ 1`` và từ chối khung TRƯỚC khi tới bước alignment, nên meta
    không có các khoá ``alignment_*``. Máy/worktree không có BiSeNet: mask rơi
    về mask model (đầy) → cổng cho qua. Hai môi trường cho hai hành vi khác
    nhau, vì vậy test phải cố định nhánh này. Assertion KHÔNG bị nới lỏng.
    """
    from imageguard.evaluation import neural_swap as ns

    monkeypatch.setattr(
        ns, "_parse_crop_semantics", lambda *_a, **_k: (None, None, None, None)
    )


def test_realtime_wiring_gate_tracker_temporal_alignment(monkeypatch) -> None:
    """Luồng realtime đầy đủ (generator fake): meta phải có đủ các khoá W1."""
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(frame, (160, 120), 70, (150, 160, 170), -1)
    pts = _tpl_pts5(160.0, 130.0, 0.9)
    bbox = (100, 60, 120, 130)
    sw = _build_synth_swapper(pts, bbox)

    out, meta = sw.swap(frame)
    assert out is not None and out.shape == frame.shape
    assert meta["face"] is True and meta["swapped"] is True
    # frame gate
    assert meta["gate_ok"] is True and meta["gate_reason"] == "no_mask"
    assert abs(meta["yaw_deg"]) < 15.0
    assert meta["occlusion_frac"] == 0.0
    # tracker id ổn định
    assert meta["face_id"] == 1
    # alignment có cổng: mốc đúng tỉ lệ → không fallback
    assert meta["alignment_fallback"] is False
    assert meta["alignment_error_px"] <= 3.0
    # temporal state được dùng qua từng khung
    assert len(meta["lab_stats"]) == 3 and len(meta["lab_stats"][0]) == 2
    assert isinstance(meta.get("maskf"), np.ndarray)

    # Khung 2: có mask khung trước → reason "ok", id không đổi.
    out2, meta2 = sw.swap(frame)
    assert out2 is not None
    assert meta2["gate_reason"] == "ok"
    assert meta2["face_id"] == 1
    assert "bbox_smooth" in meta2


def test_realtime_wiring_rejects_profile_frame(monkeypatch) -> None:
    """Khung quay ngang > 60° → trả (None, meta) kèm reason "yaw", không swap."""
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    profile = np.array(
        [
            [150.0, 100.0],
            [153.0, 100.5],
            [200.0, 128.0],
            [192.0, 155.0],
            [196.0, 155.0],
        ],
        np.float32,
    )
    sw = _build_synth_swapper(profile, (110, 50, 140, 140))
    out, meta = sw.swap(frame)
    assert out is None
    assert meta["face"] is True and meta["swapped"] is False
    assert meta["gate_ok"] is False and meta["gate_reason"] == "yaw"
    assert abs(meta["yaw_deg"]) > 60.0


def test_realtime_wiring_tracker_switches_id_on_far_face(monkeypatch) -> None:
    """Mặt nhảy thật sự (tâm xa > nửa cạnh mặt) → id mới trong meta."""
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    pts = _tpl_pts5(160.0, 130.0, 0.9)
    sw = _build_synth_swapper(pts, (100, 60, 120, 130))
    _out1, meta1 = sw.swap(frame)
    assert meta1["face_id"] == 1
    # mặt "nhảy" sang góc khác khung: bbox mới không giao bbox cũ
    sw._detect = lambda _f: (  # type: ignore[method-assign]
        (300, 10, 120, 130),
        0.95,
        _tpl_pts5(360.0, 80.0, 0.9),
    )
    _out2, meta2 = sw.swap(frame)
    assert meta2["face_id"] != meta1["face_id"]


def test_realtime_wiring_alignment_fallback_reuses_prev_matrix(monkeypatch) -> None:
    """Mốc méo đột ngột (sai số > 3px) → tái dùng ma trận tốt khung trước."""
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    pts = _tpl_pts5(160.0, 130.0, 0.9)
    sw = _build_synth_swapper(pts, (100, 60, 120, 130))
    _out1, meta1 = sw.swap(frame)
    assert meta1["alignment_fallback"] is False
    prev_mat = sw._prev_good_mat
    assert prev_mat is not None
    # khung kế: mốc bị giãn trục y (không phải similarity) → vượt cổng 3px
    bad = pts.astype(np.float32).copy()
    bad[:, 1] *= 1.6
    sw._detect = lambda _f: ((100, 60, 120, 130), 0.95, bad)  # type: ignore[method-assign]
    _out2, meta2 = sw.swap(frame)
    assert meta2["alignment_fallback"] is True
    assert meta2["alignment_used_prev"] is True
    assert meta2["alignment_error_px"] > 3.0


def test_realtime_reset_clears_w1_state(monkeypatch) -> None:
    """reset() phải xoá sạch tracker/temporal/matrix/mask của W1."""
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw.swap(frame)
    assert sw._prev_good_mat is not None
    assert sw._prev_mask_full is not None
    # gán tracker thành trạng thái có sẵn rồi reset
    sw._tracker.update((500, 500, 80, 80))
    sw.reset()
    assert sw._prev_good_mat is None
    assert sw._prev_mask_full is None
    assert sw._prev_bbox is None
    assert sw._tracker.update((100, 100, 80, 80)) == 1  # đếm lại từ 1


def test_realtime_passes_ema_color_stats_into_blend(monkeypatch) -> None:
    """W3-S1: thống kê màu đã EMA phải THẬT SỰ đi vào bước chuyển màu.

    Trước khi sửa, ``lab_stats`` chỉ nằm trong meta còn ``_match_pure_skin_lab``
    tự tính lại thống kê từ khung hiện tại, nên EMA không có tác dụng lên ảnh
    đầu ra. Test này bắt đúng lỗi đó: spy trên hàm chuyển màu và khẳng định
    ``target_stats`` chính là giá trị EMA đã báo trong meta.
    """
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    real_fn = mod._match_pure_skin_lab
    captured: dict = {}

    def _spy(face_bgr, target_bgr, pure_skin, fallback_mask_u8, alpha=0.72, target_stats=None):
        captured["target_stats"] = target_stats
        return real_fn(
            face_bgr, target_bgr, pure_skin, fallback_mask_u8,
            alpha=alpha, target_stats=target_stats,
        )

    monkeypatch.setattr(mod, "_match_pure_skin_lab", _spy)
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(frame, (160, 120), 70, (150, 160, 170), -1)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    _out, meta = sw.swap(frame)
    assert captured.get("target_stats") is not None, "EMA colour stats không tới được blend"
    assert np.asarray(captured["target_stats"]).shape == (3, 2)
    np.testing.assert_allclose(
        np.asarray(captured["target_stats"], dtype=np.float64),
        np.asarray(meta["lab_stats"], dtype=np.float64),
        atol=0.01,
    )


def test_match_pure_skin_lab_rejects_bad_target_stats() -> None:
    """``target_stats`` sai shape/NaN phải bị bỏ qua, không phá bước chuyển màu."""
    from imageguard.evaluation.neural_swap import _match_pure_skin_lab

    rng = np.random.default_rng(7)
    face = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    target = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    mask[16:48, 16:48] = 255
    base = _match_pure_skin_lab(face, target, None, mask, alpha=0.8)
    for bad in (np.zeros((3, 3)), np.full((3, 2), np.nan), np.array([[1.0, -2.0]] * 3)):
        got = _match_pure_skin_lab(face, target, None, mask, alpha=0.8, target_stats=bad)
        np.testing.assert_array_equal(got, base)


def test_alignment_reuse_streak_is_capped(monkeypatch) -> None:
    """W4: không tái dùng ma trận cũ vô hạn — hết lượt phải fit lại và gắn cờ.

    Nếu không cap, một ma trận cũ có thể bị áp lên mặt đã dịch/quay mãi mãi,
    tạo crop sai mà trông vẫn hợp lý.
    """
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    pts = _tpl_pts5(160.0, 130.0, 0.9)
    sw = _build_synth_swapper(pts, (100, 60, 120, 130))
    _o, m0 = sw.swap(frame)
    assert m0["alignment_fallback"] is False
    assert sw._prev_good_mat is not None

    bad = pts.astype(np.float32).copy()
    bad[:, 1] *= 1.6  # không phải similarity → vượt cổng 3 px
    sw._detect = lambda _f: ((100, 60, 120, 130), 0.95, bad)  # type: ignore[method-assign]

    seen = []
    for _ in range(mod.MAX_REUSE_STREAK + 2):
        _o, mi = sw.swap(frame)
        seen.append((mi.get("alignment_used_prev"), mi.get("alignment_reuse_exhausted")))

    # MAX_REUSE_STREAK lần đầu còn được reuse
    for i in range(mod.MAX_REUSE_STREAK):
        assert seen[i][0] is True, (i, seen)
    # ngay sau đó: ngừng reuse, fit lại, gắn cờ exhausted
    assert seen[mod.MAX_REUSE_STREAK][0] is False
    assert seen[mod.MAX_REUSE_STREAK][1] is True


def test_fast_alpha_composite_preserves_outside_roi_and_rim() -> None:
    """Đường nhanh ``use_laplacian=False`` (cv2.blendLinear) giữ nền bit-identical và giữ rim kính."""
    rng = np.random.default_rng(13)
    frame = rng.integers(20, 200, (360, 480, 3), dtype=np.uint8)
    face = np.full((128, 128, 3), 240, dtype=np.uint8)
    mat = np.array([[1.0, 0.0, -176.0], [0.0, 1.0, -116.0]], dtype=np.float32)
    mask = np.zeros((128, 128), dtype=np.float32)
    cv2.circle(mask, (64, 64), 48, 1.0, -1)
    rim = np.zeros((128, 128), dtype=np.float32)
    rim[56:72, 56:72] = 1.0

    out_fast, m_fast = RealtimeFaceSwapper._composite(
        frame, face, mat, (176, 116, 128, 128), mask, rim_mask=rim, use_laplacian=False
    )
    assert out_fast.shape == frame.shape
    assert m_fast.shape == frame.shape[:2]
    # Ngoài ROI: giữ nguyên từng bit
    np.testing.assert_array_equal(out_fast[:40, :40], frame[:40, :40])
    # Tâm rim (176+64, 116+64) = (240, 180) phải được giữ gần frame gốc thay vì bị phủ 240
    rim_diff = float(
        np.mean(np.abs(out_fast[176:184, 236:244].astype(np.float32) - frame[176:184, 236:244].astype(np.float32)))
    )
    non_rim_diff = float(
        np.mean(np.abs(out_fast[145:155, 236:244].astype(np.float32) - face[29:39, 60:68].astype(np.float32)))
    )
    assert rim_diff < 15.0
    assert non_rim_diff < 15.0


def test_async_realtime_swapper_latest_drop_and_flush() -> None:
    """``AsyncRealtimeSwapper`` giữ khung mới nhất, drop khung tồn, ``flush`` chờ khung đang chạy."""
    import threading
    import time

    started = threading.Event()
    release = threading.Event()

    class _DummySwapper:
        def __init__(self) -> None:
            self.stats = RealtimeStats()
            self.seen: list[int] = []

        def swap(self, frame_bgr: np.ndarray):
            tag = int(frame_bgr[0, 0, 0])
            self.seen.append(tag)
            if tag == 1:
                started.set()
                release.wait(timeout=2.0)
            self.stats.record(10.0)
            return frame_bgr.copy(), {"tag": tag, "swapped": True}

    dummy = _DummySwapper()
    with mod.AsyncRealtimeSwapper(dummy) as async_sw:  # type: ignore[arg-type]
        async_sw.submit(np.full((8, 8, 3), 1, np.uint8))
        assert started.wait(timeout=2.0)
        # Gửi 2, 3, 4 khi worker đang bận xử lý 1 → 2 và 3 phải bị drop, chỉ giữ 4
        async_sw.submit(np.full((8, 8, 3), 2, np.uint8))
        async_sw.submit(np.full((8, 8, 3), 3, np.uint8))
        async_sw.submit(np.full((8, 8, 3), 4, np.uint8))
        release.set()
        out, meta = async_sw.flush(timeout=2.0)
        assert out is not None and int(out[0, 0, 0]) == 4
        assert meta["tag"] == 4
        st = async_sw.stats
        assert st["processed"] == 2
        assert st["dropped"] == 2
        assert dummy.seen == [1, 4]
        latest_f, latest_m = async_sw.latest()
        assert latest_f is not None and latest_m["tag"] == 4
        # Đảm bảo worker kết thúc sạch
        time.sleep(0.01)
