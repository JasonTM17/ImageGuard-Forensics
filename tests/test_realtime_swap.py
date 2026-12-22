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


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("planar", [True, False])
def test_hyperswap_exact_pixels_on_strided_crop(monkeypatch, dtype, planar) -> None:
    from types import SimpleNamespace

    from imageguard.evaluation import neural_swap as ns

    pixels = np.arange(16 * 32 * 3, dtype=np.uint8).reshape(16, 32, 3)
    crop = pixels.astype(dtype)[:, ::-1]
    if dtype == np.float32:
        crop += 0.25
    rgb = (crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="target")])

    def infer(_session, feed):
        assert feed["target"].flags.c_contiguous
        np.testing.assert_array_equal(feed["target"], rgb.transpose(2, 0, 1)[None])
        out = (rgb * 1.3).transpose(2, 0, 1) if planar else rgb * 1.3
        return [out[None], rgb[None, None, :, :, 0]]

    monkeypatch.setattr(ns, "_session_run", infer)
    face, mask = ns._run_hyperswap(session, np.zeros(512), crop)
    expected = (np.clip(rgb * 1.3 * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    np.testing.assert_array_equal(face, expected[:, :, ::-1])
    np.testing.assert_array_equal(mask, np.clip(rgb[:, :, 0], 0.0, 1.0))
    assert face.flags.c_contiguous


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


@pytest.mark.parametrize(
    "enabled,prefer,restore,local,skip",
    [(True, True, False, False, True), (False, True, False, False, False),
     (True, False, False, False, False), (True, True, True, False, False),
     (True, True, True, True, True)],
)
def test_live_skips_unused_donor_extras(monkeypatch, enabled, prefer, restore, local, skip):
    from imageguard.evaluation import neural_swap as ns

    monkeypatch.setenv("IMAGEGUARD_LIVE_EMBEDDING_ONLY", str(int(enabled)))
    monkeypatch.setattr(mod, "hyperswap_available", lambda: True)
    monkeypatch.setattr(ns, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(ns, "_arcface_session", lambda: None)
    monkeypatch.setattr(ns, "_hyper_session", lambda: None)
    monkeypatch.setattr(ns, "detect_primary_face_details", lambda _: (None, 1, ns.ARC_DST))
    monkeypatch.setattr(ns, "_embedding_from_aligned", lambda _: np.float32([3, 4]))
    monkeypatch.setattr(ns, "bisenet_available", lambda: True)
    calls = []

    def classify(crop):
        calls.append(crop.shape)
        return np.full((512, 512), 6, np.uint8)

    monkeypatch.setattr(ns, "predict_bisenet_classes", classify)
    image = np.full((144, 144, 3), 90, np.uint8)
    sw = RealtimeFaceSwapper(
        image, prefer_model_mask=prefer, restore=restore, live_detail_restore=local,
    )
    assert calls == ([] if skip else [(256, 256, 3)])
    full = ns.NeuralFaceSwapper(model="hyperswap").prepare_source(image)
    assert full["source_wears_glasses"] and full["source_crop_256"].shape == (256, 256, 3)
    np.testing.assert_array_equal(sw._embedding, full["embedding"])
    assert len(calls) == (1 if skip else 2)
    if skip:
        # An unusable model mask must still trigger parsing on the live image.
        camera = np.full((256, 256, 3), 150, np.uint8)
        rim = np.ones((256, 256), np.float32)
        seen = []

        def parse(frame, **kwargs):
            seen.append(frame)
            return rim, None, None, rim

        monkeypatch.setattr(ns, "_parse_crop_semantics", parse)
        result = sw._blend_mask(camera, np.zeros_like(rim), 256, jumped=False)
        assert len(seen) == 1 and seen[0] is camera
        assert result[3] is rim
    sw.close()
    monkeypatch.setattr(ns, "detect_primary_face_details", lambda _: None)
    with pytest.raises(ValueError, match="ảnh nguồn"):
        RealtimeFaceSwapper(image, prefer_model_mask=prefer, restore=restore)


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


def test_crop_only_skips_pixel_blend_and_keeps_mask_history(monkeypatch) -> None:
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            np.full_like(aligned, 150),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    frame = np.full((360, 480, 3), 60, np.uint8)
    pts = _tpl_pts5(240.0, 185.0, 1.25)
    bbox = (150, 90, 180, 195)
    full = _build_synth_swapper(pts, bbox)
    for _ in range(2):
        full_out, full_meta = full.swap(frame)
        assert full_out is not None and full_out.shape == frame.shape

    def unexpected_blend(*_args, **_kwargs):
        pytest.fail("A clean crop must not also composite the full frame")

    monkeypatch.setattr(mod, "laplacian_pyramid_blend", unexpected_blend)
    cropped = _build_synth_swapper(pts, bbox)
    for _ in range(2):
        crop, meta = cropped.swap(frame, crop_only=True)
        assert crop is meta["face_crop"] and crop.shape == (256, 256, 3)
        assert meta["crop_only"] is True
        np.testing.assert_array_equal(
            meta["motion_ref"], np.full((128, 128), 60, np.uint8)
        )

    assert "motion_ref" not in full_meta
    for key in ("face_id", "gate_reason", "occlusion_frac", "landmarks"):
        assert meta[key] == full_meta[key]
    np.testing.assert_array_equal(meta["maskf"], full_meta["maskf"])
    np.testing.assert_array_equal(cropped._prev_mask_full, full._prev_mask_full)
    np.testing.assert_array_equal(crop, full_meta["face_crop"])
    assert cropped.stats.swaps == full.stats.swaps == 2

    monkeypatch.setattr(mod, "_warp_crop_roi_bounds", lambda *_args: None)
    outside, meta = cropped.swap(frame, crop_only=True)
    assert outside is None and meta["gate_reason"] == "outside_frame"
    assert cropped._prev_mask_full is None


@pytest.mark.parametrize("center,angle,scale,width", [
    ((313, 238), 14, 1.4, 194),
    ((34, 39), -24, 2.1, 287),
    ((593, 461), 47, 1.8, 301),
    ((278, 203), -4, 0.7, 126),
])
def test_compact_gate_samples_same_mask_as_full_projection(center, angle, scale, width):
    frame = np.zeros((480, 640, 3), np.uint8)
    crop = np.zeros((256, 256, 3), np.uint8)
    mask = np.random.default_rng(17).random((256, 256), dtype=np.float32)
    inv = cv2.getRotationMatrix2D((128, 128), angle, scale)
    inv[:, 2] += np.array(center) - 128
    x, y = center[0] - width // 2, center[1] - width // 2
    args = frame, crop, cv2.invertAffineTransform(inv), (x, y, width, width + 10), mask
    _, full = RealtimeFaceSwapper._composite(*args, crop_only=True)
    actual, compact = RealtimeFaceSwapper._composite(*args, crop_only=True, compact_gate=True)
    assert actual is crop and isinstance(compact, mod._ProjectedGateMask)
    padded = cv2.copyMakeBorder(full, 500, 500, 500, 500, cv2.BORDER_CONSTANT)
    for w, h in ((width, width + 10), (width + 53, width + 37), (117, 111)):
        ref = padded[y + 500:y + 500 + h, x + 500:x + 500 + w]
        sub = compact.sample(x, y, w, h)
        np.testing.assert_allclose(sub, ref, atol=2e-6, rtol=0)
        np.testing.assert_array_equal(sub > 0.5, ref > 0.5)
    assert not compact.sample(-401, -310, 100, 120).any()


def test_compact_gate_skips_full_mask_and_resets_history(monkeypatch):
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(mod, "_run_hyperswap", lambda _s, _e, aligned: (
        np.full_like(aligned, 150), np.ones(aligned.shape[:2], np.float32),
    ))
    frame = np.full((360, 480, 3), 60, np.uint8)
    pts = _tpl_pts5(240.0, 185.0, 1.25)
    baseline, compact = (_build_synth_swapper(pts, (150, 90, 180, 195)) for _ in range(2))
    compact._compact_gate = True
    for width in (180, 186, 167):
        detection = ((150, 90, width, width + 15), 0.95, pts)
        before, ref = baseline.swap(frame, crop_only=True, face_detection=detection)
        after, actual = compact.swap(frame, crop_only=True, face_detection=detection)
        np.testing.assert_array_equal(after, before)
        assert actual["gate_reason"] == ref["gate_reason"]
        assert actual["occlusion_frac"] == ref["occlusion_frac"]
        assert actual["maskf"] is None and ref["maskf"].shape == frame.shape[:2]
        assert isinstance(compact._prev_mask_full, mod._ProjectedGateMask)
    compact._detect = lambda _: None
    assert compact.swap(frame, crop_only=True)[0] is None
    assert compact._prev_mask_full is None and compact._prev_bbox is None


@pytest.mark.parametrize("pipeline,sharpen,expected", [("v2", "1", 2), ("v2", "0", 2), ("v1", "1", 3)])
def test_live_crop_lab_round_trips(monkeypatch, pipeline, sharpen, expected):
    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", pipeline)
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHARPEN", sharpen)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    rng = np.random.default_rng(2150)
    camera = rng.integers(60, 190, (240, 320, 3), dtype=np.uint8)
    generated = rng.integers(75, 160, (256, 256, 3), dtype=np.uint8)
    original = generated.copy()
    monkeypatch.setattr(
        mod, "_run_hyperswap", lambda *_: (generated, np.ones(generated.shape[:2], np.float32)),
    )
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    conversions = []
    convert = cv2.cvtColor

    def count(image, code, *args, **kwargs):
        if code == cv2.COLOR_LAB2BGR:
            conversions.append(code)
        return convert(image, code, *args, **kwargs)

    monkeypatch.setattr(cv2, "cvtColor", count)
    crop, meta = sw.swap(camera, crop_only=True)
    assert meta["swapped"] and crop.shape == generated.shape
    np.testing.assert_array_equal(generated, original)
    assert len(conversions) == expected


@pytest.mark.parametrize("region", ["empty", "small", "flat", "textured"])
def test_shared_lab_preserves_detail_and_leaves_inputs_untouched(region):
    y, x = np.indices((128, 128))
    level = np.full_like(x, 135) if region == "flat" else 95 + x // 3 + (x + y) % 7
    face = np.stack([level - 16, level, level + 25], axis=2).astype(np.uint8)
    camera = np.flip(face, axis=1).copy()
    target = cv2.cvtColor(camera, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = np.ones(x.shape, np.float32)
    if region in ("small", "empty"):
        mask.fill(0)
        if region == "small":
            mask[60:66, 60:66] = 1
    inputs = (face, camera, target, mask)
    originals = [arr.copy() for arr in inputs]
    shaded = mod._match_local_shading(face, camera, mask, strength=0.60, target_lab=target)
    reference = mod._sharpen_live_crop(shaded, target, mask)
    result = mod._shade_and_sharpen_live_crop(*inputs)
    for src, original in zip(inputs, originals, strict=True):
        np.testing.assert_array_equal(src, original)
    if region != "textured":
        np.testing.assert_array_equal(result, reference)
    else:
        err = cv2.absdiff(reference, result)
        assert err.mean(axis=(0, 1)).max() <= 1.0 and np.percentile(err, 99) <= 3
        sharp = cv2.Laplacian(result, cv2.CV_32F).std()
        assert sharp == pytest.approx(cv2.Laplacian(reference, cv2.CV_32F).std(), rel=0.10)


def test_live_crop_does_not_bake_in_inference_frame_glasses_glare(monkeypatch) -> None:
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod, "_run_hyperswap",
        lambda _s, _e, aligned: (np.full_like(aligned, 100), None),
    )
    for method in ("_match_pure_skin_lab", "_match_local_shading"):
        monkeypatch.setattr(mod, method, lambda face, *_a, **_kw: face)
    aligned = np.full((256, 256, 3), 70, np.uint8)
    aligned[81:87, 78:114] = 235
    mat = np.array([[1.0, 0.0, -110.0], [0.0, 1.0, -52.0]], np.float32)
    monkeypatch.setattr(
        mod, "align_face_gated",
        lambda *_a, **_kw: (aligned, mat, {"alignment_fallback": False}),
    )
    frame = np.full((360, 480, 3), 70, np.uint8)
    pts = _tpl_pts5(240.0, 185.0, 1.25)
    sw = _build_synth_swapper(pts, (150, 90, 180, 195))
    mask = np.ones(aligned.shape[:2], np.float32)
    lens = np.zeros_like(mask)
    lens[70:99, 69:127] = 1.0
    monkeypatch.setattr(sw, "_blend_mask", lambda *_a, **_kw: (mask, None, lens, None))

    _, fixed = sw.swap(frame, crop_only=True)
    _, full = sw.swap(frame)

    np.testing.assert_array_equal(fixed["face_crop"][84, 93], (100, 100, 100))
    assert int(full["face_crop"][84, 93, 0]) > 160


def test_live_crop_alignment_filter_uses_actual_worker_interval(monkeypatch) -> None:
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod, "_run_hyperswap",
        lambda _s, _e, aligned: (aligned, np.ones(aligned.shape[:2], np.float32)),
    )
    clock = [10.0]
    monkeypatch.setattr(mod.time, "perf_counter", lambda: clock[0])
    pts = _tpl_pts5(240.0, 185.0, 1.25)
    moved = pts + (12, 0)
    frame = np.full((360, 480, 3), 70, np.uint8)
    bounds = (150, 90, 180, 195)
    full = _build_synth_swapper(pts, bounds)
    live = _build_synth_swapper(pts, bounds)
    full.swap(frame)
    live.swap(frame, crop_only=True)

    clock[0] += 0.14
    full._detect = live._detect = lambda _frame: (bounds, 0.95, moved)
    _, full_meta = full.swap(frame)
    _, live_meta = live.swap(frame, crop_only=True)

    def error(meta):
        return float(np.linalg.norm(np.asarray(meta["landmarks"]) - moved, axis=1).mean())

    assert error(live_meta) < 0.7 * error(full_meta)


def test_facedancer_live_reuses_matching_camera_detection_and_preserves_lenses(
    monkeypatch,
) -> None:
    pts = _tpl_pts5(240.0, 185.0, 1.25)
    bounds = (150, 90, 180, 195)
    sw = _build_synth_swapper(pts, bounds)
    sw._model = "facedancer"
    det = (bounds, 0.95, pts)
    detection_calls = []

    def detect(frame):
        detection_calls.append(frame)
        return det

    sw._detect = detect
    monkeypatch.setattr(mod, "_facedancer_session", lambda: None)
    monkeypatch.setattr(mod, "_run_facedancer", lambda _s, _e, aligned: aligned.copy())
    monkeypatch.setattr(sw, "_fit_current_crop", lambda *_: (None, None, None, None))
    matte = np.ones((256, 256), np.float32)
    lens = np.zeros_like(matte)
    rim = np.zeros_like(matte)
    rim[84:89, 58:104] = 1.0
    lens[88:110, 60:102] = 1.0
    monkeypatch.setattr(sw, "_blend_mask", lambda *_a, **_kw: (matte, None, lens, rim))
    frame = np.full((360, 480, 3), 85, np.uint8)
    mesh = np.zeros((478, 2), np.float32)

    crop, meta = sw.swap(frame, crop_only=True, mesh_landmarks=mesh, face_detection=det)
    assert crop is not None
    assert not detection_calls
    # Thin glasses rim is preserved without erasing the inner eye/lens region.
    assert meta["crop_rim"][86, 80] == 1.0
    assert meta["crop_rim"][98, 80] == 0.0

    sw.reset()
    _, full_meta = sw.swap(frame, mesh_landmarks=mesh, face_detection=det)
    assert len(detection_calls) == 1
    np.testing.assert_array_equal(full_meta["crop_rim"], rim)


def test_live_tone_rejects_colour_speckle_but_keeps_contours_and_mask():
    rng = np.random.default_rng(643)
    target = np.full((96, 128, 3), (140, 136, 143), np.float32)
    target[:, 58:66] = (60, 121, 125)
    mask = np.ones(target.shape[:2], np.float32)
    mask[:10] = 0
    outputs = []
    for _ in range(2):
        lab = target + rng.normal(0, (4, 3, 3), target.shape).astype(np.float32)
        original = lab.copy()
        assert mod._sharpen_live_lab(lab, target, mask)
        np.testing.assert_array_equal(lab[:10], original[:10])
        np.testing.assert_array_equal(lab[:, 57:59, 1:], original[:, 57:59, 1:])
        assert lab[16:, 57, 0].mean() - lab[16:, 58, 0].mean() >= 78
        outputs.append(lab[16:, 8:47])
    variation = np.std(outputs[0] - outputs[1], axis=(0, 1))
    assert variation[0] < 4.0
    assert max(variation[1:]) < 3.0


def test_live_noise_flat_skin_rejects_sensor_grain_without_softening_rim() -> None:
    rng = np.random.default_rng(73)
    # Two independent sensor exposures of a motionless face.
    base = np.full((128, 128), 130, np.float32)
    base[:, 59:66] = 55
    soft = cv2.GaussianBlur(base, (5, 5), 1.0)
    mask = np.ones_like(base)
    mask[:10] = 0
    results = []
    for _ in range(2):
        lab = np.dstack([soft, base, base])
        target = lab.copy()
        target[..., 0] += rng.normal(0, 6, size=base.shape)
        assert mod._sharpen_live_lab(lab, target, mask)
        np.testing.assert_array_equal(lab[:10, :, 0], soft[:10])
        np.testing.assert_array_equal(lab[..., 1], base)
        assert np.mean(lab[15:, 57, 0] - lab[15:, 60, 0]) > (soft[0, 57] - soft[0, 60]) * 1.05
        results.append(lab[15:, :45, 0])
    assert np.std(results[0] - results[1]) < 0.6


def test_sharpen_live_lab_boosts_clean_microtexture_instead_of_blurring() -> None:
    # Build a clean mid-frequency skin pore / lip-line texture with low edge span
    # (span < 3.5) and low pixel speckle — the old `-0.28` term blurred this!
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    wave = 2.4 * np.sin(2.0 * np.pi * xx / 7.5) * np.cos(2.0 * np.pi * yy / 7.5)
    base_l = 132.0 + wave
    lab = np.dstack([base_l, np.full_like(base_l, 134.0), np.full_like(base_l, 146.0)])
    target = lab.copy()
    mask = np.ones_like(base_l)
    assert mod._sharpen_live_lab(lab, target, mask)
    before_std = float(np.std(base_l[16:-16, 16:-16]))
    after_std = float(np.std(lab[16:-16, 16:-16, 0]))
    assert after_std > before_std * 1.12


def test_donor_eye_detail_precompute_and_apply_crop() -> None:
    from imageguard.evaluation import eye_detail

    hp = np.zeros((256, 256), dtype=np.float32)
    hp[95:118, 82:108] = 6.0
    crop = np.full((256, 256, 3), 120, dtype=np.uint8)
    out = eye_detail.apply_donor_eye_detail_crop(crop, hp, strength=0.42)
    assert out.shape == crop.shape and out.dtype == np.uint8
    assert int(out[105, 95, 0]) > int(crop[105, 95, 0])
    assert int(out[200, 200, 0]) == int(crop[200, 200, 0])
    assert eye_detail.prepare_donor_eye_detail(np.zeros((32, 32, 3), np.uint8)) is None


def test_realtime_swapper_precomputes_donor_eye_detail_with_valid_template(monkeypatch) -> None:
    fake_hp = np.full((256, 256), 1.5, dtype=np.float32)
    seen: list[tuple[tuple[int, ...], int]] = []

    class _FakeBase:
        def __init__(self, **_kw):
            pass

        def source_identity(self, _src):
            return np.zeros((1, 512), dtype=np.float32), None

        def prepare_source(self, _src):
            return {"embedding": np.zeros((1, 512), dtype=np.float32)}

    def _spy_prepare(_src, tpl=None, size=256, **_kw):
        seen.append((tuple(np.asarray(tpl).shape), int(size)))
        return fake_hp

    monkeypatch.setattr(mod, "hyperswap_available", lambda: True)
    monkeypatch.setattr(mod, "NeuralFaceSwapper", _FakeBase)
    monkeypatch.setattr(mod, "prepare_donor_eye_detail", _spy_prepare)
    src = np.full((128, 128, 3), 120, dtype=np.uint8)
    sw = mod.RealtimeFaceSwapper(src, model="hyperswap", neutralize_donor=False, prefer_model_mask=True)
    assert sw._donor_eye_detail is fake_hp
    assert seen == [((5, 2), 256)]


@pytest.mark.parametrize("angle,scale", [(-17, 1.15), (17, 0.85)])
def test_anchor_basis_follows_roll_and_scale_without_lag(angle, scale):
    sw = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    points = np.float32([[80, 88], [180, 88], [137, 125], [94, 163], [166, 163]])
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263, 1, 61, 291]] = points[[0, 0, 1, 1, 2, 3, 4]]
    anchors = points + np.float32([[2, 5], [-2, 6], [1, 8], [4, -6], [-4, -6]])
    sw._steady_crop_points(anchors, mesh, 0)
    transform = cv2.getRotationMatrix2D((130, 110), angle, scale)
    transform[:, 2] += (14, -2)
    moved = cv2.transform(anchors[None], transform)[0]
    current = cv2.transform(mesh[None], transform)[0]
    result = sw._steady_crop_points(moved, current, 1 / 15)
    np.testing.assert_allclose(result, moved, atol=0.01)
    # A large local change (e.g. opening the mouth) must release immediately.
    moved[3:, 1] += 16
    result = sw._steady_crop_points(moved, current, 1 / 15)
    np.testing.assert_allclose(result, moved, atol=0.01)


def test_anchor_basis_damps_alternating_detector_jitter_at_live_cadence():
    sw = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    points = np.float32([[80, 88], [180, 88], [137, 125], [94, 163], [166, 163]])
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263, 1, 61, 291]] = points[[0, 0, 1, 1, 2, 3, 4]]
    sw._steady_crop_points(points, mesh, 0)
    results = [
        sw._steady_crop_points(points + np.float32([dx, 0]), mesh, 1 / 15)
        for dx in (1.4, -1.4) * 15
    ]
    assert np.std(np.asarray(results)[:, 2, 0]) < 0.10
    np.testing.assert_allclose(sw._steady_crop_points(points + 2, mesh, 0.4), points + 2)


def test_capture_clock_controls_anchor_filter_across_irregular_model_delays(monkeypatch):
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(mod, "_run_hyperswap", lambda _, __, a: (a.copy(), np.ones(a.shape[:2], np.float32)))
    points = _tpl_pts5(237.0, 185.0, 1.8)
    bbox = (130, 70, 210, 230)
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263, 1, 61, 291]] = points[[0, 0, 1, 1, 2, 3, 4]]
    frame = np.full((360, 480, 3), 110, np.uint8)
    now = [10.0]
    monkeypatch.setattr(mod.time, "perf_counter", lambda: now[0])

    def sequence(delays):
        sw = _build_synth_swapper(points, bbox)
        sw._generated_mesh_unavailable = True
        seen = []
        stamps = (3.0, 3.06, 3.12, 3.18, 3.8, 3.7, None, 3.87)
        for i, (delay, stamp) in enumerate(zip(delays, stamps, strict=True)):
            now[0] += delay
            raw = points + np.float32([1.4 * (-1) ** i, 0])
            _, meta = sw.swap(
                frame, crop_only=True, mesh_landmarks=mesh,
                face_detection=(bbox, 0.95, raw), captured_at=stamp,
            )
            seen.append(meta["landmarks"])
            if i >= 4:  # long gap, time reversal, and switching clock sources
                np.testing.assert_allclose(seen[-1], raw, atol=1e-4)
        return np.asarray(seen)

    steady = sequence([0.06] * 8)
    delayed = sequence([0.03, 0.21, 0.01, 0.16, 0.05, 0.11, 0.03, 0.08])
    np.testing.assert_array_equal(steady, delayed)
    assert np.std(steady[1:4, 2, 0]) < 0.4


def test_live_noise_crop_tracks_mesh_motion_but_damps_detector_jitter(monkeypatch):
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(mod, "_run_hyperswap", lambda _, __, a: (a.copy(), np.ones(a.shape[:2], np.float32)))
    points = _tpl_pts5(237.0, 185.0, 1.8)
    bbox = (130, 70, 210, 230)
    frame = np.full((360, 480, 3), 110, np.uint8)
    sw = _build_synth_swapper(points, bbox)
    sw._generated_mesh_unavailable = True
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263, 1, 61, 291]] = points[[0, 0, 1, 1, 2, 3, 4]]
    # A perspective-dependent lip corner can differ across detectors.
    # It must not disengage stabilization of the eyes and nose.
    mesh[291, 0] -= 0.24 * np.linalg.norm(points[1] - points[0])

    def landmarks(dx, jitter):
        move = np.float32([dx, 0])
        _, meta = sw.swap(
            frame, crop_only=True, mesh_landmarks=mesh + move,
            face_detection=(bbox, 0.95, points + move + np.float32([jitter, 0])),
        )
        return np.asarray(meta["landmarks"])

    landmarks(0, 0)
    stationary = [landmarks(0, (-1) ** i * 1.6) for i in range(10)]
    assert np.std(np.asarray(stationary)[:, 2, 0]) < 0.55
    np.testing.assert_allclose(landmarks(19, 0), points + [19, 0], atol=0.55)
    sw.reset()
    np.testing.assert_allclose(landmarks(0, 2.0), points + [2, 0], atol=1e-4)


def test_live_fallback_after_exact_mesh_uses_current_pose(monkeypatch) -> None:
    """Sau chuỗi exact_mesh, One-Euro phải đồng bộ pose exact để fallback không trễ."""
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
    frame = np.full((360, 480, 3), 85, np.uint8)
    pts_a = _tpl_pts5(237.0, 185.0, 1.25)
    pts_b = _tpl_pts5(249.0, 185.0, 1.25)
    pts_c = pts_b + np.float32([0.5, 0.0])
    bbox = (150, 90, 180, 195)
    sw = _build_synth_swapper(pts_a, bbox)
    sw._generated_mesh_unavailable = True
    # 1) Fallback non-exact nạp filter ở pose A.
    _, meta_a = sw.swap(frame)
    assert meta_a["swapped"] is True
    assert sw._filter._x_prev is not None
    np.testing.assert_allclose(sw._filter._x_prev, pts_a, atol=1e-2)
    # 2) Exact mesh ở pose B (crop_only) phải đồng bộ filter về B.
    mesh = np.zeros((478, 2), np.float32)
    crop, meta_b = sw.swap(
        frame, crop_only=True, mesh_landmarks=mesh,
        face_detection=(bbox, 0.95, pts_b),
    )
    assert crop is not None and meta_b["swapped"] is True
    np.testing.assert_allclose(sw._filter._x_prev, pts_b, atol=1e-2)
    # 3) Mesh rớt ở frame kế (pose C gần B): landmarks fallback phải gần C,
    # không bị trộn với pose A trước chuỗi exact.
    sw._detect = lambda _f: (bbox, 0.95, pts_c)  # type: ignore[method-assign]
    _, meta_c = sw.swap(frame)
    assert meta_c["swapped"] is True
    got = np.asarray(meta_c["landmarks"], dtype=np.float32)
    error = float(np.mean(np.linalg.norm(got - pts_c, axis=1)))
    assert error < 2.0, f"filter lệch pose cũ sau exact_mesh: {error:.2f}px"


def test_generated_fit_transient_errors_do_not_lock_and_reset_clears(monkeypatch) -> None:
    sw = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    sw._filter = mod.OneEuroLandmarkFilter()
    sw._generated_mesh = None
    sw._generated_mesh_unavailable = False
    sw._generated_fit_errors = 0

    class _Tracker:
        def __init__(self) -> None:
            self.fail = True
            self.calls = 0

        def detect(self, face):
            self.calls += 1
            if self.fail:
                raise RuntimeError("transient")
            return None, np.zeros((478, 2), np.float32)

    tracker = _Tracker()
    sw._generated_mesh = tracker
    monkeypatch.setattr(mod, "mesh_anchors", lambda _mesh: np.array([[0, 0], [30, 0]], np.float32))
    monkeypatch.setattr(mod, "generated_face_offsets", lambda *_a: np.zeros((256, 256, 2), np.float32))
    monkeypatch.setattr(mod, "lip_opening", lambda *_a: (12.0, 0.1))
    face = np.zeros((256, 256, 3), np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    mat = np.eye(2, 3, dtype=np.float32)
    # Một lỗi đơn lẻ: không được khóa fit cả phiên.
    assert sw._fit_current_crop(face, mesh, mat)[0] is None
    assert sw._generated_mesh_unavailable is False
    tracker.fail = False
    offsets, opening, anchors, generated = sw._fit_current_crop(face, mesh, mat)
    assert offsets is not None and opening is not None
    assert anchors is not None and generated is not None
    assert sw._generated_fit_errors == 0
    # 5 lỗi liên tiếp mới khóa; reset() mở lại.
    tracker.fail = True
    for _ in range(5):
        sw._fit_current_crop(face, mesh, mat)
    assert sw._generated_mesh_unavailable is True
    sw.reset()
    assert sw._generated_mesh_unavailable is False
    assert sw._generated_fit_errors == 0


def test_generated_face_fit_overlaps_postprocess_on_worker_thread(monkeypatch) -> None:
    """W6: MediaPipe trên crop sinh phải chạy song song với khớp màu/sharpen.

    Trước 18/12/2026 ``_fit_current_crop`` (~27 ms) chặn tuần tự trước postprocess;
    test này cố định điều kiện quá 2 s nếu fit chạy đồng bộ để bắt hồi quy.
    """
    import threading as _threading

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
    entered_fit = _threading.Event()
    entered_post = _threading.Event()
    seen = {}

    def fake_fit(face, mesh, mat):
        seen["thread"] = _threading.get_ident()
        entered_fit.set()
        # Bản tuần tự sẽ chờ vô ích vì postprocess chưa thể bắt đầu.
        seen["post_overlapped"] = entered_post.wait(2.0)
        offsets = np.zeros((256, 256, 2), np.float32)
        return offsets, 0.2, np.zeros((7, 2), np.float32), np.zeros((478, 2), np.float32)

    def fake_postprocess(face, *_args, **_kwargs):
        entered_post.set()
        return face

    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._fit_current_crop = fake_fit  # type: ignore[method-assign]
    monkeypatch.setattr(mod, "_match_local_shading", fake_postprocess)
    monkeypatch.setattr(mod, "_shade_and_sharpen_live_crop", fake_postprocess)
    mesh = np.zeros((478, 2), np.float32)
    frame = np.zeros((240, 320, 3), np.uint8)
    crop, meta = sw.swap(
        frame,
        crop_only=True,
        mesh_landmarks=mesh,
        face_detection=((100, 60, 120, 130), 0.95, _tpl_pts5(160.0, 130.0, 0.9)),
    )
    assert crop is not None
    assert entered_fit.is_set() and entered_post.is_set()
    assert seen["post_overlapped"] is True
    assert seen["thread"] != _threading.get_ident()
    assert 0.0 <= meta["generated_fit_ms"] <= meta["ms"]
    assert 0.0 <= meta["fit_wait_ms"] <= meta["ms"]
    assert "organ_sync_ms" not in meta
    assert meta["crop_fit_offsets"].shape == (256, 256, 2)


@pytest.fixture
def generated_fit_case(monkeypatch):
    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", "1")
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(mod, "_run_hyperswap", lambda _s, _e, aligned: (
        aligned.copy(), np.ones(aligned.shape[:2], np.float32),
    ))
    points, box = _tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130)
    swapper = _build_synth_swapper(points, box)

    def run():
        return swapper.swap(
            np.zeros((240, 320, 3), np.uint8), crop_only=True,
            mesh_landmarks=np.zeros((478, 2), np.float32), face_detection=(box, 0.95, points),
        )

    try:
        yield swapper, run
    finally:
        swapper.close()


def test_generated_face_fit_reuses_one_thread_without_reusing_images(generated_fit_case):
    import threading
    import weakref

    swapper, run = generated_fit_case
    threads, inputs = [], []

    def fit(face, *_):
        threads.append(threading.current_thread())
        inputs.append(weakref.ref(face))
        return None, 0.1 * len(threads), None, None

    swapper._fit_current_crop = fit
    for i in range(3):
        assert run()[1]["generated_lip_opening"] == pytest.approx(0.1 * (i + 1))
    assert len(threads) == 3 and len(set(threads)) == 1
    assert threads[0] is not threading.current_thread()
    assert all(ref() is None for ref in inputs[:-1])
    swapper.close()
    assert not threads[0].is_alive()
    assert inputs[-1]() is None


@pytest.mark.parametrize("failure", ["mask", "colour", "projection"])
def test_generated_face_fit_finishes_before_error_leaves_swap(monkeypatch, generated_fit_case, failure):
    import threading

    swapper, run = generated_fit_case
    started, failing, returned, finished = (threading.Event() for _ in range(4))
    order = []

    def fit(*_):
        started.set()
        if failing.wait(2):
            # Let an unguarded swap return immediately. A guarded call must
            # wait until the tracker releases this frame on its own.
            returned.wait(0.1)
            order.append("fit")
        finished.set()
        return None, None, None, None

    def fail(*_args, **_kwargs):
        assert started.wait(2)
        failing.set()
        raise ValueError("injected failure")

    swapper._fit_current_crop = fit
    if failure == "colour":
        monkeypatch.setattr(mod, "_match_pure_skin_lab", fail)
    else:
        monkeypatch.setattr(swapper, "_blend_mask" if failure == "mask" else "_composite", fail)
    with pytest.raises(ValueError, match="injected failure"):
        run()
    order.append("error")
    returned.set()
    assert finished.wait(2)
    assert order == ["fit", "error"]


def test_generated_face_fit_retires_after_close_times_out(generated_fit_case):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    swapper, run = generated_fit_case
    entered, release = threading.Event(), threading.Event()
    workers, order = [], []
    swapper._generated_mesh = SimpleNamespace(close=lambda: order.append("closed"))

    def fit(*_):
        workers.append(threading.current_thread())
        entered.set()
        if release.wait(3):
            order.append("fit")
        return None, 0.3, None, None

    swapper._fit_current_crop = fit
    with ThreadPoolExecutor(max_workers=1) as caller:
        task = caller.submit(run)
        try:
            assert entered.wait(2)
            swapper.close(timeout=0.01)
            assert order == []
        finally:
            release.set()
        assert task.result(timeout=3)[1]["generated_lip_opening"] == pytest.approx(0.3)
    assert order == ["fit", "closed"]
    assert not workers[0].is_alive()
    assert swapper._fit_pool is None
    swapper.close()
    assert order == ["fit", "closed"]


def test_generated_face_fit_thread_start_failure_does_not_replay_old_job(monkeypatch, generated_fit_case):
    import threading

    swapper, run = generated_fit_case
    calls = []
    start = threading.Thread.start

    def fail_start(thread):
        if thread.name.startswith("LiveGeneratedFit"):
            raise RuntimeError("cannot start a thread")
        return start(thread)

    def fit(*_):
        calls.append(threading.current_thread())
        return None, 0.1 * len(calls), None, None

    swapper._fit_current_crop = fit
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", fail_start)
        assert run()[1]["generated_lip_opening"] == pytest.approx(0.1)
    assert calls == [threading.current_thread()]
    assert run()[1]["generated_lip_opening"] == pytest.approx(0.2)
    assert len(calls) == 2 and calls[1] is not calls[0]


def test_generated_face_fit_sync_fallback_keeps_offsets(monkeypatch) -> None:
    """Đường A/B đồng bộ (IMAGEGUARD_LIVE_FIT_ASYNC=0) vẫn phải gắn offsets vào meta."""
    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", "0")
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            aligned.copy(),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )
    offsets = np.zeros((256, 256, 2), np.float32)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._fit_current_crop = lambda *_a: (  # type: ignore[method-assign]
        offsets, 0.2, np.zeros((7, 2), np.float32), np.zeros((478, 2), np.float32)
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    crop, meta = sw.swap(
        frame,
        crop_only=True,
        mesh_landmarks=mesh,
        face_detection=((100, 60, 120, 130), 0.95, _tpl_pts5(160.0, 130.0, 0.9)),
    )
    assert crop is not None
    assert meta["fit_wait_ms"] == 0.0
    assert 0.0 <= meta["generated_fit_ms"] <= meta["ms"]
    assert meta["crop_fit_offsets"].shape == (256, 256, 2)


@pytest.mark.parametrize(
    "pipeline,provider,opt_in,active",
    [("v1", "cuda", "1", False), ("v2", "cpu", "1", False),
     ("v2", "cuda", "0", False), ("v2", "cuda", "1", True)],
)
def test_bisenet18_only_explicit_v2_cuda(monkeypatch, pipeline, provider, opt_in, active):
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", pipeline)
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", provider)
    monkeypatch.setenv("IMAGEGUARD_LIVE_R18", opt_in)
    monkeypatch.setattr(mod, "hyperswap_available", lambda: True)
    monkeypatch.setattr(mod, "NeuralFaceSwapper", lambda **kwargs: None)
    sw = RealtimeFaceSwapper(
        np.zeros((1, 1, 3), np.uint8), model="hyperswap", mask_every=10,
        async_mask=True, prefer_model_mask=True, use_xseg=True, source_embedding=np.ones(512),
    )
    assert sw._live_r18 is active
    assert sw._async_mask is not active and sw._mask_every == (1 if active else 10)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_bisenet18_rejects_nonfinite_raw_generator_mask(monkeypatch, bad):
    from types import SimpleNamespace

    from imageguard.evaluation import neural_swap as ns

    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="target")])
    crop = np.zeros((256, 256, 3), np.uint8)
    mask = np.ones((1, 1, 256, 256), np.float32)
    mask[0, 0, 90, 95] = bad
    monkeypatch.setattr(ns, "_session_run", lambda *_: [np.zeros((1, 3, 256, 256), np.float32), mask])
    with pytest.raises(ValueError, match="HyperSwap"):
        ns._run_hyperswap(session, np.zeros(512), crop)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_bisenet18_rejects_nonfinite_direct_mask_before_parsing(monkeypatch, bad):
    from imageguard.evaluation import neural_swap as ns

    sw = _build_synth_swapper(_tpl_pts5(240, 185, 1.25), (150, 90, 180, 195))
    sw._prefer_model_mask = sw._live_r18 = True
    mask = np.ones((256, 256), np.float32)
    mask[90, 95] = bad
    monkeypatch.setattr(ns, "_parse_crop_semantics", lambda *a, **kw: pytest.fail("invalid mask"))
    with pytest.raises(ValueError, match="HyperSwap"):
        sw._blend_mask(np.zeros((256, 256, 3), np.uint8), mask, 256, False, use_xseg=True)


def test_bisenet18_intersects_current_frame_before_model_shortcut(monkeypatch):
    from imageguard.evaluation import neural_swap as ns

    sw = _build_synth_swapper(_tpl_pts5(240, 185, 1.25), (150, 90, 180, 195))
    sw._prefer_model_mask = sw._async_mask = sw._live_r18 = True
    size = 256
    model = np.full((size, size), 0.75, np.float32)
    model[90:100, :] = 0.0
    rim = np.zeros_like(model)
    rim[50:54] = 1
    lens = np.zeros_like(model)
    lens[54:82] = 1
    eyes = (np.array([170, 213]), np.array([310, 213]))
    calls = []

    def parse(current, **kwargs):
        assert kwargs["live_r18"] and kwargs["use_xseg"] and kwargs["eye_centers_512"] is eyes
        calls.append(int(current[0, 0, 0]))
        sem = np.ones_like(model)
        sem[:, calls[-1]] = 0.0
        return sem, sem > 0, lens, rim

    monkeypatch.setattr(ns, "_parse_crop_semantics", parse)
    for x in (60, 130):
        crop = np.full((size, size, 3), x, np.uint8)
        mask, _, glass, edge = sw._blend_mask(crop, model, size, False, eyes, use_xseg=True)
        assert mask[70, x] == 0 and mask[70, 190 - x] == 0.75
        assert mask[95, 80] == 0 and mask[0, 80] == 0
        assert glass is lens and edge is rim
    assert calls == [60, 130] and sw._mask_cache is None and sw.stats.mask_refreshes == 2
    assert model[70, 60] == model[0, 80] == 0.75
    model.fill(0)
    with pytest.raises(ValueError, match="HyperSwap"):
        sw._blend_mask(crop, model, size, False, eyes, use_xseg=True)
    assert calls == [60, 130]


def test_bisenet18_stale_crop_does_not_disable_camera_rim_or_smooth_masks(monkeypatch):
    from imageguard.evaluation import neural_swap as ns

    pts, bounds = _tpl_pts5(240, 185, 1.25), (150, 90, 180, 195)
    sw = _build_synth_swapper(pts, bounds)
    sw._model = "hyperswap"
    sw._prefer_model_mask = sw._live_r18 = sw._use_xseg = True
    sw._generated_mesh_unavailable = True
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    model = np.ones((256, 256), np.float32)
    monkeypatch.setattr(mod, "_run_hyperswap", lambda *_: (np.full((256, 256, 3), 100, np.uint8), model))
    monkeypatch.setattr(sw._temporal, "smooth_mask", lambda *_: pytest.fail("stale mask"))
    rim = np.zeros_like(model)
    rim[90:94, 60:150] = 1
    monkeypatch.setattr(ns, "_parse_crop_semantics", lambda *a, **kw: (model, None, None, rim))
    frame = np.full((360, 480, 3), 85, np.uint8)
    _, meta = sw.swap(frame, crop_only=True, face_detection=(bounds, 0.95, pts))
    assert meta["swapped"] and meta["r18_xseg_ms"] >= 0
    assert meta["crop_rim"] is None and not meta["mask_cached"]


def test_hyperswap_live_reuses_detection_and_prefers_model_mask(monkeypatch) -> None:
    """HyperSwap live with prefer_model_mask=True uses model_mask directly & reuses MediaPipe det."""
    from imageguard.evaluation import neural_swap as ns

    pts = _tpl_pts5(240.0, 185.0, 1.25)
    bounds = (150, 90, 180, 195)
    sw = _build_synth_swapper(pts, bounds)
    sw._model = "hyperswap"
    sw._prefer_model_mask = True
    det = (bounds, 0.95, pts)
    detection_calls = []
    sem_calls = []

    sw._detect = lambda frame: (detection_calls.append(frame), det)[1]  # type: ignore[method-assign]
    monkeypatch.setattr(
        ns,
        "_parse_crop_semantics",
        lambda *_a, **_k: (sem_calls.append(1), (None, None, None, None))[1],
    )
    model_mask = np.zeros((256, 256), dtype=np.float32)
    model_mask[32:224, 32:224] = 1.0
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (np.full_like(aligned, 140), model_mask.copy()),
    )
    frame = np.full((360, 480, 3), 85, np.uint8)
    mesh = np.zeros((478, 2), np.float32)

    crop, meta = sw.swap(frame, crop_only=True, mesh_landmarks=mesh, face_detection=det)
    assert crop is not None
    assert not detection_calls
    assert not sem_calls
    assert meta["crop_mask"][128, 128] == 1.0
    assert meta["crop_mask"][0, 0] == 0.0


@pytest.mark.parametrize("crop_only", [False, True])
@pytest.mark.parametrize("stable_occlusion", [False, True])
def test_realtime_wiring_rejects_profile_frame(monkeypatch, crop_only, stable_occlusion) -> None:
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
    if stable_occlusion:
        # A stable mask may excuse occlusion alone, never an excessive turn.
        sw._prev_bbox = (110, 50, 140, 140)
        sw._prev_mask_full = np.zeros(frame.shape[:2], np.float32)
        sw._prev_mask_full[50:120, 110:250] = 1.0
        sw._prev_occ = 0.5
    out, meta = sw.swap(frame, crop_only=crop_only)
    assert out is None
    assert meta["face"] is True and meta["swapped"] is False
    assert meta["gate_ok"] is False
    assert meta["gate_reason"] == ("yaw+occlusion" if stable_occlusion else "yaw")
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


@pytest.mark.parametrize("live", [True, False])
def test_new_track_matches_fresh_first_frame(monkeypatch, live: bool) -> None:
    """A different foreground must not inherit the old track's filters or color."""
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod, "_run_hyperswap",
        lambda _s, _e, tile: (tile.copy(), np.ones(tile.shape[:2], np.float32)),
    )
    monkeypatch.setattr(mod.time, "perf_counter", lambda: 1.0)
    a = ((65, 60, 120, 130), 0.95, _tpl_pts5(125, 125, 0.9))
    b = ((365, 60, 120, 130), 0.95, _tpl_pts5(425, 125, 0.9))
    first = np.full((260, 560, 3), (45, 72, 92), np.uint8)
    second = np.full_like(first, (160, 175, 211))
    sw = _build_synth_swapper(a[2], a[0])
    fresh = _build_synth_swapper(b[2], b[0])
    _, start = sw.swap(first, crop_only=live, face_detection=a if live else None)
    sw._detect = lambda _f: b
    _, changed = sw.swap(second, crop_only=live, face_detection=b if live else None)
    _, expected = fresh.swap(second, crop_only=live, face_detection=b if live else None)
    assert start["swapped"] and changed["swapped"] and expected["swapped"]
    assert changed["face_id"] != start["face_id"]
    assert changed["lab_stats"] == expected["lab_stats"]
    for key in ("bbox_smooth", "landmarks", "crop_mat", "crop_mask", "face_crop"):
        np.testing.assert_array_equal(changed[key], expected[key])


def test_new_track_after_failed_inference_has_fresh_geometry(monkeypatch) -> None:
    """A failure on B must not transfer B's filters to C when switching from A."""
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(mod.time, "perf_counter", lambda: 1.0)
    calls = 0

    def predict(_session, _embedding, tile):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted generation")
        return tile.copy(), np.ones(tile.shape[:2], np.float32)

    monkeypatch.setattr(mod, "_run_hyperswap", predict)
    frame = np.full((260, 720, 3), 120, np.uint8)
    detections = [
        ((x - 60, 60, 120, 130), 0.95, _tpl_pts5(x, 125, 0.9)) for x in (125, 355, 585)
    ]
    a, b, c = detections
    sw = _build_synth_swapper(a[2], a[0])
    sw.swap(frame, crop_only=True, face_detection=a)
    with pytest.raises(RuntimeError, match="interrupted generation"):
        sw.swap(frame, crop_only=True, face_detection=b)
    _, changed = sw.swap(frame, crop_only=True, face_detection=c)
    assert changed["face_id"] == 3
    assert changed["bbox_smooth"] == list(c[0])
    np.testing.assert_array_equal(changed["landmarks"], c[2])


def test_new_track_drops_pending_mask_from_previous_face(monkeypatch) -> None:
    """Finish an old semantic refresh after a different face has already been pasted."""
    import threading

    from imageguard.evaluation import neural_swap

    started, release = threading.Event(), threading.Event()
    old_mask = np.ones((256, 256), np.float32)
    new_mask = old_mask.copy()
    new_mask[:, :40] = 0.0

    def parse(tile, **kwargs):
        if threading.current_thread() is not owner:
            started.set()
            release.wait(timeout=5.0)
            return old_mask, None, None, None
        return new_mask, None, None, None

    owner = threading.current_thread()
    monkeypatch.setattr(neural_swap, "_parse_crop_semantics", parse)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(mod, "_run_hyperswap", lambda _s, _e, tile: (tile.copy(), None))
    a = ((65, 60, 120, 130), 0.95, _tpl_pts5(125, 125, 0.9))
    b = ((365, 60, 120, 130), 0.95, _tpl_pts5(425, 125, 0.9))
    sw = _build_synth_swapper(a[2], a[0])
    sw._async_mask = True
    sw._prev_face_id = sw._tracker.update(a[0])
    sw._mask_cache = {"mask": old_mask, "pure_skin": None, "lens": None, "rim": None}
    frame = np.full((260, 560, 3), 120, np.uint8)
    try:
        sw.swap(frame, crop_only=True, face_detection=a)
        assert started.wait(timeout=2.0)
        pending = sw._mask_thread
        _, result = sw.swap(frame, crop_only=True, face_detection=b)
    finally:
        release.set()
    pending.join(timeout=2.0)
    assert not pending.is_alive()
    np.testing.assert_array_equal(result["crop_mask"], new_mask)
    np.testing.assert_array_equal(sw._mask_cache["mask"], new_mask)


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

    def _spy(
        face_bgr,
        target_bgr,
        pure_skin,
        fallback_mask_u8,
        alpha=0.72,
        target_stats=None,
        **kwargs,
    ):
        captured["target_stats"] = target_stats
        return real_fn(
            face_bgr,
            target_bgr,
            pure_skin,
            fallback_mask_u8,
            alpha=alpha,
            target_stats=target_stats,
            **kwargs,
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


def test_async_realtime_swapper_exception_preserves_latest_and_stays_alive() -> None:
    """Lỗi ở 1 khung không được ghi đè ``_latest_frame`` bằng biến cũ hoặc giết worker."""

    class _FlakySwapper:
        def __init__(self) -> None:
            self.stats = RealtimeStats()

        def swap(self, frame_bgr: np.ndarray):
            tag = int(frame_bgr[0, 0, 0])
            if tag == 2:
                raise RuntimeError("transient swap failure")
            self.stats.record(5.0)
            return frame_bgr.copy(), {"tag": tag, "swapped": True}

    with mod.AsyncRealtimeSwapper(_FlakySwapper()) as async_sw:  # type: ignore[arg-type]
        async_sw.submit(np.full((8, 8, 3), 1, np.uint8))
        out1, meta1 = async_sw.flush(timeout=2.0)
        assert out1 is not None and int(out1[0, 0, 0]) == 1
        assert meta1["tag"] == 1

        async_sw.submit(np.full((8, 8, 3), 2, np.uint8))
        out2, meta2 = async_sw.flush(timeout=2.0)
        assert out2 is not None and int(out2[0, 0, 0]) == 1  # giữ frame 1 hợp lệ
        assert meta2 == {"error": "RuntimeError", "swapped": False}

        async_sw.submit(np.full((8, 8, 3), 3, np.uint8))
        out3, meta3 = async_sw.flush(timeout=2.0)
        assert out3 is not None and int(out3[0, 0, 0]) == 3  # worker vẫn sống
        assert meta3["tag"] == 3
        assert async_sw.stats["processed"] == 3


def test_async_realtime_swapper_flush_returns_early_when_worker_dead() -> None:
    """``flush()`` phải thoát ngay nếu thread nền đã chết dù ``_pending`` chưa rỗng."""
    import time

    class _Dummy:
        stats = RealtimeStats()

        def swap(self, frame_bgr: np.ndarray):
            return frame_bgr, {"swapped": True}

    async_sw = mod.AsyncRealtimeSwapper(_Dummy())  # type: ignore[arg-type]
    async_sw.close(timeout=2.0)
    with async_sw._cond:
        async_sw._stop = False
        async_sw._pending = np.zeros((4, 4, 3), np.uint8)
    t0 = time.perf_counter()
    _out, _meta = async_sw.flush(timeout=3.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5


def test_realtime_preserves_prev_mask_full_on_transient_gate_rejection(
    monkeypatch,
) -> None:
    """Bị gate yaw/occlusion tạm thời phải giữ ``_prev_mask_full``; mất mặt/đổi id mới xoá."""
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
    frontal = _tpl_pts5(160.0, 130.0, 0.9)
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
    sw = _build_synth_swapper(frontal, (100, 60, 120, 130))
    out1, meta1 = sw.swap(frame)
    assert out1 is not None and meta1["swapped"] is True
    saved_mask = sw._prev_mask_full
    assert saved_mask is not None

    # Khung 2 quay nghiêng cùng face_id → bị cổng yaw từ chối nhưng vẫn giữ mask cũ.
    sw._detect = lambda _f: ((100, 60, 120, 130), 0.95, profile)  # type: ignore[method-assign]
    sw._filter.reset()
    out2, meta2 = sw.swap(frame)
    assert out2 is None and meta2["gate_reason"] == "yaw"
    assert sw._prev_mask_full is saved_mask

    # Khung 3 quay thẳng lại → gate_mask dùng được từ mask đã giữ → reason "ok".
    sw._detect = lambda _f: ((100, 60, 120, 130), 0.95, frontal)  # type: ignore[method-assign]
    sw._filter.reset()
    out3, meta3 = sw.swap(frame)
    assert out3 is not None and meta3["gate_reason"] == "ok"

    # Đổi sang mặt khác → xoá mask cũ; mất mặt → xoá mask cũ.
    sw._detect = lambda _f: None  # type: ignore[method-assign]
    out4, meta4 = sw.swap(frame)
    assert out4 is None and meta4["face"] is False
    assert sw._prev_mask_full is None


def test_realtime_syncs_pure_skin_and_avoids_redundant_bgr2lab(monkeypatch) -> None:
    """``lab_stats`` phải đo đúng trên ``pure_skin`` và ``aligned`` chỉ đổi BGR→LAB 1 lần."""
    from imageguard.evaluation import neural_swap as ns

    sem = np.zeros((256, 256), dtype=np.float32)
    sem[32:224, 32:224] = 1.0
    pure_skin = np.zeros((256, 256), dtype=bool)
    pure_skin[80:180, 80:180] = True

    monkeypatch.setattr(
        ns,
        "_parse_crop_semantics",
        lambda *_a, **_k: (sem.copy(), pure_skin.copy(), None, None),
    )
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)

    captured_aligned: list[np.ndarray] = []

    def _fake_hyper(_s, _e, aligned):
        captured_aligned.append(aligned)
        return np.full(aligned.shape, 90, dtype=np.uint8), np.ones(
            aligned.shape[:2], np.float32
        )

    monkeypatch.setattr(mod, "_run_hyperswap", _fake_hyper)

    # Đếm số lần chuyển BGR2LAB trên đúng buffer aligned (khung đích crop).
    orig_cvt = cv2.cvtColor
    bgr2lab_aligned_calls = 0

    def _counting_cvt(src, code, *args, **kwargs):
        nonlocal bgr2lab_aligned_calls
        if (
            code == cv2.COLOR_BGR2LAB
            and isinstance(src, np.ndarray)
            and captured_aligned
            and src is captured_aligned[-1]
        ):
            bgr2lab_aligned_calls += 1
        return orig_cvt(src, code, *args, **kwargs)

    monkeypatch.setattr(mod.cv2, "cvtColor", _counting_cvt)
    monkeypatch.setattr(ns.cv2, "cvtColor", _counting_cvt)

    # Tạo khung có vùng mặt ngoài tối (10,10,10) và vùng má/mũi trong sáng (150,170,190).
    frame = np.full((360, 480, 3), 10, dtype=np.uint8)
    frame[110:250, 170:310] = (150, 170, 190)
    sw = _build_synth_swapper(_tpl_pts5(240.0, 180.0, 1.3), (140, 80, 200, 220))
    out, meta = sw.swap(frame)
    assert out is not None and meta["swapped"] is True
    assert bgr2lab_aligned_calls == 1

    # Kiểm tra L mean trong lab_stats gần vùng da thuần (150,170,190 -> L ~ 179),
    # không bị vùng tối ngoài pure_skin bên trong sem kéo xuống.
    expected_lab = orig_cvt(
        np.full((4, 4, 3), (150, 170, 190), dtype=np.uint8), cv2.COLOR_BGR2LAB
    )
    assert float(meta["lab_stats"][0][0]) > float(expected_lab[0, 0, 0]) - 25.0


def test_should_restore_cadence() -> None:
    """Nhịp GFPGAN: lần đầu luôn phục hồi, sau đó mỗi restore_every lần."""
    sw = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    sw._restore = True
    sw._restore_every = 3
    sw._swap_index = 0
    assert [sw._should_restore() for _ in range(7)] == [
        True, False, True, False, False, True, False,
    ]  # idx 1, 3, 6

    sw2 = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    sw2._restore = False
    assert [sw2._should_restore() for _ in range(3)] == [False, False, False]

    # Instance dựng bằng __new__ không có _restore (test cũ) vẫn an toàn.
    sw3 = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    assert sw3._should_restore() is False


def test_gfpgan_restore_gate(monkeypatch) -> None:
    """_gfpgan_restore fail-closed: thiếu model hoặc lỗi enhance đều trả frame gốc."""
    frame = np.zeros((64, 64, 3), np.uint8)
    pts = np.zeros((5, 2), np.float32)

    monkeypatch.setattr(mod, "gfpgan_available", lambda: False)
    out, ok = mod._gfpgan_restore(frame, pts, frame)
    assert ok is False and out is frame

    monkeypatch.setattr(mod, "gfpgan_available", lambda: True)
    monkeypatch.setattr(
        mod, "enhance_face", lambda *a, **k: (np.full_like(frame, 7), True)
    )
    out, ok = mod._gfpgan_restore(frame, pts, frame)
    assert ok is True and float(out.mean()) == 7.0

    def _boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "enhance_face", _boom)
    out, ok = mod._gfpgan_restore(frame, pts, frame)
    assert ok is False and out is frame


@pytest.mark.parametrize("crop_only", [False, True])
def test_swap_applies_restore_on_cadence(monkeypatch, crop_only) -> None:
    """swap() gọi GFPGAN đúng nhịp và ghi cờ 'restored' vào meta (generator fake)."""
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
    calls: list[str] = []

    def fake_restore(swapped, _pts, _ref):
        calls.append("full")
        return swapped, True

    def fake_restore_crop(crop, _template, _ref):
        calls.append("crop")
        return crop, True

    monkeypatch.setattr(mod, "_gfpgan_restore", fake_restore)
    monkeypatch.setattr(mod, "_gfpgan_restore_crop", fake_restore_crop)
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(frame, (160, 120), 70, (150, 160, 170), -1)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._restore = True
    sw._restore_every = 2
    sw._swap_index = 0
    results = [sw.swap(frame, crop_only=crop_only) for _ in range(4)]
    metas = [meta for _, meta in results]
    assert all(out is not None for out, _ in results)
    if crop_only:
        # Fast live contract: crop_only stays a clean restored crop, never falls
        # back to a blurry half-resolution full-frame composite.
        assert all(out.shape == (256, 256, 3) for out, _ in results)
        assert all(meta.get("crop_only") is True for meta in metas)
        assert all(out is meta["face_crop"] for (out, _), meta in zip(results, metas))
        assert calls.count("crop") == 3
    else:
        assert all(out.shape == frame.shape for out, _ in results)
        assert calls.count("full") == 3
    assert all(m.get("swapped") for m in metas)
    assert [m.get("restored") for m in metas] == [True, True, False, True]  # idx 1, 2, 4
    # Clean crop metadata exported for FaceTrackerCompositor
    assert isinstance(metas[0].get("face_crop"), np.ndarray)
    assert isinstance(metas[0].get("crop_mat"), np.ndarray)
    assert isinstance(metas[0].get("crop_mask"), np.ndarray)


def test_realtime_uses_donor_bank_embedding_by_yaw(monkeypatch) -> None:
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    captured: list[np.ndarray] = []

    def fake_hyper(_session, embedding, aligned):
        captured.append(np.asarray(embedding, np.float32).copy())
        return aligned.copy(), np.ones(aligned.shape[:2], np.float32)

    monkeypatch.setattr(mod, "_run_hyperswap", fake_hyper)
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(frame, (160, 120), 70, (150, 160, 170), -1)
    pts = _tpl_pts5(160.0, 130.0, 0.9)
    sw = _build_synth_swapper(pts, (100, 60, 120, 130))

    class Bank:
        def __init__(self) -> None:
            self.yaws: list[float] = []

        def query(self, yaw: float) -> np.ndarray:
            self.yaws.append(float(yaw))
            return np.full((1, 512), float(yaw) + 1.0, np.float32)

    bank = Bank()
    sw._donor_bank = bank
    sw._embedding = np.zeros((1, 512), np.float32)
    out, meta = sw.swap(frame)
    assert out is not None and meta["swapped"] is True
    assert meta["donor_bank"]["used"] is True
    assert bank.yaws == [pytest.approx(meta["donor_bank"]["yaw_deg"], abs=0.011)]
    np.testing.assert_allclose(captured[-1], np.full((1, 512), bank.yaws[0] + 1.0, np.float32))

    class FailingBank:
        def query(self, yaw: float) -> np.ndarray:
            raise RuntimeError("bank unavailable")

    sw._donor_bank = FailingBank()
    fallback = np.full((1, 512), 7.0, np.float32)
    sw._embedding = fallback
    out2, meta2 = sw.swap(frame)
    assert out2 is not None
    assert meta2["donor_bank"] == {"used": False, "reason": "RuntimeError"}
    np.testing.assert_array_equal(captured[-1], fallback)


def test_realtime_constructor_accepts_donor_bank_without_single_image_prepare(monkeypatch) -> None:
    monkeypatch.setattr(mod, "hyperswap_available", lambda: True)
    monkeypatch.setattr(mod, "neural_swap_error", lambda _model=None: None)
    monkeypatch.setattr(mod, "donor_neutralization_enabled", lambda: False)
    base_calls: list[dict] = []

    class FakeBase:
        def __init__(self, model, load_arcface=True) -> None:
            base_calls.append({"model": model, "load_arcface": load_arcface})

        def prepare_source(self, _bgr):
            pytest.fail("single-image source_identity/prepare_source must not run for a bank")

    class Bank:
        def __init__(self) -> None:
            self.yaws: list[float] = []

        def query(self, yaw: float) -> np.ndarray:
            self.yaws.append(float(yaw))
            return np.full((1, 512), 3.0 + float(yaw), np.float32)

    monkeypatch.setattr(mod, "NeuralFaceSwapper", FakeBase)
    bank = Bank()
    sw = RealtimeFaceSwapper(
        np.zeros((32, 32, 3), np.uint8),
        model="hyperswap",
        donor_bank=bank,
        neutralize_donor=False,
    )
    assert bank.yaws == [0.0]
    np.testing.assert_array_equal(sw._embedding, np.full((1, 512), 3.0, np.float32))
    assert sw._cacheable_embedding is False
    assert base_calls == [{"model": "hyperswap", "load_arcface": False}]
    with pytest.raises(TypeError, match="query"):
        RealtimeFaceSwapper(
            np.zeros((32, 32, 3), np.uint8),
            model="hyperswap",
            donor_bank=object(),
            neutralize_donor=False,
        )


def test_studio_restore_never_blocks_on_gan_or_reuses_previous_crop(monkeypatch):
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(mod, "gpen_available", lambda: False)
    monkeypatch.setattr(mod, "_gfpgan_restore_crop", lambda *_: pytest.fail("blocking GFPGAN"))
    crop = np.full((256, 256, 3), 135, np.uint8)
    cv2.line(crop, (60, 160), (180, 160), (75, 75, 75), 4)
    crop = cv2.GaussianBlur(crop, (9, 9), 2)
    monkeypatch.setattr(
        mod, "_run_hyperswap",
        lambda *_: (crop.copy(), np.ones(crop.shape[:2], np.float32)),
    )
    frame = np.full((240, 320, 3), 135, np.uint8)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._restore_every = 3
    sw._live_detail_restore = True
    sw._restore = False
    base, _ = sw.swap(frame, crop_only=True)
    sw._restore = True
    for row in (160, 150, 140, 130):
        out, meta = sw.swap(frame, crop_only=True)
        assert meta["restored"] and meta["restore_method"] == "local_detail"
        assert out is meta["face_crop"]
        assert abs(int(out[:, 110, 0].argmin()) - row) <= 2
        assert out[row, 110, 0] < base[160, 110, 0]
        crop[:] = np.roll(crop, -10, axis=0)


def test_gpen_restore_crop_prefers_gpen_and_fails_closed(monkeypatch) -> None:
    crop = np.full((64, 64, 3), 120, np.uint8)
    monkeypatch.setattr(mod, "gpen_available", lambda: False)
    out, ok = mod._gpen_restore_crop(crop)
    assert out is crop and ok is False

    monkeypatch.setattr(mod, "gpen_available", lambda: True)
    monkeypatch.setattr(mod, "_gpen_session", lambda: object())
    monkeypatch.setattr(mod, "_run_gpen_256", lambda _s, img: np.full_like(img, 55))
    out, ok = mod._gpen_restore_crop(crop)
    assert ok is True and float(out.mean()) == 55.0

    def _boom(*_a, **_k):
        raise RuntimeError("gpen failed")

    monkeypatch.setattr(mod, "_run_gpen_256", _boom)
    out, ok = mod._gpen_restore_crop(crop)
    assert ok is False and out is crop


def test_swap_crop_restore_uses_gpen_when_available(monkeypatch) -> None:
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
    monkeypatch.setattr(mod, "gpen_available", lambda: True)
    monkeypatch.setattr(mod, "_gpen_session", lambda: object())
    monkeypatch.setattr(
        mod, "_run_gpen_256", lambda _s, img: np.full_like(img, 33)
    )
    monkeypatch.setattr(
        mod,
        "_gfpgan_restore_crop",
        lambda *_a, **_k: pytest.fail("GFPGAN must not run when GPEN succeeds"),
    )
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(frame, (160, 120), 70, (150, 160, 170), -1)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._restore = True
    sw._restore_every = 1
    sw._swap_index = 0
    out, meta = sw.swap(frame, crop_only=True)
    assert out is not None and float(out.mean()) == 33.0
    assert meta["restored"] is True and out is meta["face_crop"]


def test_live_restore_crop_failure_is_fail_closed(monkeypatch) -> None:
    """Thiếu GFPGAN/lỗi trong đường crop vẫn trả crop gốc, không phá luồng live."""
    monkeypatch.setattr(mod, "gfpgan_available", lambda: False)
    crop = np.full((256, 256, 3), 120, np.uint8)
    pts = np.zeros((5, 2), np.float32)
    out, ok = mod._gfpgan_restore_crop(crop, pts, crop)
    assert out is crop and ok is False

    monkeypatch.setattr(mod, "gfpgan_available", lambda: True)

    def _boom(*_a, **_k):
        raise RuntimeError("enhance failed")

    monkeypatch.setattr(mod, "enhance_face", _boom)
    out, ok = mod._gfpgan_restore_crop(crop, pts, crop)
    assert out is crop and ok is False


def test_live_crop_restore_does_not_disable_sharpen_on_non_restore_frames(monkeypatch) -> None:
    """Bật GFPGAN không được bỏ sharpen các khung không restore (lỗi W6 cũ)."""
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
    sharpen_calls: list[int] = []

    def spy_sharpen(face, *_args, **_kwargs):
        sharpen_calls.append(1)
        return face

    monkeypatch.setattr(mod, "_sharpen_live_crop", spy_sharpen)
    monkeypatch.setattr(mod, "_gfpgan_restore_crop", lambda crop, *_a, **_k: (crop, False))
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(frame, (160, 120), 70, (150, 160, 170), -1)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._restore = True
    sw._restore_every = 3
    sw._swap_index = 0
    for _ in range(4):
        out, meta = sw.swap(frame, crop_only=True)
        assert out is not None and out.shape == (256, 256, 3)
        assert meta["crop_only"] is True
    assert len(sharpen_calls) == 4


def test_swap_reapplies_glasses_rim_after_gfpgan(monkeypatch) -> None:
    """Khi GFPGAN làm mờ/xoá gọng kính trên frame đã ghép, rim gốc phải được khôi phục lại."""
    from imageguard.evaluation import neural_swap as ns

    sem = np.ones((256, 256), dtype=np.float32)
    rim = np.zeros((256, 256), dtype=np.float32)
    rim[90:105, 80:176] = 1.0
    monkeypatch.setattr(
        ns,
        "_parse_crop_semantics",
        lambda *_a, **_k: (sem.copy(), None, None, rim.copy()),
    )
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        mod,
        "_run_hyperswap",
        lambda _s, _e, aligned: (
            np.full(aligned.shape, 200, dtype=np.uint8),
            np.ones(aligned.shape[:2], np.float32),
        ),
    )

    def fake_restore(swapped, _pts, _ref):
        # Giả lập GFPGAN làm trắng xoá cả vùng gọng kính
        return np.full_like(swapped, 210), True

    monkeypatch.setattr(mod, "_gfpgan_restore", fake_restore)
    frame = np.full((240, 320, 3), 20, dtype=np.uint8)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._restore = True
    sw._restore_every = 1
    sw._swap_index = 0
    out, meta = sw.swap(frame)
    assert out is not None and meta["restored"] is True and meta["glasses_rim"] is True
    # Vùng mắt/kính quanh (160, 102) có pixel được kéo về frame gốc tối (20) thay vì trắng 210
    assert float(out[95:115, 130:190].min()) < 100.0


def test_full_frame_composite_preserves_sharpness_at_large_roi() -> None:
    """ROI >= 256 px with use_laplacian=True must not blur via half-res downscale."""
    rng = np.random.default_rng(321)
    frame = np.full((480, 640, 3), 80, np.uint8)
    # Fine alternating stripes outside the face mask (hair/glasses background).
    frame[:, ::2] = (140, 140, 140)
    face = np.full((256, 256, 3), 120, np.uint8)
    face[:, ::2] = (195, 175, 160)
    mask = np.zeros((256, 256), np.float32)
    cv2.circle(mask, (128, 128), 90, 1.0, -1)
    mat = np.float32([[1.0 / 1.4, 0.0, 128.0 - 320.0 / 1.4], [0.0, 1.0 / 1.4, 128.0 - 240.0 / 1.4]])
    out, _ = mod.RealtimeFaceSwapper._composite(
        frame, face, mat, (190, 110, 260, 260), mask, use_laplacian=True, crop_only=False
    )
    assert out is not None
    # Outside the face mask, native camera pixels must stay untouched (bit-exact).
    np.testing.assert_array_equal(out[:80, :], frame[:80, :])
    np.testing.assert_array_equal(out[:, :100], frame[:, :100])
    # Inside the mask core, fine stripes must remain sharp (no half-res blur).
    out_var = float(cv2.Laplacian(cv2.cvtColor(out[210:270, 290:350], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    inv = cv2.invertAffineTransform(mat)
    pure_warp = cv2.warpAffine(face, inv, (640, 480), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    pure_var = float(cv2.Laplacian(cv2.cvtColor(pure_warp[210:270, 290:350], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert out_var >= pure_var * 0.85 and out_var > 100.0
    assert rng is not None


@pytest.mark.parametrize("model_name,size", [("inswapper", 128), ("facedancer", 256)])
def test_non_hyperswap_models_receive_live_crop_sharpening(monkeypatch, model_name, size) -> None:
    _stub_no_semantics(monkeypatch)
    monkeypatch.setattr(mod, "_inswapper_session", lambda: None)
    monkeypatch.setattr(mod, "_facedancer_session", lambda: None)
    monkeypatch.setattr(mod, "_run_inswapper", lambda _s, _e, tile: np.full_like(tile, 125))
    monkeypatch.setattr(mod, "_run_facedancer", lambda _s, _e, tile: np.full_like(tile, 125))
    calls: list[tuple[tuple[int, ...], float]] = []
    orig_sharpen = mod._sharpen_live_crop

    def spy_sharpen(face_bgr, target_lab, maskf, **kw):
        calls.append((tuple(face_bgr.shape), float(kw.get("strength", 1.0))))
        return orig_sharpen(face_bgr, target_lab, maskf, **kw)

    monkeypatch.setattr(mod, "_sharpen_live_crop", spy_sharpen)
    frame = np.full((240, 320, 3), 100, np.uint8)
    sw = _build_synth_swapper(_tpl_pts5(160.0, 130.0, 0.9), (100, 60, 120, 130))
    sw._model = model_name
    sw._prefer_model_mask = False
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHARPEN", "1")
    out, meta = sw.swap(frame, crop_only=True)
    assert out is not None and meta["swapped"] and len(calls) == 1
    assert calls[0][0] == (size, size, 3)
    assert calls[0][1] == pytest.approx(0.42 if size <= 128 else 1.0)

    calls.clear()
    sw.reset()
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHARPEN", "0")
    out2, meta2 = sw.swap(frame, crop_only=True)
    assert out2 is not None and meta2["swapped"] and not calls


def test_realtime_swapper_precomputes_inswapper_128_donor_eye_detail(monkeypatch) -> None:
    seen: list[tuple[tuple[int, ...], int]] = []

    class _FakeBase:
        def __init__(self, **_kw):
            pass

        def source_identity(self, _src):
            return np.zeros((1, 512), dtype=np.float32), None

        def prepare_source(self, _src):
            return {"embedding": np.zeros((1, 512), dtype=np.float32)}

    def _spy_prepare(_src, tpl=None, size=256, **_kw):
        seen.append((tuple(np.asarray(tpl).shape), int(size)))
        return np.zeros((size, size), dtype=np.float32)

    monkeypatch.setattr(mod, "neural_swap_error", lambda _m: None)
    monkeypatch.setattr(mod, "NeuralFaceSwapper", _FakeBase)
    monkeypatch.setattr(mod, "prepare_donor_eye_detail", _spy_prepare)
    src = np.full((128, 128, 3), 120, dtype=np.uint8)
    sw = mod.RealtimeFaceSwapper(src, model="inswapper", neutralize_donor=False)
    assert seen == [((5, 2), 128)]
    assert sw._donor_eye_detail is not None and sw._donor_eye_detail.shape == (128, 128)
