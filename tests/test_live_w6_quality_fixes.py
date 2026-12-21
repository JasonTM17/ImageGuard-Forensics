"""Hồi quy W6 (18/12/2026): giữ nét alignment/preview và đường restore crop.

Bằng chứng đo trên clip 720p: warp align INTER_LINEAR làm mất ~45% độ nét
round-trip; đổi INTER_CUBIC nâng tỉ lệ sau ghép 0,849 -> 0,969. Qt preview
scale tốn ~22 ms so với cv2 INTER_AREA ~6,6 ms. Các test dưới khoá các hành vi
này để không quay lại đường mờ/chậm cũ.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.evaluation import neural_swap as ns
from imageguard.evaluation import tracker_compositor as tc
from imageguard.evaluation.face_mesh import (
    EYE_CONTOURS,
    EYE_DETAIL_POINTS,
    IRIS_CENTERS,
    MESH_CONTROL_POINTS,
    mesh_anchors,
)
from imageguard.evaluation.realtime_swap import _sharpen_live_crop
from imageguard.evaluation.tracker_compositor import (
    FaceTrackerCompositor,
    live_motion_reference,
)


def test_alignment_warps_use_inter_cubic(monkeypatch) -> None:
    flags: list[int] = []
    original = ns.cv2.warpAffine

    def spy(src, mat, dsize, *args, **kwargs):
        flags.append(int(kwargs.get("flags", cv2.INTER_LINEAR)))
        return original(src, mat, dsize, *args, **kwargs)

    monkeypatch.setattr(ns.cv2, "warpAffine", spy)
    frame = np.full((240, 320, 3), 90, np.uint8)
    pts = np.array(
        [[120.0, 100.0], [180.0, 100.0], [150.0, 128.0], [130.0, 160.0], [170.0, 160.0]],
        dtype=np.float32,
    )
    dst = pts.copy()
    aligned, _mat, meta = ns.align_face_gated(frame, pts, dst, 256)
    assert aligned.shape == (256, 256, 3)
    assert "alignment_fallback" in meta
    aligned2, _mat2 = ns._align_face(frame, pts, dst, 256)
    assert aligned2.shape == (256, 256, 3)
    assert len(flags) == 2
    assert all(flag == cv2.INTER_CUBIC for flag in flags)


def _expression_mesh() -> np.ndarray:
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(MESH_CONTROL_POINTS)] = (
        (75, 90), (105, 90), (90, 83), (90, 97),
        (151, 90), (181, 90), (166, 83), (166, 97),
        (128, 124), (128, 100), (111, 127), (145, 127),
        (106, 164), (150, 164), (128, 158), (128, 170),
        (128, 162), (128, 166), (108, 164), (148, 164),
        (118, 158), (138, 158), (118, 169), (138, 169),
        (128, 50), (65, 70), (191, 70), (60, 125),
        (196, 125), (73, 183), (183, 183), (128, 215),
    )
    angle = np.linspace(np.pi, -np.pi, 16, endpoint=False)
    for index, (center, aperture) in enumerate(((90, 7.0), (166, 7.0))):
        mesh[list(EYE_CONTOURS[index])] = np.column_stack(
            (center + 15 * np.cos(angle), 90 + aperture * np.sin(angle))
        )
        mesh[list(EYE_DETAIL_POINTS[index][-3:])] = (
            (center - 8, 70), (center, 68), (center + 8, 70),
        )
        mesh[IRIS_CENTERS[index]] = (center, 90)
    return mesh


def test_compositor_rgb_fallback_remap_is_cubic(monkeypatch) -> None:
    mesh = _expression_mesh()
    depth = np.linspace(-8, 8, len(mesh), dtype=np.float32)
    camera = np.full((256, 256, 3), 70, np.uint8)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(mesh)
    comp.update(
        camera,
        anchors,
        face_crop=np.full_like(camera, 145),
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32),
        motion_ref=live_motion_reference(camera),
        mesh_landmarks=mesh,
        mesh_view=(0.0, 0.0, 1.0),
        mesh_depth=depth,
        generated_mesh=mesh,
        crop_fit_offsets=None,
    )
    calls: list[tuple[tuple[int, ...], int]] = []
    original = tc.cv2.remap

    def spy(src, map1, map2, interpolation, *args, **kwargs):
        calls.append((tuple(src.shape), int(interpolation)))
        return original(src, map1, map2, interpolation, *args, **kwargs)

    monkeypatch.setattr(tc.cv2, "remap", spy)
    _, state = comp.composite(
        camera,
        anchors,
        mesh_landmarks=mesh,
        mesh_current=True,
        mesh_view=(0.0, 0.0, 1.0),
        mesh_depth=depth,
    )
    assert state == "pasted"
    face_remaps = [flag for shape, flag in calls if shape == (256, 256, 3)]
    assert face_remaps and cv2.INTER_CUBIC in face_remaps


def test_sharpen_live_crop_w6_strength_keeps_halo_controlled() -> None:
    base = np.full((128, 128, 3), 120, np.uint8)
    cv2.circle(base, (64, 64), 24, (170, 150, 140), -1)
    cv2.line(base, (40, 55), (88, 55), (70, 60, 55), 2)
    soft = cv2.GaussianBlur(base, (5, 5), 1.4)
    cam = soft.copy()
    lab = cv2.cvtColor(cam, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = np.ones((128, 128), np.float32)
    before = float(cv2.Laplacian(cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    out = _sharpen_live_crop(soft, lab, mask)
    after = float(cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert after > before * 1.5
    assert out.dtype == np.uint8 and out.shape == soft.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 255.0


def test_live_preview_downscales_before_hud_with_cv2_fast_path(monkeypatch) -> None:
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    source = np.full((720, 1280, 3), 85, np.uint8)
    source[300:420, 500:620] = (190, 170, 150)
    calls: list[int] = []
    original = cv2.resize

    def spy(src, dsize, *args, **kwargs):
        calls.append(int(kwargs.get("interpolation", cv2.INTER_LINEAR)))
        return original(src, dsize, *args, **kwargs)

    monkeypatch.setattr(cv2, "resize", spy)
    fitted, scale = LiveDemoStudioDialog._fit_live_preview_bgr(source, 959, 539)
    fit = min(959 / 1280, 539 / 720)
    expected_size = (round(720 * fit), round(1280 * fit))
    assert fitted.shape[:2] == expected_size
    assert scale == pytest.approx(expected_size[1] / 1280.0, rel=1e-3)
    assert calls and calls[-1] == cv2.INTER_LINEAR

    image = LiveDemoStudioDialog._build_live_preview_image(source, 959, 539)
    assert (image.width(), image.height()) == (expected_size[1], expected_size[0])

    # HUD phải vẽ được trên ảnh nhỏ với toạ độ đã scale, không copy full-res.
    face = ((500, 300, 120, 120), np.float32([[520, 340], [600, 340], [560, 370], [530, 400], [590, 400]]))
    hud = LiveDemoStudioDialog._draw_live_preview_hud(
        fitted, face, "EP: CUDA", 28.0, (110.0, 0.0, 150.0, ""), scale=scale,
    )
    assert hud.shape == fitted.shape
    assert not np.array_equal(hud, fitted)


def test_hud_cache_size_does_not_follow_blank_panel_width():
    from imageguard.ui.widgets.camera_utils import _hud_text_overlay

    def storage(width):
        payload = _hud_text_overlay("CUDA", "", width, 33)
        assert payload is not None
        return sum(v.nbytes for v in payload if isinstance(v, np.ndarray))

    assert 0 < storage(1920) == storage(320)


@pytest.mark.parametrize(("height", "width"), [(5, 8), (34, 53), (95, 1280)])
def test_cached_hud_matches_full_rgba_and_preserves_capture(height, width):
    from PIL import Image, ImageDraw

    from imageguard.ui.widgets import camera_utils as camera

    status, warning = "CUDA · 25 FPS", "Vùng sáng cao"
    bar_h = min(height, 55)
    rgba = Image.new("RGBA", (width, bar_h))
    draw = ImageDraw.Draw(rgba)
    draw.text((10, 6), status, font=camera._hud_font(), fill=(248, 250, 252, 255))
    draw.text((10, 28), warning, font=camera._hud_font(), fill=(253, 224, 71, 255))
    pixels = np.asarray(rgba)
    alpha = pixels[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    text = pixels[..., 2::-1].astype(np.float32)
    rng = np.random.default_rng(647)
    for copy in (True, False):
        frame = rng.integers(0, 256, (height, width + 5, 3), dtype=np.uint8)[:, :width]
        original = frame.copy()
        expected = frame.copy()
        bar = expected[:bar_h]
        tint = np.full_like(bar, (15, 23, 42))
        cv2.addWeighted(tint, 0.62, bar, 0.38, 0.0, dst=bar)
        blended = bar.astype(np.float32) * (1.0 - alpha) + text * alpha
        bar[:] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
        out = camera.draw_live_hud(frame, status_line=status, warning_line=warning, copy=copy)
        assert (out is frame) is not copy
        np.testing.assert_array_equal(out, expected)
        if copy:
            np.testing.assert_array_equal(frame, original)


def test_live_inference_tolerates_short_detector_lag(qtbot, tmp_path, monkeypatch) -> None:
    """Detector trễ 2–3 khung vẫn phải chạy inference để texture không chết cứng."""
    pytest.importorskip("PySide6")
    import threading

    from imageguard.evaluation import neural_swap
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _model=None: None)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    analysis, _history = build_services(
        db_path=tmp_path / "lag.db", artifacts_root=tmp_path / "lag_art"
    )
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_running.set()
    donor = tmp_path / "donor.png"
    donor.write_bytes(b"x")
    called = threading.Event()
    frame = np.zeros((120, 160, 3), np.uint8)
    points = np.zeros((5, 2), np.float32)
    det = ((30, 20, 60, 70), 0.99, points)

    class FakeSwapper:
        def swap(self, snap, *, crop_only, mesh_landmarks=None, face_detection=None):
            called.set()
            return snap, {"landmarks": face_detection[2].tolist()}

    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda *a, **k: FakeSwapper())
    dlg._det_latest = (2, frame, det)
    dlg._cam_latest_frame = frame
    dlg._cam_frame_seq = 5  # lag 3 khung: trước W6 bị bỏ qua vì >1
    try:
        dlg._schedule_live_neural_swap(donor)
        assert called.wait(3.0)
        qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=3000)
    finally:
        dlg.close()


def test_live_3d_wait_does_not_flash_raw_after_first_texture(qtbot, tmp_path, monkeypatch) -> None:
    """Sau khi đã có texture live, một khung thiếu fit_3d ngắn không được nháy mặt thật."""
    pytest.importorskip("PySide6")
    import time

    from imageguard.evaluation.tracker_compositor import live_motion_reference
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    analysis, _history = build_services(
        db_path=tmp_path / "wait3d.db", artifacts_root=tmp_path / "wait3d_art"
    )
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    frame = np.zeros((120, 160, 3), np.uint8)
    swapped = np.full_like(frame, 200)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)

    class Compositor:
        def __init__(self) -> None:
            self.last_decision: dict = {}
            self.updates = 0

        def update(self, *_args, **_kwargs):
            self.updates += 1

        def composite(self, _image, _points, **_kwargs):
            self.last_decision = {"fit_3d": bool(_kwargs.get("mesh_current")), "reason": "pasted"}
            return swapped, "pasted"

    comp = Compositor()
    dlg._live_mesh_requested = True
    dlg._live_effective_engine = "neural"
    dlg._live_swap_ready = True
    dlg._live_neural_result = swapped
    dlg._live_neural_prev_pts = np.ones((5, 2), np.float32)
    dlg._live_neural_meta = {
        "source_seq": 10, "inference_finished_at": time.perf_counter(),
        "mesh_landmarks": mesh, "mesh_depth": depth,
    }
    dlg._live_swap_fresh = True
    generation = dlg._live_swap_gen
    try:
        shown, info = dlg._compose_live_frame(comp, generation, frame, None, None, False, 12)
        assert not shown[2] and info["reason"] == "waiting_3d"
        # A ready flag and two unfitted crops cannot certify a first 3D paste.
        dlg._live_swap_fresh = True
        waiting, _ = dlg._compose_live_frame(comp, generation, frame, None, None, False, 13)
        assert not waiting[2] and comp.updates == 0
        # Establish the actual fitted texture whose continuity we test below.
        crop = swapped[:, :120].copy()
        view = (0.0, 0.0, 1.0)
        dlg._live_neural_meta = {
            "source_seq": 16, "inference_finished_at": time.perf_counter(),
            "mesh_landmarks": mesh, "mesh_depth": depth, "mesh_view": view,
            "face_crop": crop, "crop_mat": np.eye(2, 3, dtype=np.float32),
            "crop_mask": np.ones(crop.shape[:2], np.float32), "generated_mesh": mesh,
            "crop_fit_offsets": np.zeros((*crop.shape[:2], 2), np.float32),
            "motion_ref": live_motion_reference(crop), "alignment_method": "3d_metric",
        }
        dlg._live_swap_fresh = True
        first, fit = dlg._compose_live_frame(comp, generation, frame, None, mesh, True, 16, view, depth)
        assert first[2] and fit["fit_3d"] and comp.updates == 1
        dlg._live_neural_meta = {
            "source_seq": 18, "inference_finished_at": time.perf_counter(),
            "mesh_landmarks": mesh, "mesh_depth": depth,
        }
        dlg._live_swap_fresh = True
        shown2, info2 = dlg._compose_live_frame(comp, generation, frame, None, None, False, 19)
        assert shown2[2] is True and shown2[0] is swapped, info2
        assert not info2["fit_3d"] and info2["seq_gap"] == 3 and comp.updates == 1
    finally:
        dlg.close()
