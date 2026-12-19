"""Full-frame glasses occlusion (``face_occlusion_full``) — 03/12.

Bản cũ (``face_occlusion.glasses_frame_mask``) chỉ giữ pixel TỐI trong BiSeNet
class 6 nên gọng sáng + tròng kính vẫn bị thay: đo 57,8% / 59,9% pixel vùng gọng
bị hỏng. Bản mới giữ toàn bộ class 6 (trừ mắt): 16,4% / 18,6%.
Test stub BiSeNet + YuNet để không cần ONNX; model-dependent test ở cuối.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation import face_occlusion_full as m

REPO = Path(__file__).resolve().parents[1]


def _face(det=("glasses")):
    """Stub YuNet: mặt ở giữa ảnh, 5 landmark; class 6 là một dải ngang qua mắt."""
    H, W = 120, 160
    bbox = (20, 10, 120, 100)
    pts = np.array(
        [[55.0, 52.0], [105.0, 52.0], [80.0, 68.0], [62.0, 88.0], [98.0, 88.0]],
        np.float64,
    )

    def fake_detect(bgr, *_a, **_k):
        return bbox, 0.9, pts

    def fake_bisenet(crop):
        cls = np.zeros(crop.shape[:2], np.int64)
        h, w = cls.shape
        if det == "glasses":
            # dải "gọng" sáng (KHÔNG tối) — bản cũ sẽ bỏ lọt vì lọc gray<120
            cls[int(h * 0.30) : int(h * 0.42), int(w * 0.15) : int(w * 0.85)] = 6
        return cls

    return H, W, fake_detect, fake_bisenet


def _install(monkeypatch, det="glasses"):
    H, W, fake_detect, fake_bisenet = _face(det)
    monkeypatch.setattr(m, "detect_primary_face_details", fake_detect)
    import imageguard.evaluation.neural_swap as ns

    monkeypatch.setattr(ns, "predict_bisenet_classes", fake_bisenet)
    return np.zeros((H, W, 3), np.uint8)


def test_full_mask_keeps_bright_frame(monkeypatch) -> None:
    """Gọng SÁNG (gray 200) vẫn được giữ — bản cũ lọc gray<120 nên bỏ lọt."""
    img = _install(monkeypatch)
    img[:] = 200  # toàn ảnh sáng → không pixel nào < 120
    got = m.full_glasses_frame_mask(img)
    assert got is not None, "phải giữ gọng sáng"
    mask, bbox = got
    assert bbox == (20, 10, 120, 100)
    assert int(np.count_nonzero(mask)) > 200


def test_full_mask_removes_eye_ellipses(monkeypatch) -> None:
    """Tròng kính nơi có mắt phải trống để mắt nguồn lọt qua."""
    img = _install(monkeypatch)
    mask, _ = m.full_glasses_frame_mask(img, keep_eyes=True)
    # vị trí mắt (theo landmark stub) phải KHÔNG thuộc mask
    assert mask[52, 55] == 0 and mask[52, 105] == 0
    # còn vùng gọng phía trên mắt vẫn thuộc mask
    assert int(np.count_nonzero(mask[35:45, :])) > 50


def test_no_glasses_returns_none(monkeypatch) -> None:
    img = _install(monkeypatch, det="none")
    assert m.full_glasses_frame_mask(img) is None


def test_apply_overlay_restores_target_pixels(monkeypatch) -> None:
    img = _install(monkeypatch)
    img[:] = 200
    swapped = np.full_like(img, 10)  # mặt nguồn: hoàn toàn khác màu
    out, meta = m.apply_full_glasses_overlay(swapped, img)
    assert meta["glasses_frame_preserved"] is True
    assert meta["glasses_mode"] == "full_class6"
    mask, _ = m.full_glasses_frame_mask(img)
    core = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    # pixel lõi vùng gọng phải là pixel GỐC (200), không phải mặt nguồn (10)
    assert float(out[core].mean()) > 150.0


def test_full_glasses_overlay_keeps_the_selected_target(monkeypatch) -> None:
    img = _install(monkeypatch)
    img[:] = 200
    chosen = m.detect_primary_face_details(img)
    scans = []
    monkeypatch.setattr(m, "detect_primary_face_details", lambda frame: scans.append(frame))

    out, meta = m.apply_full_glasses_overlay(
        np.full_like(img, 10), img, face_detection=chosen,
    )

    assert meta["glasses_frame_preserved"] is True
    assert scans == []
    assert out[40, 80].mean() > 150.0


def test_apply_overlay_skipped_when_source_wears_glasses(monkeypatch) -> None:
    img = _install(monkeypatch)
    img[:] = 200
    swapped = np.full_like(img, 10)
    out, meta = m.apply_full_glasses_overlay(swapped, img, source_bgr=img)
    assert meta["glasses_overlay_skipped"] == "source_wears_glasses"
    assert np.array_equal(out, swapped)


def test_apply_overlay_identity_without_glasses(monkeypatch) -> None:
    img = _install(monkeypatch, det="none")
    swapped = np.full_like(img, 10)
    out, meta = m.apply_full_glasses_overlay(swapped, img)
    assert np.array_equal(out, swapped)
    assert meta["glasses_frame_preserved"] is False


def test_bad_shape_returns_none() -> None:
    assert m.full_glasses_frame_mask(np.zeros((10, 10), np.uint8)) is None


def test_classical_swap_glasses_mode_param_exists() -> None:
    """Hàm shipped có ``glasses_mode``; mặc định "dark" giữ hành vi cũ."""
    import inspect

    from imageguard.evaluation.face_swap_demo import synthesize_face_swap_prepared

    sig = inspect.signature(synthesize_face_swap_prepared)
    assert "glasses_mode" in sig.parameters
    assert sig.parameters["glasses_mode"].default == "dark"


_MODEL = (REPO / "models/bisenet_resnet_34.onnx").is_file() and (
    REPO / "data/camera_demo/dev0/camera_orig_f00.png"
).is_file()


@pytest.mark.skipif(not _MODEL, reason="BiSeNet / live capture not installed")
def test_live_glasses_damage_below_threshold() -> None:
    """Model thật: hỏng gọng phải < 25% trên cả hai camera (đo 03/12: 16–19%)."""
    from imageguard.evaluation.face_swap_demo import (
        prepare_source_face,
        synthesize_face_swap_prepared,
    )
    from imageguard.evaluation.neural_swap import predict_bisenet_classes
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    donor = cv2.imread(str(REPO / "data/deepfake-coc-pilot/case-04.png"))
    if donor is None:
        pytest.skip("donor missing")
    prep = prepare_source_face(donor, label="d")
    for dev in ("dev0", "dev1"):
        orig = cv2.imread(str(REPO / f"data/camera_demo/{dev}/camera_orig_f00.png"))
        if orig is None:
            continue
        swap, meta = synthesize_face_swap_prepared(
            orig,
            prep,
            blend_mode="poisson",
            smooth_skin=True,
            preserve_glasses=True,
            glasses_mode="full",
        )
        assert meta["glasses_frame_preserved"] is True
        det = detect_primary_face_details(orig)
        assert det is not None
        x, y, w, h = (int(v) for v in det[0])
        cls = predict_bisenet_classes(orig[y : y + h, x : x + w])
        if cls.shape[:2] != (h, w):
            cls = cv2.resize(
                cls.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
            )
        g = np.zeros(orig.shape[:2], bool)
        g[y : y + h, x : x + w] = cls == 6
        diff = np.abs(orig.astype(np.int16) - swap.astype(np.int16)).mean(axis=2)
        dmg = float(((diff > 8) & g).sum()) / max(float(g.sum()), 1.0) * 100.0
        assert dmg < 25.0, f"{dev}: gọng hỏng {dmg:.1f}% (ngưỡng 25%)"
