"""Unit tests for the target-glasses occlusion helper (no ONNX/face assets)."""

from __future__ import annotations

import cv2
import numpy as np

import imageguard.evaluation.face_occlusion as occlusion


class _FakeInput:
    name = "input"


class _FakeBiSeNet:
    def get_inputs(self):
        return [_FakeInput()]

    def run(self, _names, _feed):
        # 19-class logits at 512×512; class 6 = eye_g (glasses) everywhere.
        logits = np.full((1, 19, 512, 512), -10.0, dtype=np.float32)
        logits[0, 6, :, :] = 10.0
        return [logits]


def _target_with_glasses() -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray]:
    img = np.full((240, 320, 3), 190, dtype=np.uint8)
    # Dark rectangular frame around both eyes, plus dark pupils.
    cv2.rectangle(img, (86, 84), (238, 140), (20, 20, 25), 6)
    cv2.circle(img, (120, 112), 7, (15, 15, 15), -1)
    cv2.circle(img, (200, 112), 7, (15, 15, 15), -1)
    bbox = (60, 60, 200, 140)
    pts = np.array(
        [[120, 112], [200, 112], [160, 140], [132, 164], [188, 164]],
        dtype=np.float32,
    )
    return img, bbox, pts


def test_glasses_frame_mask_keeps_frame_and_excludes_pupils(monkeypatch) -> None:
    from imageguard.evaluation import neural_swap

    img, bbox, pts = _target_with_glasses()
    monkeypatch.setattr(
        occlusion, "detect_primary_face_details", lambda _img: (bbox, 0.99, pts)
    )
    monkeypatch.setattr(neural_swap, "_bisenet_session", lambda: _FakeBiSeNet())

    mask = occlusion.glasses_frame_mask(img)
    assert mask is not None
    assert mask.shape == img.shape[:2]
    # Top bar of the frame is preserved; pupils and skin are not.
    assert int(mask[87, 120]) == 255
    assert int(mask[112, 120]) == 0
    assert int(mask[112, 160]) == 0
    assert 0.0 < float(np.mean(mask > 0)) < 0.08


def test_apply_glasses_overlay_restores_target_frame(monkeypatch) -> None:
    from imageguard.evaluation import neural_swap

    img, bbox, pts = _target_with_glasses()
    monkeypatch.setattr(
        occlusion, "detect_primary_face_details", lambda _img: (bbox, 0.99, pts)
    )
    monkeypatch.setattr(neural_swap, "_bisenet_session", lambda: _FakeBiSeNet())
    swapped = img.copy()
    swapped[80:150, 80:250] = (210, 120, 120)  # donor-like skin rectangle

    out, meta = occlusion.apply_glasses_overlay(swapped, img)
    assert meta["glasses_frame_preserved"] is True
    assert int(out[87, 120].mean()) < 80  # frame restored from target
    assert np.array_equal(out[112, 160], swapped[112, 160])  # lens/face stays swapped
    assert int(out[200, 20].mean()) == int(swapped[200, 20].mean())


def test_glasses_overlay_skips_when_donor_wears_glasses(monkeypatch) -> None:
    from imageguard.evaluation import neural_swap

    img, bbox, pts = _target_with_glasses()
    monkeypatch.setattr(
        occlusion, "detect_primary_face_details", lambda _img: (bbox, 0.99, pts)
    )
    monkeypatch.setattr(neural_swap, "_bisenet_session", lambda: _FakeBiSeNet())
    swapped = img.copy()
    out, meta = occlusion.apply_glasses_overlay(swapped, img, source_bgr=img)
    assert meta["glasses_frame_preserved"] is False
    assert meta.get("glasses_overlay_skipped") == "source_wears_glasses"
    assert np.array_equal(out, swapped)
