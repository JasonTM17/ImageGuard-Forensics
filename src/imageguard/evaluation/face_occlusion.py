"""Target-occlusion masks for the face-swap demo.

The classical (Laplacian) swap mask is geometric: it covers the face oval but
cannot cover glasses temples that stick out past the cheeks.  This module
builds a *glasses-frame* mask from the target image with BiSeNet-19
(class 6 = ``eye_g``) and restores only the dark frame pixels on top of the
swapped face.  Lenses stay transparent (the donor's eyes show through), while
the frame remains intact instead of being cut in half.

If BiSeNet is unavailable or the image has no glasses, functions return
``None`` and callers keep the normal swap.  The helper is intentionally lazy:
it imports the neural-swap session only when called, so importing the
classical engine does not require ONNX at module import time.
"""

from __future__ import annotations

import cv2
import numpy as np

from imageguard.forensics.ml.face_detect import detect_primary_face_details


def _eye_ellipses(
    pts: np.ndarray, gray_shape: tuple[int, int], *, scale_x: float, scale_y: float
) -> np.ndarray:
    """Mask of the two eye interiors (exclude pupils/iris from the frame mask)."""
    le, re = np.asarray(pts[0], np.float32), np.asarray(pts[1], np.float32)
    w_e = float(np.linalg.norm(re - le))
    d = float(np.linalg.norm(np.asarray(pts[3:5], np.float32).mean(axis=0) - (le + re) / 2))
    angle = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
    out = np.zeros(gray_shape, np.uint8)
    for eye in (le, re):
        cv2.ellipse(
            out,
            (int(eye[0]), int(eye[1])),
            (max(2, round(scale_x * w_e)), max(2, round(scale_y * d))),
            angle,
            0,
            360,
            255,
            -1,
        )
    return out


def glasses_frame_mask(
    target_bgr: np.ndarray,
    *,
    dark_threshold: int = 120,
    dilate_px: int = 2,
) -> np.ndarray | None:
    """Return a uint8 0/255 mask of the target's glasses *frame*, or None.

    Requires BiSeNet (``models/bisenet_resnet_34.onnx``); the caller's normal
    swap remains unchanged when the model or a face is missing.  Only dark
    pixels inside BiSeNet class 6 are kept, so transparent lenses and skin are
    not frozen from the target.
    """
    if target_bgr.ndim != 3 or target_bgr.shape[2] != 3:
        return None
    try:
        det = detect_primary_face_details(target_bgr)
        if det is None:
            return None
        bbox, _conf, pts = det
        from imageguard.evaluation.neural_swap import (
            _IMAGENET_MEAN,
            _IMAGENET_STD,
            _bisenet_session,
        )

        session = _bisenet_session()
        x, y, w, h = (int(v) for v in bbox)
        if w < 24 or h < 24:
            return None
        crop = target_bgr[y : y + h, x : x + w]
        c512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        inp = (
            (c512.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        ).transpose(2, 0, 1)[None]
        input_name = session.get_inputs()[0].name
        try:
            logits = np.asarray(session.run(["output"], {input_name: np.ascontiguousarray(inp)})[0])[0]
        except Exception:  # noqa: BLE001 - some exports use a numeric output name
            logits = np.asarray(session.run(None, {input_name: np.ascontiguousarray(inp)})[0])[0]
        cls = logits.argmax(axis=0)
        glasses = (cls == 6).astype(np.uint8) * 255
        glasses = cv2.resize(glasses, (w, h), interpolation=cv2.INTER_NEAREST)
        full = np.zeros(target_bgr.shape[:2], np.uint8)
        full[y : y + h, x : x + w] = glasses
        if int(np.count_nonzero(full)) < 200:
            return None

        gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
        frame = ((full > 0) & (gray < int(dark_threshold))).astype(np.uint8) * 255
        # Remove pupils/iris so the donor's eyes remain visible through lenses.
        frame = cv2.bitwise_and(
            frame,
            cv2.bitwise_not(_eye_ellipses(pts, frame.shape, scale_x=0.22, scale_y=0.16)),
        )
        # Remove speckles, bridge tiny gaps, then grow the thin frame slightly.
        frame = cv2.morphologyEx(frame, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        frame = cv2.morphologyEx(frame, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if dilate_px > 0:
            k = 2 * int(dilate_px) + 1
            frame = cv2.dilate(frame, np.ones((k, k), np.uint8))
        frame[:2, :] = 0
        frame[-2:, :] = 0
        frame[:, :2] = 0
        frame[:, -2:] = 0
        frac = float(np.mean(frame > 0))
        if frac < 0.0005 or frac > 0.08:
            return None
        return frame
    except Exception:  # noqa: BLE001 - optional occlusion helper must never break the swap
        return None


def apply_glasses_overlay(
    swapped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    *,
    source_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Restore the target's glasses frame on a swapped face.

    If ``source_bgr`` already wears glasses (same detector), the overlay is
    skipped: preserving the target frame would fight the donor's own frame.
    """
    meta: dict[str, object] = {"glasses_frame_preserved": False}
    if source_bgr is not None:
        source_frame = glasses_frame_mask(source_bgr)
        if source_frame is not None and float(np.mean(source_frame > 0)) >= 0.001:
            meta["glasses_overlay_skipped"] = "source_wears_glasses"
            return swapped_bgr, meta
    frame = glasses_frame_mask(target_bgr)
    if frame is None:
        return swapped_bgr, meta
    soft = cv2.GaussianBlur(frame.astype(np.float32) / 255.0, (0, 0), 1.0)[:, :, None]
    out = swapped_bgr.astype(np.float32) * (1.0 - soft) + target_bgr.astype(np.float32) * soft
    meta["glasses_frame_preserved"] = True
    meta["glasses_frame_frac"] = round(float(np.mean(frame > 0)), 6)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), meta
