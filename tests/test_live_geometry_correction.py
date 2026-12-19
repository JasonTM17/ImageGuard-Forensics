"""Regression H2 (plan 261210): correction cho detection/mesh stale phải xử lý
rotation + scale, không chỉ translation thuần — và khi correction không tin được
thì không được âm thầm dùng mốc cũ hoàn toàn không bù.

Baseline đo bằng ``scripts/verify_live_face_fit.py`` (control self-swap, lỗi
hình học pipeline thuần, chuẩn hoá theo eye-span):

========================  ==========  ============
case                      mesh p95    ghi chú
========================  ==========  ============
sync hoàn hảo (motion)    0,006–0,011 paste machinery gần như hoàn hảo
stale1 shift OK (shiftx)  0,012       translation đủ cho tịnh tiến thuần
stale1 scale 1,06         0,051–0,054 translation KHÔNG đủ cho scale
stale1 rot ±12°           0,052–0,074 ``track_face_translation`` trả None →
                                      live fallback dùng mốc CŨ không bù
========================  ==========  ============

Ngưỡng chấp nhận của plan: sai số chuẩn hoá p95/mean ≤ 0,08 eye-span cho
rotation/tilt mạnh; 0,05 cho chuyển động vừa. Test này mô phỏng đúng ngữ cảnh
live: detection khung trước + correction → so với ground-truth affine.

Fail trên mã hiện tại vì ``track_face_translation`` chỉ ước lượng tịnh tiến và
trả None khi quay; không có đường correction nào xử lý similarity transform.
Pass khi Phase 3 đưa correction xoay/scale-aware (hoặc policy fail-closed tương
đương về độ chính xác) vào đường live.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / "data/demo_samples/demo_live_orig_364d33d2.png"

# Ngưỡng plan cho rotation mạnh (chuẩn hoá theo eye-span).
MAX_NORM_ERR_ROT = 0.08
MAX_NORM_ERR_SCALE = 0.05


def _load_base() -> tuple[np.ndarray, tuple, np.ndarray] | None:
    """Khung camera thật + detection YuNet (bbox, conf, pts5)."""
    if not TARGET.is_file():
        return None
    from imageguard.forensics.ml.face_detect import (
        detect_primary_face_details,
        yunet_integrity_error,
    )

    if yunet_integrity_error() is not None:
        return None
    raw = np.fromfile(str(TARGET), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    det = detect_primary_face_details(frame, 640)
    if det is None:
        return None
    return frame, det[0], np.asarray(det[2], dtype=np.float32)


def _correct_like_live(
    frame0: np.ndarray,
    frame1: np.ndarray,
    bbox: tuple,
    pts0: np.ndarray,
) -> np.ndarray:
    """Mô phỏng đúng semantics correction của live hiện tại.

    Correction thành công → mốc đã hiệu chỉnh; thất bại (None) → live giữ mốc
    cũ tại chỗ (không còn render mốc cũ không bù trên khung mới: compositor
    nhận det=None — xem ``live_demo_dialog._on_live_tick``). Test là behavioral
    contract của đường correction chung, không phải test một hàm cụ thể.
    """
    from imageguard.evaluation.tracker_compositor import correct_stale_face_pose

    out = correct_stale_face_pose(frame0, frame1, bbox, pts0)
    if out is not None:
        return np.asarray(out, dtype=np.float32)
    return np.asarray(pts0, dtype=np.float32)


def _norm_err(pts_est: np.ndarray, pts_gt: np.ndarray) -> float:
    span = float(np.linalg.norm(pts_gt[0] - pts_gt[1]))
    assert span > 8.0
    err = np.linalg.norm(pts_est - pts_gt, axis=1).mean()
    return float(err) / span


def _warp(frame: np.ndarray, mat: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.warpAffine(
        frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


@pytest.mark.skipif(not TARGET.is_file(), reason="thiếu asset camera chuẩn")
@pytest.mark.parametrize("angle", (12.0, -12.0))
def test_stale_correction_rotation_accuracy(angle: float) -> None:
    base = _load_base()
    if base is None:
        pytest.skip("YuNet/detection không khả dụng")
    frame0, bbox, pts0 = base
    center = (float(pts0[2][0]), float(pts0[2][1]))  # nose tip
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    frame1 = _warp(frame0, mat)
    pts1_gt = cv2.transform(pts0.reshape(-1, 1, 2).astype(np.float64), mat).reshape(-1, 2)
    corrected = _correct_like_live(frame0, frame1, bbox, pts0)
    err = _norm_err(corrected, pts1_gt.astype(np.float32))
    assert err <= MAX_NORM_ERR_ROT, (
        f"correction stale dưới rotation {angle:+.0f}° lệch {err:.3f} eye-span "
        f"(ngưỡng {MAX_NORM_ERR_ROT}) — live đang dùng mốc cũ translation-only/không bù"
    )


@pytest.mark.skipif(not TARGET.is_file(), reason="thiếu asset camera chuẩn")
def test_stale_correction_scale_accuracy() -> None:
    base = _load_base()
    if base is None:
        pytest.skip("YuNet/detection không khả dụng")
    frame0, bbox, pts0 = base
    center = (float(pts0[2][0]), float(pts0[2][1]))
    mat = cv2.getRotationMatrix2D(center, 0.0, 1.06)
    frame1 = _warp(frame0, mat)
    pts1_gt = cv2.transform(pts0.reshape(-1, 1, 2).astype(np.float64), mat).reshape(-1, 2)
    corrected = _correct_like_live(frame0, frame1, bbox, pts0)
    err = _norm_err(corrected, pts1_gt.astype(np.float32))
    assert err <= MAX_NORM_ERR_SCALE, (
        f"correction stale dưới scale 1,06 lệch {err:.3f} eye-span "
        f"(ngưỡng {MAX_NORM_ERR_SCALE})"
    )


@pytest.mark.skipif(not TARGET.is_file(), reason="thiếu asset camera chuẩn")
def test_stale_correction_translation_still_works() -> None:
    """Tịnh tiến thuần vốn đã hoạt động — giữ như control không được regression."""
    base = _load_base()
    if base is None:
        pytest.skip("YuNet/detection không khả dụng")
    frame0, bbox, pts0 = base
    mat = np.array([[1.0, 0.0, 24.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    frame1 = _warp(frame0, mat)
    pts1_gt = pts0 + np.array([24.0, 0.0], dtype=np.float32)
    corrected = _correct_like_live(frame0, frame1, bbox, pts0)
    err = _norm_err(corrected, pts1_gt)
    assert err <= MAX_NORM_ERR_SCALE, (
        f"correction tịnh tiến thuần lệch {err:.3f} eye-span — regression đường cũ"
    )
