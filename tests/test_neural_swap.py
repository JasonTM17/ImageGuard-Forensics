"""Tests neural face-swap (inswapper_128 + arcface) — model thật, skip nếu thiếu."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation import neural_swap
from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    neural_swap_error,
)


def _assets() -> tuple[np.ndarray, np.ndarray]:
    if neural_swap_error() is not None:
        pytest.skip("model neural swap chưa tải (scripts/download_neural_swap.py)")
    captures = sorted(Path("data/captures").glob("camera_burst_dev0_f0*.png"))
    source = Path("data/deepfake-coc-pilot/case-03.png")
    if not captures or not source.is_file():
        pytest.skip("thiếu ảnh mẫu camera/case-03")
    target = cv2.imread(str(captures[0]))
    donor = cv2.imread(str(source))
    assert target is not None and donor is not None
    return target, donor


def test_neural_swap_covers_face_and_changes_pixels() -> None:
    target, donor = _assets()
    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    assert prepared["embedding"].shape == (1, 512)

    swapped, meta = swapper.swap(target, prepared)
    assert swapped.shape == target.shape
    assert swapped.dtype == np.uint8
    assert not np.array_equal(swapped, target)
    # auto ưu tiên hyperswap nếu đã tải, fallback inswapper
    assert meta["engine"].startswith(("inswapper_128", "hyperswap_256"))
    # mask phủ trọn vùng mặt: >5% khung (ellipse 128 bán trục 58×72)
    assert meta["mask_area_frac"] > 0.05


def test_neural_swap_identity_and_pose_transfer() -> None:
    """Regression 'sát khuôn mặt': mặt ghép phải MANG danh tính nguồn,
    giữ đúng vị trí/pose mặt đích và không phá vỡ nền khung hình.

    - cos_src (ArcFace swapped↔donor) > 0.30 — identity chuyển giao thật,
      không phải "gắn như không gắn" (đo cross-swap 2026-12-02: 0.62).
    - landmark drift sau swap < 15% đường chéo bbox — mặt bám đúng chỗ.
    - SSIM khung (ngoài vùng ghép) > 0.90 — nền không bị xới.
    """
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        _align_face,
        _embedding_from_aligned,
    )
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    target, donor = _assets()
    det_t = detect_primary_face_details(target)
    assert det_t is not None, "ảnh mẫu phải có mặt"
    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    swapped, meta = swapper.swap(target, prepared)

    det_s = detect_primary_face_details(swapped)
    assert det_s is not None, "swap xong vẫn phải thấy mặt đúng vị trí"

    def _emb(img: np.ndarray) -> np.ndarray:
        det = detect_primary_face_details(img)
        aligned, _ = _align_face(img, det[2], ARC_DST, 112)
        e = _embedding_from_aligned(aligned).reshape(-1)
        return e / np.linalg.norm(e)

    cos_src = float(_emb(swapped) @ _emb(donor))
    cos_tgt = float(_emb(swapped) @ _emb(target))
    assert cos_src > 0.30, f"identity nguồn không chuyển giao (cos_src={cos_src:.3f})"
    assert cos_src > cos_tgt + 0.10, (
        f"mặt ghép vẫn là mặt đích (cos_src={cos_src:.3f} cos_tgt={cos_tgt:.3f})"
    )

    drift = float(
        np.mean(
            np.linalg.norm(np.asarray(meta["landmarks"]) - np.asarray(det_t[2]), axis=1)
        )
    )
    face_diag = float(np.hypot(det_t[0][2], det_t[0][3]))
    assert drift < 0.15 * face_diag, f"mặt trôi khỏi vị trí đích ({drift:.1f}px)"

    gray_a = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray_b = cv2.cvtColor(swapped, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(gray_a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gray_b, (11, 11), 1.5)
    sa = cv2.GaussianBlur(gray_a * gray_a, (11, 11), 1.5) - mu_a * mu_a
    sb = cv2.GaussianBlur(gray_b * gray_b, (11, 11), 1.5) - mu_b * mu_b
    sab = cv2.GaussianBlur(gray_a * gray_b, (11, 11), 1.5) - mu_a * mu_b
    ssim = float(
        (
            ((2 * mu_a * mu_b + c1) * (2 * sab + c2))
            / ((mu_a**2 + mu_b**2 + c1) * (sa + sb + c2))
        ).mean()
    )
    assert ssim > 0.90, f"nền khung bị phá (ssim={ssim:.3f})"


def test_neural_swap_requires_models(monkeypatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"
    monkeypatch.setattr(neural_swap, "INSWAPPER_PATH", missing)
    monkeypatch.setattr(neural_swap, "INSWAPPER_FUSION_PATH", missing)
    issue = neural_swap_error("inswapper")
    assert issue is not None and "inswapper" in issue
    with pytest.raises(ValueError, match="download_neural_swap"):
        NeuralFaceSwapper(model="inswapper")


def test_invalid_engine_rejected_in_video_control(tmp_path: Path) -> None:
    from imageguard.evaluation.video_deepfake_demo import (
        run_video_deepfake_control,
    )

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="engine"):
        run_video_deepfake_control(
            tmp_path / "nope.mp4",
            tmp_path / "out",
            source_bgr=blank,
            engine="bogus",
        )


def test_one_euro_filter_and_local_shading() -> None:
    from imageguard.evaluation.neural_swap import (
        OneEuroLandmarkFilter,
        _match_local_shading,
    )

    filt = OneEuroLandmarkFilter(fps=24.0)
    base = np.array(
        [
            [100.0, 100.0],
            [160.0, 100.0],
            [130.0, 130.0],
            [110.0, 160.0],
            [150.0, 160.0],
        ],
        np.float32,
    )
    rng = np.random.default_rng(11)
    outputs = [
        filt.filter(base + rng.normal(0.0, 2.0, size=base.shape).astype(np.float32))
        for _ in range(12)
    ]
    raw_var = float(np.var([rng.normal(0.0, 2.0, size=base.shape) for _ in range(12)]))
    filt_var = float(np.var(np.stack(outputs) - base))
    assert filt_var < raw_var

    # Local shading shifts illumination toward target crop inside mask
    face = np.full((64, 64, 3), 180, dtype=np.uint8)
    target = np.full((64, 64, 3), 90, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.float32)
    shaded = _match_local_shading(face, target, mask, strength=0.8)
    assert shaded.dtype == np.uint8
    assert float(shaded.mean()) < float(face.mean()) - 25.0


def test_68pt_refinement_and_boost2_and_enhance() -> None:
    target, donor = _assets()
    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    swapped, meta = swapper.swap(
        target, prepared, boost=2 if swapper.model == "hyperswap" else 1, enhance=True
    )
    assert swapped.shape == target.shape
    assert meta["local_shading"] is True
    assert "landmarks_68_used" in meta
    if neural_swap.fan68_available():
        assert meta["landmarks_68_used"] is True
        assert meta["nonrigid_tps_used"] is True
    assert meta["micrograin"] is True
    if neural_swap.gfpgan_available():
        assert meta["enhanced"] is True


def test_tps_warp_crop_identity_and_translation() -> None:
    from imageguard.evaluation.neural_swap import _tps_warp_crop

    img = np.zeros((96, 96, 3), dtype=np.uint8)
    cv2.circle(img, (48, 48), 10, (255, 255, 255), -1)
    pts = np.array(
        [[30.0, 30.0], [66.0, 30.0], [48.0, 48.0], [34.0, 66.0], [62.0, 66.0]],
        dtype=np.float32,
    )
    same = _tps_warp_crop(img, pts, pts, grid_step=8, reg=12.0)
    assert same.shape == img.shape
    assert (
        float(np.mean(np.abs(same.astype(np.float32) - img.astype(np.float32)))) < 1.0
    )

    dst = pts.copy()
    dst[:, 0] += 3.0
    warped = _tps_warp_crop(img, pts, dst, grid_step=8, reg=12.0)
    ys, xs = np.where(warped[:, :, 0] > 180)
    assert ys.size > 50 and float(np.mean(xs)) > 49.5
