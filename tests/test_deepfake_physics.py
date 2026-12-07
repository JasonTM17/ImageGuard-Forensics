"""Tests cho DeepfakePhysics (``deepfake_physics``) — Native-Grid CFA/SRM & FFT."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import ImageDocument
from imageguard.evaluation.face_swap_demo import default_demo_face_paths
from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    gfpgan_available,
    neural_swap_error,
)
from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics, detect_chroma_420
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.forensics.registry import load_method


def _doc(
    bgr: np.ndarray, *, layout: str = "single", split_x: int | None = None
) -> ImageDocument:
    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr,
        width=w,
        height=h,
        channels=3 if bgr.ndim == 3 else 1,
        image_format="png",
        sha256="a" * 64,
        file_bytes=int(bgr.nbytes),
        file_name="probe.png",
        exif={},
        capture_layout=layout,
        capture_split_x=split_x,
    )


def test_registry_and_contract_guards() -> None:
    cfg = load_thresholds()
    m = load_method("deepfake_physics")
    assert isinstance(m, DeepfakePhysics)

    blank = np.full((128, 128, 3), 120, dtype=np.uint8)
    dual_res = m.analyze(_doc(blank, layout="dual_side_by_side", split_x=64), cfg)
    assert dual_res.method is MethodName.DEEPFAKE_PHYSICS
    assert dual_res.verdict is Verdict.NOT_APPLICABLE
    assert dual_res.evidence["unavailable_reason"] == "unsupported_capture_layout"

    gray = np.full((128, 128), 120, dtype=np.uint8)
    gray_res = m.analyze(_doc(gray), cfg)
    assert gray_res.verdict is Verdict.NOT_APPLICABLE
    assert gray_res.evidence["unavailable_reason"] == "grayscale_unsupported"


def test_detect_chroma_420_distinguishes_subsampled_chroma() -> None:
    rng = np.random.default_rng(7)
    clean = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
    is_420_clean, ratio_clean = detect_chroma_420(clean)
    assert not is_420_clean
    assert ratio_clean > 0.85

    # Simulate exact 4:2:0 2x2 chroma replication in YCrCb space
    ycc = cv2.cvtColor(clean, cv2.COLOR_BGR2YCrCb)
    for ch in (1, 2):
        sub = cv2.resize(ycc[:, :, ch], (64, 64), interpolation=cv2.INTER_AREA)
        ycc[:, :, ch] = cv2.resize(sub, (128, 128), interpolation=cv2.INTER_NEAREST)
    sub_bgr = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    is_420_sub, ratio_sub = detect_chroma_420(sub_bgr)
    assert is_420_sub
    assert ratio_sub < 0.72


def test_real_captures_vs_neural_swap_separation() -> None:
    if yunet_integrity_error() is not None or neural_swap_error() is not None:
        pytest.skip("Thiếu YuNet hoặc neural swap ONNX")
    captures = sorted(Path("data/captures").glob("camera_burst_dev0_f0*.png"))
    _target, donor_path = default_demo_face_paths(Path("data"))
    if len(captures) < 3 or donor_path is None:
        pytest.skip("Thiếu ảnh mẫu camera_burst hoặc mặt nguồn")

    cfg = load_thresholds()
    detector = DeepfakePhysics()
    swapper = NeuralFaceSwapper()
    donor = cv2.imread(str(donor_path))
    assert donor is not None
    src = swapper.prepare_source(donor)

    has_gfp = gfpgan_available()
    for p in captures[:3]:
        real_img = cv2.imread(str(p))
        assert real_img is not None
        r_real = detector.analyze(_doc(real_img), cfg)
        assert r_real.verdict is Verdict.NO_INDICATION
        assert r_real.score is not None and r_real.score <= 0.25

        fake_img, _meta = swapper.swap(real_img, src, enhance=False)
        r_fake = detector.analyze(_doc(fake_img), cfg)
        assert r_fake.verdict is Verdict.SUSPICIOUS_INDICATION
        assert r_fake.score is not None and r_fake.score >= 0.60
        assert r_fake.mask is not None and np.any(r_fake.mask > 0)
        assert r_fake.heatmap is not None and r_fake.heatmap.shape == fake_img.shape[:2]
        assert r_fake.heatmap.dtype == np.float32
        assert float(r_fake.heatmap.min()) >= 0.0 and float(r_fake.heatmap.max()) <= 1.0
        assert "bag8_gap" in r_fake.evidence and "xray_seam_gap" in r_fake.evidence
        assert {"s_cfa", "s_cd", "s_fft", "s_grid", "s_bag", "s_xray"} <= set(
            r_fake.evidence["components"]
        )

        if has_gfp:
            fake_gfp, _meta2 = swapper.swap(real_img, src, enhance=True)
            r_gfp = detector.analyze(_doc(fake_gfp), cfg)
            assert r_gfp.verdict is Verdict.SUSPICIOUS_INDICATION
            assert r_gfp.score is not None and r_gfp.score >= 0.60
            assert (
                r_gfp.heatmap is not None and r_gfp.heatmap.shape == fake_gfp.shape[:2]
            )


def test_420_resampling_wavelet_cues_zero_fpr_on_real_jpegs() -> None:
    if yunet_integrity_error() is not None:
        pytest.skip("Thiếu YuNet ONNX")
    captures = sorted(Path("data/captures").glob("*.png"))
    if not captures:
        pytest.skip("Thiếu ảnh mẫu thật trong data/captures")

    cfg = load_thresholds()
    detector = DeepfakePhysics()
    for idx, p in enumerate(captures[:3]):
        img = cv2.imread(str(p))
        assert img is not None
        ok, jpg_bytes = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        assert ok
        jpg_img = cv2.imdecode(jpg_bytes, cv2.IMREAD_COLOR)
        res_jpg = detector.analyze(_doc(jpg_img), cfg)
        assert res_jpg.verdict is not Verdict.SUSPICIOUS_INDICATION
        assert "dwt_hh_deficit" in res_jpg.evidence
        assert "dct8_zero_deficit" in res_jpg.evidence
        assert {"s_dwt", "s_dct"} <= set(res_jpg.evidence["components"])

        # Khẳng định nhánh subsampling 4:2:0 tường minh giữ 0% FPR trên ảnh thật.
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        h2, w2 = max(2, img.shape[0] // 2), max(2, img.shape[1] // 2)
        for ch in (1, 2):
            sub = cv2.resize(ycc[:, :, ch], (w2, h2), interpolation=cv2.INTER_AREA)
            ycc[:, :, ch] = cv2.resize(
                sub, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        img_420 = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        res_420 = detector.analyze(_doc(img_420), cfg)
        assert res_420.evidence.get("chroma_420_detected") is True
        assert res_420.verdict is not Verdict.SUSPICIOUS_INDICATION, (
            f"FP on capture #{idx}"
        )


def test_arc_ref_512_matches_arc128_dst_without_mouth_skew() -> None:
    """Template _ARC_REF_512 phải khớp ARC128_DST (không lệch +5.44px ở khoé miệng phải)."""
    from imageguard.evaluation.neural_swap import ARC128_DST
    from imageguard.forensics.ml.deepfake_physics import _ARC_REF_512

    expected = (ARC128_DST / 128.0) * 320.0 + np.array([96.0, 96.0], dtype=np.float32)
    assert np.allclose(_ARC_REF_512, expected, atol=1e-3)


def test_detector_landmark_alignment_is_deterministic_and_rejects_degenerate() -> None:
    """aligned_face_crop (GenConViT) và align_face_coc (CoC) phải xác định tuyệt đối."""
    from imageguard.forensics.ml.deepfake_genconvit import aligned_face_crop
    from imageguard.forensics.ml.deepfake_screen_coc import align_face_coc

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    pts = np.array(
        [[110.0, 120.0], [190.0, 121.0], [150.0, 155.0], [120.0, 195.0], [180.0, 194.0]],
        dtype=np.float64,
    )
    g1 = aligned_face_crop(img, pts)
    g2 = aligned_face_crop(img, pts)
    assert g1 is not None and g2 is not None and np.array_equal(g1, g2)
    c1 = align_face_coc(img, pts)
    c2 = align_face_coc(img, pts)
    assert c1 is not None and c2 is not None and np.array_equal(c1, c2)

    degenerate = np.full((5, 2), 100.0, dtype=np.float64)
    assert aligned_face_crop(img, degenerate) is None
    assert align_face_coc(img, degenerate) is None


def test_merge_face_overlays_excludes_inconclusive_faces() -> None:
    """Mask/heatmap chỉ được phủ lên khuôn mặt SUSPICIOUS_INDICATION, không lem sang INCONCLUSIVE."""
    from imageguard.forensics.ml.deepfake_physics import _merge_face_overlays

    susp_local = np.ones((20, 20), dtype=bool)
    inc_local = np.ones((20, 20), dtype=bool)
    hm_susp = np.full((20, 20), 0.75, dtype=np.float32)
    hm_inc = np.full((20, 20), 0.58, dtype=np.float32)

    evaluated = [
        {
            "verdict": Verdict.SUSPICIOUS_INDICATION,
            "score": 0.62,
            "roi_bounds": (10, 10, 30, 30),
            "face_mask_local": susp_local,
            "heatmap_local": hm_susp,
        },
        {
            "verdict": Verdict.INCONCLUSIVE,
            "score": 0.58,  # >= 0.62 * 0.9 nhưng verdict là INCONCLUSIVE -> phải bỏ qua
            "roi_bounds": (50, 50, 70, 70),
            "face_mask_local": inc_local,
            "heatmap_local": hm_inc,
        },
    ]

    mask, heatmap = _merge_face_overlays((90, 90), evaluated, Verdict.SUSPICIOUS_INDICATION, 0.62)
    assert mask is not None and heatmap is not None
    assert np.all(mask[10:30, 10:30] == 255)
    assert np.all(mask[50:70, 50:70] == 0)
    assert float(heatmap[10:30, 10:30].min()) == pytest.approx(0.75)
    assert float(heatmap[50:70, 50:70].max()) == 0.0

    # Khi toàn bộ khuôn mặt là INCONCLUSIVE hoặc NO_INDICATION -> không phát sinh mask/heatmap
    mask_inc, hm_only_inc = _merge_face_overlays((90, 90), [evaluated[1]], Verdict.INCONCLUSIVE, 0.58)
    assert mask_inc is None and hm_only_inc is None

    mask_clean, hm_clean = _merge_face_overlays((90, 90), evaluated, Verdict.NO_INDICATION, 0.1)
    assert mask_clean is None and hm_clean is None
