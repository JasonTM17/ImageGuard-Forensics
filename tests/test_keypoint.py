"""Keypoint copy-move — regression trên synthforge tiers.

Acceptance nội bộ (ghi N mẫu đo thật, KHÔNG phải benchmark claim):
- easy tier: detector phải bắt được translate copy-move đa số mẫu.
- authentic: không được SUSPICIOUS ép.
- low-texture: INCONCLUSIVE + lý do.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.core.enums import Verdict
from imageguard.core.io import safe_open
from imageguard.core.models import ImageDocument
from imageguard.evaluation.synthforge import ForgeSpec, forge, generate_set
from imageguard.forensics.keypoint import pipeline as keypoint_pipeline
from imageguard.forensics.keypoint.geo_verify import VerifyResult
from imageguard.forensics.keypoint.matchers import MatchPairs
from imageguard.forensics.keypoint.pipeline import KeypointCopyMove


def _doc_from(bgr: np.ndarray) -> ImageDocument:
    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr, width=w, height=h, channels=3, image_format="png",
        sha256="t" * 64, file_bytes=0, file_name="synthetic.png",
    )


def _iou(mask: np.ndarray, gt: np.ndarray) -> float:
    a, b = mask > 0, gt > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


@pytest.fixture(scope="module")
def synth_easy(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("easy")
    generate_set(5, seed=11, out_dir=d, tier="easy")
    return d


def test_easy_tier_detects_majority(synth_easy: Path, ts) -> None:
    method = KeypointCopyMove()
    hits = ious = 0
    n = 0
    for f in sorted(synth_easy.glob("*_F.png")):
        doc = safe_open(f, ts)
        assert isinstance(doc, ImageDocument)
        gt = cv2.imread(str(f).replace("_F.png", "_M.png"), 0)
        r = method.analyze(doc, ts)
        n += 1
        if r.verdict == Verdict.SUSPICIOUS_INDICATION and r.mask is not None:
            hits += 1
            ious += _iou(r.mask, gt)
    # ≥60% easy-tier → SUSPICIOUS và mask IoU trung bình > 0.15 (keypoint blob
    # bao quanh điểm, luôn nhỏ hơn vùng copy thật — IoU khiêm tốn là đúng).
    assert hits >= max(1, int(0.6 * n)), f"chỉ {hits}/{n} easy samples được bắt"
    assert ious / max(hits, 1) > 0.15


def test_authentic_no_false_suspicious(valid_png: Path, ts) -> None:
    doc = safe_open(valid_png, ts)
    assert isinstance(doc, ImageDocument)
    r = KeypointCopyMove().analyze(doc, ts)
    assert r.verdict != Verdict.SUSPICIOUS_INDICATION


def test_low_texture_inconclusive(ts) -> None:
    flat = np.full((256, 256, 3), 128, np.uint8)  # không texture → không keypoint
    r = KeypointCopyMove().analyze(_doc_from(flat), ts)
    assert r.verdict == Verdict.INCONCLUSIVE
    assert any("insufficient texture" in lim for lim in r.limitations)
    assert r.evidence["n_keypoints"] < int(ts.value("keypoint", "k_min"))


def test_rotate_scale_medium(ts) -> None:
    rng = np.random.default_rng(3)
    base = rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)
    spec = ForgeSpec((400, 400), "rect", [[50, 50], [150, 50], [150, 150], [50, 150]],
                     (140, 120), rotate_deg=15.0, scale=1.0, postproc="none", tier="medium")
    forged, _ = forge(base, spec)
    r = KeypointCopyMove().analyze(_doc_from(forged), ts)
    # Medium tier: chấp nhận SUSPICIOUS hoặc INCONCLUSIVE — không NO_INDICATION
    # (vùng copy 100×100 rotate 15° trên nền nhiễu ngẫu nhiên phải để lại dấu).
    assert r.verdict != Verdict.NO_INDICATION


def test_mask_maps_to_original_size(ts) -> None:
    base = np.random.default_rng(5).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    spec = ForgeSpec((300, 300), "rect", [[20, 20], [80, 20], [80, 80], [20, 80]],
                     (120, 100), 0.0, 1.0, "none", "easy")
    forged, _ = forge(base, spec)
    doc = _doc_from(forged)
    r = KeypointCopyMove().analyze(doc, ts)
    if r.mask is not None:
        assert r.mask.shape == (300, 300)
        assert set(np.unique(r.mask)) <= {0, 255}


def test_cancel_after_geometric_verify_returns_inconclusive(ts, monkeypatch) -> None:
    cancel = threading.Event()
    k_min = int(ts.value("keypoint", "k_min"))
    kps = [object() for _ in range(k_min)]
    descriptors = np.empty((k_min, 1), dtype=np.float32)
    backend = SimpleNamespace(
        norm=0,
        detect=lambda gray: (kps, descriptors),
    )
    monkeypatch.setattr(keypoint_pipeline, "create_backend", lambda cfg: backend)
    monkeypatch.setattr(
        keypoint_pipeline,
        "self_match",
        lambda *args: MatchPairs(pairs=np.empty((0, 2), dtype=np.int32)),
    )

    def cancel_during_verify(pairs, kps, cfg):
        assert pairs.shape == (0, 2)
        cancel.set()
        return VerifyResult(inlier_pairs=np.empty(0, dtype=np.int32), n_clusters=0)

    monkeypatch.setattr(keypoint_pipeline, "geometric_verify", cancel_during_verify)

    result = KeypointCopyMove().analyze(_doc_from(np.zeros((64, 64, 3), np.uint8)), ts, cancel)

    assert cancel.is_set()
    assert result.verdict == Verdict.INCONCLUSIVE
    assert "n_verified" not in result.evidence


def test_dual_camera_keypoint_and_block_isolate_sensors(ts) -> None:
    from imageguard.forensics.block.pipeline import BlockCopyMove

    rng = np.random.default_rng(99)
    half = rng.integers(30, 225, (480, 320, 3), dtype=np.uint8)
    dual_clean = np.hstack([half, half.copy()])
    doc_clean = ImageDocument(
        array=dual_clean, width=640, height=480, channels=3, image_format="png",
        sha256="d" * 64, file_bytes=0, file_name="dual.png",
        capture_layout="dual_side_by_side", capture_split_x=320,
    )
    kp_clean = KeypointCopyMove().analyze(doc_clean, ts)
    bl_clean = BlockCopyMove().analyze(doc_clean, ts)
    assert kp_clean.evidence["dual_camera_isolated"] is True
    assert bl_clean.evidence["dual_camera_isolated"] is True
    assert kp_clean.verdict is not Verdict.SUSPICIOUS_INDICATION
    assert bl_clean.verdict is not Verdict.SUSPICIOUS_INDICATION

    # Genuine copy-move inside left camera half alone must still be detected.
    left_tampered = half.copy()
    left_tampered[260:350, 170:260] = left_tampered[40:130, 30:120]
    doc_tampered = ImageDocument(
        array=np.hstack([left_tampered, half.copy()]),
        width=640, height=480, channels=3, image_format="png",
        sha256="e" * 64, file_bytes=0, file_name="dual_tampered.png",
        capture_layout="dual_side_by_side", capture_split_x=320,
    )
    kp_tampered = KeypointCopyMove().analyze(doc_tampered, ts)
    bl_tampered = BlockCopyMove().analyze(doc_tampered, ts)
    assert kp_tampered.verdict is Verdict.SUSPICIOUS_INDICATION
    assert bl_tampered.verdict is Verdict.SUSPICIOUS_INDICATION
    assert kp_tampered.mask is not None and kp_tampered.mask.shape == (480, 640)
    assert bl_tampered.mask is not None and bl_tampered.mask.shape == (480, 640)
    assert np.count_nonzero(bl_tampered.mask[:, 320:]) == 0


def test_self_match_high_norm_near_duplicates_and_dual_error_isolation(ts) -> None:
    from types import SimpleNamespace

    import cv2

    from imageguard.core.enums import MethodName
    from imageguard.forensics.base import analyze_dual_isolated
    from imageguard.forensics.keypoint.matchers import _exact_l2_self_match, self_match

    rng = np.random.default_rng(7)
    d_big = np.full((300, 128), 1000.0, dtype=np.float32)
    d_big += rng.normal(0.0, 0.01, d_big.shape).astype(np.float32)
    d_big[100] = d_big[0].copy()
    d_big[100, 0] += 0.05
    pts = np.column_stack([np.arange(300) * 30.0, np.zeros(300)]).astype(np.float32)
    kps = [cv2.KeyPoint(float(x), float(y), 8.0) for x, y in pts]

    sg_pairs = _exact_l2_self_match(d_big, pts, 0.8, 20.0)
    sm_pairs = self_match(kps, d_big, ts, norm=cv2.NORM_L2).pairs.tolist()
    assert (0, 100) in sg_pairs or (100, 0) in sg_pairs
    assert [0, 100] in sm_pairs

    # Narrow split_x on dual layout must never bypass isolation back to cross-sensor matching.
    narrow_doc = ImageDocument(
        array=np.zeros((120, 120, 3), dtype=np.uint8), width=120, height=120, channels=3,
        image_format="png", sha256="f" * 64, file_bytes=0, file_name="narrow.png",
        capture_layout="dual_side_by_side", capture_split_x=16,
    )
    narrow_res = analyze_dual_isolated(KeypointCopyMove(), narrow_doc, ts)
    assert narrow_res is not None
    assert narrow_res.verdict is Verdict.INCONCLUSIVE
    assert narrow_res.evidence["dual_camera_isolated"] is False

    # Right-sensor ERROR must never be masked by left-sensor NO_INDICATION.
    ok_left = SimpleNamespace(
        method=MethodName.COPY_MOVE_KEYPOINT, verdict=Verdict.NO_INDICATION, score=0.0,
        score_definition="pairs", mask=None, heatmap=None, evidence={"n_keypoints": 40, "n_verified": 0},
        limitations=[],
    )
    err_right = SimpleNamespace(
        method=MethodName.COPY_MOVE_KEYPOINT, verdict=Verdict.ERROR, score=None,
        score_definition="pairs", mask=None, heatmap=None, evidence={"error": "boom"},
        limitations=["method crashed"],
    )
    seq = iter([ok_left, err_right])

    class _FakeDualMethod:
        name = MethodName.COPY_MOVE_KEYPOINT.value

        def analyze(self, sub, cfg, cancel=None):
            return next(seq)

    doc_ok = ImageDocument(
        array=np.zeros((160, 200, 3), dtype=np.uint8), width=200, height=160, channels=3,
        image_format="png", sha256="1" * 64, file_bytes=0, file_name="err_dual.png",
        capture_layout="dual_side_by_side", capture_split_x=100,
    )
    combined_res = analyze_dual_isolated(_FakeDualMethod(), doc_ok, ts)
    assert combined_res is not None
    assert combined_res.verdict is Verdict.ERROR
    assert combined_res.evidence["n_keypoints"] == 40
    assert combined_res.evidence["n_verified"] == 0
