"""Tests cho Multi-Camera Cross-Sensor Forensics (``deepfake_multicam``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import ImageDocument
from imageguard.evaluation.face_swap_demo import default_demo_face_paths
from imageguard.evaluation.neural_swap import NeuralFaceSwapper, neural_swap_error
from imageguard.forensics.ml import multi_camera_forensics as multicam_mod
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.forensics.ml.multi_camera_forensics import (
    DeepfakeMultiCam,
    analyze_dual_camera_pair,
    render_multicam_verification_plate,
)
from imageguard.forensics.registry import load_method


def _doc(
    bgr: np.ndarray, *, layout: str = "single", split_x: int | None = None
) -> ImageDocument:
    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr,
        width=w,
        height=h,
        channels=3,
        image_format="png",
        sha256="b" * 64,
        file_bytes=int(bgr.nbytes),
        file_name="dual.png",
        exif={},
        capture_layout=layout,
        capture_split_x=split_x,
    )


def _unit_embedding(index: int) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _side(
    label: str,
    *,
    face_detected: bool = True,
    physics_verdict: str | None = Verdict.NO_INDICATION.value,
    physics_score: float | None = 0.05,
    ml_verdict: str = Verdict.NO_INDICATION.value,
    ml_score: float | None = 0.1,
    suspicious: bool = False,
    risk: float = 0.1,
    embedding: np.ndarray | None = None,
    pose: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "label": label,
        "face_detected": face_detected,
        "bbox": [10, 10, 40, 40] if face_detected else None,
        "physics_verdict": physics_verdict,
        "physics_score": physics_score,
        "ml_verdict": ml_verdict,
        "ml_score": ml_score,
        "suspicious": suspicious,
        "risk": risk,
        "embedding": embedding,
        "pose": pose
        if pose is not None
        else {"ear": 0.28, "mar": 0.10, "yaw_asym": 0.02},
    }


def _screen_from(left: dict[str, Any], right: dict[str, Any]):
    def _screen(_bgr, label, _cfg, _cancel):
        return left if label == left["label"] else right

    return _screen


@pytest.mark.parametrize("mode", ["duplicate_frame", "multiple_faces", "sensor_conflict"])
def test_multicam_ambiguous_sources_never_accuse_a_camera(mode):
    left = _side("Camera 0", embedding=_unit_embedding(0))
    right = _side(
        "Camera 1", embedding=_unit_embedding(1 if mode == "multiple_faces" else 0),
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value, ml_score=0.99,
        suspicious=True, risk=0.99,
    )
    left["face_count"] = 2 if mode == "multiple_faces" else 1
    right["face_count"] = 1
    frame = np.full((120, 160, 3), 90, np.uint8)
    other = frame.copy() if mode == "duplicate_frame" else frame + 1
    report = analyze_dual_camera_pair(
        frame, other, load_thresholds(), _screen_fn=_screen_from(left, right)
    )
    assert report["identity_status"] == mode
    assert report["verdict"] is Verdict.INCONCLUSIVE
    assert report["score"] is None and report["suspect_camera"] == "none"
    assert report["right"]["ml_score"] == 0.99
    assert "embedding" not in report["left"]


def test_matching_identity_needs_same_side_confirmation_for_sensor_artifacts():
    left = _side("Camera 0", embedding=_unit_embedding(0), suspicious=True,
                 risk=0.97, physics_score=0.97,
                 physics_verdict=Verdict.SUSPICIOUS_INDICATION.value)
    right = _side("Camera 1", embedding=_unit_embedding(0), suspicious=True,
                  ml_score=0.94, ml_verdict=Verdict.SUSPICIOUS_INDICATION.value)
    frame = np.full((120, 160, 3), 90, np.uint8)

    def check():
        return analyze_dual_camera_pair(
            frame, frame + 1, load_thresholds(), _screen_fn=_screen_from(left, right)
        )

    assert check()["identity_status"] == "sensor_conflict"
    right.update(ml_verdict=Verdict.NO_INDICATION.value, ml_score=0.1, suspicious=False)
    assert check()["verdict"] is Verdict.INCONCLUSIVE
    left.update(ml_verdict=Verdict.SUSPICIOUS_INDICATION.value, ml_score=0.91)
    assert check()["suspect_camera"] == "left"


def test_different_single_face_regions_do_not_share_identity(monkeypatch):
    from types import SimpleNamespace

    def detector(rect):
        return lambda *a: SimpleNamespace(
            score=0.95, verdict=Verdict.SUSPICIOUS_INDICATION,
            evidence={"per_face_scores": [{"roi_rect": rect}]},
        )

    monkeypatch.setattr(multicam_mod.DeepfakePhysics, "analyze", detector([10, 8, 40, 50]))
    monkeypatch.setattr(multicam_mod.DeepfakeGenConViT, "analyze", detector([102, 8, 40, 50]))
    monkeypatch.setattr(
        multicam_mod, "detect_faces_details",
        lambda *a, **k: [((10, 8, 40, 50), 0.95, np.ones((5, 2)))],
    )
    monkeypatch.setattr(multicam_mod, "_extract_arcface_embedding", lambda *a: _unit_embedding(0))
    monkeypatch.setattr(multicam_mod, "_pose_expression_metrics", lambda *a: None)
    frame = np.full((120, 160, 3), 120, np.uint8)
    result = analyze_dual_camera_pair(frame, frame + 1, load_thresholds())
    assert result["verdict"] is Verdict.INCONCLUSIVE
    assert result["identity_status"] == "region_conflict"
    assert result["cos_id"] is None and result["suspect_camera"] == "none"


@pytest.mark.parametrize("verdict", [Verdict.INCONCLUSIVE, Verdict.SUSPICIOUS_INDICATION])
def test_unresolved_pair_never_marks_either_camera_as_a_clean_control(monkeypatch, verdict):
    from PIL import ImageDraw

    titles = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, *args, **kwargs):
        if text.startswith("Cam "):
            titles.append((text, kwargs["fill"]))
        return original(draw, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    frame = np.full((180, 240, 3), 90, np.uint8)
    render_multicam_verification_plate(frame, frame, {
        "left": _side("Cam A"), "right": _side("Cam B"), "verdict": verdict,
        "suspect_camera": "undetermined" if verdict is Verdict.SUSPICIOUS_INDICATION else "none",
    })
    assert len(titles) == 2
    assert all("CHƯA XÁC ĐỊNH" in t and c != (21, 128, 61) for t, c in titles)


def test_multicam_single_layout_not_applicable() -> None:
    cfg = load_thresholds()
    m = load_method("deepfake_multicam")
    assert isinstance(m, DeepfakeMultiCam)
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    res = m.analyze(_doc(img, layout="single"), cfg)
    assert res.method is MethodName.DEEPFAKE_MULTICAM
    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.evidence["unavailable_reason"] == "single_camera_image"


def test_analyze_dual_camera_pair_identity_match_vs_mismatch() -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    emb_a = np.zeros(512, dtype=np.float32)
    emb_a[0] = 1.0
    emb_a_same = np.zeros(512, dtype=np.float32)
    emb_a_same[0] = 0.85
    emb_a_same[1] = float(np.sqrt(1.0 - 0.85**2))
    emb_b = np.zeros(512, dtype=np.float32)
    emb_b[1] = 1.0  # cos = 0.0 (identity mismatch)

    def _screen_same(_bgr, label, _cfg, _c):
        return {
            "label": label,
            "face_detected": True,
            "bbox": [10, 10, 40, 40],
            "physics_verdict": Verdict.NO_INDICATION.value,
            "physics_score": 0.05,
            "ml_verdict": Verdict.NO_INDICATION.value,
            "ml_score": 0.12,
            "suspicious": False,
            "risk": 0.12,
            "embedding": emb_a if "0" in label else emb_a_same,
            "pose": {"ear": 0.28, "mar": 0.10, "yaw_asym": 0.02},
        }

    real_out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        left_label="Cam 0",
        right_label="Cam 1",
        _screen_fn=_screen_same,
    )
    assert real_out["verdict"] is Verdict.NO_INDICATION
    assert real_out["cos_id"] == pytest.approx(0.85, abs=1e-3)
    assert real_out["suspect_camera"] == "none"

    def _screen_spoof(_bgr, label, _cfg, _c):
        is_right = "1" in label
        return {
            "label": label,
            "face_detected": True,
            "bbox": [10, 10, 40, 40],
            "physics_verdict": Verdict.SUSPICIOUS_INDICATION.value
            if is_right
            else Verdict.NO_INDICATION.value,
            "physics_score": 0.82 if is_right else 0.04,
            "ml_verdict": Verdict.NO_INDICATION.value,
            "ml_score": 0.15,
            "suspicious": is_right,
            "risk": 0.82 if is_right else 0.15,
            "embedding": emb_b if is_right else emb_a,
            "pose": {"ear": 0.28, "mar": 0.10, "yaw_asym": 0.02},
        }

    fake_out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        left_label="Cam 0",
        right_label="Cam 1",
        _screen_fn=_screen_spoof,
    )
    assert fake_out["verdict"] is Verdict.SUSPICIOUS_INDICATION
    assert fake_out["cos_id"] == pytest.approx(0.0, abs=1e-3)
    assert fake_out["suspect_camera"] == "right"

    def only_ml(*args):
        sample = _screen_spoof(*args)
        sample["physics_verdict"] = Verdict.INCONCLUSIVE.value
        return sample

    uncertain = analyze_dual_camera_pair(
        dummy, dummy, cfg, left_label="Cam 0", right_label="Cam 1", _screen_fn=only_ml
    )
    assert uncertain["identity_status"] == "identity_mismatch"
    assert uncertain["suspect_camera"] == "undetermined"

    plate = render_multicam_verification_plate(dummy, dummy, fake_out)
    assert plate.ndim == 3 and plate.shape[2] == 3 and plate.shape[0] > 400


def test_multicam_real_vs_swapped_assets() -> None:
    if yunet_integrity_error() is not None or neural_swap_error() is not None:
        pytest.skip("Thiếu YuNet hoặc neural swap ONNX")
    captures = sorted(Path("data/captures").glob("camera_burst_dev0_f0*.png"))
    _target, donor_path = default_demo_face_paths(Path("data"))
    if len(captures) < 2 or donor_path is None:
        pytest.skip("Thiếu ảnh mẫu burst hoặc mặt nguồn")

    cfg = load_thresholds()
    f0 = cv2.imread(str(captures[0]))
    f1 = cv2.imread(str(captures[1]))
    donor = cv2.imread(str(donor_path))
    assert f0 is not None and f1 is not None and donor is not None

    real_out = analyze_dual_camera_pair(f0, f1, cfg)
    assert real_out["verdict"] is Verdict.NO_INDICATION
    assert real_out["cos_id"] is not None and real_out["cos_id"] > 0.70

    sw = NeuralFaceSwapper()
    f1_fake, _ = sw.swap(f1, sw.prepare_source(donor))
    dual_fake = np.hstack([f0, f1_fake])
    res_method = DeepfakeMultiCam().analyze(
        _doc(dual_fake, layout="dual_side_by_side", split_x=f0.shape[1]), cfg
    )
    assert res_method.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res_method.evidence["cos_id"] < 0.30
    assert res_method.evidence["suspect_camera"] == "right"
    assert res_method.mask is not None and np.any(res_method.mask > 0)


EXPECTED_PAIR_KEYS = {
    "verdict",
    "score",
    "cos_id",
    "identity_status",
    "suspect_camera",
    "left",
    "right",
    "pose_sync",
    "limitations",
}


@pytest.mark.parametrize(
    ("left_kwargs", "right_kwargs"),
    [
        (
            {
                "physics_verdict": Verdict.INCONCLUSIVE.value,
                "physics_score": None,
                "ml_verdict": Verdict.SUSPICIOUS_INDICATION.value,
                "ml_score": 0.88,
                "suspicious": True,
                "risk": 0.88,
            },
            {
                "physics_verdict": Verdict.INCONCLUSIVE.value,
                "physics_score": None,
            },
        ),
        (
            {"physics_verdict": Verdict.NO_INDICATION.value},
            {"physics_verdict": Verdict.ERROR.value, "physics_score": None},
        ),
        (
            {"physics_verdict": Verdict.INCONCLUSIVE.value, "physics_score": None},
            {"physics_verdict": None, "physics_score": None},
        ),
    ],
)
def test_identity_mismatch_insufficient_physics_is_undetermined_and_warns(
    left_kwargs: dict[str, Any], right_kwargs: dict[str, Any]
) -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    left = _side("Camera 0", embedding=_unit_embedding(0), **left_kwargs)
    right = _side("Camera 1", embedding=_unit_embedding(1), **right_kwargs)

    out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        _screen_fn=_screen_from(left, right),
    )

    assert set(out) == EXPECTED_PAIR_KEYS
    assert out["verdict"] is Verdict.SUSPICIOUS_INDICATION
    assert out["identity_status"] == "identity_mismatch"
    assert out["suspect_camera"] == "undetermined"
    assert any(
        "physics" in limitation
        and "chưa đủ" in limitation
        and "quy kết" in limitation
        for limitation in out["limitations"]
    )


def test_physics_corroborated_side_attributes_camera_not_raw_risk_maximum() -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    left = _side(
        "Camera 0",
        physics_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        physics_score=0.62,
        ml_score=0.20,
        suspicious=True,
        risk=0.62,
        embedding=_unit_embedding(0),
    )
    right = _side(
        "Camera 1",
        physics_verdict=Verdict.NO_INDICATION.value,
        physics_score=0.05,
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        ml_score=0.97,
        suspicious=True,
        risk=0.97,
        embedding=_unit_embedding(1),
    )

    out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        _screen_fn=_screen_from(left, right),
    )

    assert out["verdict"] is Verdict.SUSPICIOUS_INDICATION
    assert out["identity_status"] == "identity_mismatch"
    assert out["suspect_camera"] == "left"


@pytest.mark.parametrize(
    "other_physics",
    [
        Verdict.INCONCLUSIVE.value,
        Verdict.ERROR.value,
        Verdict.NOT_APPLICABLE.value,
        None,
    ],
)
def test_attribution_requires_clean_physics_on_the_other_camera(
    other_physics: str | None,
) -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    left = _side(
        "Camera 0",
        physics_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        physics_score=0.70,
        suspicious=True,
        risk=0.70,
        embedding=_unit_embedding(0),
    )
    right = _side(
        "Camera 1",
        physics_verdict=other_physics,
        physics_score=None,
        embedding=_unit_embedding(1),
    )

    out = analyze_dual_camera_pair(
        dummy, dummy, cfg, _screen_fn=_screen_from(left, right)
    )

    assert out["verdict"] is Verdict.SUSPICIOUS_INDICATION
    assert out["identity_status"] == "identity_mismatch"
    assert out["suspect_camera"] == "undetermined"
    assert any(
        "physics" in limitation
        and "chưa đủ" in limitation
        and "quy kết" in limitation
        for limitation in out["limitations"]
    )


def test_both_physics_supported_sides_are_undetermined() -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    left = _side(
        "Camera 0",
        physics_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        physics_score=0.91,
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        ml_score=0.90,
        suspicious=True,
        risk=0.91,
        embedding=_unit_embedding(0),
    )
    right = _side(
        "Camera 1",
        physics_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        physics_score=0.73,
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        ml_score=0.81,
        suspicious=True,
        risk=0.81,
        embedding=_unit_embedding(1),
    )

    out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        _screen_fn=_screen_from(left, right),
    )

    assert out["verdict"] is Verdict.SUSPICIOUS_INDICATION
    assert out["identity_status"] == "identity_mismatch"
    assert out["suspect_camera"] == "undetermined"
    assert any(
        "physics" in limitation
        and "cả 2 camera" in limitation
        and "quy kết" in limitation
        for limitation in out["limitations"]
    )


def test_missing_face_is_not_applicable_without_merging_side_scores() -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    left = _side(
        "Camera 0",
        face_detected=False,
        physics_verdict=Verdict.INCONCLUSIVE.value,
        physics_score=None,
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        ml_score=0.99,
        suspicious=True,
        risk=0.99,
        embedding=None,
    )
    right = _side(
        "Camera 1",
        physics_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        physics_score=0.95,
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        ml_score=0.94,
        suspicious=True,
        risk=0.95,
        embedding=_unit_embedding(1),
    )

    out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        _screen_fn=_screen_from(left, right),
    )

    assert set(out) == EXPECTED_PAIR_KEYS
    assert out["verdict"] is Verdict.NOT_APPLICABLE
    assert out["score"] is None
    assert out["cos_id"] is None
    assert out["identity_status"] == "missing_face"
    assert out["suspect_camera"] == "none"
    assert out["pose_sync"] is None
    assert any("chưa thấy mặt rõ" in limitation for limitation in out["limitations"])
    assert out["left"]["ml_score"] == pytest.approx(0.99)
    assert out["right"]["physics_score"] == pytest.approx(0.95)
    assert "embedding" not in out["left"]
    assert "embedding" not in out["right"]


def test_multicam_method_propagates_insufficient_physics_warning(monkeypatch) -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 320, 3), dtype=np.uint8)
    left = _side(
        "Camera 0",
        physics_verdict=Verdict.INCONCLUSIVE.value,
        physics_score=None,
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        ml_score=0.86,
        suspicious=True,
        risk=0.86,
        embedding=_unit_embedding(0),
    )
    right = _side(
        "Camera 1",
        physics_verdict=Verdict.INCONCLUSIVE.value,
        physics_score=None,
        embedding=_unit_embedding(1),
    )
    monkeypatch.setattr(multicam_mod, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        multicam_mod, "_run_per_camera_screen", _screen_from(left, right)
    )

    res = DeepfakeMultiCam().analyze(
        _doc(dummy, layout="dual_side_by_side", split_x=160), cfg
    )

    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.score is not None
    assert res.evidence["identity_status"] == "identity_mismatch"
    assert res.evidence["suspect_camera"] == "undetermined"
    assert any(
        "physics" in limitation
        and "chưa đủ" in limitation
        and "quy kết" in limitation
        for limitation in res.limitations
    )
    assert res.mask is not None


def test_multicam_method_missing_face_is_not_applicable(monkeypatch) -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 320, 3), dtype=np.uint8)
    left = _side("Camera 0", face_detected=False, embedding=None)
    right = _side(
        "Camera 1",
        physics_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        physics_score=0.92,
        suspicious=True,
        risk=0.92,
        embedding=_unit_embedding(1),
    )
    monkeypatch.setattr(multicam_mod, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        multicam_mod, "_run_per_camera_screen", _screen_from(left, right)
    )

    res = DeepfakeMultiCam().analyze(
        _doc(dummy, layout="dual_side_by_side", split_x=160), cfg
    )

    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.score is None
    assert res.mask is None
    assert res.evidence["identity_status"] == "missing_face"
    assert res.evidence["suspect_camera"] == "none"
    assert res.evidence["cos_id"] is None
    assert any("chưa thấy mặt rõ" in limitation for limitation in res.limitations)


def test_multicam_attribution_keeps_global_thresholds_unchanged() -> None:
    cfg = load_thresholds()
    before_hash = cfg.snapshot_hash()
    expected = {
        "identity_mismatch_thresh": 0.30,
        "identity_match_thresh": 0.45,
        "ear_diff_thresh": 0.16,
        "mar_diff_thresh": 0.22,
    }
    for key, value in expected.items():
        assert cfg.value("deepfake_multicam", key) == pytest.approx(value)

    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    left = _side(
        "Camera 0",
        physics_verdict=Verdict.INCONCLUSIVE.value,
        physics_score=None,
        suspicious=True,
        ml_verdict=Verdict.SUSPICIOUS_INDICATION.value,
        ml_score=0.88,
        risk=0.88,
        embedding=_unit_embedding(0),
    )
    right = _side(
        "Camera 1",
        physics_verdict=Verdict.INCONCLUSIVE.value,
        physics_score=None,
        embedding=_unit_embedding(1),
    )
    analyze_dual_camera_pair(dummy, dummy, cfg, _screen_fn=_screen_from(left, right))

    assert cfg.snapshot_hash() == before_hash
    for key, value in expected.items():
        assert cfg.value("deepfake_multicam", key) == pytest.approx(value)
    fresh = load_thresholds()
    assert fresh.snapshot_hash() == before_hash
    for key, value in expected.items():
        assert fresh.value("deepfake_multicam", key) == pytest.approx(value)
