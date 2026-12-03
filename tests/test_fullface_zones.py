"""Regression 'deepfake TOÀN MẶT': mọi vùng giải phẫu khuôn mặt phải đổi pixels.

Engine neural (HyperSwap + BiSeNet/XSeg + jaw/forehead mask) phải phủ TRỌN mặt
— trán, mày, từng mắt, mũi, hai má, miệng, viền hàm — và không được xáo nền.
Số nền (đo 2026-12-03, scripts/verify_fullface_zones.py): mỗi vùng ≥34%,
FACE_ALL 68–77%, OUTSIDE_FACE ≤1,2%.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "verify_fullface_zones", REPO / "scripts" / "verify_fullface_zones.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assets():
    from imageguard.evaluation.neural_swap import fan68_available, neural_swap_error

    target = REPO / "data/camera_demo/dev0/camera_orig_f00.png"
    donor = REPO / "data/deepfake-coc-pilot/case-04.png"
    if neural_swap_error() is not None or not fan68_available():
        pytest.skip("neural swap / 2dfan4 model not installed")
    if not target.is_file() or not donor.is_file():
        pytest.skip("live capture assets unavailable")
    return target, donor


def test_fullface_swap_changes_every_anatomical_zone() -> None:
    mod = _load_module()
    target_p, donor_p = _assets()
    orig = cv2.imread(str(target_p))
    donor = cv2.imread(str(donor_p))
    assert orig is not None and donor is not None

    from imageguard.evaluation.neural_swap import NeuralFaceSwapper, refine_landmarks_68
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    det = detect_primary_face_details(orig)
    assert det is not None
    _, lm68_o = refine_landmarks_68(orig, det[0], det[2])
    assert lm68_o is not None, "2DFAN-4 phải cho 68 mốc trên frame live"

    sw = NeuralFaceSwapper()
    prep = sw.prepare_source(donor)
    swap, meta = sw.swap(orig, prep, boost=2)
    assert meta["semantic_mask"] is True

    det_s = detect_primary_face_details(swap)
    assert det_s is not None, "swap không được làm mất mặt"
    _, lm68_s = refine_landmarks_68(swap, det_s[0], det_s[2])
    assert lm68_s is not None

    st = mod.zone_stats(orig, swap, lm68_o, lm68_s)
    zone_names = (
        "forehead",
        "brows",
        "eye_left",
        "eye_right",
        "nose",
        "cheek_left",
        "cheek_right",
        "mouth",
        "jaw_line",
    )
    for name in zone_names:
        pct = st[name][1]
        assert pct > 25.0, f"vùng {name} chỉ đổi {pct:.1f}% — KHÔNG phải toàn mặt"
    assert st["FACE_ALL"][1] > 40.0
    assert st["OUTSIDE_FACE"][1] < 10.0, "nền bị xáo — mask tràn ngoài mặt"
