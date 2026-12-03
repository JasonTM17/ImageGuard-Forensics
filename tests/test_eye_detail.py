"""Eye-detail transfer (``evaluation.eye_detail``) — 03/12.

Generator 256px tái tạo mắt với độ nét chỉ 105–144 (Laplacian var) dù ảnh
nguồn nét 445–2959. Chuyển high-pass mắt nguồn vào ảnh ghép với k=0,5: mắt
nét gấp 2–3 lần, cos_src gần như không đổi.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation import eye_detail as m

REPO = Path(__file__).resolve().parents[1]
_MODELS = (REPO / "models/hyperswap_1a_256.onnx").is_file() and (
    REPO / "models/w600k_r50.onnx"
).is_file()
_ASSETS = (REPO / "data/camera_demo/dev0/camera_orig_f00.png").is_file() and (
    REPO / "data/demo_output/sources/portrait_03.jpg"
).is_file()


def test_eye_mask_shape_and_soft() -> None:
    mask = m._eye_mask(256)
    assert mask.shape == (256, 256, 1)
    assert 0.0 <= float(mask.min()) and float(mask.max()) <= 1.0
    # mắt nằm đúng template: tâm ellipse ARC128×2
    ex, ey = (int(v) for v in m.ARC128_DST[0] * 2.0)
    assert float(mask[ey, ex, 0]) > 0.9


def test_strength_zero_is_identity() -> None:
    img = np.full((100, 100, 3), 120, np.uint8)
    out, meta = m.transfer_eye_detail(img, img, strength=0.0)
    assert np.array_equal(out, img)
    assert meta == {"eye_detail": 0.0}


def test_no_face_returns_input(monkeypatch) -> None:
    monkeypatch.setattr(m, "detect_primary_face_details", lambda *_a, **_k: None)
    img = np.zeros((64, 64, 3), np.uint8)
    out, meta = m.transfer_eye_detail(img, img, strength=0.5)
    assert np.array_equal(out, img)
    assert meta["reason"] == "no_source_face"


def test_swap_goals_exposes_eye_detail_param() -> None:
    import inspect

    from imageguard.evaluation.swap_goals import swap_for_identity

    sig = inspect.signature(swap_for_identity)
    assert "eye_detail" in sig.parameters
    assert sig.parameters["eye_detail"].default == 0.5


@pytest.mark.skipif(not (_MODELS and _ASSETS), reason="models / assets not installed")
def test_eye_detail_sharpens_without_losing_identity() -> None:
    """Model thật: mắt nét >= 1,6× và cos_src giữ >= 95%."""
    from imageguard.evaluation.neural_swap import NeuralFaceSwapper
    from imageguard.evaluation.swap_goals import measure_identity
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    def eye_sharp(img):
        d = detect_primary_face_details(img)
        vals = []
        for ex, ey in d[2][:2]:
            p = cv2.cvtColor(
                img[int(ey) - 9 : int(ey) + 9, int(ex) - 9 : int(ex) + 9],
                cv2.COLOR_BGR2GRAY,
            )
            vals.append(float(cv2.Laplacian(p, cv2.CV_64F).var()))
        return float(np.mean(vals))

    donor = cv2.imread(str(REPO / "data/demo_output/sources/portrait_03.jpg"))
    orig = cv2.imread(str(REPO / "data/camera_demo/dev0/camera_orig_f00.png"))
    sw = NeuralFaceSwapper(model="hyperswap")
    swap, _ = sw.swap(orig, sw.prepare_source(donor), boost=1)
    enh, meta = m.transfer_eye_detail(swap, donor, strength=0.5)
    assert meta["eye_mask_px"] > 200
    assert eye_sharp(enh) >= 1.6 * eye_sharp(swap)
    c0 = measure_identity(swap, donor, orig)["cos_src"]
    c1 = measure_identity(enh, donor, orig)["cos_src"]
    assert c1 is not None and c0 is not None and c1 >= 0.95 * c0
