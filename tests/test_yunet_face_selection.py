"""YuNet primary-face selection uses visible clipped area, not raw bbox area."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from imageguard.forensics.ml import face_detect


def _row(x, y, w, h, confidence=0.9):
    return [
        x,
        y,
        w,
        h,
        x + 15,
        y + 10,
        x + 5,
        y + 10,
        x + 10,
        y + 14,
        x + 14,
        y + 20,
        x + 6,
        y + 20,
        confidence,
    ]


def _mock_yunet(monkeypatch, rows):
    faces = np.array(rows, dtype=np.float32)
    monkeypatch.setattr(
        face_detect,
        "_detector",
        lambda *_: SimpleNamespace(detect=lambda _: (1, faces)),
    )


@pytest.mark.parametrize(
    "first",
    [
        (-185, 0, 200, 100),
        (-145, 0, 200, 90),
        (float("nan"), 0, 100, 100),
    ],
)
def test_yunet_selects_largest_eligible_visible_face(monkeypatch, first) -> None:
    second = _row(35, 25, 80, 70, 0.8)
    _mock_yunet(monkeypatch, [_row(*first), second])

    result = face_detect.detect_primary_face_details(np.zeros((120, 160, 3), np.uint8))

    assert result is not None
    rect, confidence, landmarks = result
    assert rect == (35, 25, 80, 70)
    assert confidence == pytest.approx(0.8)
    np.testing.assert_array_equal(
        landmarks,
        np.array([[40, 35], [50, 35], [45, 39], [41, 45], [49, 45]]),
    )


def test_yunet_preserves_coordinates_and_first_tie_after_downscaling(
    monkeypatch,
) -> None:
    _mock_yunet(monkeypatch, [_row(10, 15, 40, 40, 0.7), _row(75, 30, 40, 40, 0.99)])

    result = face_detect.detect_primary_face_details(
        np.zeros((240, 320, 3), np.uint8), detect_max_side=160
    )

    assert result is not None
    rect, confidence, landmarks = result
    assert rect == (20, 30, 80, 80)
    assert confidence == pytest.approx(0.7)
    np.testing.assert_array_equal(
        landmarks,
        np.array([[30, 50], [50, 50], [40, 58], [32, 70], [48, 70]]),
    )


def test_yunet_returns_no_face_when_all_crops_are_too_small_or_invalid(
    monkeypatch,
) -> None:
    _mock_yunet(monkeypatch, [_row(-185, 0, 200, 100), _row(15, 30, 40, 30)])

    assert face_detect.detect_primary_face(np.zeros((120, 160, 3), np.uint8)) is None


def test_yunet_detect_calls_are_serialized_across_threads(monkeypatch) -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class _Detector:
        def detect(self, image):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.02)
                return 1, np.array([_row(35, 25, 80, 70, 0.8)], dtype=np.float32)
            finally:
                with lock:
                    state["active"] -= 1

    monkeypatch.setattr(face_detect, "_detector", lambda *_: _Detector())
    image = np.zeros((120, 160, 3), np.uint8)

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _: face_detect.detect_primary_face_details(image), range(4)
            )
        )

    assert all(result is not None for result in results)
    assert state["peak"] == 1


def test_yunet_detect_faces_details_returns_sorted_capped_faces(monkeypatch) -> None:
    small = _row(5, 5, 36, 36, 0.9)
    medium = _row(50, 10, 48, 48, 0.85)
    large = _row(90, 20, 60, 60, 0.8)
    _mock_yunet(monkeypatch, [small, medium, large])

    faces = face_detect.detect_faces_details(np.zeros((160, 200, 3), np.uint8), max_faces=2)
    assert len(faces) == 2
    assert faces[0][0] == (90, 20, 60, 60)
    assert faces[1][0] == (50, 10, 48, 48)
    assert face_detect.detect_primary_face_details(np.zeros((160, 200, 3), np.uint8))[0] == faces[0][0]


def test_genconvit_multiface_mask_highlights_only_suspicious_faces(monkeypatch) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.core.enums import Verdict
    from imageguard.core.models import ImageDocument
    from imageguard.forensics.ml import deepfake_genconvit as gc_mod

    f1 = (10, 10, 40, 40)
    f2 = (80, 10, 40, 40)
    monkeypatch.setattr(gc_mod, "model_integrity_error", lambda: None)
    monkeypatch.setattr(gc_mod, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        gc_mod,
        "detect_faces_details",
        lambda bgr, detect_max_side=1280, max_faces=4: [
            (f1, 0.9, np.zeros((5, 2), np.float32)),
            (f2, 0.8, np.zeros((5, 2), np.float32)),
        ],
    )
    scores_iter = iter([[0.95, 0.05], [0.45, 0.55]])
    monkeypatch.setattr(
        gc_mod,
        "infer_sigmoids",
        lambda _tensor: np.array([next(scores_iter)], dtype=np.float32),
    )
    arr = np.full((120, 160, 3), 120, dtype=np.uint8)
    doc = ImageDocument(
        array=arr, width=160, height=120, channels=3, image_format="png",
        sha256="a" * 64, file_bytes=0, file_name="group.png",
    )
    res = gc_mod.DeepfakeGenConViT().analyze(doc, load_thresholds())
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.mask is not None
    assert int(res.mask[25, 25]) == 255
    assert int(res.mask[25, 100]) == 0
