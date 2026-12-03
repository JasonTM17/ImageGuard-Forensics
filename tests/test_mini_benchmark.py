"""Mini-benchmark physics: nén JPEG thật và gom điểm từ hàm đã ship."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.evaluation.mini_benchmark import (
    jpeg_roundtrip,
    score_bgr,
    summarize_rows,
)


def test_case_tags_come_from_coc_metadata() -> None:
    from imageguard.evaluation.mini_benchmark import (
        case_tags,
        load_angle_table,
        load_case_index,
    )

    root = Path("data/deepfake-coc-pilot")
    if not (root / "cases.json").is_file():
        pytest.skip("Thiếu metadata CoC")
    cases = load_case_index(root / "cases.json")
    angles = load_angle_table(root / "configurations.csv")
    tilted = case_tags(cases["case-09.png"], angles)
    assert tilted["condition"] == "angle"
    assert tilted["source"] == "data/deepfake-coc-pilot/case-09.png"
    assert tilted["horizontal_angle_deg"] == 30
    assert tilted["vertical_angle_deg"] == 30
    assert "glasses" not in tilted
    plain = case_tags(cases["case-01.png"], angles)
    assert plain["condition"] == "normal"
    assert plain["label"] == "real"
    assert "glasses" not in plain
    assert plain["horizontal_angle_deg"] == 0
    assert plain["vertical_angle_deg"] == 0
    moire = case_tags(cases["case-13.png"], angles)
    assert moire["condition"] == "moire"
    assert "glasses" not in moire
    assert "horizontal_angle_deg" not in moire


def test_jpeg_roundtrip_changes_bytes_and_keeps_shape() -> None:
    rng = np.random.default_rng(3)
    src = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    out = jpeg_roundtrip(src, 70)
    assert out.shape == src.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, src)


def test_summarize_rows_groups_real_scores() -> None:
    rows = [
        {"encode": "png", "score": 0.2, "verdict": "no_indication"},
        {"encode": "png", "score": 0.4, "verdict": "suspicious_indication"},
        {"encode": "jpeg_q70", "score": None, "verdict": None},
    ]
    summary = summarize_rows(rows)
    png = next(item for item in summary["groups"] if item["encode"] == "png")
    assert png["n"] == 2
    assert png["mean_score"] == pytest.approx(0.3)
    assert png["suspicious"] == 1
    assert summary["no_face"] == 1


def test_score_bgr_runs_physics_on_coc_face() -> None:
    path = Path("data/deepfake-coc-pilot/case-03.png")
    if not path.is_file():
        pytest.skip("Thiếu ảnh CoC case-03")
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert bgr is not None
    measured = score_bgr(bgr, load_thresholds())
    assert measured is not None
    assert 0.0 <= measured["score"] <= 1.0
    assert measured["verdict"]
