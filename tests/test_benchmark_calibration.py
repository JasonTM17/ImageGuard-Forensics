"""Unit tests cho benchmark_calibration (Brier, Wilson 95% CI, Pixel F1/IoU, manifests)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from imageguard.evaluation.benchmark_calibration import (
    GATE_C_MIN_CLUSTERS,
    brier_score,
    calibrate_and_summarize,
    load_dataset_manifest,
    pixel_f1_iou,
    wilson_ci,
)


def test_brier_and_wilson_ci_properties() -> None:
    assert brier_score([0.0, 1.0], [0, 1]) == pytest.approx(0.0)
    assert brier_score([0.5, 0.5], [0, 1]) == pytest.approx(0.25)
    lo0, hi0 = wilson_ci(0, 39)
    assert lo0 == pytest.approx(0.0)
    assert 0.05 < hi0 < 0.12  # 0/39 FPR Wilson upper bound ~9.0%
    lo1, hi1 = wilson_ci(39, 39)
    assert hi1 == pytest.approx(1.0)
    assert lo1 > 0.88


def test_pixel_f1_iou_exact() -> None:
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[2:6, 2:6] = 255  # 16 px
    pred = np.zeros((10, 10), dtype=np.float32)
    pred[2:6, 2:4] = 0.9  # 8 TP, 8 FN, 0 FP
    m = pixel_f1_iou(pred, gt, threshold=0.5)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["iou"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 * 8 / 24, abs=1e-4)


def test_calibrate_and_summarize_temperature_scaling() -> None:
    rng = np.random.default_rng(7)
    real = rng.uniform(0.05, 0.35, size=30)
    fake = rng.uniform(0.75, 0.99, size=30)
    scores = np.concatenate([real, fake])
    labels = np.array([0] * 30 + [1] * 30)
    clusters = [f"vid_{i}" for i in range(60)]
    summary = calibrate_and_summarize(
        scores, labels, clusters, op_thresh=0.6, n_bootstrap=200
    )
    assert summary["auc"] == pytest.approx(1.0)
    assert summary["op_tpr"] == pytest.approx(1.0)
    assert summary["op_fpr"] == pytest.approx(0.0)
    assert summary["gate_c_min_clusters"] == GATE_C_MIN_CLUSTERS
    assert summary["gate_c_power_met"] is False
    assert summary["ece_calibrated"] <= summary["ece_raw"] + 1e-4
    assert summary["auc_ci95"][0] == pytest.approx(1.0)


def test_manifest_loaders_ffpp_dfdc_wilddeepfake_modelforge(tmp_path: Path) -> None:
    # FF++
    ffpp = tmp_path / "ffpp"
    (ffpp / "original_sequences" / "youtube" / "c23" / "videos").mkdir(parents=True)
    (ffpp / "manipulated_sequences" / "Deepfakes" / "c23" / "videos").mkdir(parents=True)
    (ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "001.mp4").write_bytes(b"0")
    (ffpp / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / "001_002.mp4").write_bytes(b"1")
    ff_items = load_dataset_manifest(ffpp)
    assert len(ff_items) == 2
    assert {it.label for it in ff_items} == {0, 1}
    assert all(it.cluster == "001" for it in ff_items)

    # DFDC
    dfdc = tmp_path / "dfdc"
    dfdc.mkdir()
    (dfdc / "a.mp4").write_bytes(b"0")
    (dfdc / "b.mp4").write_bytes(b"1")
    (dfdc / "metadata.json").write_text(
        json.dumps({"a.mp4": {"label": "REAL"}, "b.mp4": {"label": "FAKE", "original": "a.mp4"}}),
        encoding="utf-8",
    )
    dfdc_items = load_dataset_manifest(dfdc)
    assert len(dfdc_items) == 2
    assert {it.cluster for it in dfdc_items} == {"a"}

    # ModelForge
    mf = tmp_path / "mf"
    mf.mkdir()
    (mf / "erase_0000_O.png").write_bytes(b"0")
    (mf / "erase_0000_F.jpg").write_bytes(b"1")
    (mf / "erase_0000_M.png").write_bytes(b"2")
    mf_items = load_dataset_manifest(mf)
    assert len(mf_items) == 2
    forged = next(it for it in mf_items if it.label == 1)
    assert forged.mask_path == mf / "erase_0000_M.png"
