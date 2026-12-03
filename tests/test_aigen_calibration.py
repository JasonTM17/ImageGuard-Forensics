"""Tests for the aigen_cues calibration script (synthetic, offline)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path("scripts/calibrate_aigen_cues.py")


def _load_module():
    if not SCRIPT.is_file():
        pytest.skip("thiếu scripts/calibrate_aigen_cues.py")
    spec = importlib.util.spec_from_file_location("calibrate_aigen", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_cohort(tmp_path: Path) -> tuple[Path, Path]:
    real = tmp_path / "real"
    fake = tmp_path / "fake"
    real.mkdir()
    fake.mkdir()
    rng = np.random.default_rng(17)
    for i in range(3):
        base = rng.integers(40, 210, (192, 192, 3), dtype=np.uint8)
        noise = rng.normal(0, 10, base.shape)
        cv2.imwrite(
            str(real / f"real_{i}.png"),
            np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8),
        )
        low = rng.integers(30, 220, (48, 48, 3), dtype=np.uint8)
        up = cv2.resize(low, (192, 192), interpolation=cv2.INTER_NEAREST)
        up[::2, ::2] = np.clip(up[::2, ::2].astype(np.int16) + 30, 0, 255)
        cv2.imwrite(str(fake / f"fake_{i}.png"), up)
    return real, fake


def test_calibrate_writes_report_and_never_applies(tmp_path: Path) -> None:
    module = _load_module()
    real, fake = _write_cohort(tmp_path)
    out = tmp_path / "aigen_calibration.json"
    payload = module.calibrate(real, fake, out_path=out)

    assert payload["kind"] == "aigen_cues_calibration"
    assert payload["n_real"] == 3 and payload["n_fake"] == 3
    assert payload["n_errors"] == 0
    assert set(payload["per_cue"]) == {
        "aigen_index", "spectral_peaks", "slope_out", "residual_anom",
    }
    assert len(payload["operating_points"]) == 3
    assert payload["recommendation"]["apply"] is False
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    assert "aigen_cues_calibration" in text
    assert "limitations" in text


def test_youden_perfect_separation() -> None:
    module = _load_module()
    best = module._youden([0.1, 0.2, 0.8, 0.9], [False, False, True, True])
    assert best is not None
    assert best["tpr"] == 1.0 and best["fpr"] == 0.0
    assert best["threshold"] in {0.8, 0.9}


def test_calibrate_rejects_missing_class(tmp_path: Path) -> None:
    module = _load_module()
    real, _fake = _write_cohort(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    payload = module.calibrate(real, empty, out_path=tmp_path / "out.json")
    assert payload["n_fake"] == 0
    assert payload["recommendation"]["support_flags"] is None
    assert payload["recommendation"]["apply"] is False
