"""Unit tests (CI-safe, offline) covering R5 calibration/CI/scripts and R6 hardening."""

from __future__ import annotations

import hashlib
import json
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from imageguard.core import limits
from imageguard.core.config import ThresholdSet, clone_with_overrides, load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult
from imageguard.evaluation import (
    benchmark_calibration,
    comofod,
    face_swap_demo,
    modelbench,
    robustness,
)
from imageguard.evaluation.datasets import Sample
from imageguard.ingest import camera as camera_mod
from scripts import calibrate_video_deepfake as cvd
from scripts import download_models as dm
from scripts import download_neural_swap as dns
from scripts import eval_forensics_benchmark as efb


def _write_png(path: Path, arr: np.ndarray) -> Path:
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    path.write_bytes(buf.tobytes())
    return path


# ---------------------------------------------------------------------------
# R5: ADR-014 calibration & manifest bounds / traversal
# ---------------------------------------------------------------------------


def test_calibrate_and_summarize_out_of_sample_does_not_refit(monkeypatch) -> None:
    def _must_not_fit(*_a, **_kw):  # pragma: no cover
        raise AssertionError("fit_temperature must not run when temperature is supplied")

    monkeypatch.setattr(benchmark_calibration, "fit_temperature", _must_not_fit)
    scores = [0.1, 0.2, 0.3, 0.7, 0.85, 0.95]
    labels = [0, 0, 0, 1, 1, 1]
    clusters = [f"c{i}" for i in range(6)]
    out = benchmark_calibration.calibrate_and_summarize(
        scores, labels, clusters, op_thresh=0.6, n_bootstrap=50, temperature=1.6
    )
    assert out["temperature"] == pytest.approx(1.6)
    assert isinstance(out["ece_calibrated"], float)
    assert isinstance(out["brier_calibrated"], float)
    assert out["temperature_insample_fit"] is None
    assert out["ece_calibrated_insample"] is None
    assert out["brier_calibrated_insample"] is None
    assert "validation" in out["calibration_note"]


def test_calibrate_and_summarize_default_reports_insample_only() -> None:
    scores = [0.05, 0.15, 0.25, 0.75, 0.85, 0.95]
    labels = [0, 0, 0, 1, 1, 1]
    clusters = [f"c{i}" for i in range(6)]
    out = benchmark_calibration.calibrate_and_summarize(
        scores, labels, clusters, op_thresh=0.5, n_bootstrap=50
    )
    assert out["temperature"] is None
    assert out["ece_calibrated"] is None
    assert out["brier_calibrated"] is None
    assert out["temperature_insample_fit"] > 0.0
    assert isinstance(out["ece_calibrated_insample"], float)
    assert isinstance(out["brier_calibrated_insample"], float)
    assert "in-sample" in out["calibration_note"]


def test_load_dataset_manifest_rejects_traversal_and_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = tmp_path / "ds"
    ds.mkdir()
    outside = tmp_path / "outside.png"
    _write_png(outside, np.zeros((64, 64, 3), dtype=np.uint8))
    inside = _write_png(ds / "inside.png", np.zeros((64, 64, 3), dtype=np.uint8))

    bad_json = ds / "bad_path.json"
    bad_json.write_text(
        json.dumps([{"path": "../outside.png", "label": 1}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="vượt khỏi"):
        benchmark_calibration.load_dataset_manifest(bad_json, layout="json")

    bad_mask = ds / "bad_mask.json"
    bad_mask.write_text(
        json.dumps([{"path": inside.name, "label": 1, "mask_path": "../outside.png"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vượt khỏi"):
        benchmark_calibration.load_dataset_manifest(bad_mask, layout="json")

    bad_csv = ds / "bad.csv"
    bad_csv.write_text("path,label\n../outside.png,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vượt khỏi"):
        benchmark_calibration.load_dataset_manifest(bad_csv, layout="csv")

    dfdc = tmp_path / "dfdc"
    dfdc.mkdir()
    (dfdc / "metadata.json").write_text(
        json.dumps({"../outside.png": {"label": "FAKE"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="vượt khỏi"):
        benchmark_calibration.load_dataset_manifest(dfdc, layout="dfdc")

    # Enforce row & byte caps
    monkeypatch.setattr(benchmark_calibration, "_MAX_MANIFEST_ROWS", 2)
    too_many_json = ds / "many.json"
    too_many_json.write_text(
        json.dumps([{"path": inside.name, "label": 0}] * 3), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="số dòng"):
        benchmark_calibration.load_dataset_manifest(too_many_json, layout="json")

    too_many_csv = ds / "many.csv"
    too_many_csv.write_text(
        "path,label\n" + f"{inside.name},0\n" * 3, encoding="utf-8"
    )
    with pytest.raises(ValueError, match="số dòng"):
        benchmark_calibration.load_dataset_manifest(too_many_csv, layout="csv")

    monkeypatch.setattr(benchmark_calibration, "_MAX_MANIFEST_BYTES", 32)
    with pytest.raises(ValueError, match=r"Manifest quá lớn|giới hạn"):
        benchmark_calibration.load_dataset_manifest(too_many_json, layout="json")


# ---------------------------------------------------------------------------
# R5: eval_forensics_benchmark & calibrate_video_deepfake
# ---------------------------------------------------------------------------


def test_eval_forensics_benchmark_threshold_mapping_all_methods() -> None:
    cfg = load_thresholds()
    expected = {
        "keypoint": cfg.value("keypoint", "t_susp"),
        "block": cfg.value("block", "min_area_frac"),
        "ela": cfg.value("ela", "indication_p99"),
        "freq": cfg.value("freq", "blockiness_t"),
        "noise": cfg.value("noise", "min_outlier_frac"),
        "noise_local": cfg.value("noise", "local_min_frac"),
        "splicing": cfg.value("splicing", "overlap_frac"),
        "splicing_trufor": cfg.value("splicing_trufor", "fake_thresh"),
        "deepfake": cfg.value("deepfake", "score_thresh"),
        "deepfake_ml": cfg.value("deepfake_ml", "fake_thresh"),
        "deepfake_screen": cfg.value("deepfake_screen_coc", "fake_thresh"),
        "deepfake_sbi": cfg.value("deepfake_sbi", "fake_thresh"),
        "deepfake_effort": cfg.value("deepfake_effort", "fake_thresh"),
        "deepfake_ensemble": cfg.value("deepfake_ensemble", "fake_thresh"),
        "deepfake_physics": cfg.value("deepfake_physics", "fake_thresh"),
    }
    for spec, want in expected.items():
        assert efb.resolve_op_thresh(spec, cfg) == pytest.approx(float(want))
    with pytest.raises(KeyError):
        efb.resolve_op_thresh("unknown_method", cfg)


def test_eval_forensics_benchmark_normalizes_keypoint_and_counts_fn_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img = np.full((96, 96, 3), 120, dtype=np.uint8)
    real_p = _write_png(tmp_path / "real.png", img)
    fake_p = _write_png(tmp_path / "fake.png", img)
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    mask_p = _write_png(tmp_path / "fake_mask.png", mask)

    items = [
        benchmark_calibration.BenchmarkItem(path=real_p, label=0, cluster="c0"),
        benchmark_calibration.BenchmarkItem(
            path=fake_p, label=1, cluster="c1", mask_path=mask_p
        ),
    ]

    class _FakeKeypointDetector:
        name = "copy_move_keypoint"

        def analyze(self, doc, _cfg):
            sc = 25.0 if doc.file_name == "fake.png" else 0.0
            verdict = (
                Verdict.SUSPICIOUS_INDICATION if sc >= 10.0 else Verdict.NO_INDICATION
            )
            return AlgorithmResult(
                method=MethodName.COPY_MOVE_KEYPOINT,
                verdict=verdict,
                score=sc,
                score_definition="dummy kp",
                heatmap=None,  # FN localization miss on fake item
            )

    monkeypatch.setattr(efb, "load_method", lambda _spec: _FakeKeypointDetector())
    report = efb.evaluate_items("keypoint", items, n_bootstrap=20)
    assert report["op_thresh"] == pytest.approx(0.5)
    assert report["op_thresh_raw"] == pytest.approx(10.0)
    assert report["op_tpr"] == pytest.approx(1.0)
    assert report["op_fpr"] == pytest.approx(0.0)
    assert report["auc"] == pytest.approx(1.0)
    assert report["pixel_n"] == 1
    assert report["pixel_f1_mean"] == pytest.approx(0.0)
    assert report["pixel_iou_mean"] == pytest.approx(0.0)


def test_sample_video_frames_uses_grab_retrieve_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state: dict[str, object] = {
        "grabbed": [],
        "retrieved": [],
        "released": False,
        "fail_idx": None,
    }

    class _FakeCap:
        def __init__(self, _path: str) -> None:
            self._pos = -1

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 7.0
            return 0.0

        def set(self, *_a) -> bool:  # pragma: no cover
            raise AssertionError("CAP_PROP_POS_FRAMES seek must not be used")

        def grab(self) -> bool:
            self._pos += 1
            state["grabbed"].append(self._pos)
            return self._pos < 7

        def retrieve(self):
            state["retrieved"].append(self._pos)
            if state["fail_idx"] == self._pos:
                raise RuntimeError("boom on retrieve")
            return True, np.full((32, 32, 3), self._pos, dtype=np.uint8)

        def release(self) -> None:
            state["released"] = True

    monkeypatch.setattr(efb.cv2, "VideoCapture", _FakeCap)
    frames = efb._sample_video_frames(tmp_path / "dummy.mp4", 3)
    assert len(frames) == 3
    assert state["grabbed"] == [0, 1, 2, 3, 4, 5, 6]
    assert state["retrieved"] == [0, 3, 6]
    assert state["released"] is True

    # Verify release runs even on exception
    state["grabbed"] = []
    state["retrieved"] = []
    state["released"] = False
    state["fail_idx"] = 3
    with pytest.raises(RuntimeError, match="boom"):
        efb._sample_video_frames(tmp_path / "dummy.mp4", 3)
    assert state["released"] is True


def test_calibrate_video_deepfake_ranges_and_effort() -> None:
    assert "deepfake_effort" in cvd.CALIBRATION_METHODS
    cfg = load_thresholds()
    overrides = cvd.build_overrides(
        {
            "deepfake_screen": {"best_threshold": {"threshold": 0.48}, "auc_frame_level": 0.9},
            "deepfake_effort": {"best_threshold": {"threshold": 0.52}, "auc_frame_level": 0.95},
        },
        cfg=cfg,
    )
    assert "deepfake_screen" not in overrides
    assert "deepfake_screen_coc" not in overrides
    assert set(overrides) == {"deepfake_effort"}
    cloned = clone_with_overrides(cfg, overrides)
    assert cloned.value("deepfake_effort", "fake_thresh") == 0.52
    assert cloned.value("deepfake_effort", "real_thresh") == 0.22


# ---------------------------------------------------------------------------
# R5: download_models optional specs, download_neural_swap, pyproject & ci.yml
# ---------------------------------------------------------------------------


def test_download_models_cli_verify_only_optional(tmp_path: Path) -> None:
    rc = dm.main(["--models-dir", str(tmp_path), "--include-optional", "--verify-only"])
    assert rc == 1
    assert dm.DEFAULT_RELEASE_TAG == "models-v0.2"
    assert len(dm.MODEL_SPECS) == 5
    assert {s.key for s in dm.OPTIONAL_MODEL_SPECS} == {"effort", "trufor", "sbi"}


def test_download_neural_swap_specs_and_local_verification(tmp_path: Path) -> None:
    by_key = {h.spec.key: h for h in dns.NEURAL_SPECS}
    assert "hyperswap_1c" in by_key
    h1c = by_key["hyperswap_1c"]
    assert h1c.spec.filename == "hyperswap_1c_256.onnx"
    assert h1c.spec.size == 402_742_682
    assert h1c.spec.sha256 == (
        "5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5"
    )
    assert by_key["facedancer"].spec.filename == "facedancer_c_hq.onnx"
    assert by_key["facedancer"].url is None
    assert by_key["facedancer_arcface"].spec.filename == "facedancer_arcface_r50.onnx"
    assert by_key["facedancer_arcface"].url is None

    # Local-only spec with url=None handles missing, valid, and corrupted gracefully
    payload = b"facedancer-local-test"
    local_spec = dns.HfSpec(
        dm.ModelSpec(
            key="local_fd",
            filename="local_fd.onnx",
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            license_note="CC BY-NC-SA 4.0",
            role="test",
        ),
        None,
    )
    assert dns.fetch(local_spec, tmp_path) == "local_only_missing"
    (tmp_path / "local_fd.onnx").write_bytes(payload)
    assert dns.fetch(local_spec, tmp_path) == "verified_existing"
    (tmp_path / "local_fd.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="xác thực cục bộ thất bại"):
        dns.fetch(local_spec, tmp_path)


def test_pyproject_and_ci_gates() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert "onnx>=1.16,<2" in deps

    ci = yaml.safe_load((root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = ci["jobs"]
    assert not jobs["package-smoke"].get("continue-on-error", False)
    assert not jobs["test-py313"].get("continue-on-error", False)


# ---------------------------------------------------------------------------
# R6: security & thread-safety hardening
# ---------------------------------------------------------------------------


def test_modelbench_rejects_traversal_oversize_meta_and_bomb_gt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "meta.json").write_text(
        json.dumps([{"id": "../escape", "kind": "erase"}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="manifest id invalid"):
        modelbench.run_bench(tmp_path, [], load_thresholds())

    img = np.random.default_rng(1).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    _write_png(tmp_path / "erase_0000_O.png", img)
    _write_png(tmp_path / "erase_0000_F.png", img)
    _write_png(tmp_path / "erase_0000_M.png", np.zeros((128, 128), dtype=np.uint8))
    (tmp_path / "meta.json").write_text(
        json.dumps([{"id": "erase_0000", "kind": "erase", "format": "png"}]),
        encoding="utf-8",
    )

    monkeypatch.setattr(modelbench, "_MAX_MANIFEST_BYTES", 10)
    with pytest.raises(ValueError, match="too large"):
        modelbench.run_bench(tmp_path, [], load_thresholds())

    monkeypatch.setattr(modelbench, "_MAX_MANIFEST_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(limits, "MAX_PIXELS", 100)
    # _imread_unicode returns None cleanly when GT exceeds MAX_PIXELS
    assert (
        modelbench._imread_unicode(tmp_path / "erase_0000_M.png", cv2.IMREAD_GRAYSCALE)
        is None
    )


def test_face_swap_demo_and_robustness_enforce_safe_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = _write_png(tmp_path / "tiny.png", np.zeros((16, 16, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="Không giải mã được"):
        face_swap_demo._read_bgr_image(tiny, "ảnh thử")

    valid = _write_png(
        tmp_path / "valid.png",
        np.random.default_rng(2).integers(0, 255, (96, 96, 3), dtype=np.uint8),
    )
    arr = face_swap_demo._read_bgr_image(valid, "ảnh thử")
    assert arr.shape == (96, 96, 3)

    called = {"n": 0}

    def _bomb_trap(img_arr: np.ndarray) -> np.ndarray:  # pragma: no cover
        called["n"] += 1
        return img_arr

    class _DummyMethod:
        name = "ela"

        def analyze(self, _doc, _cfg):  # pragma: no cover
            return AlgorithmResult(method=MethodName.ELA, verdict=Verdict.NO_INDICATION)

    monkeypatch.setattr(limits, "MAX_PIXELS", 4000)
    res = robustness.run_battery(
        [valid], [_DummyMethod()], ThresholdSet(raw={}), distortions={"noop": _bomb_trap}
    )
    assert called["n"] == 0
    assert res["ela"]["noop"]["n"] == 0


def test_comofod_verify_masks_enforces_root_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = tmp_path / "comofod"
    ds.mkdir()
    outside = _write_png(tmp_path / "outside.png", np.zeros((16, 16, 3), dtype=np.uint8))
    img_p = _write_png(ds / "001_F.png", np.zeros((16, 16, 3), dtype=np.uint8))
    msk_p = _write_png(ds / "001_B.png", np.zeros((16, 16), dtype=np.uint8))

    adapter = comofod.CoMoFoDAdapter(ds)
    rep = adapter.verify_masks()
    assert rep["checked"] in (0, 1)  # 001 may hash to dev or test split

    # Force a sample in dev split that escapes root
    monkeypatch.setattr(
        adapter,
        "samples",
        lambda _split="dev": [Sample(img_p, outside, "forged", "comofod", "001")],
    )
    with pytest.raises(ValueError, match="escapes CoMoFoD root"):
        adapter.verify_masks()

    # Force sample inside root exceeding MAX_PIXELS
    monkeypatch.setattr(
        adapter,
        "samples",
        lambda _split="dev": [Sample(img_p, msk_p, "forged", "comofod", "001")],
    )
    monkeypatch.setattr(limits, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="exceed limits"):
        adapter.verify_masks()


def test_muted_process_stderr_handles_oserror_and_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    closed: list[int] = []
    real_close = os.close

    def _bad_dup(_fd: int) -> int:
        raise OSError("Bad file descriptor")

    def _track_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "dup", _bad_dup)
    monkeypatch.setattr(os, "close", _track_close)
    with camera_mod._MutedProcessStderr() as ctx:
        assert ctx._null is None and ctx._saved is None
    assert len(closed) == 1  # null_fd opened before dup(2) was closed cleanly

    monkeypatch.undo()
    # Real concurrent enter/exit without deadlock or fd corruption
    fake_state = SimpleNamespace(errors=[])

    def _worker() -> None:
        try:
            for _ in range(10):
                with camera_mod._MutedProcessStderr():
                    pass
        except (OSError, RuntimeError, ValueError, AssertionError) as exc:  # pragma: no cover
            fake_state.errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert fake_state.errors == []
