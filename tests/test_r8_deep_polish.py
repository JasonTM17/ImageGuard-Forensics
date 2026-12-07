"""Tests for JSON export, TruFor tiled localization, video k-of-N, corroborated fusion, and fused overlays."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import (
    AlgorithmResult,
    ForensicReport,
    ImageDocument,
)
from imageguard.forensics.fusion import combine, combine_corroborated
from imageguard.forensics.ml import splicing_trufor as trufor_mod
from imageguard.forensics.video.scan import (
    FrameScanResult,
    MethodOutcome,
    VideoDeepfakeScanner,
    VideoScanReport,
)
from imageguard.services.report_service import ReportService
from imageguard.storage.artifacts import ArtifactStore
from imageguard.ui import strings


def _doc(arr: np.ndarray, name: str = "sample.png") -> ImageDocument:
    return ImageDocument(
        array=arr,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        channels=int(arr.shape[2]) if arr.ndim == 3 else 1,
        image_format="png",
        sha256="a" * 64,
        file_bytes=int(arr.nbytes),
        file_name=name,
    )


def _res(
    method: MethodName,
    verdict: Verdict,
    *,
    score: float | None = 0.5,
    mask: np.ndarray | None = None,
    cue_unavailable: bool = False,
) -> AlgorithmResult:
    return AlgorithmResult(
        method=method,
        verdict=verdict,
        score=score,
        score_definition="test score" if score is not None else "",
        mask=mask,
        evidence={"cue_unavailable": True} if cue_unavailable else {},
    )


# ---------- 1. ReportService.export_json & UI buttons ----------


def test_report_service_export_json_roundtrip_and_guards(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    svc = ReportService(store)
    assert svc.export_json("missing-id", tmp_path / "out.json") is None

    payload = {
        "report_id": "aid-1234",
        "image_name": "test.png",
        "image_width": 64,
        "image_height": 64,
        "image_sha256": "b" * 64,
        "created_at": "2026-12-07T00:00:00Z",
        "tool_version": "0.1.0",
        "overall_verdict": "no_indication",
        "thresholds_hash": "0" * 16,
        "methods": [],
    }
    store.put_bytes("aid-1234", "report.json", json.dumps(payload).encode("utf-8"))

    canon = svc.export_json("aid-1234")
    assert canon is not None and canon.is_file()

    out_file = tmp_path / "exported.json"
    saved = svc.export_json("aid-1234", out_file)
    assert saved == out_file
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["report_id"] == "aid-1234"

    # Guard against overwriting sibling artifacts
    with pytest.raises(ValueError):
        svc.export_json("aid-1234", store.root / "aid-1234" / "other.json")


def test_analyze_and_history_export_json_buttons(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from imageguard.ui.app import build_services
    from imageguard.ui.screens.analyze import AnalyzeScreen
    from imageguard.ui.screens.history import AnalysisDetailDialog, HistoryScreen

    analysis, history = build_services(
        db_path=tmp_path / "db.sqlite", artifacts_root=tmp_path / "art"
    )
    screen = AnalyzeScreen(analysis)
    qtbot.addWidget(screen)
    assert screen.btn_export_json.isHidden()

    img_p = tmp_path / "face_free.png"
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    cv2.imwrite(str(img_p), arr)
    screen.load_path(img_p)
    assert screen._doc is not None

    analysis.store.put_bytes(
        "rep-json",
        "report.json",
        json.dumps(
            {
                "report_id": "rep-json",
                "image_name": "face_free.png",
                "image_width": 96,
                "image_height": 96,
                "image_sha256": screen._doc.sha256,
                "created_at": "2026-12-07T00:00:00Z",
                "tool_version": "0.1.0",
                "overall_verdict": "no_indication",
                "thresholds_hash": "cfg",
                "methods": [],
            }
        ).encode("utf-8"),
    )
    report = ForensicReport(
        report_id="rep-json",
        image_sha256=screen._doc.sha256,
        image_name="face_free.png",
        image_width=96,
        image_height=96,
        created_at="2026-12-07T00:00:00Z",
        tool_version="0.1.0",
        overall_verdict=Verdict.NO_INDICATION,
        methods=[],
        thresholds_hash="cfg",
    )
    screen._on_result(report)
    assert not screen.btn_export_json.isHidden()
    assert screen.btn_export_json.isEnabled()

    screen._set_running(True)
    assert not screen.btn_export_json.isEnabled()
    screen._set_running(False)
    assert screen.btn_export_json.isEnabled()

    dst = tmp_path / "analyze_out.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(dst), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *_a: None)
    screen._export_json()
    assert dst.is_file() and json.loads(dst.read_text(encoding="utf-8"))["report_id"] == "rep-json"

    hist = HistoryScreen(history)
    qtbot.addWidget(hist)
    assert not hist.btn_export_json.isEnabled()

    detail = {
        "id": "rep-json",
        "image_name": "face_free.png",
        "created_at": "2026-12-07T00:00:00Z",
        "verdict": "no_indication",
        "duration_ms": 12,
        "config_hash": "cfg",
        "methods": [],
        "artifacts": [],
    }
    dlg = AnalysisDetailDialog(detail, history)
    qtbot.addWidget(dlg)
    dst2 = tmp_path / "detail_out.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(dst2), ""))
    dlg._export_json()
    assert dst2.is_file()


# ---------- 2. TruFor native-resolution tiled sliding-window ----------


def test_trufor_compute_tile_grid_respects_max_tiles_and_native_scale() -> None:
    boxes_hd, scale_hd = trufor_mod.compute_tile_grid(720, 1280, tile_size=512, stride=384, max_tiles=9)
    assert scale_hd == pytest.approx(1.0)
    assert len(boxes_hd) == 6  # 2 rows * 3 cols
    assert boxes_hd[-1][2] == 720 and boxes_hd[-1][3] == 1280

    boxes_4k, scale_4k = trufor_mod.compute_tile_grid(2160, 3840, tile_size=512, stride=384, max_tiles=9)
    assert len(boxes_4k) <= 9
    assert 0.1 < scale_4k < 1.0


def test_trufor_tiled_boosts_small_splice_and_handles_cancel_and_max_tiles_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trufor_mod, "model_integrity_error", lambda: None)
    monkeypatch.setattr("imageguard.forensics.ml.ort_runtime._session_has_ort", lambda: True, raising=False)
    import builtins

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "onnxruntime":
            return SimpleNamespace()
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    call_n = {"count": 0}

    def _fake_infer(tensor: np.ndarray):
        call_n["count"] += 1
        h, w = int(tensor.shape[2]), int(tensor.shape[3])
        tmap = np.full((h, w), 0.10, dtype=np.float32)
        cmap = np.full((h, w), 0.90, dtype=np.float32)
        if call_n["count"] == 1:
            # Global downsampled pass misses small splice
            return tmap, cmap, 0.20
        # Tile containing small bright patch catches it
        tmap[64:140, 64:140] = 0.92
        return tmap, cmap, 0.88

    monkeypatch.setattr(trufor_mod, "infer_trufor", _fake_infer)

    cfg = load_thresholds()
    img = np.zeros((720, 1024, 3), dtype=np.uint8)
    det = trufor_mod.SplicingTruFor()
    res = det.analyze(_doc(img), cfg)
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.score == pytest.approx(0.88)
    assert res.evidence["tiled_mode"] is True
    assert res.evidence["tiles_evaluated"] > 0
    assert res.evidence["global_det_score"] == pytest.approx(0.20)
    assert res.mask is not None and bool(res.mask.any())

    # max_tiles = 0 bypasses tiling cleanly
    from imageguard.core.config import clone_with_overrides

    cfg_no_tile = clone_with_overrides(cfg, {"splicing_trufor": {"max_tiles": 0}})
    call_n["count"] = 0
    res_no_tile = det.analyze(_doc(img), cfg_no_tile)
    assert res_no_tile.evidence["tiled_mode"] is False
    assert res_no_tile.evidence["tiles_evaluated"] == 0
    assert res_no_tile.verdict is Verdict.NO_INDICATION

    # Cancel during tiling returns INCONCLUSIVE cancelled
    ev = threading.Event()
    call_n["count"] = 0

    def _infer_and_cancel(tensor: np.ndarray):
        res_t = _fake_infer(tensor)
        if call_n["count"] == 2:
            ev.set()
        return res_t

    monkeypatch.setattr(trufor_mod, "infer_trufor", _infer_and_cancel)
    res_cancel = det.analyze(_doc(img), cfg, cancel=ev)
    assert res_cancel.verdict is Verdict.INCONCLUSIVE
    assert res_cancel.evidence.get("unavailable_reason") == "cancelled"


# ---------- 3. Video k-of-N calibration aggregation (ADR-016) ----------


def _frame_res(idx: int, verdict: Verdict) -> FrameScanResult:
    return FrameScanResult(
        frame_index=idx,
        timestamp_s=idx * 0.1,
        frame_sha256="f" * 64,
        width=64,
        height=64,
        face_count=1,
        face_boxes=[(0, 0, 32, 32)],
        outcomes=[MethodOutcome(spec="deepfake_ml", verdict=verdict, score=0.8 if verdict is Verdict.SUSPICIOUS_INDICATION else 0.1)],
        warnings=[],
        verdict=verdict,
    )


def _make_vid_rep(name: str, frames: list[FrameScanResult]) -> VideoScanReport:
    return VideoScanReport(
        report_id="rep-" + name,
        video_name=name,
        video_bytes=1024,
        width=64,
        height=64,
        total_frames=max(len(frames) * 10, len(frames)),
        sampled_frames=len(frames),
        fps=30.0,
        duration_s=len(frames) / 3.0,
        methods=["deepfake_ml"],
        overall_screening=Verdict.INCONCLUSIVE,
        frame_results=frames,
    )


def test_video_aggregate_k_of_n_demotes_single_outlier_keeps_short_clip() -> None:
    scanner = VideoDeepfakeScanner(load_thresholds())

    rep_1_of_8 = _make_vid_rep(
        "v.mp4",
        [_frame_res(i, Verdict.SUSPICIOUS_INDICATION if i == 3 else Verdict.NO_INDICATION) for i in range(8)],
    )
    assert scanner._aggregate(rep_1_of_8) is Verdict.INCONCLUSIVE
    assert rep_1_of_8.suspicious_frame_indices == [3]
    assert any("k-of-N" in lim for lim in rep_1_of_8.limitations)

    rep_2_of_8 = _make_vid_rep(
        "v.mp4",
        [_frame_res(i, Verdict.SUSPICIOUS_INDICATION if i in (1, 5) else Verdict.NO_INDICATION) for i in range(8)],
    )
    assert scanner._aggregate(rep_2_of_8) is Verdict.SUSPICIOUS_INDICATION
    assert rep_2_of_8.suspicious_frame_indices == [1, 5]

    rep_1_of_4 = _make_vid_rep(
        "short.mp4",
        [_frame_res(i, Verdict.SUSPICIOUS_INDICATION if i == 2 else Verdict.NO_INDICATION) for i in range(4)],
    )
    assert scanner._aggregate(rep_1_of_4) is Verdict.SUSPICIOUS_INDICATION


# ---------- 4. Corroborated fusion & AnalyzeScreen multi-detector fuse_masks ----------


def test_corroborated_fusion_and_analyze_screen_fused_masks(
    qtbot, tmp_path: Path
) -> None:
    kp_susp = _res(MethodName.COPY_MOVE_KEYPOINT, Verdict.SUSPICIOUS_INDICATION, score=22.0)
    block_clean = _res(MethodName.COPY_MOVE_BLOCK, Verdict.NO_INDICATION, score=0.0)
    ela_clean = _res(MethodName.ELA, Verdict.NO_INDICATION, score=0.1)
    ela_inc = _res(MethodName.ELA, Verdict.INCONCLUSIVE, score=0.6)

    # Default policy="any" preserved
    v_any, sig_any, _ = combine([kp_susp, block_clean, ela_clean])
    assert v_any is Verdict.SUSPICIOUS_INDICATION and sig_any == ["copy_move_keypoint"]

    # Corroborated policy demotes isolated keypoint FP
    v_corr_alone, sig_alone, warn_alone = combine_corroborated([kp_susp, block_clean, ela_clean])
    assert v_corr_alone is Verdict.INCONCLUSIVE
    assert sig_alone == ["uncorroborated_keypoint: copy_move_keypoint"]
    assert len(warn_alone) == 1

    # With ELA INCONCLUSIVE or another suspicious detector, corroborated stays SUSPICIOUS
    v_corr_ela, sig_ela, _ = combine([kp_susp, block_clean, ela_inc], policy="corroborated")
    assert v_corr_ela is Verdict.SUSPICIOUS_INDICATION and sig_ela == ["copy_move_keypoint"]

    # Single-method run stays SUSPICIOUS
    v_single, _, _ = combine_corroborated([kp_susp])
    assert v_single is Verdict.SUSPICIOUS_INDICATION

    # AnalyzeScreen fuse_masks Union & Intersection overlays
    from imageguard.ui.app import build_services
    from imageguard.ui.screens.analyze import AnalyzeScreen

    analysis, _ = build_services(
        db_path=tmp_path / "db2.sqlite", artifacts_root=tmp_path / "art2"
    )
    screen = AnalyzeScreen(analysis)
    qtbot.addWidget(screen)
    img_p = tmp_path / "img.png"
    cv2.imwrite(str(img_p), np.full((96, 96, 3), 128, dtype=np.uint8))
    screen.load_path(img_p)

    m1 = np.zeros((96, 96), dtype=np.uint8)
    m1[10:40, 10:40] = 255
    m2 = np.zeros((96, 96), dtype=np.uint8)
    m2[25:60, 25:60] = 255

    assert screen._doc is not None
    rep = ForensicReport(
        report_id="rep-fuse",
        image_sha256=screen._doc.sha256,
        image_name="img.png",
        image_width=96,
        image_height=96,
        created_at="2026-12-07T00:00:00Z",
        tool_version="0.1.0",
        overall_verdict=Verdict.SUSPICIOUS_INDICATION,
        methods=[
            _res(MethodName.COPY_MOVE_KEYPOINT, Verdict.SUSPICIOUS_INDICATION, mask=m1),
            _res(MethodName.SPLICING_TRUFOR, Verdict.SUSPICIOUS_INDICATION, mask=m2),
        ],
        thresholds_hash="cfg",
    )
    screen._on_result(rep)
    labels = [screen.overlay_box.itemText(i) for i in range(screen.overlay_box.count())]
    assert strings.OVERLAY_FUSED_UNION in labels
    assert strings.OVERLAY_FUSED_INTERSECT in labels

    union_idx = labels.index(strings.OVERLAY_FUSED_UNION)
    screen.overlay_box.setCurrentIndex(union_idx)
    assert screen.canvas._overlay is not None
