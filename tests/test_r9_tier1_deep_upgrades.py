"""Tests for Tier-1 deep upgrades: corroborated fusion UI/CLI, metadata/ghost forensics, split/colorbar/batch UI, and swap async/VRAM eviction."""

from __future__ import annotations

import csv
import json
import struct
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.io import safe_open
from imageguard.core.metadata import extract_exif
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.evaluation import neural_swap as ns_mod
from imageguard.evaluation import realtime_swap as rt_mod
from imageguard.forensics.auxiliary.ela import ELA, compute_jpeg_ghost
from imageguard.forensics.auxiliary.meta_report import audit_exif
from imageguard.services.analysis_service import AnalysisRequest, AnalysisService
from imageguard.ui.widgets.colorbar import ProbabilityColorbar
from imageguard.ui.widgets.image_canvas import ImageCanvas


def _make_doc(arr: np.ndarray, *, exif: dict | None = None, fmt: str = "jpeg") -> ImageDocument:
    return ImageDocument(
        array=arr,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        channels=int(arr.shape[2]) if arr.ndim == 3 else 1,
        image_format=fmt,
        sha256="a" * 64,
        file_bytes=int(arr.nbytes),
        file_name=f"test.{fmt}",
        exif=exif or {"present": {}, "missing": [], "tag_count": 0},
    )


def _build_exif_app1_with_thumbnail(thumb_jpeg: bytes) -> bytes:
    """Build a valid little-endian TIFF APP1 Exif payload with IFD1 pointing to thumb_jpeg."""
    # TIFF header (8 bytes) + IFD0 (1 entry: Software='Test') + next_ifd -> IFD1 (2 entries: 0x0201, 0x0202)
    ifd0_off = 8
    # IFD0: 2 + 12*1 + 4 = 18 bytes -> offset 26
    ifd1_off = 26
    # IFD1: 2 + 12*2 + 4 = 30 bytes -> offset 56
    thumb_off = 56
    ifd0 = struct.pack("<H", 1) + struct.pack("<HHII", 0x0131, 2, 4, int.from_bytes(b"IMG\x00", "little")) + struct.pack("<I", ifd1_off)
    ifd1 = (
        struct.pack("<H", 2)
        + struct.pack("<HHII", 0x0201, 4, 1, thumb_off)
        + struct.pack("<HHII", 0x0202, 4, 1, len(thumb_jpeg))
        + struct.pack("<I", 0)
    )
    tiff = b"II" + struct.pack("<HI", 42, ifd0_off) + ifd0 + ifd1 + thumb_jpeg
    payload = b"Exif\x00\x00" + tiff
    return struct.pack(">HH", 0xFFE1, len(payload) + 2) + payload


def _inject_jpeg_segment(jpeg_bytes: bytes, segment: bytes) -> bytes:
    assert jpeg_bytes.startswith(b"\xff\xd8")
    return jpeg_bytes[:2] + segment + jpeg_bytes[2:]


# ---------- 1. Corroborated fusion wired to CLI, Service & UI ----------


def test_corroborated_fusion_wired_service_cli_and_ui(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_p = tmp_path / "sample.png"
    rng = np.random.default_rng(11)
    cv2.imwrite(str(img_p), rng.integers(0, 255, (96, 96, 3), dtype=np.uint8))

    kp_susp = AlgorithmResult(
        method=MethodName.COPY_MOVE_KEYPOINT,
        verdict=Verdict.SUSPICIOUS_INDICATION,
        score=20.0,
        score_definition="inliers",
    )
    blk_clean = AlgorithmResult(
        method=MethodName.COPY_MOVE_BLOCK,
        verdict=Verdict.NO_INDICATION,
        score=0.0,
        score_definition="area",
    )

    class _FakeLoader:
        def __init__(self, res: AlgorithmResult) -> None:
            self._res = res

        def analyze(self, *_a, **_kw) -> AlgorithmResult:
            return self._res

    monkeypatch.setattr(
        "imageguard.services.analysis_service.load_method",
        lambda spec: _FakeLoader(kp_susp if spec == "keypoint" else blk_clean),
    )
    svc = AnalysisService(load_thresholds())
    rep_any = svc.analyze(AnalysisRequest(path=img_p, methods=["keypoint", "block"], include_exif=False))
    assert not isinstance(rep_any, Exception)
    assert rep_any.overall_verdict is Verdict.SUSPICIOUS_INDICATION  # type: ignore[union-attr]

    rep_corr = svc.analyze(
        AnalysisRequest(
            path=img_p,
            methods=["keypoint", "block"],
            include_exif=False,
            fusion_policy="corroborated",
        )
    )
    assert rep_corr.overall_verdict is Verdict.INCONCLUSIVE  # type: ignore[union-attr]

    # CLI --help includes --fusion-policy
    help_res = subprocess.run(
        [sys.executable, "-m", "imageguard", "analyze", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert help_res.returncode == 0
    assert "--fusion-policy" in help_res.stdout

    # AnalyzeScreen checkbox locks during run and forwards policy
    from imageguard.ui.app import build_services
    from imageguard.ui.screens.analyze import AnalyzeScreen

    analysis, _ = build_services(db_path=tmp_path / "db.sqlite", artifacts_root=tmp_path / "art")
    screen = AnalyzeScreen(analysis)
    qtbot.addWidget(screen)
    assert not screen.chk_corroborated_fusion.isChecked()
    screen._set_running(True)
    assert not screen.chk_corroborated_fusion.isEnabled()
    screen._set_running(False)
    assert screen.chk_corroborated_fusion.isEnabled()


# ---------- 2. EXIF thumbnail mismatch, JPEG DQT, C2PA marker, JPEG Ghost ----------


def test_metadata_thumbnail_mismatch_dqt_and_c2pa_markers(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    orig_rgb = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    orig_rgb[:64, :] = 230
    orig_rgb[64:, :] = 20

    # Different content for main image (checkerboard) vs thumbnail (horizontal split)
    main_rgb = np.full((128, 128, 3), 20, dtype=np.uint8)
    main_rgb[:64, :64] = 240
    main_rgb[64:, 64:] = 240
    # Wait: resize aspect mismatch or completely inverted pixels gives negative NCC
    main_rgb = 255 - orig_rgb

    tb_buf = BytesIO()
    Image.fromarray(orig_rgb).resize((48, 32)).save(tb_buf, "JPEG", quality=85)
    mn_buf = BytesIO()
    Image.fromarray(main_rgb).save(mn_buf, "JPEG", quality=85)

    app1 = _build_exif_app1_with_thumbnail(tb_buf.getvalue())
    app11_payload = b"jumb" + b"c2pa" + b"\x00" * 16
    app11 = struct.pack(">HH", 0xFFEB, len(app11_payload) + 2) + app11_payload
    forged_jpg = _inject_jpeg_segment(_inject_jpeg_segment(mn_buf.getvalue(), app11), app1)

    forged_p = tmp_path / "forged_meta.jpg"
    forged_p.write_bytes(forged_jpg)
    doc = safe_open(forged_p)
    assert isinstance(doc, ImageDocument)
    assert doc.exif["thumbnail_audit"]["present"] is True
    assert doc.exif["thumbnail_audit"]["mismatch"] is True
    assert doc.exif["c2pa_marker"] == {"present": True, "container": "jpeg_app11_jumbf"}
    assert doc.exif["jpeg_dqt"] is not None
    assert doc.exif["jpeg_dqt"]["table_count"] >= 1

    res = audit_exif(doc)
    assert res.verdict is Verdict.INCONCLUSIVE
    assert any("thumbnail IFD1" in f for f in res.evidence["findings"])
    assert any("chưa xác thực chữ ký mật mã" in lim for lim in res.limitations)

    # Matching thumbnail yields mismatch=False
    same_tb = BytesIO()
    Image.fromarray(main_rgb).save(same_tb, "JPEG", quality=85)
    same_app1 = _build_exif_app1_with_thumbnail(same_tb.getvalue())
    clean_jpg = _inject_jpeg_segment(mn_buf.getvalue(), same_app1)
    parsed_clean = extract_exif(clean_jpg, main_bgr=doc.array)
    assert parsed_clean["thumbnail_audit"]["present"] is True
    assert parsed_clean["thumbnail_audit"]["mismatch"] is False


def test_ela_computes_jpeg_ghost_evidence() -> None:
    rng = np.random.default_rng(9)
    base = rng.integers(30, 220, (96, 96, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(base).save(buf, "JPEG", quality=92)
    with Image.open(buf) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    # Splice a heavily compressed Q55 square inside
    p_buf = BytesIO()
    Image.fromarray(base[24:72, 24:72]).save(p_buf, "JPEG", quality=55)
    with Image.open(p_buf) as pim:
        rgb[24:72, 24:72] = np.asarray(pim.convert("RGB"), dtype=np.uint8)

    ghost = compute_jpeg_ghost(rgb, [95, 85, 75, 55])
    assert 0.0 <= ghost["ghost_contrast"] <= 1.0
    assert ghost["ghost_map"].shape == (96, 96)
    assert ghost["ghost_best_q_mode"] in {95, 85, 75, 55}

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ela_res = ELA().analyze(_make_doc(bgr, fmt="jpeg"), load_thresholds())
    assert "ghost_contrast" in ela_res.evidence
    assert "ghost_q_std" in ela_res.evidence
    assert "ghost_best_q_mode" in ela_res.evidence


# ---------- 3. Split-curtain, TruFor colorbar & BatchFolderDialog ----------


def test_image_canvas_split_curtain_and_colorbar_and_batch_dialog(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from imageguard.ui.app import build_services
    from imageguard.ui.screens.analyze import AnalyzeScreen
    from imageguard.ui.widgets.batch_folder_dialog import BatchFolderDialog

    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.set_image(np.zeros((80, 100, 3), dtype=np.uint8))
    pm = QPixmap(100, 80)
    canvas.set_overlay(pm, alpha=0.5)
    assert canvas._overlay is not None and canvas._overlay.pixmap().width() == 100
    assert canvas._split_line is None

    canvas.set_overlay_split(0.4)
    assert canvas._overlay is not None and canvas._overlay.pixmap().width() == 40
    assert canvas._split_line is not None

    canvas.set_overlay_split(0.0)
    assert canvas._overlay is None and canvas._split_line is None

    cb = ProbabilityColorbar()
    qtbot.addWidget(cb)
    assert cb.lbl_bar.pixmap() is not None and cb.lbl_bar.pixmap().width() == 256

    analysis, _ = build_services(db_path=tmp_path / "db2.sqlite", artifacts_root=tmp_path / "art2")
    screen = AnalyzeScreen(analysis)
    qtbot.addWidget(screen)
    assert screen.split_row.isHidden()
    assert screen.trufor_colorbar.isHidden()

    img_dir = tmp_path / "batch_in"
    img_dir.mkdir()
    cv2.imwrite(str(img_dir / "a.png"), np.full((80, 80, 3), 120, dtype=np.uint8))
    cv2.imwrite(str(img_dir / "b.png"), np.full((80, 80, 3), 160, dtype=np.uint8))

    dlg = BatchFolderDialog(analysis, fusion_policy="corroborated")
    qtbot.addWidget(dlg)
    dlg.set_folder(img_dir)
    assert dlg.btn_run.isEnabled()
    dlg._start_scan()
    qtbot.waitUntil(lambda: len(dlg._rows) == 2 and dlg.btn_export_csv.isEnabled(), timeout=15000)
    assert dlg.table.rowCount() == 2

    out_json = tmp_path / "batch.json"
    out_csv = tmp_path / "batch.csv"
    monkeypatch.setattr(QMessageBox, "information", lambda *_a: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a: pytest.fail(f"unexpected warning: {_a}"))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(out_json), ""))
    dlg._export_summary("json")
    assert len(json.loads(out_json.read_text(encoding="utf-8"))) == 2

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(out_csv), ""))
    dlg._export_summary("csv")
    with out_csv.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    dlg.reject()
    assert dlg._closed is True


# ---------- 4. Swap VRAM session eviction & async BiSeNet refresh ----------


def test_unload_swap_sessions_and_async_bisenet_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ns_mod, "_swap_session", object())
    monkeypatch.setattr(ns_mod, "_hyper_session_obj", object())
    monkeypatch.setattr(ns_mod, "_emap_cache", np.zeros((2, 2), dtype=np.float32))

    released_partial = ns_mod.unload_swap_sessions(keep={"hyperswap"})
    assert "inswapper" in released_partial
    assert "emap" in released_partial
    assert "hyperswap" not in released_partial
    assert ns_mod._hyper_session_obj is not None
    assert ns_mod._swap_session is None

    released_rest = ns_mod.unload_swap_sessions()
    assert "hyperswap" in released_rest
    assert ns_mod._hyper_session_obj is None

    calls = {"n": 0}

    def _slow_parse(*_a, **_kw):
        calls["n"] += 1
        time.sleep(0.05)
        m = np.full((64, 64), 0.9, dtype=np.float32)
        return m, (m > 0.5), None, None

    monkeypatch.setattr(ns_mod, "_parse_crop_semantics", _slow_parse)

    class _DummySwapper:
        def __init__(self, model="hyperswap"):
            pass

        def prepare_source(self, bgr):
            return {"embedding": np.ones((1, 512), dtype=np.float32)}

    monkeypatch.setattr(rt_mod, "hyperswap_available", lambda: True)
    monkeypatch.setattr(rt_mod, "NeuralFaceSwapper", _DummySwapper)

    sw = rt_mod.RealtimeFaceSwapper(
        np.zeros((64, 64, 3), dtype=np.uint8),
        mask_every=2,
        model="hyperswap",
        async_mask=True,
    )
    aligned = np.zeros((64, 64, 3), dtype=np.uint8)
    # Cold start runs synchronously
    sw._blend_mask(aligned, None, 64, jumped=False)
    assert calls["n"] == 1
    # Next frame uses cache; frame after triggers background async refresh without blocking
    sw._blend_mask(aligned, None, 64, jumped=False)
    t0 = time.perf_counter()
    sw._blend_mask(aligned, None, 64, jumped=False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.04  # non-blocking (< 50ms sleep)
    sw.close(timeout=2.0)
    assert calls["n"] >= 2
