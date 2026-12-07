"""Unit tests for M2: R2 SHA-256 cache, R2/R3 UI non-blocking & canvas zoom, R4 TruFor scale & per-face UI."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QLabel

from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ForensicReport
from imageguard.forensics.localize.heatmap import (
    normalize_map,
    overlay_heatmap,
    render_heatmap,
)
from imageguard.forensics.ml import (
    deepfake_effort,
    deepfake_genconvit,
    deepfake_sbi,
    deepfake_screen_coc,
    face_detect,
    splicing_trufor,
)
from imageguard.ui import strings
from imageguard.ui.widgets.image_canvas import ImageCanvas, heat_to_qpixmap
from imageguard.ui.widgets.verdict_panel import (
    MethodCard,
    _deepfake_effort_context_lines,
    _format_evidence_summary,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------- R2: SHA-256 cache ----------


def test_cached_sha256_file_hits_invalidates_and_never_caches_failures(
    tmp_path: Path,
) -> None:
    target = tmp_path / "weights.onnx"
    payload1 = b"model-payload-v1"
    target.write_bytes(payload1)

    calls = 0

    def counting_hash(p: Path) -> str:
        nonlocal calls
        calls += 1
        return face_detect.sha256_file(p)

    d1 = face_detect.cached_sha256_file(target, hash_fn=counting_hash)
    d2 = face_detect.cached_sha256_file(target, hash_fn=counting_hash)
    assert d1 == _sha256_bytes(payload1)
    assert d2 == d1
    assert calls == 1

    # Modified size/mtime invalidates stale entry
    payload2 = b"model-payload-v2-modified"
    target.write_bytes(payload2)
    d3 = face_detect.cached_sha256_file(target, hash_fn=counting_hash)
    assert d3 == _sha256_bytes(payload2)
    assert calls == 2

    # Same size but bumped mtime_ns also invalidates
    stat_before = target.stat()
    os.utime(target, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000))
    d4 = face_detect.cached_sha256_file(target, hash_fn=counting_hash)
    assert d4 == d3
    assert calls == 3

    # Failing hash_fn must not cache
    fail_file = tmp_path / "flaky.onnx"
    fail_file.write_bytes(b"flaky")
    attempts = 0

    def flaky_hash(p: Path) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("transient read error")
        return face_detect.sha256_file(p)

    with pytest.raises(OSError, match="transient"):
        face_detect.cached_sha256_file(fail_file, hash_fn=flaky_hash)
    assert face_detect.cached_sha256_file(fail_file, hash_fn=flaky_hash) == _sha256_bytes(
        b"flaky"
    )
    assert attempts == 2

    # Missing file raises and is not cached
    missing = tmp_path / "missing.onnx"
    with pytest.raises(FileNotFoundError):
        face_detect.cached_sha256_file(missing, hash_fn=counting_hash)
    missing.write_bytes(b"appeared")
    assert face_detect.cached_sha256_file(missing, hash_fn=counting_hash) == _sha256_bytes(
        b"appeared"
    )


def test_cached_sha256_file_thread_safe_concurrent_miss(tmp_path: Path) -> None:
    target = tmp_path / "concurrent.onnx"
    payload = b"concurrent-weight-bytes"
    target.write_bytes(payload)
    calls = 0
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def slow_hash(p: Path) -> str:
        nonlocal calls
        time.sleep(0.02)
        with lock:
            calls += 1
        return face_detect.sha256_file(p)

    def worker() -> str:
        barrier.wait(timeout=5)
        return face_detect.cached_sha256_file(target, hash_fn=slow_hash)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _i: worker(), range(6)))

    expected = _sha256_bytes(payload)
    assert all(r == expected for r in results)
    assert calls == 1


@pytest.mark.parametrize(
    ("mod", "path_attr", "bytes_attr", "sha_attr", "fn_name"),
    [
        (face_detect, "YUNET_MODEL_PATH", "YUNET_MODEL_BYTES", "YUNET_MODEL_SHA256", "yunet_integrity_error"),
        (deepfake_effort, "MODEL_PATH", "MODEL_BYTES", "MODEL_SHA256", "model_integrity_error"),
        (splicing_trufor, "MODEL_PATH", "MODEL_BYTES", "MODEL_SHA256", "model_integrity_error"),
        (deepfake_genconvit, "MODEL_PATH", "MODEL_BYTES", "MODEL_SHA256", "model_integrity_error"),
        (deepfake_screen_coc, "MODEL_PATH", "MODEL_BYTES", "MODEL_SHA256", "model_integrity_error"),
        (deepfake_sbi, "MODEL_PATH", "MODEL_BYTES", "MODEL_SHA256", "model_integrity_error"),
    ],
)
def test_detectors_cache_integrity_and_honor_monkeypatched_sha256(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mod,
    path_attr: str,
    bytes_attr: str,
    sha_attr: str,
    fn_name: str,
) -> None:
    payload = f"fake-weights-{mod.__name__}".encode()
    weight_file = tmp_path / f"{mod.__name__.split('.')[-1]}.onnx"
    weight_file.write_bytes(payload)

    monkeypatch.setattr(mod, path_attr, weight_file)
    monkeypatch.setattr(mod, bytes_attr, len(payload))
    monkeypatch.setattr(mod, sha_attr, _sha256_bytes(payload))

    check_fn = getattr(mod, fn_name)
    assert check_fn() is None
    assert face_detect.peek_cached_sha256(weight_file) == _sha256_bytes(payload)

    # Even with warm default cache, monkeypatching mod.sha256_file must take effect
    monkeypatch.setattr(mod, "sha256_file", lambda _p: "0" * 64)
    assert check_fn() == "sha256-mismatch"


# ---------- R2 + R3: AnalyzeScreen non-blocking probe, locking, closeEvent ----------


def _make_face_png(path: Path) -> Path:
    img = np.full((96, 96, 3), 120, dtype=np.uint8)
    path.write_bytes(cv2.imencode(".png", img)[1].tobytes())
    return path


def test_analyze_screen_nonblocking_effort_probe_and_user_override(
    qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.screens.analyze import AnalyzeScreen

    analysis, _ = build_services(
        db_path=tmp_path / "db.sqlite", artifacts_root=tmp_path / "art"
    )
    screen = AnalyzeScreen(analysis)
    qtbot.addWidget(screen)
    assert screen._deepfake_screening_checks["deepfake_effort"] is screen.chk_dfeffort

    payload = b"effort-cold-model"
    model_file = tmp_path / "effort.onnx"
    model_file.write_bytes(payload)
    monkeypatch.setattr(deepfake_effort, "MODEL_PATH", model_file)
    monkeypatch.setattr(deepfake_effort, "MODEL_BYTES", len(payload))
    monkeypatch.setattr(deepfake_effort, "MODEL_SHA256", _sha256_bytes(payload))
    monkeypatch.setattr(face_detect, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        face_detect, "detect_primary_face", lambda *_a: ((10, 10, 48, 48), 0.95)
    )

    gui_tid = threading.get_ident()
    hash_threads: list[int] = []
    probe_started = threading.Event()
    probe_release = threading.Event()
    orig_cached = face_detect.cached_sha256_file

    def spy_cached(p: Path, *, hash_fn=face_detect.sha256_file) -> str:
        if Path(p) == model_file:
            hash_threads.append(threading.get_ident())
            probe_started.set()
            assert probe_release.wait(5)
        return orig_cached(p, hash_fn=hash_fn)

    monkeypatch.setattr(face_detect, "cached_sha256_file", spy_cached)
    monkeypatch.setattr(deepfake_effort, "cached_sha256_file", spy_cached)

    face_png = _make_face_png(tmp_path / "face.png")
    try:
        # 1. Cold load updates chk_dfeffort & lbl_status immediately without hashing on GUI thread
        screen.load_path(face_png)
        assert "deepfake_effort" in screen._methods()
        assert screen.lbl_status.text() == strings.DEEPFAKE_AUTO_ENABLED
        assert gui_tid not in hash_threads
        assert probe_started.wait(3)
        assert all(tid != gui_tid for tid in hash_threads)

        probe_release.set()
        qtbot.waitUntil(lambda: screen._pool.activeThreadCount() == 0, timeout=5000)
        assert "deepfake_effort" in screen._methods()
        assert face_detect.peek_cached_sha256(model_file) == _sha256_bytes(payload)

        # 2. Warm load uses cached digest synchronously without starting another probe
        hash_threads.clear()
        screen.btn_preset_default.click()
        screen.load_path(face_png)
        assert "deepfake_effort" in screen._methods()
        assert hash_threads == []

        # 3. Cold corrupt file: unchecks chk_dfeffort after background SHA-256 mismatch
        bad_file = tmp_path / "effort_bad.onnx"
        bad_file.write_bytes(b"corrupted-effort!")
        monkeypatch.setattr(deepfake_effort, "MODEL_PATH", bad_file)
        monkeypatch.setattr(deepfake_effort, "MODEL_BYTES", len(b"corrupted-effort!"))
        monkeypatch.setattr(deepfake_effort, "MODEL_SHA256", "f" * 64)
        probe_started.clear()
        probe_release.clear()

        def spy_cached_bad(p: Path, *, hash_fn=face_detect.sha256_file) -> str:
            if Path(p) == bad_file:
                probe_started.set()
                assert probe_release.wait(5)
            return orig_cached(p, hash_fn=hash_fn)

        monkeypatch.setattr(face_detect, "cached_sha256_file", spy_cached_bad)
        monkeypatch.setattr(deepfake_effort, "cached_sha256_file", spy_cached_bad)

        screen.btn_preset_default.click()
        screen.load_path(face_png)
        assert screen.chk_dfeffort.isChecked()
        assert probe_started.wait(3)
        probe_release.set()
        qtbot.waitUntil(lambda: not screen.chk_dfeffort.isChecked(), timeout=5000)

        # 4. User toggle in flight must NEVER be overwritten by failing probe
        bad_file2 = tmp_path / "effort_bad2.onnx"
        bad_file2.write_bytes(b"corrupted-effort2")
        monkeypatch.setattr(deepfake_effort, "MODEL_PATH", bad_file2)
        monkeypatch.setattr(deepfake_effort, "MODEL_BYTES", len(b"corrupted-effort2"))
        probe_started.clear()
        probe_release.clear()

        def spy_cached_bad2(p: Path, *, hash_fn=face_detect.sha256_file) -> str:
            if Path(p) == bad_file2:
                probe_started.set()
                assert probe_release.wait(5)
            return orig_cached(p, hash_fn=hash_fn)

        monkeypatch.setattr(face_detect, "cached_sha256_file", spy_cached_bad2)
        monkeypatch.setattr(deepfake_effort, "cached_sha256_file", spy_cached_bad2)

        screen.btn_preset_default.click()
        screen.load_path(face_png)
        assert probe_started.wait(3)
        # User manually unchecks then checks -> leaves _automatic_deepfake_checks
        screen.chk_dfeffort.click()
        screen.chk_dfeffort.click()
        assert screen.chk_dfeffort.isChecked()
        probe_release.set()
        qtbot.waitUntil(lambda: screen._pool.activeThreadCount() == 0, timeout=5000)
        qtbot.wait(20)
        assert screen.chk_dfeffort.isChecked()

        # 5. Size mismatch skips chk_dfeffort synchronously with zero hashing
        monkeypatch.setattr(deepfake_effort, "MODEL_BYTES", 999_999)
        screen.btn_preset_default.click()
        screen.load_path(face_png)
        assert "deepfake_effort" not in screen._methods()
        assert screen._pool.activeThreadCount() == 0
    finally:
        probe_release.set()
        screen._pool.waitForDone(3000)


def test_analyze_screen_stale_probe_and_running_worker_guards(
    qtbot, tmp_path: Path
) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.screens.analyze import AnalyzeScreen

    analysis, _ = build_services(
        db_path=tmp_path / "db.sqlite", artifacts_root=tmp_path / "art"
    )
    screen = AnalyzeScreen(analysis)
    qtbot.addWidget(screen)

    screen.chk_dfeffort.setChecked(True)
    screen._automatic_deepfake_checks.add(screen.chk_dfeffort)
    screen._probe_gen = 5

    # Stale generation ignored
    screen._on_effort_probe_done(4, "sha256-mismatch")
    assert screen.chk_dfeffort.isChecked()

    # Running worker blocks probe mutation
    screen._worker = SimpleNamespace(cancel=lambda: None)  # type: ignore[assignment]
    screen._on_effort_probe_done(5, "sha256-mismatch")
    assert screen.chk_dfeffort.isChecked()
    screen._worker = None

    # _set_running locks chk_trufor, chk_dfsbi, chk_dfeffort, btn_video
    screen._set_running(True)
    for w in (screen.btn_video, screen.chk_trufor, screen.chk_dfsbi, screen.chk_dfeffort):
        assert not w.isEnabled()
    screen._set_running(False)
    for w in (screen.btn_video, screen.chk_trufor, screen.chk_dfsbi, screen.chk_dfeffort):
        assert w.isEnabled()

    # closeEvent cancels pending probe cleanly
    screen.close()
    assert screen._closed is True


# ---------- R3: ImageCanvas zoom/pan persistence across resizeEvent ----------


def test_image_canvas_preserves_zoom_and_pan_across_resize(qtbot) -> None:
    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(300, 240)
    canvas.show()

    bgr = np.full((600, 800, 3), 120, dtype=np.uint8)
    canvas.set_image(bgr)
    assert canvas._user_transformed is False
    fit_scale = canvas.transform().m11()

    # Before user transforms, resize re-fits
    canvas.resize(450, 360)
    qtbot.wait(20)
    assert canvas.transform().m11() > fit_scale

    # Zoom marks _user_transformed and survives resize
    canvas._zoom_step(True)
    assert canvas._user_transformed is True
    zoomed_scale = canvas.transform().m11()
    canvas.resize(320, 260)
    qtbot.wait(20)
    assert canvas.transform().m11() == pytest.approx(zoomed_scale)

    # _reset_view restores fit-on-resize
    canvas._reset_view()
    assert canvas._user_transformed is False
    reset_scale = canvas.transform().m11()
    canvas.resize(500, 400)
    qtbot.wait(20)
    assert canvas.transform().m11() > reset_scale

    # Arrow-key _pan_step marks _user_transformed and survives resize
    canvas._pan_step(24, 16)
    assert canvas._user_transformed is True
    panned_scale = canvas.transform().m11()
    canvas.resize(280, 220)
    qtbot.wait(20)
    assert canvas.transform().m11() == pytest.approx(panned_scale)

    # Mouse-drag pan marks _user_transformed and resets on set_image / clear_image
    canvas._reset_view()
    assert canvas._user_transformed is False
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(50, 50),
        QPointF(50, 50),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(90, 80),
        QPointF(90, 80),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(90, 80),
        QPointF(90, 80),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(press)
    canvas.mouseMoveEvent(move)
    canvas.mouseReleaseEvent(release)
    assert canvas._user_transformed is True

    canvas.set_image(bgr)
    assert canvas._user_transformed is False
    canvas._zoom_step(True)
    assert canvas._user_transformed is True
    canvas.clear_image()
    assert canvas._user_transformed is False


# ---------- R4: Heatmap absolute [0, 1] scale & TruFor UI overlay ----------


def test_heatmap_normalize_false_preserves_probability_scale(qtbot) -> None:
    low = np.full((16, 16), 0.25, dtype=np.float32)
    assert normalize_map(low).max() == pytest.approx(1.0)

    hm_norm = render_heatmap(low, normalize=True)
    hm_abs = render_heatmap(low, normalize=False)
    # OpenCV COLORMAP_JET: 1.0 (255) -> BGR [0, 0, 128]; 0.25 (63) -> BGR [255, 124, 0]
    assert int(hm_norm[8, 8, 2]) >= 120 and int(hm_norm[8, 8, 0]) < 20
    assert int(hm_abs[8, 8, 2]) < 50 and int(hm_abs[8, 8, 0]) > 200

    bgr = np.full((16, 16, 3), 100, dtype=np.uint8)
    ov_norm = overlay_heatmap(bgr, low, alpha=0.5, normalize=True)
    ov_abs = overlay_heatmap(bgr, low, alpha=0.5, normalize=False)
    assert not np.array_equal(ov_norm, ov_abs)

    # Clipping [0, 1] and non-finite sanitization when normalize=False
    mixed = np.array([[np.nan, np.inf], [-0.5, 2.5]], dtype=np.float32)
    hm_mixed = render_heatmap(mixed, normalize=False)
    assert hm_mixed.shape == (2, 2, 3)

    pm_norm = heat_to_qpixmap(low, (16, 16), normalize=True)
    pm_abs = heat_to_qpixmap(low, (16, 16), normalize=False)
    c_norm = pm_norm.toImage().pixelColor(8, 8)
    c_abs = pm_abs.toImage().pixelColor(8, 8)
    assert c_norm.red() >= 120 and c_norm.blue() < 20
    assert c_abs.red() < 50 and c_abs.blue() > 200


def test_analyze_screen_uses_unnormalized_overlay_for_trufor(
    qtbot, tmp_path: Path
) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.screens.analyze import AnalyzeScreen

    analysis, _ = build_services(
        db_path=tmp_path / "db.sqlite", artifacts_root=tmp_path / "art"
    )
    screen = AnalyzeScreen(analysis)
    qtbot.addWidget(screen)
    img_path = _make_face_png(tmp_path / "trufor.png")
    screen.load_path(img_path)
    assert screen._doc is not None

    low_prob = np.full((96, 96), 0.25, dtype=np.float32)
    report = ForensicReport(
        report_id="rep-trufor",
        image_sha256=screen._doc.sha256,
        image_name="trufor.png",
        image_width=96,
        image_height=96,
        created_at="2026-12-07T00:00:00Z",
        tool_version="0.1.0",
        overall_verdict=Verdict.INCONCLUSIVE,
        methods=[
            AlgorithmResult(
                method=MethodName.SPLICING_TRUFOR,
                verdict=Verdict.INCONCLUSIVE,
                score=0.48,
                score_definition="TruFor det_score",
                heatmap=low_prob,
                evidence={"model_available": True, "det_score": 0.48, "heatmap_scale": "probability_0_1"},
            ),
            AlgorithmResult(
                method=MethodName.COPY_MOVE_KEYPOINT,
                verdict=Verdict.NO_INDICATION,
                score=0.1,
                score_definition="kp",
                heatmap=low_prob,
                evidence={},
            ),
        ],
        thresholds_hash="cfg",
    )
    screen._on_result(report)
    tru_idx = next(
        i
        for i in range(screen.overlay_box.count())
        if (screen.overlay_box.itemData(i) or (None, None))[0] == "heat"
        and screen.overlay_box.itemData(i)[1].method is MethodName.SPLICING_TRUFOR
    )
    kp_idx = next(
        i
        for i in range(screen.overlay_box.count())
        if (screen.overlay_box.itemData(i) or (None, None))[0] == "heat"
        and screen.overlay_box.itemData(i)[1].method is MethodName.COPY_MOVE_KEYPOINT
    )

    screen.overlay_box.setCurrentIndex(tru_idx)
    assert screen.canvas._overlay is not None
    tru_color = screen.canvas._overlay.pixmap().toImage().pixelColor(48, 48)

    screen.overlay_box.setCurrentIndex(kp_idx)
    assert screen.canvas._overlay is not None
    kp_color = screen.canvas._overlay.pixmap().toImage().pixelColor(48, 48)

    assert tru_color.red() < 50 and tru_color.blue() > 200
    assert kp_color.red() >= 120 and kp_color.blue() < 20


# ---------- R4: per_face_scores UI surface ----------


def test_per_face_scores_rendered_in_method_card_and_history_detail(qtbot) -> None:
    from imageguard.ui.screens.history import AnalysisDetailDialog

    per_face = [
        {
            "face_index": 0,
            "roi_rect": [30, 50, 150, 160],
            "detector_confidence": 0.99,
            "fake_prob": 0.22,
            "verdict": Verdict.NO_INDICATION.value,
        },
        {
            "face_index": 1,
            "roi_rect": [300, 90, 100, 110],
            "detector_confidence": 0.95,
            "fake_prob": 0.91,
            "verdict": Verdict.SUSPICIOUS_INDICATION.value,
        },
    ]
    ev = {
        "model_available": True,
        "face_detected": True,
        "faces_evaluated": 2,
        "suspicious_face_count": 1,
        "fake_prob": 0.91,
        "fake_thresh": 0.78,
        "per_face_scores": per_face,
    }

    ctx_lines = _deepfake_effort_context_lines(ev)
    joined_ctx = "\n".join(ctx_lines)
    assert "Mặt #0: 0.220" in joined_ctx
    assert "Mặt #1: 0.910" in joined_ctx
    assert "[300, 90, 100, 110]" in joined_ctx
    assert strings.VERDICT_LABEL["suspicious_indication"] in joined_ctx

    summary = _format_evidence_summary(ev)
    assert "per_face_scores=" in summary
    assert "Mặt #0: 0.220" in summary
    assert "Mặt #1: 0.910" in summary

    card = MethodCard(
        AlgorithmResult(
            method=MethodName.DEEPFAKE_EFFORT,
            verdict=Verdict.SUSPICIOUS_INDICATION,
            score=0.91,
            score_definition="Effort CLIP ViT-L/14",
            evidence=ev,
            limitations=["cần đối chiếu chuyên gia"],
            duration_ms=88,
        )
    )
    qtbot.addWidget(card)
    card_text = "\n".join(lbl.text() for lbl in card.findChildren(QLabel))
    assert "Mặt #0: 0.220" in card_text
    assert "Mặt #1: 0.910" in card_text
    assert "[300, 90, 100, 110]" in card_text

    dlg = AnalysisDetailDialog(
        {
            "id": "r-effort",
            "image_name": "group.png",
            "created_at": "2026-12-07T08:00:00",
            "verdict": "suspicious_indication",
            "duration_ms": 88,
            "config_hash": "cfg",
            "methods": [
                {
                    "method": "deepfake_effort",
                    "verdict": "suspicious_indication",
                    "score": 0.91,
                    "score_definition": "Effort",
                    "evidence": ev,
                    "limitations": [],
                    "duration_ms": 88,
                }
            ],
            "artifacts": [],
        },
        SimpleNamespace(store=SimpleNamespace()),
    )
    qtbot.addWidget(dlg)
    dlg_text = "\n".join(lbl.text() for lbl in dlg.findChildren(QLabel))
    assert "Mặt #0: 0.220" in dlg_text
    assert "Mặt #1: 0.910" in dlg_text
