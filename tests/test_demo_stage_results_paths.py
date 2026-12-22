"""F5, F9, F10 và đối chứng video mở thư mục có plate, Markdown và JSON."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QDesktopServices

from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ForensicReport


class _NotCancelled:
    def is_set(self) -> bool:
        return False


class _Worker:
    cancelled = _NotCancelled()


def _opened(monkeypatch) -> list[str]:
    found: list[str] = []

    def _fake_open(url) -> bool:
        found.append(url.toLocalFile())
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", _fake_open)
    return found


def _assert_pack(folder: Path, names: tuple[str, str, str]) -> None:
    plate, markdown, payload = names
    assert (folder / plate).is_file()
    assert (folder / plate).stat().st_size > 100
    assert (folder / markdown).is_file()
    assert (folder / markdown).read_text(encoding="utf-8").strip()
    assert (folder / payload).is_file()
    assert (folder / payload).read_text(encoding="utf-8").strip().startswith("{")


def _report(name: str, score: float, verdict: Verdict) -> ForensicReport:
    return ForensicReport(
        report_id="r-" + name,
        image_sha256="a" * 64,
        image_name=name,
        image_width=32,
        image_height=24,
        created_at="2026-12-03T00:00:00Z",
        tool_version="test",
        overall_verdict=verdict,
        methods=[
            AlgorithmResult(
                method=MethodName.DEEPFAKE_PHYSICS,
                verdict=verdict,
                score=score,
                score_definition="điểm physics trên vùng mặt",
            )
        ],
    )


def test_f5_writes_and_opens_plate_markdown_json(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as live_mod
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(live_mod, "data_root", lambda: tmp_path)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    analysis, _history = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path / "temp-pngs")
    qtbot.addWidget(dlg)
    opened = _opened(monkeypatch)
    orig = np.full((32, 40, 3), 90, dtype=np.uint8)
    fake = orig.copy()
    fake[8:24, 10:30] = (20, 20, 200)
    donor = tmp_path / "donor.png"
    donor.write_bytes(cv2.imencode(".png", orig)[1].tobytes())
    dlg.cmb_donor.addItem("Mẫu", str(donor))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    monkeypatch.setattr(
        dlg, "_synthesize_compare_pair", lambda *_args: (tmp_path / "ghep.png", fake, orig, {}),
    )
    reports = iter((
        _report("goc.png", 0.05, Verdict.NO_INDICATION),
        _report("ghep.png", 0.8, Verdict.SUSPICIOUS_INDICATION),
    ))
    monkeypatch.setattr(dlg._demo_svc, "analyze", lambda _request: next(reports))
    monkeypatch.setattr(
        "imageguard.evaluation.swap_goals.compute_facefit_metrics",
        lambda *_args, **_kwargs: {"cos_src": 0.62},
    )
    write_pack = dlg._persist_closed_loop_pack
    thread_ids = []

    def record_write_thread(*args, **kwargs):
        thread_ids.append(threading.get_ident())
        return write_pack(*args, **kwargs)

    monkeypatch.setattr(dlg, "_persist_closed_loop_pack", record_write_thread)
    dlg.run_closed_loop_comparison(frame_bgr=orig)
    qtbot.waitUntil(lambda: dlg._worker is None and dlg._compare_result is not None)
    assert len(thread_ids) == 1 and thread_ids[0] != threading.get_ident()
    folder = dlg._results_dir
    assert folder is not None and folder.parent == tmp_path / "camera_demo" / "closed_loop"
    _assert_pack(folder, ("closed_loop_plate.png", "closed_loop.md", "closed_loop.json"))
    markdown = (folder / "closed_loop.md").read_text(encoding="utf-8")
    summary = dlg.lbl_delta.text()
    for text in (markdown, summary):
        assert "Ảnh gốc" in text and "Ảnh ghép thử nghiệm" in text
        assert "Không thấy dấu hiệu" in text and "Có dấu hiệu nghi vấn" in text
        assert "cos_src" not in text and "CFA/SRM" not in text
    payload = json.loads((folder / "closed_loop.json").read_text(encoding="utf-8"))
    assert payload["fit_metrics"]["cos_src"] == 0.62
    assert payload["fake"]["methods"][0]["score"] == 0.8
    dlg.btn_open_results.click()
    assert Path(opened[-1]) == folder.resolve()
    dlg.close()


def test_f5_curtain_builds_heatmap_only_when_requested(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    orig = np.full((72, 96, 3), 90, dtype=np.uint8)
    fake = orig.copy()
    calls = []

    def heatmap(left, right, _report):
        calls.append(left)
        return right

    monkeypatch.setattr(dlg, "_heatmap_view", heatmap)
    dlg._compare_result = {"orig_bgr": orig, "fake_bgr": fake}
    dlg.slider_curtain.setValue(100)
    assert not calls
    dlg.cmb_curtain.setCurrentIndex(dlg.cmb_curtain.findData("orig_heat"))
    dlg.slider_curtain.setValue(200)
    dlg.slider_curtain.setValue(300)
    assert len(calls) == 1
    dlg._compare_result = {"orig_bgr": orig.copy(), "fake_bgr": fake}
    dlg.slider_curtain.setValue(400)
    assert len(calls) == 2


def test_f9_multi_pack_opens_plate_markdown_json(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.evaluation import camera_deepfake_demo as demo
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    def _stub_run(idx, source_bgr, out_dir, **kwargs):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        frame = np.full((36, 48, 3), 100, dtype=np.uint8)
        swapped = frame.copy()
        swapped[4:18, 8:28] = (0, 0, 210)
        clean = {
            "label": "goc",
            "suspicious_frames": 0,
            "frames": 1,
            "suspicious_ratio": 0.0,
            "mean_scores": {"deepfake": 0.1},
            "per_frame": [],
        }
        forged = {
            "label": "deepfake",
            "suspicious_frames": 1,
            "frames": 1,
            "suspicious_ratio": 1.0,
            "mean_scores": {"deepfake": 0.9},
            "per_frame": [],
        }
        payload = {
            "created_at": "2026-12-03T00:00:00+00:00",
            "device_index": idx,
            "frame_count": 1,
            "frame_interval_s": 0.5,
            "source_face": "donor",
            "engine": "poisson",
            "swap_goal": "identity",
            "boost": 1,
            "methods": ["deepfake"],
            "frame_width": 48,
            "frame_height": 36,
            "face_fit": {},
            "legs": [clean, forged],
        }
        demo._write_camera_evidence_pack(
            out, payload, [frame], [swapped], frame, swapped, [clean, forged]
        )
        return payload

    monkeypatch.setattr(demo, "run_camera_deepfake_control", _stub_run)
    combined = demo.run_multi_camera_deepfake_control(
        [0], np.zeros((16, 16, 3), dtype=np.uint8), tmp_path / "camera_demo"
    )
    analysis, _history = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path / "unused")
    qtbot.addWidget(dlg)
    opened = _opened(monkeypatch)
    dlg._render_burst_control(combined)
    folder = dlg._results_dir
    assert folder == tmp_path / "camera_demo"
    _assert_pack(
        folder,
        (
            "camera_multi_control_plate.png",
            "camera_multi_control.md",
            "camera_multi_control.json",
        ),
    )
    dlg.btn_open_results.click()
    assert Path(opened[-1]) == folder.resolve()
    dlg.close()


@pytest.mark.parametrize("restore", [False, True])
def test_f10_cross_captures_restore_choice(qtbot, tmp_path, monkeypatch, restore) -> None:
    from imageguard.evaluation import camera_deepfake_demo as demo
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    donor = tmp_path / "source.png"
    with donor.open("xb") as stream:
        stream.write(cv2.imencode(".png", np.full((32, 32, 3), 90, np.uint8))[1].tobytes())
    analysis, _ = build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)
    monkeypatch.setattr(dlg.cmb_donor, "currentData", lambda: str(donor))
    monkeypatch.setattr(dlg, "_selected_pair", lambda: (0, 1))
    monkeypatch.setattr(dlg, "_selected_engine", lambda: "neural")
    tasks = {}
    monkeypatch.setattr(dlg, "_start_worker", lambda key, task: tasks.update({key: task}))
    monkeypatch.setattr(demo, "run_cross_camera_deepfake_control", lambda *a, **kw: kw)
    dlg.chk_live_restore.setChecked(restore)
    dlg.run_cross_camera_tamper_demo()
    dlg.chk_live_restore.setChecked(not restore)
    result = tasks["cross"](lambda *_: None, threading.Event())
    assert result["enhance"] is restore
    dlg.close()


def test_f10_cross_pack_opens_plate_markdown_json(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.evaluation import camera_deepfake_demo as demo
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(demo, "yunet_integrity_error", lambda: None)

    def _capture(primary, secondary, out_dir):
        image = np.full((32, 64, 3), 120, dtype=np.uint8)
        image[:, 32:] = 30
        path = Path(out_dir) / "dual.png"
        ok, buf = cv2.imencode(".png", image)
        assert ok
        path.write_bytes(buf.tobytes())
        return path

    def _swap(right_real, source_bgr, *, engine, swap_goal, enhance):
        forged = right_real.copy()
        forged[:10] = 15
        return forged, {"engine": engine}

    def _pair(left, right, cfg, cancel=None, *, left_label, right_label):
        return {
            "verdict": "no_indication",
            "cos_id": 0.5,
            "suspect_camera": "none",
            "left": {
                "label": left_label,
                "physics_verdict": "no_indication",
                "ml_verdict": "no_indication",
            },
            "right": {
                "label": right_label,
                "physics_verdict": "no_indication",
                "ml_verdict": "no_indication",
            },
        }

    monkeypatch.setattr(
        "imageguard.ingest.camera.capture_dual_device_frames", _capture
    )
    monkeypatch.setattr(demo, "_synthesize_cross_camera_target", _swap)
    monkeypatch.setattr(
        "imageguard.forensics.ml.multi_camera_forensics.analyze_dual_camera_pair",
        _pair,
    )
    monkeypatch.setattr(
        "imageguard.evaluation.swap_goals.compute_facefit_metrics",
        lambda *args, **kwargs: {"cos_src": 0.4},
    )
    out = tmp_path / "cross_camera"
    payload = demo.run_cross_camera_deepfake_control(
        0, 1, np.full((24, 24, 3), 80, dtype=np.uint8), out
    )
    payload["out_dir"] = str(out)
    analysis, _history = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path / "unused")
    qtbot.addWidget(dlg)
    opened = _opened(monkeypatch)
    dlg._render_cross_camera_control(payload)
    folder = dlg._results_dir
    assert folder == out
    _assert_pack(
        folder,
        (
            "multicam_fake_plate.png",
            "cross_camera_control.md",
            "cross_camera_control.json",
        ),
    )
    dlg.btn_open_results.click()
    assert Path(opened[-1]) == folder.resolve()
    dlg.close()


def test_video_control_opens_plate_markdown_json(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.evaluation.video_deepfake_demo import (
        ControlLeg,
        _leg_to_dict,
        _write_video_control_artifacts,
    )
    from imageguard.forensics.video.scan import VideoScanReport
    from imageguard.ui.widgets.video_deepfake_dialog import VideoDeepfakeDialog

    out = tmp_path / "video_demo"
    out.mkdir()
    orig = np.full((28, 36, 3), 70, dtype=np.uint8)
    swapped = orig.copy()
    swapped[6:18, 8:24] = (10, 10, 180)
    scan = VideoScanReport(
        report_id="vid",
        video_name="clip.mp4",
        video_bytes=12,
        width=36,
        height=28,
        fps=8.0,
        total_frames=4,
        duration_s=0.5,
        sampled_frames=2,
        methods=["deepfake"],
    )
    clean = ControlLeg(
        label="goc",
        video_name="clip.mp4",
        video_sha256="aa",
        overall="no_indication",
        sampled_frames=2,
        suspicious_frames=0,
        suspicious_ratio=0.0,
        mean_scores={"deepfake": 0.1},
        max_scores={"deepfake": 0.2},
    )
    forged = ControlLeg(
        label="deepfake",
        video_name="clip_swap.mp4",
        video_sha256="bb",
        overall="suspicious_indication",
        sampled_frames=2,
        suspicious_frames=2,
        suspicious_ratio=1.0,
        mean_scores={"deepfake": 0.9},
        max_scores={"deepfake": 0.95},
    )
    payload = {
        "created_at": "2026-12-03T00:00:00+00:00",
        "video_name": "clip.mp4",
        "video_bytes": 12,
        "blend_mode": "poisson",
        "smooth_skin": True,
        "methods": ["deepfake"],
        "max_frames": 2,
    }
    _write_video_control_artifacts(
        out,
        Path("clip.mp4"),
        out / "clip_swap.mp4",
        scan,
        [clean, forged],
        {
            "sample_orig": orig,
            "sample_swapped": swapped,
            "frames_swapped": 2,
            "frames_total": 2,
        },
        payload,
    )
    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    opened = _opened(monkeypatch)
    dlg._on_control_done(
        {
            "legs": [_leg_to_dict(clean), _leg_to_dict(forged)],
            "evidence_files": payload["evidence_files"],
            "out_dir": str(out),
        }
    )
    folder = dlg._results_dir
    assert folder == out
    _assert_pack(
        folder,
        ("clip_control_plate.png", "clip_control.md", "clip_control.json"),
    )
    dlg.btn_open_results.click()
    assert Path(opened[-1]) == folder.resolve()
    dlg.close()
