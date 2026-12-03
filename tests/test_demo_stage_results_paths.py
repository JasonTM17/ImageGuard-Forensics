"""F5 và F10 phải bật đúng thư mục kết quả."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QDesktopServices


class _NotCancelled:
    def is_set(self) -> bool:
        return False


class _Worker:
    cancelled = _NotCancelled()


def test_f5_and_f10_open_their_result_folders(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    analysis, _history = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    f5_dir = tmp_path / "f5"
    f10_dir = tmp_path / "cross_camera"
    f5_dir.mkdir()
    f10_dir.mkdir()
    dlg = LiveDemoStudioDialog(analysis, out_dir=f5_dir)
    qtbot.addWidget(dlg)
    opened: list[str] = []

    def _fake_open(url) -> bool:
        opened.append(url.toLocalFile())
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", _fake_open)
    monkeypatch.setattr(dlg, "_refresh_compare_views", lambda: None)
    dlg._worker = _Worker()
    dlg._on_worker_done(
        "compare",
        {"orig_bgr": np.zeros((8, 8, 3), dtype=np.uint8)},
        "",
    )
    assert dlg._results_dir == f5_dir
    dlg.btn_open_results.click()

    dlg._render_cross_camera_control(
        {
            "real_pair": {
                "verdict": "no_indication",
                "cos_id": 0.86,
                "identity_status": "identity_matched",
                "suspect_camera": "none",
                "left": {"label": "Webcam"},
                "right": {"label": "USB"},
            },
            "fake_pair": {
                "verdict": "suspicious_indication",
                "cos_id": 0.087,
                "identity_status": "identity_mismatch",
                "suspect_camera": "right",
                "left": {"label": "Webcam"},
                "right": {"label": "USB"},
            },
            "out_dir": str(f10_dir),
            "face_fit": {},
        }
    )
    assert dlg._results_dir == f10_dir
    dlg.btn_open_results.click()
    assert Path(opened[0]) == f5_dir.resolve()
    assert Path(opened[1]) == f10_dir.resolve()
    dlg.close()
