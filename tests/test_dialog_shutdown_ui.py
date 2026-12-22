"""Regression: hủy xác minh model và đóng dialog Qt không treo/crash native."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from imageguard.core.config import load_thresholds
from imageguard.forensics.ml import deepfake_effort, face_detect
from imageguard.ui.widgets import video_deepfake_dialog as vdd


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _subprocess_env() -> dict[str, str]:
    import imageguard

    src = Path(imageguard.__file__).resolve().parents[1]
    repo = src.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(src), str(repo)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def _run_loop_script(tmp_path: Path, script: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "CLEAN_EXIT" in proc.stdout


def test_cancellable_sha256_stops_before_reading_and_does_not_cache(
    tmp_path: Path,
) -> None:
    target = tmp_path / "weights.onnx"
    target.write_bytes(b"uncached-cancellable-payload")
    cancel = threading.Event()
    cancel.set()

    assert face_detect.peek_cached_sha256(target) is None
    with pytest.raises(face_detect.HashCancelled):
        face_detect.sha256_file(target, cancel=cancel)
    with pytest.raises(face_detect.HashCancelled):
        face_detect.cached_sha256_file(target, cancel=cancel)
    assert face_detect.peek_cached_sha256(target) is None


def test_model_verify_worker_cancel_is_silent_and_releases_keepalive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    payload = b"cancel-during-verify"
    weight = tmp_path / "effort.onnx"
    weight.write_bytes(payload)
    monkeypatch.setattr(deepfake_effort, "MODEL_PATH", weight)
    monkeypatch.setattr(deepfake_effort, "MODEL_BYTES", len(payload))
    monkeypatch.setattr(
        deepfake_effort, "MODEL_SHA256", hashlib.sha256(payload).hexdigest()
    )
    monkeypatch.setattr(vdd, "_ACTIVE_WORKERS", {})

    worker = vdd._ModelVerifyWorker(["deepfake_effort"], 1)
    verified: list[tuple[str, bool, int]] = []
    finished: list[object] = []
    worker.signals.verified.connect(
        lambda spec, ok, gen: verified.append((spec, ok, gen))
    )
    worker.signals.finished.connect(finished.append)
    vdd._ACTIVE_WORKERS[id(worker)] = worker
    worker.cancel()

    with pytest.raises(face_detect.HashCancelled):
        worker._verify_spec("deepfake_effort")
    worker.run()

    assert verified == []
    assert finished == []
    assert id(worker) not in vdd._ACTIVE_WORKERS


def test_pair_step_buttons_call_expected_delta(
    qapp, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = vdd.VideoDeepfakeDialog(load_thresholds())
    try:
        seen: list[int] = []
        monkeypatch.setattr(dialog, "_step_pair_frame", seen.append)
        dialog._on_pair_prev(False)
        dialog._on_pair_next(False)
        assert seen == [-1, 1]
    finally:
        dialog.close()


def test_batch_export_callbacks_record_kind(
    qapp, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from imageguard.ui.widgets.batch_folder_dialog import BatchFolderDialog

    dialog = BatchFolderDialog(object())  # constructor không gọi service
    try:
        seen: list[str] = []
        monkeypatch.setattr(dialog, "_export_summary", seen.append)
        dialog._export_json(False)
        dialog._export_csv(False)
        assert seen == ["json", "csv"]
    finally:
        dialog.close()


def test_sample_faceswap_worker_releases_keepalive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from imageguard.ui.widgets import sample_dialog as sd

    monkeypatch.setattr(sd, "_ACTIVE_FACESWAP_WORKERS", {})
    monkeypatch.setattr(sd, "_run_faceswap_synthesis", lambda *_a, **_k: None)
    worker = sd._SampleFaceSwapWorker(
        tmp_path / "t.png",
        tmp_path / "s.png",
        tmp_path,
        "classical",
        None,
    )
    sd._ACTIVE_FACESWAP_WORKERS[id(worker)] = worker
    cancelled: list[bool] = []
    worker.signals.cancelled.connect(lambda: cancelled.append(True))
    worker.run()
    assert cancelled == [True]
    assert id(worker) not in sd._ACTIVE_FACESWAP_WORKERS


def test_video_deepfake_create_delete_loop_exits_cleanly_in_subprocess(
    tmp_path: Path,
) -> None:
    """Trước bản sửa, lambda bắt ``self`` + worker nền làm tiến trình thoát access violation."""
    _run_loop_script(
        tmp_path,
        """
import gc
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
from imageguard.core.config import load_thresholds
import imageguard.ui.widgets.video_deepfake_dialog as vdd
vdd._fast_model_available = lambda spec: (False, False)
app = QApplication.instance() or QApplication([])
cfg = load_thresholds()
for _ in range(8):
    dlg = vdd.VideoDeepfakeDialog(cfg)
    dlg.close()
    del dlg
    gc.collect()
print("CLEAN_EXIT")
""",
    )


def test_batch_multicam_and_sample_dialogs_exit_cleanly_in_subprocess(
    tmp_path: Path,
) -> None:
    """Các dialog từng crash native khi đóng do lambda bắt ``self`` trong signal."""
    _run_loop_script(
        tmp_path,
        """
import gc
import os
from pathlib import Path
from types import SimpleNamespace
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication
from imageguard.ui.app import build_services
from imageguard.ui.widgets.batch_folder_dialog import BatchFolderDialog
from imageguard.ui.widgets.multicam_live_dialog import MultiCamLiveDialog
from imageguard.ui.widgets.sample_dialog import SampleGeneratorDialog
app = QApplication.instance() or QApplication([])
tmp = Path.cwd()
analysis, _ = build_services(db_path=tmp / "d.sqlite", artifacts_root=tmp / "d")
session = SimpleNamespace(
    comparison=object(), single=True, indices=(0, 0), start=lambda: None,
    stop=lambda: None, running=lambda: False, snapshot=lambda: ([None, None], None, ""),
)
for _ in range(6):
    batch = BatchFolderDialog(analysis)
    batch.close()
    del batch
    gc.collect()
    multi = MultiCamLiveDialog(None, session, ("A", "B"))
    multi.close()
    del multi
    gc.collect()
    sample = SampleGeneratorDialog(out_dir=tmp / "samples")
    sample.close()
    del sample
    gc.collect()
print("CLEAN_EXIT")
""",
    )
