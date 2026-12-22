"""Tests đối chứng khép kín cấp video (synthesize + control evidence pack).

Skip theo pattern ``test_face_swap_demo``: cần YuNet ONNX và ảnh mẫu
camera/CoC trên máy (data/ là gitignored — máy CI trống sẽ skip, không fake).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_swap_demo import default_demo_face_paths
from imageguard.forensics.ml.face_detect import yunet_integrity_error


def _need_demo_assets() -> tuple[Path, Path]:
    if yunet_integrity_error() is not None:
        pytest.skip("Thiếu mô hình YuNet ONNX")
    target, source = default_demo_face_paths(Path("data"))
    if target is None or source is None:
        pytest.skip("Thiếu ảnh mẫu camera/CoC để test đối chứng video")
    return target, source


@pytest.fixture()
def short_face_video(tmp_path: Path) -> Path:
    """Video 8 khung từ ảnh webcam thật (mỗi khung có mặt người)."""
    target, _source = _need_demo_assets()
    img = cv2.imread(str(target))
    assert img is not None
    h, w = img.shape[:2]
    out = tmp_path / "short_face.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (w, h))
    if not writer.isOpened():
        pytest.skip("codec mp4v không khả dụng")
    for _ in range(8):
        writer.write(img)
    writer.release()
    return out


def test_synthesize_face_swap_video_swaps_every_face_frame(
    short_face_video: Path,
    tmp_path: Path,
) -> None:
    from imageguard.evaluation.video_deepfake_demo import synthesize_face_swap_video

    _target, source = _need_demo_assets()
    source_bgr = cv2.imread(str(source))
    assert source_bgr is not None
    out = tmp_path / "swapped.mp4"

    stats = synthesize_face_swap_video(
        short_face_video,
        out,
        source_bgr,
        smooth_skin=True,
    )
    assert stats["frames_total"] == 8
    assert stats["frames_swapped"] == 8
    assert stats["sample_orig"] is not None
    assert stats["sample_swapped"] is not None
    assert not np.array_equal(stats["sample_orig"], stats["sample_swapped"])
    assert out.is_file() and out.stat().st_size > 0

    # video ra phải đọc lại được và giữ đúng số khung
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 8


def test_run_control_produces_evidence_pack(
    short_face_video: Path,
    tmp_path: Path,
) -> None:
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control

    _target, source = _need_demo_assets()
    source_bgr = cv2.imread(str(source))
    out_dir = tmp_path / "evidence"

    payload = run_video_deepfake_control(
        short_face_video,
        out_dir,
        source_bgr=source_bgr,
        methods=["deepfake", "deepfake_ml"],
        max_frames=4,
    )

    assert payload["kind"] == "video_deepfake_control"
    assert len(payload["legs"]) == 2
    clean, fake = payload["legs"]
    assert clean["label"] == "goc" and fake["label"] == "deepfake"
    assert payload["synth"]["frames_swapped"] >= 1
    assert "disclaimer" in payload

    # evidence pack đầy đủ
    assert (out_dir / "short_face_control.json").is_file()
    md = out_dir / "short_face_control.md"
    assert md.is_file()
    md_text = md.read_text(encoding="utf-8")
    assert "Đối chứng khép kín" in md_text
    assert "deepfake_ml" in md_text
    assert (out_dir / "short_face_control_plate.png").is_file()
    assert (out_dir / "short_face_deepfake.mp4").is_file()

    # JSON parse lại được và khớp payload
    reloaded = json.loads(
        (out_dir / "short_face_control.json").read_text(encoding="utf-8")
    )
    assert reloaded["legs"][1]["label"] == "deepfake"
    assert reloaded["evidence_files"]["plate"] == "short_face_control_plate.png"


def test_cancel_isolated_control_during_loading_preserves_previous_run(tmp_path):
    import threading

    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control

    source = tmp_path / "input.mp4"
    previous = tmp_path / "input_deepfake.mp4"
    for path in (source, previous):
        with path.open("xb") as dest:
            dest.write(b"synthetic")
    cancel = threading.Event()
    with pytest.raises(InterruptedError):
        run_video_deepfake_control(
            source, tmp_path, source_bgr=np.zeros((64, 64, 3), np.uint8),
            isolated=True, methods=["deepfake"], cancel=cancel,
            progress_cb=lambda *_: cancel.set(),
        )
    assert previous.read_bytes() == b"synthetic"
    assert set(tmp_path.iterdir()) == {source, previous}


def test_run_control_rejects_missing_video(tmp_path: Path) -> None:
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="tồn tại"):
        run_video_deepfake_control(
            tmp_path / "nope.mp4",
            tmp_path / "out",
            source_bgr=blank,
        )


def test_markdown_report_has_both_legs_and_limits(
    short_face_video: Path,
    tmp_path: Path,
) -> None:
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control

    _target, source = _need_demo_assets()
    source_bgr = cv2.imread(str(source))
    payload = run_video_deepfake_control(
        short_face_video,
        tmp_path / "ev2",
        source_bgr=source_bgr,
        methods=["deepfake"],
        max_frames=3,
    )
    md_text = (tmp_path / "ev2" / "short_face_control.md").read_text(encoding="utf-8")
    assert "| goc |" in md_text and "| deepfake |" in md_text
    assert "Giới hạn" in md_text and "không overclaim" in md_text
    assert payload["evidence_files"]["fake_video"].endswith(".mp4")


def test_run_video_deepfake_control_includes_effort_and_forwards_expr_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mặc định thêm ``deepfake_effort`` khi khả dụng và truyền ``neutralize_donor``/``sync_expression``."""
    from imageguard.core.enums import Verdict
    from imageguard.evaluation import video_deepfake_demo as vd
    from imageguard.forensics.ml import deepfake_effort
    from imageguard.forensics.video import VideoScanReport

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"0" * 64)
    out_dir = tmp_path / "out"
    captured: dict[str, object] = {}

    def _fake_scan(_self, _path, *, methods, max_frames, cancel=None, progress_cb=None):
        if progress_cb is not None:
            progress_cb(0.5, "khung 1/2")
        captured.setdefault("scan_methods", []).append(list(methods))
        return VideoScanReport(
            report_id="r1",
            video_name="clip.mp4",
            video_bytes=64,
            width=64,
            height=64,
            fps=12.0,
            total_frames=4,
            duration_s=0.33,
            sampled_frames=2,
            methods=list(methods),
            frame_results=[],
            suspicious_frame_indices=[],
            face_coverage=1.0,
            overall_screening=Verdict.NO_INDICATION,
            wall_ms=10,
        )

    def _fake_synth(
        _video_in,
        video_out,
        _source_bgr,
        *,
        neutralize_donor=False,
        sync_expression=False,
        **kwargs,
    ):
        captured["neutralize_donor"] = neutralize_donor
        captured["sync_expression"] = sync_expression
        out_p = Path(video_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"1" * 32)
        return {
            "frames_total": 4,
            "frames_with_face": 4,
            "frames_swapped": 4,
            "source_frames_est": 4,
            "max_synth_frames": None,
            "truncated": False,
            "sample_orig": None,
            "sample_swapped": None,
            "sample_meta": None,
            "cancelled": False,
            "fps": 12.0,
            "width": 64,
            "height": 64,
            "codec": "mp4v",
            "boost": 1,
            "video_out": str(out_p),
        }

    monkeypatch.setattr(deepfake_effort, "model_integrity_error", lambda: None)
    monkeypatch.setattr(vd.VideoDeepfakeScanner, "scan", _fake_scan)
    monkeypatch.setattr(vd, "synthesize_face_swap_video", _fake_synth)

    progress = []
    payload = vd.run_video_deepfake_control(
        vid,
        out_dir,
        source_bgr=np.zeros((64, 64, 3), dtype=np.uint8),
        progress_cb=lambda frac, stage: progress.append((frac, stage)),
        neutralize_donor=True,
        sync_expression=True,
    )
    assert any(0.02 < f < 0.35 and "gốc" in s and "1/2" in s for f, s in progress)
    assert any(0.70 < f < 1.00 and "deepfake" in s and "1/2" in s for f, s in progress)
    assert [p[0] for p in progress] == sorted(p[0] for p in progress)
    assert "deepfake_effort" in captured["scan_methods"][0]
    assert "deepfake_effort" in payload["methods"]
    assert captured["neutralize_donor"] is True
    assert captured["sync_expression"] is True

    # Khi model Effort thiếu, không đưa vào chosen_methods mặc định.
    captured.clear()
    monkeypatch.setattr(deepfake_effort, "model_integrity_error", lambda: "missing")
    vd.run_video_deepfake_control(
        vid,
        tmp_path / "out2",
        source_bgr=np.zeros((64, 64, 3), dtype=np.uint8),
    )
    assert "deepfake_effort" not in captured["scan_methods"][0]


def test_synthesize_face_swap_video_releases_cap_on_init_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nếu ``_init_video_swap_engine`` ném lỗi thì ``VideoCapture`` vẫn phải được release."""
    from imageguard.evaluation import video_deepfake_demo as vd

    class _FakeCap:
        def __init__(self) -> None:
            self.released = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return 24.0
            if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
                return 128.0
            return 0.0

        def release(self) -> None:
            self.released += 1

    fake_cap = _FakeCap()
    monkeypatch.setattr(vd, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(vd.cv2, "VideoCapture", lambda _p: fake_cap)
    monkeypatch.setattr(
        vd,
        "_init_video_swap_engine",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("missing source face")),
    )

    with pytest.raises(ValueError, match="missing source face"):
        vd.synthesize_face_swap_video(
            tmp_path / "in.mp4",
            tmp_path / "out.mp4",
            np.zeros((64, 64, 3), dtype=np.uint8),
        )
    assert fake_cap.released == 1
