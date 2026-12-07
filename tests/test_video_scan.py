"""Tests VideoDeepfakeScanner — quét deepfake từng khung trên file video.

Video test được sinh bằng ``cv2.VideoWriter`` (mp4v); nếu build OpenCV
không có codec thì cả module skip — không fake kết quả.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import Verdict
from imageguard.core.errors import ErrorResult
from imageguard.forensics.video import (
    VideoDeepfakeScanner,
    video_scan_report_to_dict,
)
from imageguard.forensics.video.scan import _frame_indices

pytestmark = pytest.mark.filterwarnings("ignore:.*:DeprecationWarning")


def _make_video(
    path: Path,
    frames: int = 12,
    w: int = 320,
    h: int = 240,
    fps: float = 12.0,
    with_face: bool = True,
) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        pytest.skip("codec mp4v không khả dụng trên build OpenCV này")
    rng = np.random.default_rng(9)
    for i in range(frames):
        frame = np.zeros((h, w, 3), np.uint8)
        frame[..., 0] = 50
        frame[..., 1] = 70
        frame[..., 2] = 90
        if with_face:
            cx = int(w // 2 + (w // 6) * np.sin(2 * np.pi * i / max(frames, 1)))
            cv2.ellipse(frame, (cx, h // 2), (56, 72), 0, 0, 360, (150, 170, 210), -1)
        frame = np.clip(
            frame.astype(np.int16) + rng.normal(0, 6, (h, w, 3)), 0, 255
        ).astype(np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def face_video(tmp_path: Path) -> Path:
    return _make_video(tmp_path / "face_video.mp4")


@pytest.fixture()
def scanner() -> VideoDeepfakeScanner:
    return VideoDeepfakeScanner(load_thresholds())


def test_frame_indices_math() -> None:
    # tổng ≤ max → quét mọi khung
    assert _frame_indices(5, 48) == [0, 1, 2, 3, 4]
    # chia đều: luôn có đầu & cuối, duy nhất, tăng dần
    idx = _frame_indices(96, 8)
    assert idx[0] == 0 and idx[-1] == 95
    assert idx == sorted(set(idx)) and len(idx) == 8
    # trần cap
    assert len(_frame_indices(10_000, 100_000)) == 600
    assert _frame_indices(0, 8) == []


def test_scan_returns_report_structure(
    scanner: VideoDeepfakeScanner, face_video: Path
) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=6)
    assert not isinstance(result, ErrorResult)
    assert 1 <= result.sampled_frames <= 6
    assert result.total_frames == 12
    assert result.fps == pytest.approx(12.0)
    assert result.duration_s == pytest.approx(1.0, rel=0.05)
    assert result.overall_screening in {
        Verdict.NO_INDICATION,
        Verdict.INCONCLUSIVE,
        Verdict.SUSPICIOUS_INDICATION,
        Verdict.NOT_APPLICABLE,
    }
    for fr in result.frame_results:
        assert fr.frame_index >= 0
        assert fr.timestamp_s >= 0.0
        assert len(fr.frame_sha256) == 64
        for o in fr.outcomes:
            assert o.verdict in set(Verdict)
        # method AUX cues không bao giờ đẩy SUSPICIOUS — cảnh báo chỉ đến từ
        # method kết luận; chọn riêng cues thì khung không có cảnh báo.
        if all(o.spec == "deepfake" for o in fr.outcomes):
            assert fr.warnings == []
    # mọi khung lấy mẫu đều chia đều thời lượng
    if result.sampled_frames >= 2:
        stamps = [fr.frame_index for fr in result.frame_results]
        assert stamps == sorted(stamps)


def test_scan_to_dict_serializable(
    scanner: VideoDeepfakeScanner, face_video: Path
) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=4)
    assert not isinstance(result, ErrorResult)
    payload = video_scan_report_to_dict(result)
    text = json.dumps(payload, ensure_ascii=False)
    reloaded = json.loads(text)
    assert reloaded["kind"] == "video_deepfake_scan"
    assert reloaded["video_name"] == "face_video.mp4"
    assert len(reloaded["frame_results"]) == result.sampled_frames
    assert reloaded["overall_screening"] == result.overall_screening.value
    assert reloaded["suspicious_frames"] == len(result.suspicious_frame_indices)
    assert "disclaimer" in reloaded


def test_scan_all_frames_when_max_exceeds_total(
    scanner: VideoDeepfakeScanner, face_video: Path
) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=100)
    assert not isinstance(result, ErrorResult)
    assert result.sampled_frames == 12
    assert [fr.frame_index for fr in result.frame_results] == list(range(12))


def test_scan_missing_file_is_path_invalid(
    scanner: VideoDeepfakeScanner, tmp_path: Path
) -> None:
    result = scanner.scan(tmp_path / "nope.mp4", methods=["deepfake"])
    assert isinstance(result, ErrorResult)
    assert result.code.value == "PATH_INVALID"


def test_scan_rejects_unknown_and_duplicate_methods(
    scanner: VideoDeepfakeScanner, face_video: Path
) -> None:
    unknown = scanner.scan(face_video, methods=["deepfake", "khong_co_method"])
    assert isinstance(unknown, ErrorResult)
    assert unknown.code.value == "UNSUPPORTED_FORMAT"

    dup = scanner.scan(face_video, methods=["deepfake", "deepfake"])
    assert isinstance(dup, ErrorResult)
    assert dup.code.value == "UNSUPPORTED_FORMAT"

    empty = scanner.scan(face_video, methods=[])
    assert isinstance(empty, ErrorResult)
    assert empty.code.value == "UNSUPPORTED_FORMAT"


def test_scan_corrupt_file_is_decode_failed(
    scanner: VideoDeepfakeScanner, tmp_path: Path
) -> None:
    bogus = tmp_path / "fake.mp4"
    bogus.write_bytes(b"not-a-video-at-all" * 64)
    result = scanner.scan(bogus, methods=["deepfake"])
    assert isinstance(result, ErrorResult)
    assert result.code.value == "DECODE_FAILED"


def test_scan_cancel_returns_partial_report(
    scanner: VideoDeepfakeScanner, face_video: Path
) -> None:
    cancel = threading.Event()
    cancel.set()  # huỷ ngay trước khung đầu
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=4, cancel=cancel)
    assert not isinstance(result, ErrorResult)
    assert result.cancelled is True
    assert result.sampled_frames == 0
    assert result.overall_screening is Verdict.INCONCLUSIVE


def test_scan_frame_cb_receives_every_frame(
    scanner: VideoDeepfakeScanner, face_video: Path
) -> None:
    seen: list[tuple[int, np.ndarray]] = []
    result = scanner.scan(
        face_video,
        methods=["deepfake"],
        max_frames=5,
        frame_cb=lambda fr, bgr: seen.append((fr.frame_index, bgr)),
    )
    assert not isinstance(result, ErrorResult)
    assert len(seen) == result.sampled_frames
    for _idx, bgr in seen:
        assert isinstance(bgr, np.ndarray) and bgr.size > 0


def test_scan_no_face_video_not_applicable_or_notes(
    scanner: VideoDeepfakeScanner, tmp_path: Path
) -> None:
    plain = _make_video(tmp_path / "plain.mp4", frames=6, with_face=False)
    result = scanner.scan(plain, methods=["deepfake"], max_frames=6)
    assert not isinstance(result, ErrorResult)
    # khong co mat: hoac NOT_APPLICABLE, hoac INCONCLUSIVE kem limitation
    if result.overall_screening is Verdict.NOT_APPLICABLE:
        assert result.face_coverage == 0.0
    else:
        assert result.overall_screening is Verdict.INCONCLUSIVE


def test_per_method_summary_shape(
    scanner: VideoDeepfakeScanner, face_video: Path
) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=4)
    assert not isinstance(result, ErrorResult)
    summary = result.per_method_summary()
    assert "deepfake" in summary
    entry = summary["deepfake"]
    assert entry["n"] == result.sampled_frames
    assert entry["scored"] <= entry["n"]
    assert set(entry) >= {
        "n",
        "scored",
        "max_score",
        "mean_score",
        "suspicious_frames",
        "inconclusive_frames",
        "errors",
    }


def test_sharpness_retry_never_consumes_planned_frame(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Regression: retry khung mờ không được consume mất khung kế hoạch.

    Trước bản sửa, mỗi lần retry đọc thêm 4 khung làm con trỏ vượt qua target
    kế tiếp: video 12 khung / 6 mốc chỉ trả 3 khung và ``frame_index`` không
    còn khớp pixel (timestamp sai). Test ép mọi khung "mờ" để retry luôn bật,
    rồi đối chiếu sha256 với khung decode đúng index.
    """
    import hashlib

    import imageguard.forensics.video.scan as scanmod
    from imageguard.core.config import clone_with_overrides

    video = tmp_path / "retry.mp4"
    total = 12
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (160, 120)
    )
    if not writer.isOpened():
        pytest.skip("codec mp4v không khả dụng trên build OpenCV này")
    for i in range(total):
        frame = np.full((120, 160, 3), 60, np.uint8)
        frame[..., 0] = 20 + i * 10
        writer.write(frame)
    writer.release()

    # Khung chẵn dưới ngưỡng (mờ), khung lẻ trên ngưỡng (nét) — best candidate
    # được chọn là khung kế tiếp, nên frame_index phải là index THẬT.
    monkeypatch.setattr(scanmod, "_frame_sharpness", lambda bgr: float(bgr[0, 0, 0]))
    cfg = clone_with_overrides(
        load_thresholds(),
        {
            "video_scan": {"min_sharpness": 50.0, "sharpness_retries": 4},
        },
    )
    result = VideoDeepfakeScanner(cfg).scan(video, methods=["deepfake"], max_frames=6)
    assert not isinstance(result, ErrorResult)
    assert result.sampled_frames == 6
    indices = [fr.frame_index for fr in result.frame_results]
    assert indices == sorted(set(indices))
    assert all(0 <= idx < total for idx in indices)
    assert indices != [0, 2, 4, 7, 9, 11]  # phải chọn khung nét kế tiếp

    cap = cv2.VideoCapture(str(video))
    decoded = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        decoded.append(frame)
    cap.release()
    assert len(decoded) == total
    for fr in result.frame_results:
        digest = hashlib.sha256(
            np.ascontiguousarray(decoded[fr.frame_index])
        ).hexdigest()
        assert fr.frame_sha256 == digest, (
            f"khung {fr.frame_index} không khớp pixel đã decode"
        )
        assert fr.timestamp_s == pytest.approx(fr.frame_index / 12.0, abs=1e-3)


def test_suspicious_frame_verdict_not_overwritten_by_later_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
    face_video: Path,
) -> None:
    """Regression: method sau trả INCONCLUSIVE không được hạ SUSPICIOUS trước đó."""
    import imageguard.forensics.video.scan as scanmod
    from imageguard.core.enums import MethodName
    from imageguard.core.models import AlgorithmResult

    class _FakeSus:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ML,
                verdict=Verdict.SUSPICIOUS_INDICATION,
                score=0.95,
                score_definition="fake-sus",
            )

    class _FakeInc:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_SCREEN_COC,
                verdict=Verdict.INCONCLUSIVE,
                score=0.50,
                score_definition="fake-inc",
            )

    monkeypatch.setattr(scanmod, "_spec_availability", lambda _s: (True, "ok"))
    monkeypatch.setattr(
        scanmod,
        "load_method",
        lambda spec: _FakeSus() if spec == "deepfake_ml" else _FakeInc(),
    )
    result = VideoDeepfakeScanner(load_thresholds()).scan(
        face_video,
        methods=["deepfake_ml", "deepfake_screen"],
        max_frames=3,
    )
    assert not isinstance(result, ErrorResult)
    assert result.overall_screening is Verdict.SUSPICIOUS_INDICATION
    assert all(
        fr.verdict is Verdict.SUSPICIOUS_INDICATION for fr in result.frame_results
    )


@pytest.mark.parametrize(
    ("phys_verdict", "expected_overall"),
    [
        (Verdict.NO_INDICATION, Verdict.INCONCLUSIVE),
        (Verdict.SUSPICIOUS_INDICATION, Verdict.SUSPICIOUS_INDICATION),
        (Verdict.NOT_APPLICABLE, Verdict.SUSPICIOUS_INDICATION),
    ],
)
def test_physics_corroboration_gate_on_classifier_alerts(
    monkeypatch: pytest.MonkeyPatch,
    face_video: Path,
    phys_verdict: Verdict,
    expected_overall: Verdict,
) -> None:
    """Classifier SUSPICIOUS đơn lẻ hạ INCONCLUSIVE nếu physics không xác nhận."""
    import imageguard.forensics.video.scan as scanmod
    from imageguard.core.enums import MethodName
    from imageguard.core.models import AlgorithmResult

    class _FakeMlSus:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ML,
                verdict=Verdict.SUSPICIOUS_INDICATION,
                score=0.88,
                score_definition="fake-ml-sus",
            )

    class _FakePhys:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_PHYSICS,
                verdict=phys_verdict,
                score=None
                if phys_verdict is Verdict.NOT_APPLICABLE
                else (0.82 if phys_verdict is Verdict.SUSPICIOUS_INDICATION else 0.14),
                score_definition="fake-phys",
            )

    monkeypatch.setattr(scanmod, "_spec_availability", lambda _s: (True, "ok"))
    monkeypatch.setattr(
        scanmod,
        "load_method",
        lambda spec: _FakePhys() if spec == "deepfake_physics" else _FakeMlSus(),
    )
    result = VideoDeepfakeScanner(load_thresholds()).scan(
        face_video,
        methods=["deepfake_physics", "deepfake_ml"],
        max_frames=3,
    )
    assert not isinstance(result, ErrorResult)
    assert result.overall_screening is expected_overall
    assert all(fr.verdict is expected_overall for fr in result.frame_results)
    if phys_verdict is Verdict.NO_INDICATION:
        assert any(
            "ngoài phân phối" in w for fr in result.frame_results for w in fr.warnings
        )
        assert any("deepfake_physics" in lim for lim in result.limitations)


def test_intact_sensor_clears_ood_ml_gray_zone_and_service_demotes(
    monkeypatch: pytest.MonkeyPatch,
    face_video: Path,
    tmp_path: Path,
) -> None:
    """sensor_intact=True phủ quyết nhiễu OOD của deepfake_ml, 4:2:0 giữ lại."""
    import imageguard.forensics.video.scan as scanmod
    import imageguard.services.analysis_service as svcmod
    from imageguard.core.enums import MethodName
    from imageguard.core.models import AlgorithmResult
    from imageguard.services.analysis_service import AnalysisRequest, AnalysisService

    class _FakeMlGray:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ML,
                verdict=Verdict.INCONCLUSIVE,
                score=0.58,
                score_definition="fake-ml-gray",
            )

    class _FakePhysIntact:
        def __init__(self, intact: bool) -> None:
            self._intact = intact

        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_PHYSICS,
                verdict=Verdict.NO_INDICATION,
                score=0.02,
                score_definition="fake-phys-intact",
                evidence={
                    "sensor_intact": self._intact,
                    "chroma_420_detected": not self._intact,
                },
            )

    monkeypatch.setattr(scanmod, "_spec_availability", lambda _s: (True, "ok"))
    monkeypatch.setattr(
        scanmod,
        "load_method",
        lambda spec: (
            _FakePhysIntact(True) if spec == "deepfake_physics" else _FakeMlGray()
        ),
    )
    cleared = VideoDeepfakeScanner(load_thresholds()).scan(
        face_video,
        methods=["deepfake_physics", "deepfake_ml"],
        max_frames=3,
    )
    assert not isinstance(cleared, ErrorResult)
    assert cleared.overall_screening is Verdict.NO_INDICATION
    assert "temporal" in video_scan_report_to_dict(cleared)

    monkeypatch.setattr(
        scanmod,
        "load_method",
        lambda spec: (
            _FakePhysIntact(False) if spec == "deepfake_physics" else _FakeMlGray()
        ),
    )
    kept_inc = VideoDeepfakeScanner(load_thresholds()).scan(
        face_video,
        methods=["deepfake_physics", "deepfake_ml"],
        max_frames=3,
    )
    assert not isinstance(kept_inc, ErrorResult)
    assert kept_inc.overall_screening is Verdict.INCONCLUSIVE

    class _FakeMlSus82:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ML,
                verdict=Verdict.SUSPICIOUS_INDICATION,
                score=0.82,
                score_definition="fake-ml-ood",
            )

    img_p = tmp_path / "single.png"
    cv2.imwrite(str(img_p), np.zeros((64, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(
        svcmod,
        "load_method",
        lambda spec: (
            _FakePhysIntact(True) if spec == "deepfake_physics" else _FakeMlSus82()
        ),
    )
    rep = AnalysisService().analyze(
        AnalysisRequest(
            img_p,
            methods=["deepfake_physics", "deepfake_ml"],
            include_exif=False,
        )
    )
    assert rep.overall_verdict is Verdict.INCONCLUSIVE
    ml_res = next(r for r in rep.methods if r.method is MethodName.DEEPFAKE_ML)
    assert ml_res.verdict is Verdict.INCONCLUSIVE
    assert ml_res.evidence.get("corroboration_demoted") is True


def test_420_blind_physics_does_not_veto_ml_suspicious(
    monkeypatch: pytest.MonkeyPatch,
    face_video: Path,
    tmp_path: Path,
) -> None:
    """Khi chroma_420_detected=True, physics không phủ quyết SUSPICIOUS của ML."""
    import imageguard.forensics.video.scan as scanmod
    import imageguard.services.analysis_service as svcmod
    from imageguard.core.enums import MethodName
    from imageguard.core.models import AlgorithmResult
    from imageguard.services.analysis_service import AnalysisRequest, AnalysisService

    class _FakeMlSus:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ML,
                verdict=Verdict.SUSPICIOUS_INDICATION,
                score=0.82,
                score_definition="fake-ml-sus",
            )

    class _FakePhys420:
        def analyze(self, _doc, _cfg, _cancel=None):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_PHYSICS,
                verdict=Verdict.NO_INDICATION,
                score=0.05,
                score_definition="fake-phys-420",
                evidence={"sensor_intact": False, "chroma_420_detected": True},
            )

    monkeypatch.setattr(scanmod, "_spec_availability", lambda _s: (True, "ok"))
    monkeypatch.setattr(
        scanmod,
        "load_method",
        lambda spec: _FakePhys420() if spec == "deepfake_physics" else _FakeMlSus(),
    )
    vid_rep = VideoDeepfakeScanner(load_thresholds()).scan(
        face_video,
        methods=["deepfake_physics", "deepfake_ml"],
        max_frames=3,
    )
    assert not isinstance(vid_rep, ErrorResult)
    assert vid_rep.overall_screening is Verdict.SUSPICIOUS_INDICATION

    img_p = tmp_path / "jpg420.png"
    cv2.imwrite(str(img_p), np.zeros((64, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(
        svcmod,
        "load_method",
        lambda spec: _FakePhys420() if spec == "deepfake_physics" else _FakeMlSus(),
    )
    img_rep = AnalysisService().analyze(
        AnalysisRequest(
            img_p,
            methods=["deepfake_physics", "deepfake_ml"],
            include_exif=False,
        )
    )
    assert img_rep.overall_verdict is Verdict.SUSPICIOUS_INDICATION
    ml_res = next(r for r in img_rep.methods if r.method is MethodName.DEEPFAKE_ML)
    assert ml_res.verdict is Verdict.SUSPICIOUS_INDICATION


def test_mp4_420_spatiotemporal_control_catches_fake_and_clears_real(
    tmp_path: Path,
) -> None:
    """Trên MP4 4:2:0 thật có chuyển động, bộ lọc thời gian tách sạch thật vs swap."""
    src_mkv = Path("data/camera_demo/dev0_recorded.mkv")
    donor_p = Path("data/deepfake-coc-pilot/case-03.png")
    if not src_mkv.is_file() or not donor_p.is_file():
        pytest.skip("Thiếu clip camera dev0_recorded.mkv hoặc mặt nguồn CoC")
    from imageguard.evaluation.video_deepfake_demo import synthesize_face_swap_video
    from imageguard.forensics.ml.face_detect import yunet_integrity_error

    if yunet_integrity_error() is not None:
        pytest.skip("Thiếu YuNet ONNX")

    cap = cv2.VideoCapture(str(src_mkv))
    if not cap.isOpened():
        pytest.skip("Không mở được dev0_recorded.mkv")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mp4_real = tmp_path / "real_36.mp4"
    wr = cv2.VideoWriter(str(mp4_real), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    if not wr.isOpened():
        cap.release()
        pytest.skip("codec mp4v không khả dụng")
    for _ in range(36):
        ok, fr = cap.read()
        if not ok:
            break
        wr.write(fr)
    wr.release()
    cap.release()

    donor = cv2.imread(str(donor_p))
    assert donor is not None
    mp4_fake = tmp_path / "fake_poisson_36.mp4"
    synthesize_face_swap_video(
        mp4_real, mp4_fake, donor, engine="poisson", smooth_skin=True, lossless=False
    )

    scanner = VideoDeepfakeScanner(load_thresholds())
    real_rep = scanner.scan(
        mp4_real,
        methods=["deepfake_physics", "deepfake", "deepfake_screen"],
        max_frames=8,
    )
    fake_rep = scanner.scan(
        mp4_fake,
        methods=["deepfake_physics", "deepfake", "deepfake_screen"],
        max_frames=8,
    )
    assert not isinstance(real_rep, ErrorResult)
    assert not isinstance(fake_rep, ErrorResult)
    assert real_rep.overall_screening is not Verdict.SUSPICIOUS_INDICATION
    assert len(real_rep.suspicious_frame_indices) == 0
    assert real_rep.temporal_summary.get("c420_temporal_active") is True
    assert fake_rep.overall_screening is Verdict.SUSPICIOUS_INDICATION
    assert fake_rep.temporal_summary.get("c420_temporal_active") is True


def test_video_frame_evaluation_reuses_member_cache_for_ensemble() -> None:
    """``_evaluate_frame_methods`` không chạy lặp lại detector thành viên khi có ``deepfake_ensemble``."""
    from imageguard.core.enums import MethodName
    from imageguard.core.models import AlgorithmResult, ImageDocument
    from imageguard.forensics.video.scan import _evaluate_frame_methods

    calls = {"ml": 0, "screen": 0, "ensemble": 0}

    class _StubMember:
        def __init__(self, key: str, method: MethodName) -> None:
            self._key = key
            self._method = method

        def analyze(self, _doc, _cfg, _cancel=None):
            calls[self._key] += 1
            return AlgorithmResult(
                method=self._method,
                verdict=Verdict.NO_INDICATION,
                score=0.12,
                score_definition="stub score",
            )

    ml_stub = _StubMember("ml", MethodName.DEEPFAKE_ML)
    screen_stub = _StubMember("screen", MethodName.DEEPFAKE_SCREEN_COC)

    class _StubEnsemble:
        def analyze(self, _doc, _cfg, _cancel=None, *, run_member=None):
            calls["ensemble"] += 1
            assert run_member is not None
            r1 = run_member("deepfake_ml", ml_stub)
            r2 = run_member("deepfake_screen", screen_stub)
            assert r1.score == pytest.approx(0.12)
            assert r2.score == pytest.approx(0.12)
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ENSEMBLE,
                verdict=Verdict.NO_INDICATION,
                score=0.12,
                score_definition="stub ensemble score",
            )

    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    doc = ImageDocument(
        array=arr,
        width=64,
        height=64,
        channels=3,
        image_format="png",
        sha256="0" * 64,
        file_bytes=arr.size,
        file_name="f.png",
    )
    outcomes, _w, _v, *_ = _evaluate_frame_methods(
        doc,
        0,
        "0.00",
        [
            ("deepfake_ml", ml_stub),
            ("deepfake_screen", screen_stub),
            ("deepfake_ensemble", _StubEnsemble()),
        ],
        load_thresholds(),
        None,
    )
    assert len(outcomes) == 3
    assert calls == {"ml": 1, "screen": 1, "ensemble": 1}


def test_effort_not_demoted_by_physics_corroboration_and_preserves_face_summary() -> None:
    """Rules A/B không được hạ/xoá deepfake_effort; _outcome_from_result giữ per_face_scores."""
    from imageguard.core.enums import MethodName
    from imageguard.core.models import AlgorithmResult
    from imageguard.forensics.video.scan import (
        DEFAULT_VIDEO_METHODS,
        MethodOutcome,
        _apply_physics_corroboration,
        _outcome_from_result,
    )

    assert "deepfake_effort" in DEFAULT_VIDEO_METHODS
    assert "deepfake_physics" in DEFAULT_VIDEO_METHODS

    per_face = [
        {"face_index": 0, "roi_rect": [10, 10, 40, 40], "fake_prob": 0.91, "verdict": "suspicious_indication"},
        {"face_index": 1, "roi_rect": [80, 10, 40, 40], "fake_prob": 0.12, "verdict": "no_indication"},
    ]
    eff_res = AlgorithmResult(
        method=MethodName.DEEPFAKE_EFFORT,
        verdict=Verdict.SUSPICIOUS_INDICATION,
        score=0.91,
        score_definition="effort score",
        evidence={"per_face_scores": per_face, "suspicious_face_count": 1},
    )
    eff_out = _outcome_from_result("deepfake_effort", eff_res)
    assert eff_out.evidence_summary["per_face_scores"] == per_face
    assert eff_out.evidence_summary["suspicious_face_count"] == 1

    phys_clean = MethodOutcome(
        spec="deepfake_physics",
        verdict=Verdict.NO_INDICATION,
        score=0.02,
        evidence_summary={"sensor_intact": True, "chroma_420_detected": False},
    )
    v_eff, dem_eff, clr_eff = _apply_physics_corroboration(
        [phys_clean, eff_out], Verdict.SUSPICIOUS_INDICATION
    )
    assert v_eff is Verdict.SUSPICIOUS_INDICATION
    assert dem_eff == [] and clr_eff is False

    sbi_out = MethodOutcome(
        spec="deepfake_sbi", verdict=Verdict.SUSPICIOUS_INDICATION, score=0.85
    )
    v_sbi, dem_sbi, clr_sbi = _apply_physics_corroboration(
        [phys_clean, sbi_out], Verdict.SUSPICIOUS_INDICATION
    )
    assert v_sbi is Verdict.NO_INDICATION
    assert dem_sbi == [("deepfake_sbi", 0.85)]
    assert clr_sbi is True
