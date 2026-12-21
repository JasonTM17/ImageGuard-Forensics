"""Regression tests cho bản nâng cấp độ sâu kỹ thuật & trình diễn đồ án.

Phủ các sửa lỗi cốt lõi:
1. Bảo toàn gọng kính BiSeNet trên Neural Face-Swap (InSwapper-128) và chế độ tắt.
2. Tính chỉ số Face-Fit định lượng (ArcFace cos_src/cos_tgt, drift, SSIM) an toàn.
3. Fallback preset trong ``swap_goals.build_swapper`` dùng đúng boost=2.
4. ``DeepfakeEnsemble`` kế thừa ``mask`` & ``heatmap`` khi promote từ
   ``deepfake_physics`` (không làm rò key nội bộ), và xóa mask trên ``NO_INDICATION``.
5. ``AnalysisService`` không chạy trùng ``DeepfakePhysics`` khi đi kèm ensemble.
6. ``_compute_video_pulse_jitter`` yêu cầu tối thiểu 24 khung để tránh báo động giả
   trên clip ngắn nén 4:2:0.
7. ``MethodCard`` hiển thị diễn giải pháp y cho ``DEEPFAKE_PHYSICS``,
   ``DEEPFAKE_MULTICAM`` và ``physics_corroborator`` trên ``DEEPFAKE_ENSEMBLE``.
8. ``render_before_after_comparison_plate`` hỗ trợ bản đồ 3 cột giàu thông tin
   và giữ nguyên tương thích ngược 2 cột.
9. ``LiveDemoStudioDialog`` & ``VideoDeepfakeDialog`` hiển thị đủ bộ điều khiển
   chọn mặt nguồn, chọn engine, đối chứng chéo 2 camera (F10), overlay heatmap/diff
   và bảng ảnh đối chứng trực quan.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult
from imageguard.evaluation import swap_goals
from imageguard.evaluation.face_swap_demo import render_before_after_comparison_plate
from imageguard.forensics.ml import deepfake_ensemble as ens_mod
from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble
from imageguard.forensics.video import scan as video_scan_mod
from tests.test_deepfake_cues import _doc, _synthetic_face_frame
from tests.test_deepfake_ensemble import _FakeMember, _result

DATA_DEV0 = Path("data/captures/camera_dev0_20261124T133733Z_bd08a084.png")
DATA_DONOR = Path("data/deepfake-coc-pilot/case-04.png")


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    return img


def test_neural_swap_glasses_rim_preservation_and_opt_out() -> None:
    """BiSeNet bảo toàn gọng kính trên Neural Swap khi bật và bỏ qua khi tắt."""
    from imageguard.evaluation.neural_swap import neural_swap_error

    if neural_swap_error("inswapper") is not None:
        pytest.skip("Thiếu model InSwapper-128/BiSeNet ONNX")
    if not (DATA_DEV0.is_file() and DATA_DONOR.is_file()):
        pytest.skip("Thiếu ảnh capture có kính (dev0) hoặc mặt nguồn (case-04)")

    target = _read_bgr(DATA_DEV0)
    donor = _read_bgr(DATA_DONOR)
    swapper, _ = swap_goals.build_swapper("identity")
    prepared = swapper.prepare_source(donor)
    assert prepared.get("source_wears_glasses") is False

    sw_on, meta_on = swapper.swap(
        target, prepared, boost=1, enhance=False, preserve_glasses=True
    )
    sw_off, meta_off = swapper.swap(
        target, prepared, boost=1, enhance=False, preserve_glasses=False
    )

    assert meta_on.get("glasses_rim_preserved") is True
    assert meta_off.get("glasses_rim_preserved") is False
    assert not np.array_equal(sw_on, sw_off)

    fit = swap_goals.compute_facefit_metrics(sw_on, donor, target, swap_meta=meta_on)
    assert fit["cos_src"] is not None and fit["cos_src"] > 0.55
    assert fit["cos_tgt"] is not None and fit["cos_src"] > fit["cos_tgt"] + 0.25
    assert fit["ssim"] is not None and fit["ssim"] > 0.90


def test_compute_facefit_metrics_handles_no_face_safely() -> None:
    """Ảnh không có mặt không gây lỗi và vẫn trả SSIM hợp lệ."""
    blank = np.full((120, 160, 3), 128, dtype=np.uint8)
    fit = swap_goals.compute_facefit_metrics(
        blank,
        blank,
        blank,
        swap_meta={"engine": "inswapper_128+arcface_w600k", "boost": 2},
    )
    assert fit["cos_src"] is None
    assert fit["cos_tgt"] is None
    assert fit["drift_px"] is None
    assert fit["ssim"] == pytest.approx(1.0, abs=1e-4)
    assert fit["engine"] == "inswapper_128+arcface_w600k"
    assert fit["boost"] == 2


def test_swap_goals_fallback_uses_boost_2(monkeypatch) -> None:
    """Thiếu inswapper: strict raise mặc định; opt-in mới fallback có nhãn (plan 261210)."""
    from imageguard.evaluation import neural_swap as ns_mod

    created: list[str] = []

    class _DummySwapper:
        def __init__(self, model: str = "hyperswap") -> None:
            created.append(model)
            self.model = model
            self.fallback_info = "unset"

    monkeypatch.setattr(
        ns_mod,
        "neural_swap_error",
        lambda m="hyperswap": "missing" if m == "inswapper" else None,
    )
    monkeypatch.setattr(ns_mod, "NeuralFaceSwapper", _DummySwapper)

    with pytest.raises(ValueError, match="inswapper"):
        swap_goals.build_swapper("identity")

    swapper, boost = swap_goals.build_swapper("identity", allow_fallback=True)
    assert swapper.model == "hyperswap"
    assert created == ["hyperswap"]
    assert boost == 2
    assert swapper.fallback_info == {"requested": "inswapper", "reason": "missing"}


def test_ensemble_physics_promotion_propagates_mask_and_heatmap(monkeypatch) -> None:
    """Promote từ deepfake_physics phải giữ lại mask + heatmap và lọc key nội bộ."""
    doc = _doc(_synthetic_face_frame())
    h, w = doc.height, doc.width
    fake_mask = np.zeros((h, w), dtype=np.uint8)
    fake_mask[20:60, 20:60] = 255
    fake_heat = np.zeros((h, w), dtype=np.float32)
    fake_heat[20:60, 20:60] = 0.92

    for cls, res in (
        ("DeepfakeCues", _result(0.05, Verdict.NO_INDICATION)),
        (
            "DeepfakeGenConViT",
            _result(0.12, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_ML),
        ),
        (
            "DeepfakeScreenCoC",
            _result(0.01, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC),
        ),
    ):
        member = _FakeMember(res)
        monkeypatch.setattr(ens_mod, cls, lambda _m=member: _m)

    monkeypatch.setattr(
        DeepfakeEnsemble,
        "_physics_corroborator",
        lambda *_a, **_k: {
            "available": True,
            "verdict": Verdict.SUSPICIOUS_INDICATION.value,
            "score": 0.94,
            "_mask": fake_mask,
            "_heatmap": fake_heat,
        },
    )

    out = DeepfakeEnsemble().analyze(doc, load_thresholds(), threading.Event())
    assert out.verdict is Verdict.SUSPICIOUS_INDICATION
    assert out.evidence["promoted_from_member"] == "deepfake_physics"
    assert out.evidence["mask_from"] == "deepfake_physics"
    assert out.mask is not None and int(np.count_nonzero(out.mask)) == 1600
    assert out.heatmap is not None and float(out.heatmap.max()) == pytest.approx(0.92)
    assert "_mask" not in out.evidence["physics_corroborator"]
    assert "_heatmap" not in out.evidence["physics_corroborator"]


def test_ensemble_no_indication_clears_leaked_mask(monkeypatch) -> None:
    """Khi verdict cuối là NO_INDICATION thì không giữ lại mask từ member."""
    doc = _doc(_synthetic_face_frame())
    leaked_mask = np.full((doc.height, doc.width), 255, dtype=np.uint8)
    ml_res = _result(0.05, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_ML)
    ml_res.mask = leaked_mask

    for cls, res in (
        ("DeepfakeCues", _result(0.05, Verdict.NO_INDICATION)),
        ("DeepfakeGenConViT", ml_res),
        (
            "DeepfakeScreenCoC",
            _result(0.01, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC),
        ),
    ):
        member = _FakeMember(res)
        monkeypatch.setattr(ens_mod, cls, lambda _m=member: _m)
    monkeypatch.setattr(
        DeepfakeEnsemble,
        "_physics_corroborator",
        lambda *_a, **_k: {
            "available": True,
            "verdict": Verdict.NO_INDICATION.value,
            "score": 0.0,
        },
    )

    out = DeepfakeEnsemble().analyze(doc, load_thresholds(), threading.Event())
    assert out.verdict is Verdict.NO_INDICATION
    assert out.mask is None
    assert out.evidence["mask_from"] is None


def test_analysis_service_deduplicates_deepfake_physics_with_ensemble(
    tmp_path: Path, monkeypatch
) -> None:
    """Chạy đồng thời deepfake_physics + deepfake_ensemble chỉ gọi Physics 1 lần."""
    from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics
    from imageguard.services.analysis_service import AnalysisRequest
    from imageguard.ui.app import build_services

    img_path = tmp_path / "sample.png"
    ok, buf = cv2.imencode(".png", _synthetic_face_frame())
    assert ok
    img_path.write_bytes(buf.tobytes())

    calls = {"physics": 0}

    def _fake_physics(_self, _doc, _cfg, _cancel_event=None):
        calls["physics"] += 1
        return AlgorithmResult(
            method=MethodName.DEEPFAKE_PHYSICS,
            verdict=Verdict.NO_INDICATION,
            score=0.04,
            score_definition="stub physics",
            evidence={"cfa_kv_gap": 0.01, "aligned_fake_frac": 0.0},
        )

    monkeypatch.setattr(DeepfakePhysics, "analyze", _fake_physics)
    for cls, res in (
        ("DeepfakeCues", _result(0.05, Verdict.NO_INDICATION)),
        (
            "DeepfakeGenConViT",
            _result(0.08, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_ML),
        ),
        (
            "DeepfakeScreenCoC",
            _result(0.01, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC),
        ),
    ):
        member = _FakeMember(res)
        monkeypatch.setattr(ens_mod, cls, lambda _m=member: _m)

    analysis_svc, _ = build_services(
        db_path=tmp_path / "t.db", artifacts_root=tmp_path / "a"
    )
    outcome = analysis_svc.analyze(
        AnalysisRequest(
            path=img_path,
            methods=["deepfake_physics", "deepfake_ensemble"],
        )
    )
    assert hasattr(outcome, "methods")
    methods_ran = [r.method for r in outcome.methods]
    assert MethodName.DEEPFAKE_PHYSICS in methods_ran
    assert MethodName.DEEPFAKE_ENSEMBLE in methods_ran
    assert calls["physics"] == 1


def test_video_pulse_jitter_requires_min_24_frames(monkeypatch, tmp_path: Path) -> None:
    """Clip ngắn < 24 khung trả None để tránh nhiễu rPPG gây báo động giả."""
    rng = np.random.default_rng(2026)

    def _make_frames(n: int) -> list[np.ndarray]:
        base = rng.integers(80, 170, (240, 320, 3), dtype=np.uint8)
        out = []
        for idx in range(n):
            jitter = rng.integers(-6, 7, (240, 320, 3), dtype=np.int16)
            fr = np.clip(base.astype(np.int16) + jitter + (idx % 3), 0, 255).astype(
                np.uint8
            )
            out.append(fr)
        return out

    fake_det = ((90, 40, 120, 150), 0.99, np.zeros((5, 2), dtype=np.float32))
    monkeypatch.setattr(
        video_scan_mod, "detect_primary_face_details", lambda *_a, **_k: fake_det
    )

    for short_n in (6, 16, 23):
        monkeypatch.setattr(
            video_scan_mod,
            "_read_leading_frames",
            lambda _p, _m, _n=short_n: _make_frames(_n),
        )
        assert video_scan_mod._compute_video_pulse_jitter(tmp_path / "v.mp4") is None

    monkeypatch.setattr(
        video_scan_mod,
        "_read_leading_frames",
        lambda _p, _m: _make_frames(30),
    )
    val = video_scan_mod._compute_video_pulse_jitter(tmp_path / "v.mp4")
    assert val is not None and np.isfinite(val) and val > 0.0


def test_comparison_plate_3panel_and_legacy_2panel() -> None:
    """Plate 3 cột giàu dữ liệu và tương thích ngược 2 cột cùng hoạt động."""
    rng = np.random.default_rng(11)
    orig = rng.integers(40, 200, (240, 320, 3), dtype=np.uint8)
    swapped = np.clip(orig.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    donor = rng.integers(60, 210, (128, 128, 3), dtype=np.uint8)
    heatmap = np.linspace(0.0, 1.0, 240 * 320, dtype=np.float32).reshape(240, 320)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[60:180, 90:230] = 255

    plate_2 = render_before_after_comparison_plate(
        orig, swapped, ["Gốc: sạch"], ["Deepfake: nghi vấn"]
    )
    assert plate_2.dtype == np.uint8 and plate_2.ndim == 3
    assert plate_2.shape[1] == 22 * 3 + 540 * 2

    plate_3 = render_before_after_comparison_plate(
        orig,
        swapped,
        ["Gốc: Physics 0.000"],
        ["Deepfake: Physics 0.945"],
        swapped_mask=mask,
        donor_bgr=donor,
        heatmap=heatmap,
        fit_metrics={
            "model": "inswapper",
            "boost": 2,
            "cos_src": 0.7486,
            "cos_tgt": 0.0767,
            "drift_px": 1.2,
            "drift_pct": 0.6,
            "ssim": 0.9412,
            "glasses_rim_preserved": True,
        },
        metric_bars=[
            ("Physics CFA/SRM", 0.00, 0.945),
            ("Ensemble", 0.06, 0.145),
        ],
    )
    assert plate_3.dtype == np.uint8 and plate_3.ndim == 3
    assert plate_3.shape[1] == 22 * 4 + 440 * 3
    assert float(plate_3.std()) > 10.0


def test_method_card_renders_physics_multicam_and_ensemble_corroborator() -> None:
    """MethodCard hiển thị diễn giải pháp y cho Physics, MultiCam và Ensemble."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLabel

    from imageguard.ui.widgets.verdict_panel import MethodCard

    _app = QApplication.instance() or QApplication([])

    ph_card = MethodCard(
        AlgorithmResult(
            method=MethodName.DEEPFAKE_PHYSICS,
            verdict=Verdict.SUSPICIOUS_INDICATION,
            score=0.945,
            score_definition="Chỉ số bất liên tục cảm biến",
            evidence={
                "cfa_kv_gap": 0.42,
                "cd_srm_ratio": 1.85,
                "chroma_grid_gap": 0.31,
                "xray_seam_gap": 0.44,
                "bag8_gap": 0.22,
                "fft_slope_delta": 0.35,
                "bisenet_used": True,
                "chroma_420_detected": False,
                "aligned_fake_frac": 0.88,
            },
        )
    )
    ph_txt = "\n".join(lbl.text() for lbl in ph_card.findChildren(QLabel))
    assert "Bayer CFA" in ph_txt
    assert "Color-Diff SRM" in ph_txt
    assert "BiSeNet" in ph_txt
    assert "X-ray" in ph_txt

    mc_card = MethodCard(
        AlgorithmResult(
            method=MethodName.DEEPFAKE_MULTICAM,
            verdict=Verdict.SUSPICIOUS_INDICATION,
            score=0.91,
            score_definition="Đối chứng chéo 2 camera",
            evidence={
                "cos_id": 0.19,
                "identity_status": "identity_mismatch",
                "suspect_camera": "cam_b",
                "left": {"label": "dev0", "physics_score": 0.02, "ml_score": 0.05},
                "right": {"label": "dev1", "physics_score": 0.94, "ml_score": 0.21},
                "pose_sync": {"ear_diff": 0.03, "mar_diff": 0.05},
            },
        )
    )
    mc_txt = "\n".join(lbl.text() for lbl in mc_card.findChildren(QLabel))
    assert "ArcFace" in mc_txt
    assert "0.19" in mc_txt or "0,19" in mc_txt
    assert "cam_b" in mc_txt
    assert "2DFAN-4" in mc_txt

    ens_card = MethodCard(
        AlgorithmResult(
            method=MethodName.DEEPFAKE_ENSEMBLE,
            verdict=Verdict.SUSPICIOUS_INDICATION,
            score=0.145,
            score_definition="Điểm tổ hợp deepfake",
            evidence={
                "members_available": ["deepfake_cues", "deepfake_ml"],
                "promoted_from_member": "deepfake_physics",
                "physics_corroborator": {
                    "available": True,
                    "verdict": Verdict.SUSPICIOUS_INDICATION.value,
                    "score": 0.945,
                    "aligned_fake_frac": 0.85,
                },
            },
        )
    )
    ens_txt = "\n".join(lbl.text() for lbl in ens_card.findChildren(QLabel))
    assert "deepfake_physics" in ens_txt or "Vật lý" in ens_txt
    assert "0.94" in ens_txt or "0,94" in ens_txt


def test_live_demo_studio_upgraded_controls_and_burst_render(tmp_path: Path) -> None:
    """LiveDemoStudioDialog có đủ điều khiển mới và render F9 không tràn khung."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    _app = QApplication.instance() or QApplication([])
    analysis_svc, _ = build_services(
        db_path=tmp_path / "ld.db", artifacts_root=tmp_path / "a"
    )
    dlg = LiveDemoStudioDialog(analysis_svc, out_dir=tmp_path, parent=None)
    try:
        assert dlg.lbl_donor_thumb is not None
        assert dlg.btn_cross_cam_demo is not None
        assert dlg.cmb_burst_engine.findData("neural") >= 0
        assert dlg.cmb_burst_engine.findData("neural_hyperswap") >= 0
        assert dlg.cmb_burst_engine.findData("poisson") >= 0
        assert dlg.cmb_overlay_mode.findData("mask") >= 0
        assert dlg.cmb_overlay_mode.findData("heatmap") >= 0
        assert dlg.cmb_overlay_mode.findData("diff") >= 0

        # Kiểm tra _render_burst_control đọc đúng payload["evidence_dir"] (<=240×170)
        ev_dir = tmp_path / "burst_ev"
        dev_dir = ev_dir / "dev0"
        dev_dir.mkdir(parents=True, exist_ok=True)
        big = np.full((720, 1280, 3), (33, 144, 211), dtype=np.uint8)
        for name in ("camera_orig_f00.png", "camera_deepfake_f00.png"):
            ok, buf = cv2.imencode(".png", big)
            assert ok
            (dev_dir / name).write_bytes(buf.tobytes())

        payload = {
            "evidence_dir": str(ev_dir),
            "devices": [
                {
                    "device_index": 0,
                    "engine": "neural:inswapper",
                    "face_fit": {"cos_src": 0.748, "cos_tgt": 0.077, "ssim": 0.942},
                    "legs": [
                        {
                            "label": "goc",
                            "frames": 3,
                            "mean_scores": {
                                "deepfake_physics": 0.01,
                                "deepfake_ml": 0.04,
                                "deepfake_screen": 0.01,
                                "deepfake": 0.08,
                            },
                            "suspicious_frames": 0,
                            "suspicious_ratio": 0.0,
                        },
                        {
                            "label": "deepfake",
                            "frames": 3,
                            "mean_scores": {
                                "deepfake_physics": 0.945,
                                "deepfake_ml": 0.14,
                                "deepfake_screen": 0.02,
                                "deepfake": 0.45,
                            },
                            "suspicious_frames": 3,
                            "suspicious_ratio": 1.0,
                        },
                    ],
                }
            ],
            "failures": [],
        }
        dlg._render_burst_control(payload)
        fake_txt = dlg.lbl_fake_scores.text()
        assert "Physics" in fake_txt
        assert "0.748" in fake_txt or "0,748" in fake_txt
        pm = dlg.lbl_orig_thumb.pixmap()
        assert pm is not None and not pm.isNull()
        assert pm.width() <= 240 and pm.height() <= 170
        # Đảm bảo đã đọc đúng ảnh từ ev_dir (không đọc nhầm data/camera_demo/dev0)
        sample_px = pm.toImage().pixelColor(pm.width() // 2, pm.height() // 2)
        assert abs(sample_px.red() - 211) <= 3 and abs(sample_px.green() - 144) <= 3

        # Kiểm tra _render_cross_camera_control xóa state cũ & nối nút mở ảnh dual
        cross_dir = tmp_path / "cross_ev"
        cross_dir.mkdir(parents=True, exist_ok=True)
        real_dual = cross_dir / "real_dual.png"
        fake_dual = cross_dir / "tampered_dual.png"
        real_plate = cross_dir / "multicam_real_plate.png"
        fake_plate = cross_dir / "multicam_fake_plate.png"
        for p in (real_dual, fake_dual, real_plate, fake_plate):
            ok, buf = cv2.imencode(".png", np.full((180, 320, 3), 90, dtype=np.uint8))
            assert ok
            p.write_bytes(buf.tobytes())
        dlg._render_cross_camera_control(
            {
                "out_dir": str(cross_dir),
                "real_dual_path": str(real_dual),
                "tampered_dual_path": str(fake_dual),
                "face_fit": {"cos_src": 0.74},
                "real_pair": {
                    "verdict": "no_indication",
                    "cos_id": 0.78,
                    "identity_status": "identity_matched",
                    "suspect_camera": "none",
                },
                "fake_pair": {
                    "verdict": "suspicious_indication",
                    "cos_id": 0.09,
                    "identity_status": "identity_mismatch",
                    "suspect_camera": "right",
                },
            }
        )
        assert dlg._compare_result is None
        assert dlg.btn_open_orig.isEnabled()
        assert dlg.btn_open_fake.isEnabled()
        assert dlg.btn_save_plate.isEnabled()
        assert "0,780" in dlg.lbl_delta.text() and "0,090" in dlg.lbl_delta.text()
        dlg._accept_fake()
        assert dlg.selected_path == fake_dual
    finally:
        dlg.close()


def test_video_deepfake_dialog_donor_engine_and_plate_preview(tmp_path: Path) -> None:
    """VideoDeepfakeDialog chọn donor/engine, hiện ảnh plate và cho phép click bảng."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from imageguard.forensics.video import FrameScanResult
    from imageguard.ui.widgets.video_deepfake_dialog import VideoDeepfakeDialog

    _app = QApplication.instance() or QApplication([])
    dlg = VideoDeepfakeDialog(load_thresholds())
    try:
        assert dlg.cmb_donor is not None
        assert dlg.btn_pick_donor is not None
        assert dlg.cmb_control_engine.findData("neural:identity") >= 0
        assert dlg.cmb_control_engine.findData("neural:reconstruction") >= 0
        assert dlg.cmb_control_engine.findData("poisson:identity") >= 0

        # Kiểm tra _on_control_done hiện plate PNG và tóm tắt Face-Fit
        plate_path = tmp_path / "control_plate.png"
        plate_img = np.full((300, 600, 3), 80, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", plate_img)
        assert ok
        plate_path.write_bytes(buf.tobytes())

        payload = {
            "out_dir": str(tmp_path),
            "engine": "neural:inswapper",
            "evidence_files": {"plate": plate_path.name, "markdown": "ctrl.md"},
            "face_fit": {"cos_src": 0.742, "cos_tgt": 0.081, "ssim": 0.935},
            "legs": [
                {
                    "label": "goc",
                    "video_name": "orig.mp4",
                    "sampled_frames": 4,
                    "suspicious_frames": 0,
                    "suspicious_ratio": 0.0,
                    "overall": "no_indication",
                    "mean_scores": {"deepfake_physics": 0.02},
                    "warning_timestamps_s": [],
                },
                {
                    "label": "deepfake",
                    "video_name": "fake.mkv",
                    "sampled_frames": 4,
                    "suspicious_frames": 4,
                    "suspicious_ratio": 1.0,
                    "overall": "suspicious_indication",
                    "mean_scores": {"deepfake_physics": 0.96},
                    "warning_timestamps_s": [0.0, 0.5],
                },
            ],
        }
        dlg._on_control_done(payload)
        assert "0.742" in dlg.lbl_summary.text() or "0,742" in dlg.lbl_summary.text()
        assert dlg.lbl_preview.pixmap() is not None
        assert not dlg.lbl_preview.pixmap().isNull()

        # Kiểm tra click hàng trên bảng mở lại khung đã lưu bộ đệm
        dlg.table.setRowCount(0)
        fr = FrameScanResult(
            frame_index=5,
            timestamp_s=0.4,
            frame_sha256="b" * 64,
            width=320,
            height=240,
            face_count=1,
            face_boxes=[(40, 30, 80, 90)],
            outcomes=[],
            warnings=["deepfake_physics: điểm 0,95 — dấu hiệu nghi vấn"],
            verdict=Verdict.SUSPICIOUS_INDICATION,
        )
        dlg._on_frame_done(fr, np.full((240, 320, 3), 90, dtype=np.uint8))
        dlg._on_row_selected(0, 0)
        assert "5" in dlg.lbl_status.text()
    finally:
        dlg.close()


def test_hyperswap_and_arcface_work_without_inswapper_file(
    monkeypatch, tmp_path: Path
) -> None:
    """Thiếu inswapper_128.onnx không được làm crash NeuralFaceSwapper('hyperswap')."""
    from imageguard.evaluation import neural_swap as ns

    if ns.neural_swap_error("hyperswap") is not None:
        pytest.skip("Thiếu model HyperSwap-256 hoặc ArcFace")

    missing = tmp_path / "missing_inswapper.onnx"
    monkeypatch.setattr(ns, "INSWAPPER_PATH", missing)
    monkeypatch.setattr(ns, "INSWAPPER_FUSION_PATH", missing)
    monkeypatch.setattr(ns, "_swap_session", None)
    monkeypatch.setattr(ns, "_arc_session", None)

    assert ns.neural_swap_error("hyperswap") is None
    swapper = ns.NeuralFaceSwapper(model="hyperswap")
    assert swapper.model == "hyperswap"


def test_glasses_rim_excludes_geometric_eyes_when_bisenet_eye_classes_zero() -> None:
    """Dù BiSeNet trả 0 pixel cho lớp 4/5 (bị lớp 6 che), mắt vẫn bị loại hoàn toàn."""
    from imageguard.evaluation import neural_swap as ns

    cls = np.zeros((512, 512), dtype=np.uint8)
    # Vẽ 2 tròng kính lớn bằng lớp 6 (eye_g), lớp 4/5 = 0 hoàn toàn
    le = ns.ARC128_DST[0] * 4.0
    re = ns.ARC128_DST[1] * 4.0
    for c in (le, re):
        cv2.rectangle(
            cls,
            (int(c[0] - 58), int(c[1] - 42)),
            (int(c[0] + 58), int(c[1] + 42)),
            6,
            -1,
        )
    # Vẽ đồng tử tối đen ngay tâm hai mắt trên crop BGR
    crop = np.full((512, 512, 3), 185, dtype=np.uint8)
    for c in (le, re):
        cv2.circle(crop, (int(c[0]), int(c[1])), 18, (15, 15, 15), -1)

    rim = ns._extract_glasses_rim_512(cls, crop, 512)
    assert rim is not None
    # Tại tâm hai đồng tử: mặt nạ gọng kính phải = 0 (không đè mắt người đích)
    for c in (le, re):
        assert float(rim[int(c[1]), int(c[0])]) == 0.0
    # Tại vành ngoài của kính: mặt nạ gọng kính phải > 0.5
    assert float(rim[int(le[1] - 40), int(le[0])]) > 0.5


def test_video_control_aborts_when_cancelled_mid_synthesis(
    monkeypatch, tmp_path: Path
) -> None:
    """Hủy giữa lúc ghép video phải dừng hẳn, không ghi evidence pack dở dang."""
    from imageguard.evaluation import video_deepfake_demo as vd

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    cancel_ev = threading.Event()

    from types import SimpleNamespace

    fake_leg = SimpleNamespace(
        label="goc",
        video_name="clip.mp4",
        video_sha256="0" * 64,
        overall="no_indication",
        sampled_frames=4,
        suspicious_frames=0,
        suspicious_ratio=0.0,
        mean_scores={"deepfake": 0.1},
        max_scores={"deepfake": 0.1},
        warning_timestamps=[],
        scan=None,
    )
    fake_scan = SimpleNamespace(methods=["deepfake"])

    monkeypatch.setattr(
        vd, "_scan_control_leg", lambda *_a, **_k: (fake_scan, fake_leg)
    )

    def _cancelled_synth(*_a, **_k):
        cancel_ev.set()
        return {
            "frames_total": 10,
            "frames_with_face": 1,
            "frames_swapped": 1,
            "sample_orig": np.zeros((64, 64, 3), dtype=np.uint8),
            "sample_swapped": np.zeros((64, 64, 3), dtype=np.uint8),
            "sample_meta": {},
            "cancelled": True,
            "video_out": str(out_dir / "clip_deepfake.mp4"),
        }

    monkeypatch.setattr(vd, "synthesize_face_swap_video", _cancelled_synth)

    with pytest.raises(ValueError, match="huỷ"):
        vd.run_video_deepfake_control(
            vid,
            out_dir,
            source_bgr=np.zeros((64, 64, 3), dtype=np.uint8),
            cancel=cancel_ev,
        )
    assert not (out_dir / "clip_control.json").exists()
    assert not (out_dir / "clip_control.md").exists()


def test_multicam_plate_renders_vietnamese_and_pose_sync() -> None:
    """render_multicam_verification_plate dựng plate đầy đủ với pose_sync."""
    from imageguard.forensics.ml.multi_camera_forensics import (
        render_multicam_verification_plate,
    )

    left = np.full((240, 320, 3), 110, dtype=np.uint8)
    right = np.full((240, 320, 3), 130, dtype=np.uint8)
    analysis = {
        "verdict": Verdict.SUSPICIOUS_INDICATION,
        "cos_id": 0.112,
        "suspect_camera": "right",
        "left": {
            "label": "Camera 0 (Thật)",
            "bbox": [60, 40, 120, 140],
            "physics_score": 0.02,
            "physics_verdict": "no_indication",
            "ml_score": 0.08,
            "ml_verdict": "no_indication",
        },
        "right": {
            "label": "Camera 1 (Deepfake)",
            "bbox": [60, 40, 120, 140],
            "physics_score": 0.96,
            "physics_verdict": "suspicious_indication",
            "ml_score": 0.25,
            "ml_verdict": "no_indication",
        },
        "pose_sync": {"ear_diff": 0.021, "mar_diff": 0.045},
    }
    plate = render_multicam_verification_plate(left, right, analysis)
    assert plate.dtype == np.uint8 and plate.ndim == 3
    assert plate.shape[0] > 480 and plate.shape[1] > 900


def test_multicam_vietnamese_suspect_labels_in_ui_and_card(tmp_path: Path) -> None:
    """Hiển thị nhãn tiếng Việt cho suspect_camera & identity_status trên UI/card."""
    from imageguard.forensics.ml.multi_camera_forensics import (
        format_suspect_camera_vi,
    )

    assert format_suspect_camera_vi("none") == "Không có"
    assert format_suspect_camera_vi("undetermined") == "Chưa phân tách rõ"
    assert format_suspect_camera_vi("left") == "Camera trái"
    assert format_suspect_camera_vi("right") == "Camera phải"
    assert (
        format_suspect_camera_vi("right", right_label="Camera 1 (Deepfake)")
        == "Camera 1 (Deepfake)"
    )
    assert format_suspect_camera_vi(None) == "Không có"

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLabel

    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog
    from imageguard.ui.widgets.verdict_panel import MethodCard

    _app = QApplication.instance() or QApplication([])
    mc_card = MethodCard(
        AlgorithmResult(
            method=MethodName.DEEPFAKE_MULTICAM,
            verdict=Verdict.SUSPICIOUS_INDICATION,
            score=0.91,
            score_definition="Đối chứng chéo 2 camera",
            evidence={
                "cos_id": 0.08,
                "identity_status": "identity_mismatch",
                "suspect_camera": "right",
                "left": {"label": "Camera 0", "physics_score": 0.01, "ml_score": 0.04},
                "right": {
                    "label": "Camera 1 (USB)",
                    "physics_score": 0.94,
                    "ml_score": 0.21,
                },
            },
        )
    )
    mc_txt = "\n".join(lbl.text() for lbl in mc_card.findChildren(QLabel))
    assert "Luồng nghi vấn: Camera 1 (USB)" in mc_txt
    assert "Luồng nghi vấn: right" not in mc_txt

    analysis_svc, _ = build_services(
        db_path=tmp_path / "mc.db", artifacts_root=tmp_path / "a"
    )
    dlg = LiveDemoStudioDialog(analysis_svc, out_dir=tmp_path, parent=None)
    try:
        dlg._render_cross_camera_control(
            {
                "out_dir": str(tmp_path),
                "real_pair": {
                    "verdict": "no_indication",
                    "cos_id": 0.81,
                    "identity_status": "identity_matched",
                    "suspect_camera": "none",
                },
                "fake_pair": {
                    "verdict": "suspicious_indication",
                    "cos_id": 0.05,
                    "identity_status": "identity_mismatch",
                    "suspect_camera": "right",
                    "right": {"label": "Camera 1 (Deepfake)"},
                },
            }
        )
        assert "Không có" in dlg.lbl_orig_scores.text()
        assert "Khớp danh tính" in dlg.lbl_orig_scores.text()
        assert "Camera 1 (Deepfake)" in dlg.lbl_fake_scores.text()
        assert "Camera 1 (Deepfake)" in dlg.lbl_delta.text()
        assert "Luồng nghi vấn: right" not in dlg.lbl_fake_scores.text()
        assert "<b>right</b>" not in dlg.lbl_delta.text()

        dual_png = tmp_path / "dual.png"
        ok, buf = cv2.imencode(".png", np.full((120, 240, 3), 100, dtype=np.uint8))
        assert ok
        dual_png.write_bytes(buf.tobytes())
        dlg._apply_dual_worker_result(
            {
                "path": dual_png,
                "bgr": np.full((120, 240, 3), 100, dtype=np.uint8),
                "diag": "ok",
                "multicam": {
                    "verdict": Verdict.INCONCLUSIVE,
                    "cos_id": 0.42,
                    "suspect_camera": "undetermined",
                    "left": {
                        "label": "Cam 0",
                        "physics_verdict": "no_indication",
                        "physics_score": 0.05,
                        "ml_score": 0.1,
                    },
                    "right": {
                        "label": "Cam 1",
                        "physics_verdict": "no_indication",
                        "physics_score": 0.06,
                        "ml_score": 0.1,
                    },
                },
            }
        )
        assert "Chưa phân tách rõ" in dlg.lbl_delta.text()
        assert "undetermined" not in dlg.lbl_delta.text()
    finally:
        dlg.close()


def test_video_control_plate_vietnamese_verdicts_and_synth_cap(
    monkeypatch, tmp_path: Path
) -> None:
    """Plate video dùng nhãn verdict tiếng Việt và cắt đúng số khung tổng hợp."""
    from types import SimpleNamespace

    from imageguard.evaluation import video_deepfake_demo as vd

    captured: dict[str, list[str]] = {}

    def _spy_plate(_orig, _sw, orig_lines, fake_lines, **_kw):
        captured["orig"] = list(orig_lines)
        captured["fake"] = list(fake_lines)
        return np.full((120, 240, 3), 200, dtype=np.uint8)

    monkeypatch.setattr(vd, "render_before_after_comparison_plate", _spy_plate)
    dummy_img = np.full((120, 160, 3), 90, dtype=np.uint8)
    clean_leg = vd.ControlLeg(
        label="goc",
        video_name="clip.mp4",
        video_sha256="0" * 64,
        overall="no_indication",
        sampled_frames=4,
        suspicious_frames=0,
        suspicious_ratio=0.0,
        mean_scores={"deepfake_physics": 0.01},
        max_scores={"deepfake_physics": 0.02},
    )
    fake_leg = vd.ControlLeg(
        label="deepfake",
        video_name="clip_deepfake.mkv",
        video_sha256="1" * 64,
        overall="suspicious_indication",
        sampled_frames=4,
        suspicious_frames=4,
        suspicious_ratio=1.0,
        mean_scores={"deepfake_physics": 0.94},
        max_scores={"deepfake_physics": 0.96},
    )
    synth = {
        "frames_total": 3,
        "frames_with_face": 3,
        "frames_swapped": 3,
        "source_frames_est": 8,
        "max_synth_frames": 3,
        "truncated": True,
        "sample_orig": dummy_img,
        "sample_swapped": dummy_img,
    }
    payload = {
        "created_at": "2026-12-03T00:00:00+00:00",
        "video_name": "clip.mp4",
        "video_bytes": 123,
        "engine": "neural",
        "swap_goal": "identity",
        "boost": 1,
        "enhance": False,
        "methods": ["deepfake_physics"],
        "max_frames": 4,
    }
    vd._write_video_control_artifacts(
        tmp_path,
        tmp_path / "clip.mp4",
        tmp_path / "clip_deepfake.mkv",
        SimpleNamespace(methods=["deepfake_physics"]),
        [clean_leg, fake_leg],
        synth,
        payload,
    )
    assert "Không thấy dấu hiệu" in captured["orig"][0]
    assert "Có dấu hiệu nghi vấn" in captured["fake"][0]
    assert "no_indication" not in captured["orig"][0]
    assert "suspicious_indication" not in captured["fake"][0]

    # Tạo clip 8 khung thực sự để kiểm chứng probe_video_metadata & max_synth_frames=3
    clip_in = tmp_path / "eight.avi"
    wr = cv2.VideoWriter(
        str(clip_in), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (160, 120)
    )
    assert wr.isOpened()
    for i in range(8):
        wr.write(np.full((120, 160, 3), 40 + i * 10, dtype=np.uint8))
    wr.release()

    meta = vd.probe_video_metadata(clip_in)
    assert meta["opened"] is True
    assert meta["frame_count"] == 8
    assert meta["width"] == 160 and meta["height"] == 120

    miss_meta = vd.probe_video_metadata(tmp_path / "missing.mp4")
    assert miss_meta["opened"] is False and miss_meta["frame_count"] == 0

    eff_cap, sec_cap = vd.estimate_video_control_seconds(
        300, engine="neural", max_synth_frames=36, max_scan_frames=16
    )
    eff_full, sec_full = vd.estimate_video_control_seconds(
        300, engine="neural", max_synth_frames=None, max_scan_frames=16
    )
    assert eff_cap == 36 and eff_full == 300 and sec_full > sec_cap * 5

    monkeypatch.setattr(vd, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        vd, "_init_video_swap_engine", lambda *_a, **_k: (None, None, None, "prep", 1)
    )
    monkeypatch.setattr(
        vd,
        "synthesize_face_swap_prepared",
        lambda frame, *_a, **_k: (frame.copy(), {"mask_area_frac": 0.1}),
    )
    clip_out = tmp_path / "capped.avi"
    res = vd.synthesize_face_swap_video(
        clip_in, clip_out, dummy_img, max_synth_frames=3
    )
    assert res["frames_total"] == 3
    assert res["frames_swapped"] == 3
    assert res["truncated"] is True
    assert res["max_synth_frames"] == 3
    assert vd.probe_video_metadata(res["video_out"])["frame_count"] == 3


def test_comparison_plate_adapts_16_9_aspect_without_letterbox() -> None:
    """Khung 16:9 HD không bị viền đen trên/dưới thừa và xử lý an toàn mọi tỉ lệ."""
    fill_bgr = (180, 210, 195)
    hd_orig = np.full((720, 1280, 3), fill_bgr, dtype=np.uint8)
    hd_fake = np.full((720, 1280, 3), (170, 190, 220), dtype=np.uint8)

    plate_rich = render_before_after_comparison_plate(
        hd_orig,
        hd_fake,
        ["Gốc: sạch"],
        ["Deepfake: nghi vấn"],
        fit_metrics={"cos_src": 0.76, "cos_tgt": 0.06, "ssim": 0.98},
    )
    # 3-panel 16:9 dùng panel_w=480, panel_h=270 (khít 16:9, không letterbox)
    assert plate_rich.shape[1] == 22 * 4 + 480 * 3
    top_panel_px = plate_rich[70 + 11 + 2, 22 + 240]
    bot_panel_px = plate_rich[70 + 11 + 267, 22 + 240]
    assert abs(int(top_panel_px[1]) - fill_bgr[1]) <= 3
    assert abs(int(bot_panel_px[1]) - fill_bgr[1]) <= 3

    plate_2 = render_before_after_comparison_plate(
        hd_orig, hd_fake, ["Gốc"], ["Deepfake"]
    )
    assert plate_2.shape[1] == 22 * 3 + 580 * 2

    # Biên cực trị (dọc 1:2 & toàn cảnh 6:1) vẫn dựng ổn định trong biên an toàn
    for shape in ((600, 300, 3), (200, 1200, 3), (400, 400, 3)):
        img = np.full(shape, 120, dtype=np.uint8)
        out = render_before_after_comparison_plate(img, img, ["A"], ["B"])
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[0] > 350


def test_sample_dialog_async_worker_busy_cancel_and_error(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """SampleGeneratorDialog chạy Face-Swap trên nền, hủy hợp tác & báo lỗi gọn."""
    pytest.importorskip("PySide6")
    from imageguard.ui.widgets import sample_dialog as sd

    started = threading.Event()
    release = threading.Event()
    fake_t = tmp_path / "t.png"
    fake_s = tmp_path / "s.png"
    fake_t.write_bytes(b"png")
    fake_s.write_bytes(b"png")

    def _blocking_synth(_t, _s, out_dir, _bm, _mp, cancel):
        started.set()
        release.wait(timeout=5.0)
        if cancel.is_set():
            return None
        out = out_dir / "should_not_appear.png"
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(sd, "_run_faceswap_synthesis", _blocking_synth)
    dlg = sd.SampleGeneratorDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.rad_faceswap.setChecked(True)
    dlg.txt_fs_target.setText(str(fake_t))
    dlg.txt_fs_source.setText(str(fake_s))

    dlg.create_now()
    assert started.wait(timeout=5.0)
    assert not dlg.btn_create.isEnabled()
    assert dlg.btn_cancel.isEnabled()
    assert dlg.progress_bar.isVisible()

    # Hủy hợp tác giữa chừng — không chấp nhận hộp thoại, không để lại file mồ côi
    dlg.reject()
    release.set()
    dlg._pool.waitForDone(5000)
    assert dlg.generated_path is None
    assert not (tmp_path / "should_not_appear.png").exists()

    # Kiểm chứng nhánh lỗi khôi phục nút và hiển thị lbl_err
    def _failing_synth(*_a, **_k):
        raise ValueError("Không tìm thấy khuôn mặt trên ảnh đích.")

    monkeypatch.setattr(sd, "_run_faceswap_synthesis", _failing_synth)
    dlg2 = sd.SampleGeneratorDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg2)
    dlg2.show()
    dlg2.rad_faceswap.setChecked(True)
    dlg2.txt_fs_target.setText(str(fake_t))
    dlg2.txt_fs_source.setText(str(fake_s))
    dlg2.create_now()
    qtbot.waitUntil(
        lambda: dlg2._worker is None and dlg2.lbl_err.isVisible(),
        timeout=5000,
    )
    assert dlg2.btn_create.isEnabled()
    assert "khuôn mặt" in dlg2.lbl_err.text()
    assert dlg2.generated_path is None


def test_video_dialog_duration_guard_and_vietnamese_control_table(
    monkeypatch, tmp_path: Path
) -> None:
    """VideoDeepfakeDialog ước lượng thời lượng clip dài và dùng nhãn tiếng Việt."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from imageguard.evaluation import video_deepfake_demo as vd
    from imageguard.ui.widgets.video_deepfake_dialog import VideoDeepfakeDialog

    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        vd,
        "probe_video_metadata",
        lambda _p: {
            "opened": True,
            "frame_count": 300,
            "fps": 30.0,
            "width": 1280,
            "height": 720,
            "duration_s": 10.0,
        },
    )
    dlg = VideoDeepfakeDialog(load_thresholds())
    try:
        assert dlg.spin_synth_frames.value() == 36
        assert dlg.spin_synth_frames.specialValueText() == "Toàn bộ clip"
        dlg.cmb_control_engine.setCurrentIndex(0)  # neural:identity
        dlg._load_video_metadata(tmp_path / "long_clip.mp4")
        assert "300 khung" in dlg.lbl_file.text()
        assert "36/300" in dlg.lbl_clip_estimate.text()
        assert "Cảnh báo thời lượng" not in dlg.lbl_clip_estimate.text()
        assert dlg.lbl_clip_estimate.isHidden()

        # Tắt giới hạn (0 = toàn bộ 300 khung) → bật cảnh báo thời lượng CPU
        dlg.spin_synth_frames.setValue(0)
        assert "Cảnh báo thời lượng" in dlg.lbl_clip_estimate.text()
        assert "phút" in dlg.lbl_clip_estimate.text()
        assert not dlg.lbl_clip_estimate.isHidden()
        dlg.spin_synth_frames.setValue(36)
        assert dlg.lbl_clip_estimate.isHidden()

        # Kiểm tra bảng đối chứng dùng nhãn tiếng Việt ở cột 3
        dlg._on_control_done(
            {
                "out_dir": str(tmp_path),
                "evidence_files": {"plate": None, "markdown": "x.md"},
                "legs": [
                    {
                        "video_name": "a.mp4",
                        "overall": "no_indication",
                        "suspicious_frames": 0,
                        "sampled_frames": 4,
                        "suspicious_ratio": 0.0,
                        "mean_scores": {},
                        "warning_timestamps_s": [],
                    },
                    {
                        "video_name": "b.mkv",
                        "overall": "suspicious_indication",
                        "suspicious_frames": 4,
                        "sampled_frames": 4,
                        "suspicious_ratio": 1.0,
                        "mean_scores": {},
                        "warning_timestamps_s": [0.5],
                    },
                ],
            }
        )
        assert dlg.table.item(0, 3).text() == "Không thấy dấu hiệu"
        assert dlg.table.item(1, 3).text() == "Có dấu hiệu nghi vấn"
    finally:
        dlg.close()


def test_sample_dialog_handles_late_cancel_orphan_and_cv2_error(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """Hủy sát lúc ghi file phải xóa ảnh mồ côi; cv2.error không làm treo hộp thoại."""
    pytest.importorskip("PySide6")
    from imageguard.ui.widgets import sample_dialog as sd

    fake_t, fake_s = tmp_path / "t.png", tmp_path / "s.png"
    fake_t.write_bytes(b"png")
    fake_s.write_bytes(b"png")

    wrote = threading.Event()
    proceed = threading.Event()

    def _late_cancel_synth(_t, _s, out_dir, _bm, _mp, _cancel):
        out = out_dir / "orphan_late.png"
        out.write_bytes(b"pngdata")
        wrote.set()
        proceed.wait(timeout=5.0)
        return out

    monkeypatch.setattr(sd, "_run_faceswap_synthesis", _late_cancel_synth)
    dlg = sd.SampleGeneratorDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.rad_faceswap.setChecked(True)
    dlg.txt_fs_target.setText(str(fake_t))
    dlg.txt_fs_source.setText(str(fake_s))
    dlg.create_now()
    assert wrote.wait(timeout=5.0)
    dlg.reject()
    proceed.set()
    qtbot.waitUntil(lambda: dlg._worker is None, timeout=5000)
    assert not (tmp_path / "orphan_late.png").exists()

    def _cv2_boom(*_a, **_k):
        raise cv2.error("simulated opencv error")

    monkeypatch.setattr(sd, "_run_faceswap_synthesis", _cv2_boom)
    dlg2 = sd.SampleGeneratorDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg2)
    dlg2.show()
    dlg2.rad_faceswap.setChecked(True)
    dlg2.txt_fs_target.setText(str(fake_t))
    dlg2.txt_fs_source.setText(str(fake_s))
    dlg2.create_now()
    qtbot.waitUntil(
        lambda: dlg2._worker is None and dlg2.lbl_err.isVisible(),
        timeout=5000,
    )
    assert dlg2.btn_create.isEnabled()
    assert "simulated opencv error" in dlg2.lbl_err.text()


def test_video_dialog_cancel_resets_controls_and_handles_vfr_meta(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """Hủy quét/đối chứng video phải mở khóa toàn bộ nút; clip 0-header vẫn cảnh báo."""
    pytest.importorskip("PySide6")
    from imageguard.evaluation import video_deepfake_demo as vd
    from imageguard.forensics.video import VideoScanReport
    from imageguard.ui.widgets.video_deepfake_dialog import VideoDeepfakeDialog

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    dlg._video_path = tmp_path / "clip.mp4"

    started = threading.Event()

    def _cancellable_scan(_p, *, methods, **_kw):
        cancel = _kw.get("cancel")
        started.set()
        cancel.wait(timeout=5.0)
        return VideoScanReport(
            report_id="r-cancel",
            video_name="clip.mp4",
            video_bytes=10,
            width=160,
            height=120,
            fps=10.0,
            total_frames=10,
            duration_s=1.0,
            sampled_frames=0,
            methods=methods,
            frame_results=[],
            suspicious_frame_indices=[],
            face_coverage=0.0,
            cancelled=True,
            overall_screening=Verdict.INCONCLUSIVE,
            wall_ms=10,
        )

    monkeypatch.setattr(dlg._scanner, "scan", _cancellable_scan)
    dlg._run_scan()
    assert started.wait(timeout=5.0)
    dlg._cancel_scan()
    qtbot.waitUntil(lambda: dlg._worker is None, timeout=5000)
    assert dlg.btn_run.isEnabled()
    assert dlg.btn_control.isEnabled()
    assert not dlg.btn_cancel.isEnabled()
    assert "hủy sớm" in dlg.lbl_status.text()

    # Kiểm tra hủy _ControlWorker + khóa checkbox khi đang chạy + truyền cfg
    captured_cfg = {}
    started_ctrl = threading.Event()

    def _cancellable_ctrl(*_a, **kw):
        captured_cfg["cfg"] = kw.get("cfg")
        started_ctrl.set()
        kw["cancel"].wait(timeout=5.0)
        return {"legs": [], "evidence_files": {}}

    monkeypatch.setattr(vd, "run_video_deepfake_control", _cancellable_ctrl)
    monkeypatch.setattr(
        dlg, "_default_control_face", lambda: np.zeros((64, 64, 3), dtype=np.uint8)
    )
    dlg._run_control()
    assert started_ctrl.wait(timeout=5.0)
    assert all(not c.isEnabled() for c in dlg._method_checks.values())
    dlg._cancel_scan()
    qtbot.waitUntil(lambda: dlg._control_worker is None, timeout=5000)
    assert dlg.btn_control.isEnabled()
    assert not dlg.btn_cancel.isEnabled()
    assert captured_cfg["cfg"] is dlg._cfg

    # Video VFR không đọc được frame_count vẫn cảnh báo khi chọn Toàn bộ clip
    monkeypatch.setattr(
        vd,
        "probe_video_metadata",
        lambda _p: {
            "opened": True,
            "frame_count": 0,
            "fps": 0.0,
            "width": 1280,
            "height": 720,
            "duration_s": 0.0,
        },
    )
    dlg._load_video_metadata(tmp_path / "vfr.mkv")
    assert "36 khung đầu" in dlg.lbl_clip_estimate.text()
    assert dlg.lbl_clip_estimate.isHidden()
    dlg.spin_synth_frames.setValue(0)
    assert "Cảnh báo thời lượng" in dlg.lbl_clip_estimate.text()
    assert not dlg.lbl_clip_estimate.isHidden()


def test_video_stream_truncation_vfr_exact_and_cancelled(monkeypatch) -> None:
    """VFR (frame_count=0) cắt đúng truncated=True; exact/hủy cho truncated=False."""
    from imageguard.evaluation import video_deepfake_demo as vd

    class _FakeCap:
        def __init__(self, n_frames: int, reported: int) -> None:
            self._n, self._rep, self._i = n_frames, reported, 0

        def get(self, _prop: int) -> float:
            return float(self._rep)

        def read(self):
            if self._i >= self._n:
                return False, None
            self._i += 1
            return True, np.zeros((64, 64, 3), dtype=np.uint8)

        def grab(self) -> bool:
            if self._i >= self._n:
                return False
            self._i += 1
            return True

        def release(self) -> None:
            pass

    class _FakeWriter:
        def write(self, _f) -> None:
            pass

        def release(self) -> None:
            pass

    monkeypatch.setattr(
        vd, "_swap_single_video_frame", lambda fr, *_a, **_k: (fr, {"ok": True})
    )
    common = {
        "blend_mode": "poisson",
        "smooth_skin": True,
        "detect_max_side": 640,
        "enhance_realism": False,
        "boost": 1,
        "enhance": False,
        "progress_cb": None,
    }
    vfr_res = vd._swap_video_stream(
        _FakeCap(10, reported=0),
        _FakeWriter(),
        None,
        None,
        None,
        "p",
        max_synth_frames=3,
        cancel=None,
        **common,
    )
    assert vfr_res["frames_total"] == 3 and vfr_res["truncated"] is True

    exact_res = vd._swap_video_stream(
        _FakeCap(3, reported=3),
        _FakeWriter(),
        None,
        None,
        None,
        "p",
        max_synth_frames=3,
        cancel=None,
        **common,
    )
    assert exact_res["frames_total"] == 3 and exact_res["truncated"] is False

    ev_cancel = threading.Event()
    ev_cancel.set()
    can_res = vd._swap_video_stream(
        _FakeCap(50, reported=50),
        _FakeWriter(),
        None,
        None,
        None,
        "p",
        max_synth_frames=10,
        cancel=ev_cancel,
        **common,
    )
    assert can_res["cancelled"] is True and can_res["truncated"] is False


def test_video_control_cancel_removes_partial_fake_video(
    monkeypatch, tmp_path: Path
) -> None:
    """Hủy giữa lúc tổng hợp video phải xóa tệp video giả dở dang trên đĩa."""
    from types import SimpleNamespace

    from imageguard.evaluation import video_deepfake_demo as vd

    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"mp4")
    out_dir = tmp_path / "ev"
    out_dir.mkdir()
    partial_fake = out_dir / "v_deepfake.mp4"
    ev2 = threading.Event()
    fake_leg = SimpleNamespace(
        label="goc",
        video_name="v.mp4",
        video_sha256="0" * 64,
        overall="no_indication",
        sampled_frames=2,
        suspicious_frames=0,
        suspicious_ratio=0.0,
        mean_scores={"deepfake": 0.1},
        max_scores={"deepfake": 0.1},
        warning_timestamps=[],
        scan=None,
    )
    monkeypatch.setattr(
        vd,
        "_scan_control_leg",
        lambda *_a, **_k: (
            SimpleNamespace(methods=["deepfake"], cancelled=False),
            fake_leg,
        ),
    )

    def _partial_synth(*_a, **_k):
        partial_fake.write_bytes(b"partial")
        ev2.set()
        return {
            "frames_total": 2,
            "frames_with_face": 1,
            "frames_swapped": 1,
            "sample_orig": None,
            "sample_swapped": None,
            "sample_meta": None,
            "cancelled": True,
            "video_out": str(partial_fake),
        }

    monkeypatch.setattr(vd, "synthesize_face_swap_video", _partial_synth)
    with pytest.raises(ValueError, match="huỷ"):
        vd.run_video_deepfake_control(
            vid, out_dir, source_bgr=np.zeros((32, 32, 3), np.uint8), cancel=ev2
        )
    assert not partial_fake.exists()


def test_multicam_portrait_plate_clamping_and_card_without_arcface() -> None:
    """Plate dọc không chồng chữ; nhãn trống fallback; card hiện khi cos=None."""
    from imageguard.forensics.ml.multi_camera_forensics import (
        _paint_clamped_bbox,
        format_suspect_camera_vi,
        render_multicam_verification_plate,
    )

    assert format_suspect_camera_vi("left", left_label="   ") == "Camera trái"
    assert format_suspect_camera_vi("right", right_label="\t ") == "Camera phải"

    # Bbox tọa độ âm vẫn vẽ mask hợp lệ thay vì slice rỗng
    mask = np.zeros((100, 200), dtype=np.uint8)
    _paint_clamped_bbox(mask, [-10, -5, 40, 35], x_offset=0, x_max=100)
    assert int(np.count_nonzero(mask)) == 30 * 30

    p_l = np.full((640, 360, 3), 120, dtype=np.uint8)
    p_r = np.full((640, 360, 3), 135, dtype=np.uint8)
    analysis = {
        "verdict": Verdict.SUSPICIOUS_INDICATION,
        "cos_id": 0.05,
        "suspect_camera": "right",
        "left": {
            "label": "Camera 0 — Webcam Laptop Tích Hợp (Thật)",
            "bbox": [40, 80, 140, 180],
            "physics_score": 0.01,
            "physics_verdict": "no_indication",
            "ml_score": 0.05,
            "ml_verdict": "no_indication",
        },
        "right": {
            "label": "Camera 1 — USB FHD Ngoài Có Chữ Rất Dài (Deepfake)",
            "bbox": [40, 80, 140, 180],
            "physics_score": 0.96,
            "physics_verdict": "suspicious_indication",
            "ml_score": 0.25,
            "ml_verdict": "no_indication",
        },
        "pose_sync": {"ear_diff": 0.02, "mar_diff": 0.04},
    }
    plate = render_multicam_verification_plate(p_l, p_r, analysis)
    assert plate.shape[1] >= 938 and plate.shape[0] == 68 + 360 + 152

    # fit_metrics rỗng nội dung không tạo dải thừa 38px trên comparison plate
    hd = np.full((720, 1280, 3), 120, dtype=np.uint8)
    p_empty_fit = render_before_after_comparison_plate(
        hd, hd, ["A"], ["B"], fit_metrics={"unrelated": True}
    )
    p_with_fit = render_before_after_comparison_plate(
        hd, hd, ["A"], ["B"], fit_metrics={"cos_src": 0.76}
    )
    assert p_with_fit.shape[0] - p_empty_fit.shape[0] == 38

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QLabel

    from imageguard.ui.widgets.verdict_panel import MethodCard

    _app = QApplication.instance() or QApplication([])
    mc_card = MethodCard(
        AlgorithmResult(
            method=MethodName.DEEPFAKE_MULTICAM,
            verdict=Verdict.SUSPICIOUS_INDICATION,
            score=0.88,
            score_definition="Đối chứng chéo 2 camera",
            evidence={
                "cos_id": None,
                "identity_status": "single_sensor_flag",
                "suspect_camera": "right",
                "left": {"label": "Cam 0", "physics_score": 0.02, "ml_score": 0.05},
                "right": {"label": "Cam 1", "physics_score": 0.88, "ml_score": 0.15},
            },
        )
    )
    mc_txt = "\n".join(lbl.text() for lbl in mc_card.findChildren(QLabel))
    assert "Cảnh báo đơn cảm biến" in mc_txt
    assert "Luồng nghi vấn: Cam 1" in mc_txt
