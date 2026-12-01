"""Kiểm tra sẵn sàng phần cứng Camera USB/Webcam, trọng số ONNX và chạy thử đối chứng khép kín."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from imageguard.core.paths import model_root
from imageguard.evaluation.face_swap_demo import (
    list_demo_source_faces,
    synthesize_face_swap_file,
)
from imageguard.forensics.ml import (
    deepfake_genconvit,
    deepfake_screen_coc,
    face_detect,
)
from imageguard.ingest.camera import (
    capture_device_frame,
    probe_camera_details,
)
from imageguard.services.analysis_service import AnalysisRequest
from imageguard.ui.app import build_services
from imageguard.ui.widgets.camera_utils import (
    format_camera_label,
    friendly_camera_names,
)


def _print_row(status: str, item: str, detail: str) -> None:
    print(f"[{status:<4}] {item:<34} | {detail}")


def _check_environment_and_models() -> bool:
    ok_all = True
    try:
        import cv2
        import numpy
        import onnxruntime
        import PySide6

        _print_row(
            "PASS",
            "Thư viện cốt lõi",
            f"Python {sys.version.split()[0]}, OpenCV {cv2.__version__}, "
            f"NumPy {numpy.__version__}, ORT {onnxruntime.__version__}, PySide6 {PySide6.__version__}",
        )
    except Exception as exc:  # noqa: BLE001
        _print_row("FAIL", "Thư viện cốt lõi", f"{type(exc).__name__}: {exc}")
        return False

    yunet_err = face_detect.yunet_integrity_error()
    _print_row(
        "PASS" if yunet_err is None else "FAIL",
        "YuNet Face Detector (ONNX)",
        "Hợp lệ (SHA-256 khớp)" if yunet_err is None else f"Lỗi: {yunet_err}",
    )
    if yunet_err is not None:
        ok_all = False

    g_err = deepfake_genconvit.model_integrity_error()
    _print_row(
        "PASS" if g_err is None else "WARN",
        "GenConViT-ED (deepfake_ml)",
        "Hợp lệ (SHA-256 khớp)" if g_err is None else f"Cảnh báo: {g_err}",
    )

    c_err = deepfake_screen_coc.model_integrity_error()
    _print_row(
        "PASS" if c_err is None else "WARN",
        "CoC Xception (deepfake_screen)",
        "Hợp lệ (SHA-256 khớp)" if c_err is None else f"Cảnh báo: {c_err}",
    )

    naf = model_root() / "models" / "deblurring_nafnet_2025may.onnx"
    _print_row(
        "PASS" if naf.is_file() else "WARN",
        "NAFNet Deblurring (ONNX)",
        f"Sẵn sàng ({naf.stat().st_size:,} B)" if naf.is_file() else "Không tìm thấy tệp tùy chọn",
    )
    return ok_all


def _check_cameras() -> list[int]:
    names = friendly_camera_names()
    details = probe_camera_details(max_index=4, warmup_frames=4)
    usable: list[int] = []
    for info in details:
        if not info.opened:
            continue
        label = format_camera_label(info.index, names)
        if info.has_signal:
            usable.append(info.index)
            status = "WARN" if info.warning else "PASS"
            detail = (
                f"{info.width}×{info.height} · Luma={info.mean_luma:.1f} · "
                f"Clip={info.clip_high_pct:.1f}% · Sharp={info.sharpness:.0f}"
                + (f" · {info.warning}" if info.warning else "")
            )
        else:
            status = "WARN"
            detail = f"{info.warning or 'Chưa có khung hình sáng (màn hình đen)'}"
        _print_row(status, label, detail)
    if not usable:
        _print_row("WARN", "Camera phần cứng", "Chưa phát hiện khung hình sáng từ camera (0..3)")
    return usable


def _run_smoke_live(camera_index: int) -> bool:
    donors = list_demo_source_faces()
    if not donors:
        _print_row("FAIL", "Nguồn mặt Face-Swap", "Không tìm thấy ảnh khuôn mặt mẫu trong data/")
        return False
    donor_label, donor_path = donors[0]
    _print_row("PASS", "Nguồn mặt Face-Swap", f"{donor_label} ({donor_path.name})")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        try:
            orig_path = capture_device_frame(camera_index, out_dir=tmp_dir, warmup_frames=4)
            fake_path, meta = synthesize_face_swap_file(
                orig_path,
                donor_path,
                tmp_dir,
                blend_mode="poisson",
                smooth_skin=True,
            )
        except Exception as exc:  # noqa: BLE001
            _print_row(
                "WARN",
                f"Smoke-live camera {camera_index}",
                f"Chưa tổng hợp được ({exc}). Đưa mặt vào chính diện khung hình rồi thử lại.",
            )
            return False
        svc, _hist = build_services(
            db_path=tmp_dir / "preflight.db",
            artifacts_root=tmp_dir / "art",
        )
        methods = ["deepfake", "deepfake_ml", "deepfake_screen", "deepfake_ensemble"]
        try:
            rep_orig = svc.analyze(AnalysisRequest(path=orig_path, methods=methods))
            rep_fake = svc.analyze(AnalysisRequest(path=fake_path, methods=methods))
        finally:
            sf = getattr(getattr(svc, "analyses", None), "_sf", None)
            bind = getattr(sf, "kw", {}).get("bind") if sf is not None else None
            if bind is not None:
                bind.dispose()

    def _scores(rep) -> dict[str, str]:
        if hasattr(rep, "code") and hasattr(rep, "message"):
            return {"error": f"{rep.code.value}: {rep.message}"}
        out: dict[str, str] = {"overall": rep.overall_verdict.value}
        for m in rep.methods:
            out[m.method.value] = "null" if m.score is None else f"{m.score:.4f}"
        return out

    print("\n--- KẾT QUẢ SMOKE TEST KHÉP KÍN TRÊN CAMERA THẬT ---")
    print(f"Camera index={camera_index} | mask_area_frac={meta['mask_area_frac']:.5f}")
    print("  1. Ảnh gốc :", _scores(rep_orig))
    print("  2. FaceSwap:", _scores(rep_fake))
    return hasattr(rep_orig, "overall_verdict") and hasattr(rep_fake, "overall_verdict")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-live",
        action="store_true",
        help="Chụp 1 khung camera thật, gắn Face-Swap và chạy đối chứng Deepfake",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Chỉ số camera dùng cho --smoke-live (mặc định: 0)",
    )
    args = parser.parse_args()

    print("=== IMAGEGUARD FORENSICS — DEMO PREFLIGHT CHECK ===")
    ok_env = _check_environment_and_models()
    _check_cameras()
    donors = list_demo_source_faces()
    _print_row(
        "PASS" if donors else "WARN",
        "Kho mặt mẫu Deepfake",
        f"Tìm thấy {len(donors)} khuôn mặt mẫu" if donors else "Chưa có tệp mẫu",
    )
    if args.smoke_live:
        ok_live = _run_smoke_live(int(args.camera))
        return 0 if (ok_env and ok_live) else 1
    return 0 if ok_env else 1


if __name__ == "__main__":
    raise SystemExit(main())
