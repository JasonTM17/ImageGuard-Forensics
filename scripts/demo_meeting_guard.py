"""Sinh bằng chứng ứng dụng "Giám sát họp trực tuyến" trên ảnh màn hình & camera.

Kịch bản: một người tham gia cuộc họp bật camera với khuôn mặt đã bị tráo
(face-swap). Ứng dụng desktop của phía bên kia chụp màn hình cuộc họp (hoặc
đọc camera trực tiếp) theo chu kỳ và cảnh báo dấu hiệu Deepfake.

Script này tái lập đúng đường ống đó mà không cần họp thật:
  1. Ghép ảnh gốc/ảnh tráo mặt vào một khung họp trực tuyến mô phỏng
     (thanh tiêu đề, ô người tham gia, tên, thanh công cụ).
  2. Chấm từng khung bằng ``FrameAnalyzer`` — cùng engine với GUI/CLI.
  3. Xuất PNG đối chứng + JSON/Markdown bằng chứng; kiểm tra tiêu chí:
     ảnh gốc KHÔNG bị cảnh báo, ảnh tráo mặt PHẢI bị cảnh báo.
  4. Tùy chọn ghép clip Deepfake có sẵn thành video "người tham gia" để dùng
     với virtual camera khi trình diễn thật.

Chạy (CPU, ~40–60 giây do Effort CLIP ViT-L/14):
    .\\.venv\\Scripts\\python.exe scripts\\demo_meeting_guard.py
    .\\.venv\\Scripts\\python.exe scripts\\demo_meeting_guard.py --methods deepfake_physics
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard import __version__
from imageguard.core.config import load_thresholds
from imageguard.core.enums import Verdict
from imageguard.core.paths import data_root
from imageguard.forensics.video import FrameAnalyzer

_CANVAS_W, _CANVAS_H = 1280, 720
_DEFAULT_REAL = data_root() / "camera_demo_adr054_p15" / "dev1_orig_f00.png"
_DEFAULT_FAKE = data_root() / "camera_demo_adr054_p15" / "dev1_fake_f00.png"
_DEFAULT_FAKE_VIDEO = data_root() / "video_demo" / "webcam_face_deepfake.mp4"


def _fit(img: np.ndarray, width: int, height: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    scale = max(width / iw, height / ih)
    nw, nh = round(iw * scale), round(ih * scale)
    big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    return big[y0 : y0 + height, x0 : x0 + width]


def compose_meeting(face_img: np.ndarray, participant: str) -> np.ndarray:
    """Ghép ảnh người tham gia vào khung họp 1280×720 mô phỏng."""
    canvas = np.full((_CANVAS_H, _CANVAS_W, 3), 28, np.uint8)
    cv2.rectangle(canvas, (0, 0), (_CANVAS_W, 52), (41, 37, 36), -1)
    cv2.putText(
        canvas,
        "Online meeting - 3 participants",
        (20, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )
    cv2.circle(canvas, (_CANVAS_W - 300, 26), 8, (60, 60, 220), -1)
    cv2.putText(
        canvas,
        "REC",
        (_CANVAS_W - 284, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (60, 60, 220),
        2,
        cv2.LINE_AA,
    )
    x, y, w, h = 24, 72, 820, 600
    canvas[y : y + h, x : x + w] = _fit(face_img, w, h)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (70, 70, 70), 2)
    cv2.rectangle(canvas, (x + 16, y + h - 46), (x + 300, y + h - 12), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        participant,
        (x + 28, y + h - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    for i, name in enumerate(("Participant 2", "Participant 3")):
        sx, sy, sw, sh = 868, 72 + i * 306, 388, 294
        canvas[sy : sy + sh, sx : sx + sw] = (52, 46, 44)
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (70, 70, 70), 2)
        cv2.circle(canvas, (sx + sw // 2, sy + sh // 2 - 20), 54, (90, 90, 90), -1)
        cv2.rectangle(
            canvas, (sx + 16, sy + sh - 44), (sx + 280, sy + sh - 12), (20, 20, 20), -1
        )
        cv2.putText(
            canvas,
            name,
            (sx + 28, sy + sh - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(canvas, (0, _CANVAS_H - 66), (_CANVAS_W, _CANVAS_H), (34, 30, 29), -1)
    for j, txt in enumerate(("Mic", "Camera", "Share", "Leave")):
        cv2.rectangle(
            canvas,
            (36 + j * 150, _CANVAS_H - 52),
            (156 + j * 150, _CANVAS_H - 18),
            (60, 60, 60) if j < 3 else (50, 40, 170),
            -1,
        )
        cv2.putText(
            canvas,
            txt,
            (58 + j * 150, _CANVAS_H - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
    return canvas


def _score_line(result) -> str:
    parts = [
        f"{o.spec}={o.score:.4f}".replace(".", ",")
        for o in result.outcomes
        if o.score is not None
    ]
    return " | ".join(parts) or "-"


def _verdict_text(result) -> str:
    labels = {
        Verdict.SUSPICIOUS_INDICATION: "CO DAU HIEU NGHI VAN",
        Verdict.NO_INDICATION: "KHONG THAY DAU HIEU",
        Verdict.INCONCLUSIVE: "KHONG DU BANG CHUNG",
        Verdict.NOT_APPLICABLE: "KHONG AP DUNG",
        Verdict.ERROR: "LOI",
    }
    return labels.get(result.verdict, result.verdict.value)


def build_plate(real_img: np.ndarray, fake_img: np.ndarray, real, fake) -> np.ndarray:
    """Ảnh đối chứng 2 cột + dải điểm số, không chứa nhãn gây nhiễu bộ dò."""
    tile_w, tile_h = 960, 540
    header = 46
    footer = 88
    plate = np.full((header + tile_h + footer, tile_w * 2 + 24, 3), 18, np.uint8)
    cv2.putText(
        plate,
        "MeetingGuard - screen/camera screening control",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    for idx, (img, res, label) in enumerate(
        ((real_img, real, "ORIGINAL"), (fake_img, fake, "FACE-SWAP"))
    ):
        x0 = idx * (tile_w + 24)
        tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        plate[header : header + tile_h, x0 : x0 + tile_w] = tile
        cv2.putText(
            plate,
            f"{label}: {_verdict_text(res)}",
            (x0 + 12, header + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            plate,
            _score_line(res),
            (x0 + 12, header + tile_h + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        plate,
        "Screening only - not a conclusion that the person is AI",
        (16, header + tile_h + 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (160, 160, 160),
        1,
        cv2.LINE_AA,
    )
    return plate


def build_demo_video(fake_video: Path, out_path: Path) -> str | None:
    """Ghép clip Deepfake có sẵn thành video họp ~30 giây cho virtual camera."""
    cap = cv2.VideoCapture(str(fake_video))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 12.0)
    source: list[np.ndarray] = []
    try:
        while len(source) < 300:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            source.append(frame)
    finally:
        cap.release()
    if not source:
        return None
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(6.0, fps),
        (_CANVAS_W, _CANVAS_H),
    )
    if not writer.isOpened():
        return None
    target = max(120, int(max(6.0, fps) * 30))
    try:
        for idx in range(target):
            writer.write(
                compose_meeting(source[idx % len(source)], "Participant A (CFO)")
            )
    finally:
        writer.release()
    return out_path.name if target else None


def _result_payload(result, frame_path: str, wall_s: float) -> dict[str, Any]:
    return {
        "frame": frame_path,
        "verdict": result.verdict.value,
        "faces": result.face_count,
        "sharpness": round(result.sharpness, 1),
        "wall_s": round(wall_s, 2),
        "methods": [
            {
                "spec": o.spec,
                "verdict": o.verdict.value,
                "score": None if o.score is None else round(o.score, 4),
                "duration_ms": o.duration_ms,
            }
            for o in result.outcomes
        ],
        "warnings": list(result.warnings),
    }


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Bằng chứng ứng dụng — Giám sát họp trực tuyến",
        "",
        f"- Thời điểm: {payload['generated_at']}",
        f"- Bộ dò: {', '.join(payload['methods'])}",
        (
            f"- Thời gian chấm: gốc {payload['real']['wall_s']}s · "
            f"tráo mặt {payload['fake']['wall_s']}s"
        ),
        f"- Kết quả kiểm tra: **{'PASS' if payload['pass'] else 'FAIL'}**",
        (
            f"- Thiết bị: Python {payload['env']['python']} · "
            f"OpenCV {payload['env']['opencv']} · model cục bộ"
        ),
        "",
        "| Chân | Kết luận | Mặt | Điểm |",
        "| --- | --- | --- | --- |",
    ]
    for name in ("real", "fake"):
        leg = payload[name]
        scores = " · ".join(
            f"{m['spec']}={m['score']}"
            for m in leg["methods"]
            if m["score"] is not None
        )
        lines.append(
            f"| {name} | {leg['verdict']} | {leg['faces']} | {scores or '—'} |"
        )
    lines += [
        "",
        "## Cách dùng khi họp thật",
        "",
        "1. Mở **Giám sát họp trực tuyến (Deepfake)…** trong tab Phân tích.",
        (
            "2. Chọn nguồn **Màn hình cuộc họp** (chụp cửa sổ Zoom/Meet/Teams) "
            "hoặc **Camera trực tiếp** (webcam/USB/virtual camera)."
        ),
        (
            "3. Bấm **Bắt đầu giám sát**; mỗi chu kỳ ứng dụng chấm một khung và "
            "cảnh báo khi có dấu hiệu."
        ),
        "",
        (
            "> Chỉ sàng lọc dấu hiệu kỹ thuật; không khẳng định người trong cuộc họp "
            "là AI. Dùng cảnh báo để xác minh qua kênh khác."
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=_DEFAULT_REAL)
    parser.add_argument("--fake", type=Path, default=_DEFAULT_FAKE)
    parser.add_argument(
        "--methods",
        default="deepfake_effort,deepfake_physics",
        help="Danh sách bộ dò, phân tách bằng dấu phẩy",
    )
    parser.add_argument("--out", type=Path, default=data_root() / "meeting_guard_demo")
    parser.add_argument(
        "--fake-video",
        type=Path,
        default=_DEFAULT_FAKE_VIDEO,
        help="Clip Deepfake để ghép thành video họp mô phỏng",
    )
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args(argv)

    real_img = cv2.imread(str(args.real), cv2.IMREAD_COLOR)
    fake_img = cv2.imread(str(args.fake), cv2.IMREAD_COLOR)
    if real_img is None or fake_img is None:
        print(
            "Không đọc được cặp ảnh đối chứng. Truyền --real và --fake "
            "(xem README mục demo camera).",
            file=sys.stderr,
        )
        return 2
    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    analyzer = FrameAnalyzer(methods, load_thresholds())

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    real_screen = compose_meeting(real_img, "Participant A (CFO)")
    fake_screen = compose_meeting(fake_img, "Participant A (CFO)")
    real_path = out_dir / "meeting_screen_real.png"
    fake_path = out_dir / "meeting_screen_deepfake.png"
    cv2.imwrite(str(real_path), real_screen)
    cv2.imwrite(str(fake_path), fake_screen)

    print(f"[1/3] Chấm ảnh gốc  ({args.real.name})…")
    t_real = time.perf_counter()
    real = analyzer.analyze(real_screen, source_name="meeting-screen-real")
    real_wall = time.perf_counter() - t_real
    print(f"[2/3] Chấm ảnh tráo mặt ({args.fake.name})…")
    t_fake = time.perf_counter()
    fake = analyzer.analyze(fake_screen, source_name="meeting-screen-deepfake")
    fake_wall = time.perf_counter() - t_fake

    real_ok = real.verdict is not Verdict.SUSPICIOUS_INDICATION
    fake_ok = fake.verdict is Verdict.SUSPICIOUS_INDICATION
    passed = bool(real_ok and fake_ok)

    plate = build_plate(real_screen, fake_screen, real, fake)
    plate_path = out_dir / "meeting_guard_control_plate.png"
    cv2.imwrite(str(plate_path), plate)

    demo_video = None
    if not args.skip_video and Path(args.fake_video).is_file():
        demo_video = build_demo_video(
            Path(args.fake_video), out_dir / "meeting_demo_deepfake.mp4"
        )

    payload: dict[str, Any] = {
        "kind": "meeting_guard_demo_evidence",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "env": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "models_dir": "models",
        },
        "methods": methods,
        "real": _result_payload(real, real_path.name, real_wall),
        "fake": _result_payload(fake, fake_path.name, fake_wall),
        "criteria": {
            "real_not_suspicious": real_ok,
            "fake_suspicious": fake_ok,
        },
        "pass": passed,
        "plate": plate_path.name,
        "demo_video": demo_video,
    }
    (out_dir / "meeting_guard_demo.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out_dir / "meeting_guard_demo.md").write_text(_markdown(payload), encoding="utf-8")

    print(
        f"  gốc      : {real.verdict.value} (mặt={real.face_count}) {_score_line(real)}"
    )
    print(
        f"  tráo mặt : {fake.verdict.value} (mặt={fake.face_count}) {_score_line(fake)}"
    )
    print(
        f"  thời gian: gốc {real_wall:.1f}s · tráo mặt {fake_wall:.1f}s "
        "(lần đầu gồm nạp model)"
    )
    print(f"[3/3] Bằng chứng: {out_dir}")
    if demo_video:
        print(f"      Video họp mô phỏng: {demo_video}")
    print("KẾT LUẬN:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
