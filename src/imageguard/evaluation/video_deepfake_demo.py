"""Đối chứng khép kín cấp VIDEO — quét nguyên bản vs bản gắn mặt Deepfake.

Mục đích trình diễn/báo cáo đồ án: cùng MỘT video người thật,
  1. quét bản gốc (chân "thật"),
  2. tổng hợp ghép mặt Deepfake trên từng khung (YuNet + CIELab +
     Poisson Seamless Cloning — tái dùng ``face_swap_demo``),
  3. quét bản ghép (chân "deepfake"),
rồi xuất **bộ bằng chứng** (evidence pack): JSON + Markdown + ảnh plate
so sánh khung đại diện. Sự chênh lệch điểm từng khung giữa hai chân là bằng
trực quan rằng pipeline bắt được tín hiệu deepfake — không phải benchmark
độ chính xác trên dataset (xem limitations trong report).

Module thuần xử lý ảnh, KHÔNG phụ thuộc Qt — chạy được CLI lẫn GUI-worker.
Tổng hợp deepfake ở đây chỉ để TẠO KỊCH BẢN kiểm chứng cho bộ dò, không
can thiệp logic suy luận (cùng triết lý ``face_swap_demo`` / ``synthforge``).
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard import __version__
from imageguard.core.config import ThresholdSet, load_thresholds
from imageguard.core.errors import ErrorResult
from imageguard.evaluation.face_swap_demo import (
    prepare_source_face,
    render_before_after_comparison_plate,
    synthesize_face_swap_prepared,
)
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.forensics.video import VideoDeepfakeScanner, VideoScanReport

ProgressCB = Any  # Callable[[float, str], None] | None

CONTROL_DISCLAIMER = (
    "Đối chứng khép kín trên chính video đầu vào: bản gốc vs bản gắn mặt "
    "Deepfake tổng hợp trong máy. Sự chênh lệch điểm giữa hai chân minh hoạ "
    "khả năng phản ứng của bộ dò trên KỊCH BẢN tự tạo — không phải độ chính "
    "xác trên dataset độc lập, không khẳng định video ngoài kịch bản."
)


@dataclass(slots=True)
class ControlLeg:
    """Một chân đối chứng: video + kết quả quét."""

    label: str  # "goc" | "deepfake"
    video_name: str
    video_sha256: str
    overall: str
    sampled_frames: int
    suspicious_frames: int
    suspicious_ratio: float
    mean_scores: dict[str, float | None]
    max_scores: dict[str, float | None]
    warning_timestamps: list[float] = field(default_factory=list)
    scan: VideoScanReport | None = None


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_video_writer(
    video_out: Path,
    fps: float,
    size: tuple[int, int],
    *,
    lossless: bool = False,
) -> tuple[cv2.VideoWriter, str, Path]:
    """Mở VideoWriter; ưu tiên FFV1 lossless nếu ``lossless=True`` hoặc đuôi .mkv."""
    use_lossless = lossless or video_out.suffix.lower() in {".mkv", ".avi"}
    candidates = (
        [
            (
                "FFV1",
                video_out
                if video_out.suffix.lower() in {".mkv", ".avi"}
                else video_out.with_suffix(".mkv"),
            ),
            ("MJPG", video_out.with_suffix(".avi")),
            ("mp4v", video_out.with_suffix(".mp4")),
        ]
        if use_lossless
        else [("mp4v", video_out)]
    )
    for fourcc_tag, cand_path in candidates:
        cand_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(cand_path),
            cv2.VideoWriter_fourcc(*fourcc_tag),
            fps,
            size,
        )
        if writer.isOpened():
            if fourcc_tag in {"MJPG", "mp4v"} and hasattr(
                cv2, "VIDEOWRITER_PROP_QUALITY"
            ):
                try:
                    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
                except Exception:
                    logging.getLogger(__name__).debug(
                        "videowriter quality hint bỏ qua", exc_info=True
                    )
            return writer, fourcc_tag, cand_path
        writer.release()
    raise ValueError(
        "không mở được codec video (FFV1/MJPG/mp4v) để ghi video deepfake."
    )


def synthesize_face_swap_video(
    video_in: str | Path,
    video_out: str | Path,
    source_bgr: np.ndarray,
    *,
    blend_mode: str = "poisson",
    smooth_skin: bool = True,
    detect_max_side: int = 640,
    enhance_realism: bool = False,
    engine: str = "poisson",
    boost: int = 1,
    enhance: bool = False,
    lossless: bool = False,
    progress_cb: ProgressCB = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Ghép mặt nguồn vào MỌI khung có mặt của video; không mặt → giữ nguyên.

    ``boost`` = pixel-boost neural (2 = nét gấp 2, 4 = tối đa). ``enhance`` = GFPGAN 1.4
    512px trên từng khung đã swap (nếu đã tải model). ``lossless=True`` ghi FFV1 (.mkv)
    không nén mất mát để bảo toàn chi tiết pixel và tín hiệu CFA/SRM.
    """
    err = yunet_integrity_error()
    if err is not None:
        raise ValueError(f"Mô hình YuNet chưa sẵn sàng ({err}).")
    if engine not in {"poisson", "neural"}:
        raise ValueError(f"engine không hỗ trợ: {engine!r} (poisson|neural)")
    neural_swapper = None
    neural_source = None
    euro_filter = None
    if engine == "neural":
        from imageguard.evaluation.neural_swap import (
            NeuralFaceSwapper,
            OneEuroLandmarkFilter,
        )

        neural_swapper = NeuralFaceSwapper()
        neural_source = neural_swapper.prepare_source(source_bgr)
        prepared = None
    else:
        prepared = prepare_source_face(source_bgr, label="video-demo-source")

    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise ValueError(f"Không mở được video: {Path(video_in).name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Không đọc được kích thước khung video.")

    if neural_swapper is not None:
        euro_filter = OneEuroLandmarkFilter(fps=fps)

    out_req = Path(video_out)
    try:
        writer, codec_used, actual_out = _open_video_writer(
            out_req,
            fps,
            (width, height),
            lossless=lossless,
        )
    except ValueError:
        cap.release()
        raise

    total = with_face = swapped_count = 0
    sample_orig = sample_swapped = None
    cancelled_flag = False
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        while True:
            if cancel is not None and cancel.is_set():
                cancelled_flag = True
                break
            ok, frame = cap.read()
            if not ok:
                break
            total += 1
            try:
                if neural_swapper is not None:
                    out_frame, _meta = neural_swapper.swap(
                        frame,
                        neural_source,
                        boost=boost,
                        landmark_filter=euro_filter,
                        enhance=enhance,
                    )
                else:
                    out_frame, _meta = synthesize_face_swap_prepared(
                        frame,
                        prepared,
                        blend_mode=blend_mode,
                        smooth_skin=smooth_skin,
                        detect_max_side=detect_max_side,
                        enhance_realism=enhance_realism,
                    )
            except ValueError:
                # khung không có mặt (hoặc affine hỏng) → giữ nguyên khung
                out_frame = frame
            else:
                with_face += 1
                swapped_count += 1
                if sample_orig is None:
                    sample_orig = frame
                    sample_swapped = out_frame
            writer.write(out_frame)
            if progress_cb is not None and total_est > 0 and total % 10 == 0:
                progress_cb(min(0.95, total / total_est), f"ghép mặt khung {total}")
    finally:
        cap.release()
        writer.release()

    return {
        "frames_total": total,
        "frames_with_face": with_face,
        "frames_swapped": swapped_count,
        "fps": fps,
        "width": width,
        "height": height,
        "codec": codec_used,
        "video_out": str(actual_out),
        "sample_orig": sample_orig,
        "sample_swapped": sample_swapped,
        "cancelled": cancelled_flag,
    }


def _leg_from_scan(label: str, video_path: Path, scan: VideoScanReport) -> ControlLeg:
    per_method = scan.per_method_summary()
    return ControlLeg(
        label=label,
        video_name=video_path.name,
        video_sha256=_sha256_file(video_path),
        overall=scan.overall_screening.value,
        sampled_frames=scan.sampled_frames,
        suspicious_frames=len(scan.suspicious_frame_indices),
        suspicious_ratio=(
            len(scan.suspicious_frame_indices) / scan.sampled_frames
            if scan.sampled_frames
            else 0.0
        ),
        mean_scores={spec: per_method[spec]["mean_score"] for spec in scan.methods},
        max_scores={spec: per_method[spec]["max_score"] for spec in scan.methods},
        warning_timestamps=[
            fr.timestamp_s
            for fr in scan.frame_results
            if fr.verdict.value == "suspicious_indication"
        ],
        scan=scan,
    )


def _leg_to_dict(leg: ControlLeg) -> dict[str, Any]:
    return {
        "label": leg.label,
        "video_name": leg.video_name,
        "video_sha256": leg.video_sha256,
        "overall": leg.overall,
        "sampled_frames": leg.sampled_frames,
        "suspicious_frames": leg.suspicious_frames,
        "suspicious_ratio": round(leg.suspicious_ratio, 4),
        "mean_scores": leg.mean_scores,
        "max_scores": leg.max_scores,
        "warning_timestamps_s": [round(t, 3) for t in leg.warning_timestamps],
    }


def _fmt_score(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}".replace(".", ",")


def _markdown_report(
    legs: list[ControlLeg],
    synth: dict[str, Any],
    payload: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Đối chứng khép kín — Quét Deepfake trên Video")
    lines.append("")
    lines.append(f"- Thời điểm: {payload['created_at']}")
    lines.append(f"- Công cụ: ImageGuard Forensics v{__version__}")
    lines.append(
        f"- Video đầu vào: `{payload['video_name']}` ({payload['video_bytes']} bytes)"
    )
    if payload.get("engine") == "neural":
        boost_n = payload.get("boost", 1)
        gfp_state = "on" if payload.get("enhance") else "off"
        swap_desc = f"neural HyperSwap/InSwapper, boost={boost_n}, GFPGAN={gfp_state}"
    else:
        swap_desc = f"{payload['blend_mode']}, smooth={payload['smooth_skin']}"
    lines.append(
        f"- Ghép mặt: {synth['frames_swapped']}/{synth['frames_total']} khung có mặt "
        f"đã swap ({swap_desc})"
    )
    lines.append(
        f"- Bộ dò: {', '.join(payload['methods'])} · {payload['max_frames']} khung lấy mẫu"
    )
    lines.append("")
    lines.append("## Kết quả hai chân")
    lines.append("")
    lines.append("| Chân | Video | Verdict | Khung nghi vấn | Tỉ lệ |")
    lines.append("| --- | --- | --- | --- | --- |")
    for leg in legs:
        pct = f"{100 * leg.suspicious_ratio:.1f}%".replace(".", ",")
        lines.append(
            f"| {leg.label} | `{leg.video_name}` | {leg.overall} | "
            f"{leg.suspicious_frames}/{leg.sampled_frames} | {pct} |"
        )
    lines.append("")
    lines.append("## Điểm trung bình / cao nhất theo bộ dò")
    lines.append("")
    spec_list = payload["methods"]
    lines.append(
        "| Bộ dò | "
        + " | ".join(f"TB {l.label}" for l in legs)
        + " | "
        + " | ".join(f"Max {l.label}" for l in legs)
        + " |"
    )
    lines.append("| --- " * (1 + 2 * len(legs)) + "|")
    for spec in spec_list:
        tb = [_fmt_score(leg.mean_scores.get(spec)) for leg in legs]
        mx = [_fmt_score(leg.max_scores.get(spec)) for leg in legs]
        lines.append(f"| {spec} | " + " | ".join(tb + mx) + " |")
    lines.append("")
    if legs and legs[-1].warning_timestamps:
        ts = ", ".join(
            f"{t:.1f}s".replace(".", ",") for t in legs[-1].warning_timestamps[:12]
        )
        lines.append(f"- Mốc cảnh báo chân deepfake: {ts}")
        lines.append("")
    lines.append("## Giới hạn (không overclaim)")
    lines.append("")
    lines.append(f"- {CONTROL_DISCLAIMER}")
    lines.append(
        "- Điểm từng method là heuristic chưa hiệu chuẩn; lấy mẫu chia đều, "
        "không quét toàn bộ khung."
    )
    if payload.get("engine") == "neural":
        lines.append(
            "- Ghép mặt neural (HyperSwap 256 + GFPGAN) là kịch bản hiện đại tự tạo; "
            "kết quả không thay cho đánh giá dataset độc lập."
        )
    else:
        lines.append(
            "- Ghép mặt Poisson trong máy là kịch bản deepfake đơn giản; deepfake "
            "hiện đại (diffusion) có thể cho tín hiệu khác."
        )
    lines.append("")
    return "\n".join(lines)


def run_video_deepfake_control(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    source_bgr: np.ndarray,
    methods: list[str] | None = None,
    max_frames: int = 48,
    cfg: ThresholdSet | None = None,
    blend_mode: str = "poisson",
    smooth_skin: bool = True,
    enhance_realism: bool = False,
    engine: str = "poisson",
    boost: int = 1,
    enhance: bool = False,
    lossless: bool = False,
    progress_cb: ProgressCB = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Chạy trọn vòng đối chứng và xuất evidence pack (JSON + MD + plate).

    Trả payload tổng hợp (cùng cấu trúc file JSON). Raise ``ValueError``
    cho lỗi hạ tầng (YuNet/codec/video hỏng) — caller (CLI/GUI) quyết định
    cách hiển thị. ``enhance_realism=True`` bật chế độ khó: gắn mặt có
    khôi phục vi kết cấu + khớp hạt nhiễu (xem face_swap_demo).
    """
    video = Path(video_path)
    if engine not in {"poisson", "neural"}:
        raise ValueError(f"engine không hỗ trợ: {engine!r} (poisson|neural)")
    if not video.is_file():
        raise ValueError(f"Không phải file tồn tại: {video.name}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = cfg or load_thresholds()
    scanner = VideoDeepfakeScanner(cfg)
    methods = methods or [
        "deepfake_physics",
        "deepfake",
        "deepfake_ml",
        "deepfake_screen",
    ]

    def _p(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, stage)

    # --- chân 1: quét bản gốc ---
    _p(0.02, "quét video gốc")
    clean_scan = scanner.scan(
        video, methods=methods, max_frames=max_frames, cancel=cancel
    )
    if isinstance(clean_scan, ErrorResult):
        # union-result handling (scan trả ErrorResult | Report), không phải
        # type-check tham số — ValueError đúng ngữ nghĩa lỗi runtime có mã.
        raise ValueError(  # noqa: TRY004
            f"Quét bản gốc thất bại: {clean_scan.code.value} — {clean_scan.message}"
        )
    clean_leg = _leg_from_scan("goc", video, clean_scan)

    # --- tổng hợp bản deepfake ---
    fake_ext = ".mkv" if lossless else ".mp4"
    fake_path = out / f"{video.stem}_deepfake{fake_ext}"
    _p(0.35, "tổng hợp ghép mặt từng khung")
    synth = synthesize_face_swap_video(
        video,
        fake_path,
        source_bgr,
        blend_mode=blend_mode,
        smooth_skin=smooth_skin,
        enhance_realism=enhance_realism,
        engine=engine,
        boost=boost,
        enhance=enhance,
        lossless=lossless,
        progress_cb=lambda f, s: _p(0.35 + 0.3 * f, s),
        cancel=cancel,
    )
    fake_path = Path(synth.get("video_out", fake_path))
    if synth["frames_swapped"] == 0:
        raise ValueError(
            "Không khung nào có mặt để ghép — chọn video có khuôn mặt rõ ràng."
        )

    # --- chân 2: quét bản deepfake ---
    _p(0.7, "quét video deepfake")
    fake_scan = scanner.scan(
        fake_path, methods=methods, max_frames=max_frames, cancel=cancel
    )
    if isinstance(fake_scan, ErrorResult):
        # union-result handling, xem chú thích ở chân gốc phía trên.
        raise ValueError(  # noqa: TRY004
            f"Quét bản deepfake thất bại: {fake_scan.code.value} — {fake_scan.message}"
        )
    fake_leg = _leg_from_scan("deepfake", fake_path, fake_scan)

    legs = [clean_leg, fake_leg]
    payload: dict[str, Any] = {
        "kind": "video_deepfake_control",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "video_name": video.name,
        "video_bytes": video.stat().st_size,
        "methods": list(clean_scan.methods),
        "max_frames": max_frames,
        "blend_mode": blend_mode,
        "smooth_skin": smooth_skin,
        "enhance_realism": enhance_realism,
        "engine": engine,
        "boost": boost,
        "enhance": enhance,
        "lossless": lossless,
        "synth": {
            "frames_total": synth["frames_total"],
            "frames_with_face": synth["frames_with_face"],
            "frames_swapped": synth["frames_swapped"],
            "fake_video": fake_path.name,
            "fake_video_sha256": fake_leg.video_sha256,
        },
        "legs": [_leg_to_dict(leg) for leg in legs],
        "disclaimer": CONTROL_DISCLAIMER,
    }

    # --- evidence pack: JSON + Markdown + plate ---
    json_path = out / f"{video.stem}_control.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    md_path = out / f"{video.stem}_control.md"
    md_path.write_text(_markdown_report(legs, synth, payload), encoding="utf-8")

    plate_path = None
    if synth["sample_orig"] is not None and synth["sample_swapped"] is not None:
        orig_lines = [
            f"Verdict: {clean_leg.overall}",
            f"Khung nghi vấn: {clean_leg.suspicious_frames}/{clean_leg.sampled_frames}",
        ]
        fake_lines = [
            f"Verdict: {fake_leg.overall}",
            f"Khung nghi vấn: {fake_leg.suspicious_frames}/{fake_leg.sampled_frames}",
        ]
        for spec in (clean_scan.methods or [])[:4]:
            orig_lines.append(
                f"{spec} TB: {_fmt_score(clean_leg.mean_scores.get(spec))}"
            )
            fake_lines.append(
                f"{spec} TB: {_fmt_score(fake_leg.mean_scores.get(spec))}"
            )
        plate = render_before_after_comparison_plate(
            synth["sample_orig"],
            synth["sample_swapped"],
            orig_lines,
            fake_lines,
            title="ImageGuard — Đối chứng Video: bản gốc vs gắn mặt Deepfake",
        )
        plate_path = out / f"{video.stem}_control_plate.png"
        # cv2.imencode + write để an toàn đường dẫn Unicode (Windows).
        ok, buf = cv2.imencode(".png", plate)
        if ok:
            plate_path.write_bytes(buf.tobytes())

    payload["evidence_files"] = {
        "json": str(json_path.name),
        "markdown": str(md_path.name),
        "plate": str(plate_path.name) if plate_path else None,
        "fake_video": str(fake_path.name),
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    _p(1.0, "done")
    return payload
