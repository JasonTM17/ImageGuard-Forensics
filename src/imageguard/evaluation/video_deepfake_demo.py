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
from imageguard.evaluation.synth_disclosure import (
    apply_deepfake_disclosure,
    disclosure_metadata,
)
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.forensics.video import VideoDeepfakeScanner, VideoScanReport
from imageguard.ui.strings import VERDICT_LABEL

ProgressCB = Any  # Callable[[float, str], None] | None


def probe_video_metadata(video_path: str | Path) -> dict[str, Any]:
    """Đọc nhanh siêu dữ liệu video (số khung, FPS, độ phân giải, thời lượng)."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        return capture_metadata(cap)
    finally:
        cap.release()


def capture_metadata(cap: cv2.VideoCapture) -> dict[str, Any]:
    """Read an existing decoder without advancing it or taking ownership."""
    if not cap.isOpened():
        return {
            "opened": False,
            "frame_count": 0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "duration_s": 0.0,
        }
    frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = max(0, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
    height = max(0, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
    duration_s = frame_count / fps if (frame_count > 0 and fps > 0) else 0.0
    return {
        "opened": True,
        "frame_count": frame_count,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration_s": round(duration_s, 2),
    }


def estimate_video_control_seconds(
    frame_count: int,
    *,
    engine: str,
    max_synth_frames: int | None = None,
    max_scan_frames: int = 48,
) -> tuple[int, float]:
    """Ước lượng số khung sẽ tổng hợp và thời gian chạy CPU thô (giây)."""
    cap_n = (
        int(max_synth_frames)
        if (max_synth_frames is not None and max_synth_frames > 0)
        else None
    )
    if frame_count > 0:
        eff_synth = min(frame_count, cap_n) if cap_n is not None else frame_count
    else:
        eff_synth = cap_n or 0
    sec_per_frame = 1.5 if engine == "neural" else 0.35
    scan_frames = (
        min(frame_count, max_scan_frames) if frame_count > 0 else max_scan_frames
    )
    fake_scan_frames = (
        min(eff_synth, max_scan_frames) if eff_synth > 0 else max_scan_frames
    )
    est_s = eff_synth * sec_per_frame + (scan_frames + fake_scan_frames) * 0.25
    return eff_synth, round(est_s, 1)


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


def _init_video_swap_engine(
    source_bgr: np.ndarray,
    engine: str,
    fps: float | None = None,
    *,
    swap_goal: str = "identity",
    neutralize_donor: bool = False,
) -> tuple[Any, Any, Any, Any, int]:
    """Khởi tạo swapper/source theo engine ``neural`` hoặc ``poisson``."""
    if engine == "neural":
        from imageguard.evaluation.neural_swap import (
            OneEuroLandmarkFilter,
            VideoColorConfig,
        )
        from imageguard.evaluation.swap_goals import build_swapper

        swapper, default_boost = build_swapper(swap_goal, allow_fallback=True)
        swapper.video_color = VideoColorConfig(hyperswap_2x_lut=True)
        neural_src = (
            swapper.prepare_source(source_bgr, neutralize_donor=True)
            if neutralize_donor
            else swapper.prepare_source(source_bgr)
        )
        euro = OneEuroLandmarkFilter(fps=fps) if fps is not None else None
        return swapper, neural_src, euro, None, default_boost
    return (
        None,
        None,
        None,
        prepare_source_face(source_bgr, label="video-demo-source"),
        1,
    )


def _swap_single_video_frame(
    frame: np.ndarray,
    neural_swapper: Any,
    neural_source: Any,
    euro_filter: Any,
    prepared: Any,
    *,
    blend_mode: str,
    smooth_skin: bool,
    detect_max_side: int,
    enhance_realism: bool,
    boost: int,
    enhance: bool,
    prev_matrix: np.ndarray | None = None,
    sync_expression: bool = False,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Ghép mặt cho 1 khung video; trả ``(khung gốc, None)`` nếu không bám được mặt."""
    try:
        if neural_swapper is not None:
            from imageguard.evaluation.swap_goals import DEFAULT_NEURAL_SWAP_KWARGS

            extra_kw = {"sync_expression": True} if sync_expression else {}
            return neural_swapper.swap(
                frame,
                neural_source,
                boost=boost,
                landmark_filter=euro_filter,
                enhance=enhance,
                prev_matrix=prev_matrix,
                **DEFAULT_NEURAL_SWAP_KWARGS,
                **extra_kw,
            )
        return synthesize_face_swap_prepared(
            frame,
            prepared,
            blend_mode=blend_mode,
            smooth_skin=smooth_skin,
            detect_max_side=detect_max_side,
            enhance_realism=enhance_realism,
            preserve_glasses=True,
            glasses_mode="full",
        )
    except ValueError:
        return frame, None


def _emit_stream_progress(
    progress_cb: ProgressCB, total: int, target_est: int, prog_step: int
) -> None:
    if progress_cb is None:
        return
    should_tick = total == 1 or total % prog_step == 0 or total == target_est
    if not should_tick:
        return
    if target_est > 0:
        progress_cb(
            min(0.95, total / target_est),
            f"ghép mặt khung {total}/{target_est}",
        )
    else:
        progress_cb(0.5, f"ghép mặt khung {total}")


def _swap_video_stream(
    cap: Any,
    writer: Any,
    neural_swapper: Any,
    neural_source: Any,
    euro_filter: Any,
    prepared: Any,
    *,
    blend_mode: str,
    smooth_skin: bool,
    detect_max_side: int,
    enhance_realism: bool,
    boost: int,
    enhance: bool,
    max_synth_frames: int | None,
    progress_cb: ProgressCB,
    cancel: threading.Event | None,
    sync_expression: bool = False,
) -> dict[str, Any]:
    """Chạy vòng lặp gắn mặt từng khung từ ``cap`` và ghi ra ``writer``."""
    total = with_face = swapped_count = 0
    sample_orig = sample_swapped = None
    sample_meta: dict[str, Any] | None = None
    cancelled_flag = False
    hit_cap = False
    total_est = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    cap_limit = (
        int(max_synth_frames)
        if (max_synth_frames is not None and max_synth_frames > 0)
        else None
    )
    target_est = (
        min(total_est, cap_limit)
        if (cap_limit is not None and total_est > 0)
        else (cap_limit or total_est)
    )
    prog_step = 2 if neural_swapper is not None else 10
    prev_matrix: np.ndarray | None = None
    try:
        while True:
            if cancel is not None and cancel.is_set():
                cancelled_flag = True
                break
            if cap_limit is not None and total >= cap_limit:
                has_more = (
                    bool(cap.grab())
                    if hasattr(cap, "grab")
                    else (total_est > cap_limit)
                )
                hit_cap = has_more
                break
            ok, frame = cap.read()
            if not ok:
                break
            total += 1
            if neural_swapper is not None and prev_matrix is not None:
                out_frame, fmeta = _swap_single_video_frame(
                    frame,
                    neural_swapper,
                    neural_source,
                    euro_filter,
                    prepared,
                    blend_mode=blend_mode,
                    smooth_skin=smooth_skin,
                    detect_max_side=detect_max_side,
                    enhance_realism=enhance_realism,
                    boost=boost,
                    enhance=enhance,
                    prev_matrix=prev_matrix,
                    sync_expression=sync_expression,
                )
            else:
                out_frame, fmeta = _swap_single_video_frame(
                    frame,
                    neural_swapper,
                    neural_source,
                    euro_filter,
                    prepared,
                    blend_mode=blend_mode,
                    smooth_skin=smooth_skin,
                    detect_max_side=detect_max_side,
                    enhance_realism=enhance_realism,
                    boost=boost,
                    enhance=enhance,
                    sync_expression=sync_expression,
                )
            if fmeta is not None:
                with_face += 1
                swapped_count += 1
                if not fmeta.get("alignment_fallback") and fmeta.get("alignment_matrix"):
                    prev_matrix = np.asarray(fmeta["alignment_matrix"], dtype=np.float32)
                if sample_orig is None:
                    sample_orig = frame
                    sample_swapped = out_frame
                    sample_meta = fmeta
            writer.write(apply_deepfake_disclosure(out_frame))
            _emit_stream_progress(progress_cb, total, target_est, prog_step)
    finally:
        cap.release()
        writer.release()

    return {
        "frames_total": total,
        "frames_with_face": with_face,
        "frames_swapped": swapped_count,
        "source_frames_est": total_est,
        "max_synth_frames": cap_limit,
        "truncated": hit_cap,
        "sample_orig": sample_orig,
        "sample_swapped": sample_swapped,
        "sample_meta": sample_meta,
        "cancelled": cancelled_flag,
    }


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
    swap_goal: str = "identity",
    boost: int | None = None,
    enhance: bool = False,
    neutralize_donor: bool = False,
    sync_expression: bool = False,
    lossless: bool = False,
    max_synth_frames: int | None = None,
    progress_cb: ProgressCB = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Ghép mặt nguồn vào từng khung có mặt của video; hỗ trợ giới hạn số khung."""
    err = yunet_integrity_error()
    if err is not None:
        raise ValueError(f"Mô hình YuNet chưa sẵn sàng ({err}).")
    if engine not in {"poisson", "neural"}:
        raise ValueError(f"engine không hỗ trợ: {engine!r} (poisson|neural)")

    cap = cv2.VideoCapture(str(video_in))
    stream_entered = False
    try:
        if not cap.isOpened():
            raise ValueError(f"Không mở được video: {Path(video_in).name}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise ValueError("Không đọc được kích thước khung video.")

        neural_swapper, neural_source, euro_filter, prepared, def_boost = (
            _init_video_swap_engine(
                source_bgr,
                engine,
                fps=fps,
                swap_goal=swap_goal,
                neutralize_donor=neutralize_donor,
            )
        )
        eff_boost = def_boost if boost is None else int(boost)
        out_req = Path(video_out)
        writer, codec_used, actual_out = _open_video_writer(
            out_req,
            fps,
            (width, height),
            lossless=lossless,
        )
        stream_entered = True
        stream_res = _swap_video_stream(
            cap,
            writer,
            neural_swapper,
            neural_source,
            euro_filter,
            prepared,
            blend_mode=blend_mode,
            smooth_skin=smooth_skin,
            detect_max_side=detect_max_side,
            enhance_realism=enhance_realism,
            boost=eff_boost,
            enhance=enhance,
            max_synth_frames=max_synth_frames,
            progress_cb=progress_cb,
            cancel=cancel,
            sync_expression=sync_expression,
        )
    finally:
        if not stream_entered:
            cap.release()
    return {
        **stream_res,
        "fps": fps,
        "width": width,
        "height": height,
        "codec": codec_used,
        "boost": eff_boost,
        "video_out": str(actual_out),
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
        goal_txt = payload.get("swap_goal", "identity")
        swap_desc = f"neural ({goal_txt}), boost={boost_n}, GFPGAN={gfp_state}"
    else:
        swap_desc = f"{payload['blend_mode']}, smooth={payload['smooth_skin']}"
    cap_note = ""
    if synth.get("truncated"):
        src_n = synth.get("source_frames_est") or "?"
        cap_note = f" (giới hạn demo {synth['frames_total']}/{src_n} khung đầu)"
    lines.append(
        f"- Ghép mặt: {synth['frames_swapped']}/{synth['frames_total']} khung có mặt "
        f"đã swap ({swap_desc}){cap_note}"
    )
    fit = payload.get("face_fit")
    if isinstance(fit, dict) and any(
        fit.get(k) is not None for k in ("cos_src", "drift_px", "ssim")
    ):
        cs_s = _fmt_score(fit.get("cos_src"))
        ct_s = _fmt_score(fit.get("cos_tgt"))
        lines.append(
            f"- Định lượng khớp mặt: ArcFace cos_src={cs_s} / cos_tgt={ct_s} · "
            f"trôi mốc={_fmt_score(fit.get('drift_px'))} px · "
            f"SSIM nền={_fmt_score(fit.get('ssim'))}"
        )
        ident_gate = fit.get("identity_ok")
        if ident_gate is not None:
            thr = _fmt_score(fit.get("identity_threshold"))
            gate_txt = (
                "ĐẠT" if ident_gate else "THẤP — danh tính nguồn không chuyển giao đủ"
            )
            lines.append(
                f"- Cổng danh tính nguồn: {gate_txt} "
                f"(cos_src {cs_s} so với ngưỡng {thr})"
            )
    lines.append(
        f"- Bộ dò: {', '.join(payload['methods'])} · "
        f"{payload['max_frames']} khung lấy mẫu"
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
        + " | ".join(f"TB {leg.label}" for leg in legs)
        + " | "
        + " | ".join(f"Max {leg.label}" for leg in legs)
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
        goal_desc = (
            "InSwapper-128 (Identity-First)"
            if payload.get("swap_goal", "identity") == "identity"
            else "HyperSwap-256"
        )
        gfp_desc = " + GFPGAN" if payload.get("enhance") else ""
        lines.append(
            f"- Ghép mặt neural ({goal_desc}{gfp_desc}) là kịch bản hiện đại tự tạo; "
            "kết quả không thay cho đánh giá dataset độc lập."
        )
    else:
        lines.append(
            "- Ghép mặt Poisson trong máy là kịch bản deepfake đơn giản; deepfake "
            "hiện đại (diffusion) có thể cho tín hiệu khác."
        )
    lines.append("")
    return "\n".join(lines)


def _scan_control_leg(
    scanner: VideoDeepfakeScanner,
    label: str,
    target_path: Path,
    methods: list[str],
    max_frames: int,
    cancel: threading.Event | None,
    progress_cb: ProgressCB = None,
) -> tuple[VideoScanReport, ControlLeg]:
    """Quét một nhánh video (gốc hoặc deepfake) và chuyển đổi thành ``ControlLeg``."""
    report = scanner.scan(
        target_path, methods=methods, max_frames=max_frames, cancel=cancel,
        progress_cb=progress_cb,
    )
    if isinstance(report, ErrorResult):
        # union-result handling (scan trả ErrorResult | Report), không phải
        # type-check tham số — ValueError đúng ngữ nghĩa lỗi runtime có mã.
        raise ValueError(  # noqa: TRY004
            f"Quét bản {label} thất bại: {report.code.value} — {report.message}"
        )
    return report, _leg_from_scan(label, target_path, report)


def _write_video_control_artifacts(
    out: Path,
    video: Path,
    fake_path: Path,
    clean_scan: VideoScanReport,
    legs: list[ControlLeg],
    synth: dict[str, Any],
    payload: dict[str, Any],
    *,
    donor_bgr: np.ndarray | None = None,
    sample_mask: np.ndarray | None = None,
    sample_heatmap: np.ndarray | None = None,
) -> None:
    """Xuất JSON, Markdown và bảng đối chứng PNG cho vòng kiểm chứng video."""
    clean_leg, fake_leg = legs[0], legs[1]
    json_path = out / f"{video.stem}_control.json"
    md_path = out / f"{video.stem}_control.md"
    md_path.write_text(_markdown_report(legs, synth, payload), encoding="utf-8")

    plate_path = None
    if synth["sample_orig"] is not None and synth["sample_swapped"] is not None:
        clean_vi = VERDICT_LABEL.get(clean_leg.overall, clean_leg.overall)
        fake_vi = VERDICT_LABEL.get(fake_leg.overall, fake_leg.overall)
        orig_lines = [
            f"Dấu hiệu: {clean_vi}",
            f"Khung nghi vấn: {clean_leg.suspicious_frames}/{clean_leg.sampled_frames}",
        ]
        fake_lines = [
            f"Dấu hiệu: {fake_vi}",
            f"Khung nghi vấn: {fake_leg.suspicious_frames}/{fake_leg.sampled_frames}",
        ]
        bar_labels = {
            "deepfake_physics": "Physics CFA/SRM",
            "deepfake_ml": "GenConViT-ED",
            "deepfake_screen": "CoC Xception",
            "deepfake_effort": "Effort CLIP L/14",
            "deepfake": "6 trụ cột DIP",
            "deepfake_ensemble": "Ensemble",
        }
        metric_bars: list[tuple[str, float | None, float | None]] = []
        for spec in (clean_scan.methods or [])[:5]:
            lbl = bar_labels.get(spec, spec)
            orig_lines.append(
                f"{lbl} TB: {_fmt_score(clean_leg.mean_scores.get(spec))}"
            )
            fake_lines.append(f"{lbl} TB: {_fmt_score(fake_leg.mean_scores.get(spec))}")
            metric_bars.append(
                (
                    lbl,
                    clean_leg.mean_scores.get(spec),
                    fake_leg.mean_scores.get(spec),
                )
            )
        plate = render_before_after_comparison_plate(
            synth["sample_orig"],
            synth["sample_swapped"],
            orig_lines,
            fake_lines,
            swapped_mask=sample_mask,
            donor_bgr=donor_bgr,
            heatmap=sample_heatmap,
            fit_metrics=payload.get("face_fit"),
            metric_bars=metric_bars or None,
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


def _abort_if_cancelled(
    cancel: threading.Event | None,
    flag: bool,
    stage: str,
    cleanup_path: Path | None = None,
) -> None:
    if flag or (cancel is not None and cancel.is_set()):
        if cleanup_path is not None:
            cleanup_path.unlink(missing_ok=True)
        raise ValueError(f"Đã huỷ đối chứng video trong lúc {stage}.")


def _sample_fit_and_heatmap(
    synth: dict[str, Any],
    source_bgr: np.ndarray,
    methods: list[str],
    eff_cfg: ThresholdSet,
) -> tuple[dict[str, Any] | None, np.ndarray | None, np.ndarray | None]:
    if synth["sample_orig"] is None or synth["sample_swapped"] is None:
        return None, None, None
    from imageguard.evaluation.swap_goals import compute_facefit_metrics

    face_fit = compute_facefit_metrics(
        synth["sample_swapped"],
        source_bgr,
        synth["sample_orig"],
        swap_meta=synth.get("sample_meta"),
    )
    if "deepfake_physics" not in methods:
        return face_fit, None, None
    try:
        from imageguard.evaluation.camera_deepfake_demo import _sample_physics_heatmap

        mask, heatmap = _sample_physics_heatmap(
            synth["sample_swapped"], list(methods), eff_cfg
        )
        return face_fit, mask, heatmap
    except Exception:  # noqa: BLE001 - heatmap minh họa bổ sung
        return face_fit, None, None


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
    swap_goal: str = "identity",
    boost: int | None = None,
    enhance: bool = False,
    neutralize_donor: bool = False,
    sync_expression: bool = False,
    lossless: bool = False,
    max_synth_frames: int | None = None,
    progress_cb: ProgressCB = None,
    cancel: threading.Event | None = None,
    isolated: bool = False,
) -> dict[str, Any]:
    """Chạy trọn vòng đối chứng và xuất evidence pack (JSON + MD + plate)."""
    video = Path(video_path)
    if engine not in {"poisson", "neural"}:
        raise ValueError(f"engine không hỗ trợ: {engine!r} (poisson|neural)")
    if not video.is_file():
        raise ValueError(f"Không phải file tồn tại: {video.name}")
    if isolated:
        from imageguard.evaluation.video_control_process import run_isolated

        return run_isolated(
            video, Path(out_dir), progress_cb, cancel, source_bgr=source_bgr,
            methods=methods, max_frames=max_frames, cfg=cfg, blend_mode=blend_mode,
            smooth_skin=smooth_skin, enhance_realism=enhance_realism, engine=engine,
            swap_goal=swap_goal, boost=boost, enhance=enhance,
            neutralize_donor=neutralize_donor, sync_expression=sync_expression,
            lossless=lossless, max_synth_frames=max_synth_frames,
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eff_cfg = cfg or load_thresholds()
    scanner = VideoDeepfakeScanner(eff_cfg)
    if methods:
        chosen_methods = list(methods)
    else:
        chosen_methods = [
            "deepfake_physics",
            "deepfake",
            "deepfake_ml",
            "deepfake_screen",
        ]
        try:
            from imageguard.forensics.ml import deepfake_effort

            if deepfake_effort.model_integrity_error() is None:
                chosen_methods.append("deepfake_effort")
        except Exception:
            logging.getLogger(__name__).debug(
                "Effort availability check skipped", exc_info=True
            )

    def _p(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, stage)

    _p(0.02, "quét video gốc")
    clean_scan, clean_leg = _scan_control_leg(
        scanner, "goc", video, chosen_methods, max_frames, cancel,
        progress_cb=lambda f, s: _p(0.02 + 0.32 * f, f"Quét video gốc · {s}"),
    )
    _abort_if_cancelled(
        cancel, bool(getattr(clean_scan, "cancelled", False)), "quét gốc"
    )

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
        swap_goal=swap_goal,
        boost=boost,
        enhance=enhance,
        neutralize_donor=neutralize_donor,
        sync_expression=sync_expression,
        lossless=lossless,
        max_synth_frames=max_synth_frames,
        progress_cb=lambda f, s: _p(0.35 + 0.3 * f, s),
        cancel=cancel,
    )
    fake_path = Path(synth.get("video_out", fake_path))
    _abort_if_cancelled(
        cancel, bool(synth.get("cancelled")), "tổng hợp gắn mặt", fake_path
    )
    if synth["frames_swapped"] == 0:
        fake_path.unlink(missing_ok=True)
        raise ValueError(
            "Không khung nào có mặt để ghép — chọn video có khuôn mặt rõ ràng."
        )

    face_fit, sample_mask, sample_heatmap = _sample_fit_and_heatmap(
        synth, source_bgr, list(clean_scan.methods), eff_cfg
    )

    _p(0.7, "quét video deepfake")
    fake_scan, fake_leg = _scan_control_leg(
        scanner, "deepfake", fake_path, chosen_methods, max_frames, cancel,
        progress_cb=lambda f, s: _p(0.70 + 0.28 * f, f"Quét video deepfake · {s}"),
    )
    _abort_if_cancelled(
        cancel, bool(getattr(fake_scan, "cancelled", False)), "quét deepfake", fake_path
    )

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
        "swap_goal": swap_goal,
        "boost": synth.get("boost", 1 if boost is None else boost),
        "enhance": enhance,
        "lossless": lossless,
        "face_fit": face_fit,
        "synth": {
            "frames_total": synth["frames_total"],
            "frames_with_face": synth["frames_with_face"],
            "frames_swapped": synth["frames_swapped"],
            "source_frames_est": synth.get("source_frames_est"),
            "max_synth_frames": synth.get("max_synth_frames"),
            "truncated": bool(synth.get("truncated")),
            "fake_video": fake_path.name,
            "fake_video_sha256": fake_leg.video_sha256,
        },
        "legs": [_leg_to_dict(leg) for leg in legs],
        "synthetic_disclosure": disclosure_metadata(),
        "disclaimer": CONTROL_DISCLAIMER,
    }
    _p(0.99, "Đang lưu kết quả đối chứng")
    _write_video_control_artifacts(
        out,
        video,
        fake_path,
        clean_scan,
        legs,
        synth,
        payload,
        donor_bgr=source_bgr,
        sample_mask=sample_mask,
        sample_heatmap=sample_heatmap,
    )
    _p(1.0, "done")
    return payload
