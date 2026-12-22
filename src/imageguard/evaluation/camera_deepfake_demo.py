"""Đối chứng khép kín LIVE: chụp burst thật → gắn mặt Deepfake → dò từng khung.

Luồng (một lệnh, không cần file video trước):
  1. Mở webcam/camera USB theo ``device_index``, đọc ``frame_count`` khung
     thật cách nhau ``frame_interval_s`` giây (đủ trôi để có chuyển động tự
     nhiên) — tái dùng burst reader của ``ingest.camera`` (CAP_DSHOW).
  2. Gắn khuôn mặt nguồn vào TỪNG khung (YuNet + CIELab + Poisson — tái dùng
     ``face_swap_demo``); khung không có mặt giữ nguyên và bị loại khỏi
     chân deepfake.
  3. Chạy bộ dò deepfake trên **mỗi khung gốc** và **mỗi khung đã gắn** —
     so sánh điểm từng khung chính là bằng chứng bộ dò phản ứng với dấu
     hiệu do chính máy tạo trên cùng một cảm biến, cùng ánh sáng.
  4. Evidence pack: PNG gốc + PNG deepfake từng khung, JSON, Markdown và
     plate hai cột cho slide.

Module thuần NumPy/OpenCV, KHÔNG phụ thuộc Qt — chạy được CLI, test và
GUI-worker. Tổng hợp deepfake chỉ để TẠO KỊCH BẢN kiểm chứng (cùng triết lý
``face_swap_demo``), không can thiệp logic suy luận.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard import __version__
from imageguard.core.config import ThresholdSet, load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.evaluation.face_swap_demo import (
    prepare_source_face,
    render_before_after_comparison_plate,
    synthesize_face_swap_prepared,
)
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.forensics.registry import load_method
from imageguard.forensics.video.scan import (
    MethodOutcome,
    _apply_physics_corroboration,
    _spec_availability,
)

ProgressCB = Callable[[float, str], None] | None

CAMERA_CONTROL_DISCLAIMER = (
    "Đối chứng trực tiếp trên cảm biến camera: cùng một burst khung thật, "
    "chân gốc so với chân gắn mặt Deepfake tổng hợp trong máy. Chênh lệch điểm "
    "minh hoạ phản ứng của bộ dò trên kịch bản tự tạo — không phải độ chính "
    "xác trên dataset độc lập, không khẳng định mọi deepfake ngoài đời."
)


def _frame_doc(bgr: np.ndarray, index: int) -> ImageDocument:
    h, w = bgr.shape[:2]
    digest = hashlib.sha256(np.ascontiguousarray(bgr)).hexdigest()
    return ImageDocument(
        array=bgr,
        width=w,
        height=h,
        channels=3,
        image_format="camera-frame",
        sha256=digest,
        file_bytes=int(bgr.nbytes),
        file_name=f"camera_burst_f{index:02d}",
        exif={},
    )


_SPEC_TO_METHOD = {
    "deepfake": MethodName.DEEPFAKE_CUES,
    "deepfake_ml": MethodName.DEEPFAKE_ML,
    "deepfake_screen": MethodName.DEEPFAKE_SCREEN_COC,
    "deepfake_physics": MethodName.DEEPFAKE_PHYSICS,
    "deepfake_multicam": MethodName.DEEPFAKE_MULTICAM,
    "deepfake_ensemble": MethodName.DEEPFAKE_ENSEMBLE,
    "aigen_cues": MethodName.AIGEN_CUES,
}
# Ngược lại: giá trị enum → registry spec (khi đọc kết quả AlgorithmResult).
_SPEC_BY_METHOD = {v.value: k for k, v in _SPEC_TO_METHOD.items()}


def _method_enum(spec: str) -> MethodName:
    """Registry spec → MethodName (alias như `deepfake` không trùng giá trị enum)."""
    try:
        return MethodName(spec)
    except ValueError:
        return _SPEC_TO_METHOD.get(spec, MethodName.DEEPFAKE_CUES)


def scan_frame_outcomes(
    bgr: np.ndarray,
    methods: list[str],
    cfg: ThresholdSet,
    cancel: threading.Event | None = None,
) -> list[AlgorithmResult]:
    """Chạy các method dò lên MỘT khung camera; lỗi method không huỷ lô."""
    doc = _frame_doc(bgr, 0)
    results: list[AlgorithmResult] = []
    for spec in methods:
        try:
            results.append(load_method(spec).analyze(doc, cfg, cancel))
        except Exception as exc:  # noqa: BLE001 - method isolation per-frame
            results.append(
                AlgorithmResult(
                    method=_method_enum(spec),
                    verdict=Verdict.ERROR,
                    score=None,
                    score_definition="",
                    evidence={"error": type(exc).__name__},
                    limitations=["method lỗi trên khung camera này"],
                )
            )
    return results


def _save_png(frame: np.ndarray, path: Path) -> None:
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("không mã hoá PNG được khung camera")
    path.write_bytes(buf.tobytes())


def _leg_stats(
    label: str,
    frames: list[np.ndarray],
    methods: list[str],
    cfg: ThresholdSet,
    cancel: threading.Event | None,
) -> dict[str, Any]:
    """Quét từng khung → {verdict, per_frame, mean/max theo method}."""
    per_frame: list[dict[str, Any]] = []
    scores: dict[str, list[float]] = {spec: [] for spec in methods}
    suspicious = 0
    for i, bgr in enumerate(frames):
        outcomes = scan_frame_outcomes(bgr, methods, cfg, cancel)
        frame_verdict = Verdict.NO_INDICATION
        norm_outcomes: list[MethodOutcome] = []
        entry: dict[str, Any] = {"index": i, "methods": {}}
        for res in outcomes:
            # AlgorithmResult.method là giá trị ENUM (vd deepfake_cues);
            # chuẩn hoá về registry spec (vd deepfake) cho khớp keys.
            spec = _SPEC_BY_METHOD.get(res.method.value, res.method.value)
            norm_outcomes.append(
                MethodOutcome(
                    spec=spec,
                    verdict=res.verdict,
                    score=res.score,
                    evidence_summary={
                        "sensor_intact": bool(res.evidence.get("sensor_intact")),
                        "chroma_420_detected": res.evidence.get("chroma_420_detected"),
                    },
                )
            )
            entry["methods"][spec] = {
                "verdict": res.verdict.value,
                "score": None if res.score is None else round(float(res.score), 4),
            }
            if res.score is not None:
                scores[spec].append(float(res.score))
            if res.verdict is Verdict.SUSPICIOUS_INDICATION:
                frame_verdict = Verdict.SUSPICIOUS_INDICATION
            elif (
                res.verdict in {Verdict.INCONCLUSIVE, Verdict.ERROR}
                and frame_verdict is not Verdict.SUSPICIOUS_INDICATION
            ):
                frame_verdict = Verdict.INCONCLUSIVE
        frame_verdict, _demoted, _cleared = _apply_physics_corroboration(
            norm_outcomes, frame_verdict
        )
        if frame_verdict is Verdict.SUSPICIOUS_INDICATION:
            suspicious += 1
        entry["verdict"] = frame_verdict.value
        per_frame.append(entry)

    n = max(len(frames), 1)
    return {
        "label": label,
        "frames": len(frames),
        "suspicious_frames": suspicious,
        "suspicious_ratio": round(suspicious / n, 4) if frames else 0.0,
        "per_frame": per_frame,
        "mean_scores": {
            spec: (round(float(np.mean(v)), 4) if v else None)
            for spec, v in scores.items()
        },
        "max_scores": {
            spec: (round(float(np.max(v)), 4) if v else None)
            for spec, v in scores.items()
        },
    }


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}".replace(".", ",")


def _markdown(payload: dict[str, Any], legs: list[dict[str, Any]]) -> str:
    lines = [
        "# Đối chứng Deepfake trực tiếp trên Camera",
        "",
        f"- Thời điểm: {payload['created_at']}",
        f"- Công cụ: ImageGuard Forensics v{__version__}",
        (
            f"- Camera: device {payload['device_index']} · "
            f"{payload['frame_count']} khung cách nhau {payload['frame_interval_s']}s"
        ),
        f"- Mặt nguồn gắn: {payload['source_face']}",
        (
            f"- Engine ghép mặt: {payload.get('engine', '?')} "
            f"(goal={payload.get('swap_goal', 'identity')}, "
            f"boost={payload.get('boost', 1)})"
        ),
        f"- Bộ dò: {', '.join(payload['methods'])}",
    ]
    fit = payload.get("face_fit")
    if isinstance(fit, dict) and any(
        fit.get(k) is not None for k in ("cos_src", "drift_px", "ssim")
    ):
        lines.append(
            f"- Định lượng khớp mặt: ArcFace cos_src={_fmt(fit.get('cos_src'))} / "
            f"cos_tgt={_fmt(fit.get('cos_tgt'))} · "
            f"trôi mốc={_fmt(fit.get('drift_px'))} px · "
            f"SSIM nền={_fmt(fit.get('ssim'))}"
        )
    lines += [
        "",
        "## Kết quả hai chân",
        "",
        "| Chân | Khung nghi vấn | "
        + " | ".join(f"TB {m}" for m in payload["methods"])
        + " |",
        "| --- " * (2 + len(payload["methods"])) + "|",
    ]
    for leg in legs:
        cells = [
            leg["label"],
            f"{leg['suspicious_frames']}/{leg['frames']}",
        ] + [_fmt(leg["mean_scores"].get(m)) for m in payload["methods"]]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Điểm từng khung",
        "",
        "| Khung | Chân gốc | Chân deepfake |",
        "| --- | --- | --- |",
    ]
    clean, fake = legs[0], legs[1]
    for i in range(max(len(clean["per_frame"]), len(fake["per_frame"]))):
        a = clean["per_frame"][i] if i < len(clean["per_frame"]) else None
        b = fake["per_frame"][i] if i < len(fake["per_frame"]) else None

        # Điểm đại diện của method chính (ưu tiên vật lý cảm biến nếu có).
        def _ml(entry: dict | None) -> str:
            if entry is None:
                return "—"
            for spec in (
                "deepfake_physics",
                "deepfake_ml",
                "deepfake_screen",
                "deepfake",
            ):
                info = entry["methods"].get(spec)
                if info and info["score"] is not None:
                    return _fmt(info["score"])
            return "—"

        lines.append(f"| f{i:02d} | {_ml(a)} | {_ml(b)} |")
    lines += [
        "",
        "## Giới hạn (không overclaim)",
        "",
        f"- {CAMERA_CONTROL_DISCLAIMER}",
        "- Điểm heuristic chưa hiệu chuẩn; khung thật từ burst một phiên chụp.",
        (
            f"- Gắn mặt Neural ({payload.get('swap_goal', 'identity')}, "
            f"boost={payload.get('boost', 2)}) là kịch bản tự tạo; "
            "kết quả không thay thế benchmark dataset độc lập."
            if payload.get("engine") == "neural"
            else "- Gắn mặt Poisson là kịch bản đơn giản; "
            "deepfake hiện đại có thể khác."
        ),
        "",
    ]
    return "\n".join(lines)


def _validate_camera_control(
    device_index: int,
    frame_count: int,
    frame_interval_s: float,
    engine: str,
    methods: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Kiểm tra tiền điều kiện YuNet, tham số camera burst & lọc bộ dò khả dụng."""
    _ = device_index
    yunet_err = yunet_integrity_error()
    if yunet_err is not None:
        raise ValueError(f"Mô hình YuNet chưa sẵn sàng ({yunet_err}).")
    if frame_count < 1:
        raise ValueError("frame_count phải >= 1")
    if not 0.0 < frame_interval_s <= 5.0:
        raise ValueError("frame_interval_s phải trong (0, 5]")
    if engine not in {"poisson", "neural"}:
        raise ValueError(f"engine không hỗ trợ: {engine!r} (poisson|neural)")

    chosen = methods or [
        "deepfake_physics",
        "deepfake",
        "deepfake_ml",
        "deepfake_screen",
    ]
    degraded: list[str] = []
    specs: list[str] = []
    for spec in chosen:
        available, reason = _spec_availability(spec)
        if available:
            specs.append(spec)
        else:
            degraded.append(f"{spec}: {reason}")
    if not specs:
        raise ValueError(
            "mọi bộ dò chọn đều cần model chưa cài — chạy scripts/download_models.py"
        )
    return specs, degraded


def _swap_camera_frames(
    frames: list[np.ndarray],
    source_bgr: np.ndarray,
    *,
    engine: str,
    swap_goal: str,
    boost: int | None,
    enhance: bool | None,
    blend_mode: str,
    smooth_skin: bool,
    progress_cb: ProgressCB,
    cancel: threading.Event | None,
) -> tuple[
    list[np.ndarray],
    np.ndarray | None,
    np.ndarray | None,
    dict[str, Any] | None,
    str,
    int,
    bool,
]:
    """Gắn mặt nguồn lên từng khung camera theo engine ``neural`` hoặc ``poisson``."""
    enhance_flag = False
    eff_boost = int(boost) if boost is not None else 1
    src_fallback = "source"
    if engine == "neural":
        if progress_cb is not None:
            progress_cb(
                0.35,
                f"gắn mặt Deepfake NEURAL (goal={swap_goal}, "
                "68-pt + BiSeNet/XSeg) từng khung",
            )
        from imageguard.evaluation.swap_goals import build_swapper

        swapper, default_boost = build_swapper(swap_goal, allow_fallback=True)
        eff_boost = default_boost if boost is None else int(boost)
        neural_prepared = swapper.prepare_source(source_bgr)
        enhance_flag = False if enhance is None else bool(enhance)
        src_fallback = "neural-source"
        prepared = None
    else:
        if progress_cb is not None:
            progress_cb(0.35, "gắn mặt Deepfake (YuNet + CIELab + Poisson) từng khung")
        prepared = prepare_source_face(source_bgr, label="camera-demo-source")
        src_fallback = prepared.label or "source"
        swapper = None

    swapped: list[np.ndarray] = []
    sample_orig = sample_fake = None
    sample_meta: dict[str, Any] | None = None
    for frame in frames:
        if cancel is not None and cancel.is_set():
            raise ValueError("đã huỷ giữa lúc gắn mặt")
        try:
            if swapper is not None:
                fake_frame, fmeta = swapper.swap(
                    frame,
                    neural_prepared,
                    boost=eff_boost,
                    enhance=enhance_flag,
                )
            else:
                fake_frame, fmeta = synthesize_face_swap_prepared(
                    frame,
                    prepared,
                    blend_mode=blend_mode,
                    smooth_skin=smooth_skin,
                    preserve_glasses=True,
                    glasses_mode="full",
                )
        except ValueError:
            continue  # khung không có mặt — loại khỏi chân deepfake
        swapped.append(fake_frame)
        if sample_orig is None:
            sample_orig = frame
            sample_fake = fake_frame
            sample_meta = fmeta
    if not swapped:
        raise ValueError(
            "không khung camera nào có mặt để gắn — đảm bảo mặt người trong khung"
        )
    return (
        swapped,
        sample_orig,
        sample_fake,
        sample_meta,
        src_fallback,
        eff_boost,
        enhance_flag,
    )


def _sample_physics_heatmap(
    sample_fake: np.ndarray, specs: list[str], cfg: ThresholdSet
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Lấy mask & heatmap CFA/SRM cho khung đại diện nếu ``deepfake_physics`` bật."""
    if "deepfake_physics" not in specs:
        return None, None
    try:
        res = load_method("deepfake_physics").analyze(_frame_doc(sample_fake, 0), cfg)
        return res.mask, res.heatmap
    except Exception:  # noqa: BLE001 - heatmap là minh họa bổ sung
        return None, None


def _write_camera_evidence_pack(
    out: Path,
    payload: dict[str, Any],
    frames: list[np.ndarray],
    swapped: list[np.ndarray],
    sample_orig: np.ndarray | None,
    sample_fake: np.ndarray | None,
    legs: list[dict[str, Any]],
    *,
    donor_bgr: np.ndarray | None = None,
    sample_mask: np.ndarray | None = None,
    sample_heatmap: np.ndarray | None = None,
) -> None:
    """Lưu khung PNG, JSON, Markdown và ảnh đối chứng camera vào ``out``."""
    clean_leg, fake_leg = legs[0], legs[1]
    for i, frame in enumerate(frames):
        _save_png(frame, out / f"camera_orig_f{i:02d}.png")
    for i, frame in enumerate(swapped):
        _save_png(frame, out / f"camera_deepfake_f{i:02d}.png")
    json_path = out / "camera_control.json"
    (out / "camera_control.md").write_text(
        _markdown(payload, legs),
        encoding="utf-8",
    )
    plate_path = None
    if sample_orig is not None and sample_fake is not None:
        bar_labels = (
            ("deepfake_physics", "Physics CFA/SRM"),
            ("deepfake_ml", "GenConViT-ED"),
            ("deepfake_screen", "CoC Xception"),
            ("deepfake", "6 trụ cột DIP"),
        )
        metric_bars = [
            (
                lbl,
                clean_leg["mean_scores"].get(spec),
                fake_leg["mean_scores"].get(spec),
            )
            for spec, lbl in bar_labels
            if spec in payload["methods"]
        ]
        orig_lines = [
            f"Nghi vấn: {clean_leg['suspicious_frames']}/{clean_leg['frames']} khung",
        ]
        fake_lines = [
            f"Nghi vấn: {fake_leg['suspicious_frames']}/{fake_leg['frames']} khung",
        ]
        for spec, lbl in bar_labels:
            if spec in payload["methods"]:
                orig_lines.append(
                    f"{lbl} TB: {_fmt(clean_leg['mean_scores'].get(spec))}"
                )
                fake_lines.append(
                    f"{lbl} TB: {_fmt(fake_leg['mean_scores'].get(spec))}"
                )
        plate = render_before_after_comparison_plate(
            sample_orig,
            sample_fake,
            orig_lines,
            fake_lines,
            swapped_mask=sample_mask,
            donor_bgr=donor_bgr,
            heatmap=sample_heatmap,
            fit_metrics=payload.get("face_fit"),
            metric_bars=metric_bars or None,
            title="ImageGuard — Đối chứng Camera sống: khung gốc vs gắn mặt Deepfake",
        )
        plate_path = out / "camera_control_plate.png"
        _save_png(plate, plate_path)

    payload["evidence_files"] = {
        "json": json_path.name,
        "markdown": "camera_control.md",
        "plate": plate_path.name if plate_path else None,
        "frames_dir": str(out),
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def run_camera_deepfake_control(
    device_index: int,
    source_bgr: np.ndarray,
    out_dir: str | Path,
    *,
    frame_count: int = 5,
    frame_interval_s: float = 0.6,
    warmup_frames: int = 3,
    methods: list[str] | None = None,
    cfg: ThresholdSet | None = None,
    blend_mode: str = "poisson",
    smooth_skin: bool = True,
    engine: str = "poisson",
    swap_goal: str = "identity",
    boost: int | None = None,
    enhance: bool | None = None,
    source_face_label: str = "",
    progress_cb: ProgressCB = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Chạy trọn vòng đối chứng camera; trả payload (đồng bộ JSON đã ghi)."""
    specs, degraded = _validate_camera_control(
        device_index, frame_count, frame_interval_s, engine, methods
    )
    cfg = cfg or load_thresholds()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _p(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, stage)

    # --- 1. burst camera thật ---
    from imageguard.ingest.camera import _read_spaced_frame_burst_from_device

    _p(0.05, f"mở camera {device_index} và chụp burst {frame_count} khung")
    try:
        frames, _times = _read_spaced_frame_burst_from_device(
            device_index,
            warmup_frames,
            frame_count,
            frame_interval_s,
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"camera {device_index} không chụp được: {exc}") from exc
    if not frames:
        raise ValueError("camera không trả về khung nào")

    # --- 2. gắn mặt deepfake từng khung ---
    (
        swapped,
        sample_orig,
        sample_fake,
        sample_meta,
        src_fallback,
        eff_boost,
        enhance_flag,
    ) = _swap_camera_frames(
        frames,
        source_bgr,
        engine=engine,
        swap_goal=swap_goal,
        boost=boost,
        enhance=enhance,
        blend_mode=blend_mode,
        smooth_skin=smooth_skin,
        progress_cb=progress_cb,
        cancel=cancel,
    )

    face_fit: dict[str, Any] | None = None
    sample_mask = sample_heatmap = None
    if sample_orig is not None and sample_fake is not None:
        from imageguard.evaluation.swap_goals import compute_facefit_metrics

        face_fit = compute_facefit_metrics(
            sample_fake, source_bgr, sample_orig, swap_meta=sample_meta
        )
        sample_mask, sample_heatmap = _sample_physics_heatmap(sample_fake, specs, cfg)

    # --- 3. dò từng khung hai chân ---
    _p(0.6, "chạy bộ dò trên từng khung (gốc)")
    clean_leg = _leg_stats("goc", frames, specs, cfg, cancel)
    _p(0.8, "chạy bộ dò trên từng khung (deepfake)")
    fake_leg = _leg_stats("deepfake", swapped, specs, cfg, cancel)

    legs = [clean_leg, fake_leg]
    fh, fw = frames[0].shape[:2]
    payload: dict[str, Any] = {
        "kind": "camera_deepfake_control",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "device_index": int(device_index),
        "frame_count": len(frames),
        "frame_width": int(fw),
        "frame_height": int(fh),
        "frame_interval_s": frame_interval_s,
        "warmup_frames": warmup_frames,
        "source_face": source_face_label or src_fallback,
        "blend_mode": blend_mode,
        "smooth_skin": smooth_skin,
        "engine": engine,
        "swap_goal": swap_goal,
        "boost": eff_boost,
        "enhance": enhance_flag,
        "face_fit": face_fit,
        "methods": specs,
        "legs": legs,
        "disclaimer": CAMERA_CONTROL_DISCLAIMER,
    }
    for entry in degraded:
        payload.setdefault("limitations", []).append(
            f"bỏ method chưa sẵn sàng — {entry}"
        )

    _write_camera_evidence_pack(
        out,
        payload,
        frames,
        swapped,
        sample_orig,
        sample_fake,
        legs,
        donor_bgr=source_bgr,
        sample_mask=sample_mask,
        sample_heatmap=sample_heatmap,
    )
    _p(1.0, "done")
    return payload


def _multi_markdown(combined: dict[str, Any]) -> str:
    """Bảng tổng hợp chéo nhiều thiết bị camera cho báo cáo."""
    methods = combined["methods"]
    lines = [
        "# Đối chứng Deepfake đa Camera (sống)",
        "",
        f"- Thời điểm: {combined['created_at']}",
        f"- Công cụ: ImageGuard Forensics v{__version__}",
        (
            "- Thiết bị: "
            f"{', '.join(f'device {d}' for d in combined['device_indices'])} · "
            f"{combined['frame_count']} khung/camera, cách "
            f"{combined['frame_interval_s']}s"
        ),
        f"- Mặt nguồn gắn: {combined['source_face']}",
        f"- Bộ dò: {', '.join(methods)}",
        "",
        "| Camera | Chân | Khung nghi vấn | "
        + " | ".join(f"TB {m}" for m in methods)
        + " |",
        "| --- " * (3 + len(methods)) + "|",
    ]
    for device in combined["devices"]:
        for leg in device["legs"]:
            cells = [
                f"dev {device['device_index']}",
                leg["label"],
                f"{leg['suspicious_frames']}/{leg['frames']}",
            ]
            cells += [_fmt(leg["mean_scores"].get(m)) for m in methods]
            lines.append("| " + " | ".join(cells) + " |")
    for fail in combined["failures"]:
        cells = [f"dev {fail['device_index']}", "lỗi", fail["message"]]
        cells += ["—"] * len(methods)
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Evidence từng camera nằm trong thư mục con ``dev<index>/``:",
        "PNG khung gốc + khung gắn, JSON, Markdown, plate slide.",
        "",
        "## Giới hạn (không overclaim)",
        "",
        f"- {CAMERA_CONTROL_DISCLAIMER}",
        "- Mỗi camera chạy một vòng đối chứng độc lập trên chính cảm biến đó.",
        "",
    ]
    return "\n".join(lines)


def run_multi_camera_deepfake_control(
    device_indices: list[int],
    source_bgr: np.ndarray,
    out_dir: str | Path,
    *,
    frame_count: int = 5,
    frame_interval_s: float = 0.6,
    warmup_frames: int = 3,
    methods: list[str] | None = None,
    cfg: ThresholdSet | None = None,
    blend_mode: str = "poisson",
    smooth_skin: bool = True,
    engine: str = "poisson",
    swap_goal: str = "identity",
    boost: int | None = None,
    enhance: bool | None = None,
    source_face_label: str = "",
    progress_cb: ProgressCB = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Chạy vòng đối chứng trên NHIỀU camera (webcam + camera USB ngoài).

    Mỗi ``device_index`` có thư mục evidence riêng ``dev<index>/``; một camera
    lỗi (bận/chiếm dụng/không có mặt trong khung) KHÔNG huỷ các camera còn
    lại — lỗi được ghi vào ``failures`` của payload tổng hợp.
    """
    if not device_indices:
        raise ValueError("danh sách device_indices rỗng — cần ít nhất một camera")
    seen: set[int] = set()
    for idx in device_indices:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(f"device index không hợp lệ: {idx!r}")
        if idx in seen:
            raise ValueError(f"device index trùng lặp: {idx}")
        seen.add(idx)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(device_indices)
    devices: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for slot, idx in enumerate(device_indices):
        if cancel is not None and cancel.is_set():
            break
        lo, hi = slot / n, (slot + 1) / n

        def _cb(
            frac: float, stage: str, _lo: float = lo, _hi: float = hi, _idx: int = idx
        ) -> None:
            if progress_cb is not None:
                progress_cb(_lo + (_hi - _lo) * frac, f"[camera {_idx}] {stage}")

        try:
            payload = run_camera_deepfake_control(
                idx,
                source_bgr,
                out / f"dev{idx}",
                frame_count=frame_count,
                frame_interval_s=frame_interval_s,
                warmup_frames=warmup_frames,
                methods=methods,
                cfg=cfg,
                blend_mode=blend_mode,
                smooth_skin=smooth_skin,
                engine=engine,
                swap_goal=swap_goal,
                boost=boost,
                enhance=enhance,
                source_face_label=source_face_label,
                progress_cb=_cb,
                cancel=cancel,
            )
        except ValueError as exc:
            failures.append(
                {
                    "device_index": idx,
                    "status": "error",
                    "message": str(exc),
                }
            )
            continue
        devices.append(
            {
                "device_index": idx,
                "status": "ok",
                "frame_width": payload["frame_width"],
                "frame_height": payload["frame_height"],
                "legs": payload["legs"],
                "face_fit": payload.get("face_fit"),
                "evidence_dir": f"dev{idx}",
            }
        )

    combined: dict[str, Any] = {
        "kind": "camera_multi_deepfake_control",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "device_indices": list(device_indices),
        "frame_count": frame_count,
        "frame_interval_s": frame_interval_s,
        "source_face": source_face_label or "source",
        "methods": methods
        or ["deepfake_physics", "deepfake", "deepfake_ml", "deepfake_screen"],
        "devices": devices,
        "failures": failures,
        "evidence_dir": str(out),
        "disclaimer": CAMERA_CONTROL_DISCLAIMER,
    }
    plate_name = None
    for device in devices:
        src_plate = out / str(device["evidence_dir"]) / "camera_control_plate.png"
        if src_plate.is_file():
            dest_plate = out / "camera_multi_control_plate.png"
            dest_plate.write_bytes(src_plate.read_bytes())
            plate_name = dest_plate.name
            break
    combined["evidence_files"] = {
        "json": "camera_multi_control.json",
        "markdown": "camera_multi_control.md",
        "plate": plate_name,
    }
    (out / "camera_multi_control.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (out / "camera_multi_control.md").write_text(
        _multi_markdown(combined),
        encoding="utf-8",
    )
    return combined


def _cross_markdown(payload: dict[str, Any]) -> str:
    """Báo cáo Markdown đặt cạnh JSON của vòng tráo mặt hai camera."""

    def _cos(pair: dict[str, Any]) -> str:
        value = pair.get("cos_id")
        return "—" if value is None else f"{float(value):.3f}"

    real = payload["real_pair"]
    fake = payload["fake_pair"]
    lines = [
        "# Đối chứng tráo mặt đa camera",
        "",
        f"- Thời điểm: {payload['created_at']}",
        f"- Công cụ: ImageGuard Forensics v{__version__}",
        (
            f"- Camera: dev {payload['primary_index']} và "
            f"dev {payload['secondary_index']}"
        ),
        f"- Engine: {payload['engine']} ({payload['swap_goal']})",
        f"- ArcFace cos_id cặp thật: {_cos(real)} · verdict {real.get('verdict')}",
        f"- ArcFace cos_id cặp tráo: {_cos(fake)} · verdict {fake.get('verdict')}",
        f"- Plate: {', '.join(payload['plates'])}",
        "",
        f"- {payload['disclaimer']}",
        "",
    ]
    return "\n".join(lines)


def _extract_dual_split_x(raw: bytes, width: int) -> int:
    from io import BytesIO

    from PIL import Image

    from imageguard.core.io import _capture_layout

    split_x = width // 2
    with Image.open(BytesIO(raw)) as im:
        _ly, sp = _capture_layout(im.info, im.size, im.getexif().get(274, 1))
        if isinstance(sp, int) and 0 < sp < width:
            split_x = sp
    return split_x


def _synthesize_cross_camera_target(
    right_real: np.ndarray,
    source_bgr: np.ndarray,
    *,
    engine: str,
    swap_goal: str,
    enhance: bool | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if engine == "neural":
        from imageguard.evaluation.swap_goals import build_swapper

        sw, def_boost = build_swapper(swap_goal, allow_fallback=True)
        prep = sw.prepare_source(source_bgr)
        # Preserve the camera rim in the original alignment. A second TPS
        # warp can displace the generated glasses before the rim is restored.
        return sw.swap(
            right_real,
            prep,
            boost=def_boost,
            nonrigid_align=False,
            sharpen=True,
            enhance=bool(enhance),
        )
    prep_c = prepare_source_face(source_bgr, label="cross-cam-source")
    return synthesize_face_swap_prepared(
        right_real,
        prep_c,
        preserve_glasses=True,
        glasses_mode="full",
    )


def _check_cross_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise ValueError("đã huỷ đối chứng đa camera")


def run_cross_camera_deepfake_control(
    primary_index: int,
    secondary_index: int,
    source_bgr: np.ndarray,
    out_dir: str | Path,
    *,
    engine: str = "neural",
    swap_goal: str = "identity",
    enhance: bool | None = None,
    cfg: ThresholdSet | None = None,
    progress_cb: ProgressCB = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Đối chứng đa camera đồng bộ: chụp 2 camera thật → tráo mặt phụ → dò chéo."""
    from imageguard.evaluation.swap_goals import compute_facefit_metrics
    from imageguard.forensics.ml.multi_camera_forensics import (
        analyze_dual_camera_pair,
        render_multicam_verification_plate,
    )
    from imageguard.ingest.camera import (
        _save_lossless_png,
        capture_dual_device_frames,
    )

    yunet_err = yunet_integrity_error()
    if yunet_err is not None:
        raise ValueError(f"Mô hình YuNet chưa sẵn sàng ({yunet_err}).")
    cfg = cfg or load_thresholds()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _p(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, stage)

    _p(0.1, f"chụp đồng bộ 2 camera dev {primary_index} & dev {secondary_index}")
    dual_path = capture_dual_device_frames(primary_index, secondary_index, out_dir=out)
    raw = dual_path.read_bytes()
    dual_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if dual_bgr is None:
        raise ValueError("Không giải mã được ảnh Dual-Camera.")
    split_x = _extract_dual_split_x(raw, dual_bgr.shape[1])

    left_real = dual_bgr[:, :split_x].copy()
    right_real = dual_bgr[:, split_x:].copy()
    _check_cross_cancel(cancel)

    _p(0.35, "tổng hợp gắn mặt Deepfake lên Camera phụ")
    right_fake, swap_meta = _synthesize_cross_camera_target(
        right_real, source_bgr, engine=engine, swap_goal=swap_goal, enhance=enhance
    )
    _check_cross_cancel(cancel)

    face_fit = compute_facefit_metrics(
        right_fake, source_bgr, right_real, swap_meta=swap_meta
    )
    tampered_dual_path = _save_lossless_png(
        np.hstack([left_real, right_fake]),
        out,
        f"camera_dual_dev{int(primary_index)}_dev{int(secondary_index)}_tampered",
        capture_layout="dual_side_by_side",
        capture_split_x=int(left_real.shape[1]),
    )

    _p(0.65, "chạy đối chiếu chéo ArcFace Identity + Physics CFA/SRM cho 2 cặp")
    real_pair = analyze_dual_camera_pair(
        left_real,
        right_real,
        cfg,
        cancel,
        left_label=f"Camera {primary_index} (Thật)",
        right_label=f"Camera {secondary_index} (Thật)",
    )
    _check_cross_cancel(cancel)
    fake_pair = analyze_dual_camera_pair(
        left_real,
        right_fake,
        cfg,
        cancel,
        left_label=f"Camera {primary_index} (Thật)",
        right_label=f"Camera {secondary_index} (Deepfake)",
    )

    real_plate = render_multicam_verification_plate(
        left_real,
        right_real,
        real_pair,
        title=f"Đa Camera THẬT — dev {primary_index} vs dev {secondary_index}",
    )
    fake_plate = render_multicam_verification_plate(
        left_real,
        right_fake,
        fake_pair,
        title=(
            f"Đa Camera NGHI VẤN — dev {primary_index} (Thật) vs "
            f"dev {secondary_index} (Swap)"
        ),
    )
    _save_png(real_plate, out / "multicam_real_plate.png")
    _save_png(fake_plate, out / "multicam_fake_plate.png")

    def _serialize(res: dict[str, Any]) -> dict[str, Any]:
        out_d = dict(res)
        out_d["verdict"] = (
            res["verdict"].value
            if hasattr(res["verdict"], "value")
            else str(res["verdict"])
        )
        return out_d

    payload = {
        "kind": "cross_camera_deepfake_control",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "primary_index": int(primary_index),
        "secondary_index": int(secondary_index),
        "engine": engine,
        "swap_goal": swap_goal,
        "face_fit": face_fit,
        "real_dual_path": str(dual_path),
        "tampered_dual_path": str(tampered_dual_path),
        "real_pair": _serialize(real_pair),
        "fake_pair": _serialize(fake_pair),
        "plates": ["multicam_real_plate.png", "multicam_fake_plate.png"],
        "disclaimer": CAMERA_CONTROL_DISCLAIMER,
        "evidence_files": {
            "json": "cross_camera_control.json",
            "markdown": "cross_camera_control.md",
            "plate": "multicam_fake_plate.png",
        },
    }
    (out / "cross_camera_control.md").write_text(
        _cross_markdown(payload),
        encoding="utf-8",
    )
    (out / "cross_camera_control.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    _p(1.0, "done")
    return payload
