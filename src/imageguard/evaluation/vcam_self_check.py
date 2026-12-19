"""Tự kiểm tra OBS readback đa khung trong tiến trình con ngắn hạn (Qt-free).

Vì sao tách tiến trình: Effort ONNX ~606 MB + ORT arena/CUDA context ~1,2 GB
không được giữ trong tiến trình UI (sẽ phình RSS và tranh `_DETECTOR_LOCK`/GIL
với detector live); child tự thoát sau khi trả kết quả thuần dữ liệu.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from imageguard.core.enums import Verdict

VCAM_CHECK_METHODS = ("deepfake_effort", "deepfake_physics")
DEFAULT_TIMEOUT_S = 45.0


@dataclass(slots=True)
class _VcamCheckOutcome:
    """Outcome đã tổng hợp qua nhiều khung cho nhãn tự kiểm tra."""

    spec: str
    verdict: Any
    score: float | None = None


@dataclass(slots=True)
class _VcamCheckResult:
    verdict: Any
    outcomes: list[_VcamCheckOutcome]
    frames_used: int = 1
    frames_analyzed: int = 1
    notes: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)
    readback_detail: str = ""
    fallback_from_readback: bool = False


class VcamCheckCancelled(RuntimeError):
    """Người dùng đóng dialog/hủy: không phải lỗi model."""


class VcamCheckError(RuntimeError):
    """Lỗi/timeout khi chạy tiến trình tự kiểm tra."""


def _vcam_verdict_str(value: Any) -> str:
    if value is None:
        return ""
    raw = getattr(value, "value", value)
    return str(raw)


def _vcam_majority_verdict(values: list[Any]) -> Verdict:
    """Bầu verdict theo đa số; skip NOT_APPLICABLE/ERROR; hòa -> INCONCLUSIVE."""
    raw = [_vcam_verdict_str(v) for v in values]
    raw = [v for v in raw if v and v not in ("not_applicable", "error")]
    if not raw:
        return Verdict.NOT_APPLICABLE
    counts = Counter(raw)
    best = max(counts.values())
    winners = [k for k, c in counts.items() if c == best]
    if len(winners) == 1:
        with contextlib.suppress(ValueError):
            return Verdict(winners[0])
    return Verdict.INCONCLUSIVE


def _vcam_frame_usable(result: Any) -> bool:
    face_count = getattr(result, "face_count", None)
    if isinstance(face_count, int) and face_count <= 0:
        return False
    for outcome in getattr(result, "outcomes", None) or ():
        score = getattr(outcome, "score", None)
        verdict = _vcam_verdict_str(getattr(outcome, "verdict", None))
        if score is not None and verdict not in ("not_applicable", "error"):
            return True
    return False


def _vcam_check_cfg(cfg: Any) -> Any:
    """Self-check chỉ chấm mặt chính (max_faces=1), không sửa cfg gốc."""
    try:
        from imageguard.core.config import clone_with_overrides

        return clone_with_overrides(
            cfg,
            {
                "deepfake_effort": {"max_faces": 1},
                "deepfake_physics": {"max_faces": 1},
            },
        )
    except Exception:  # noqa: BLE001 - cfg giả trong test -> giữ nguyên
        return cfg


def _vcam_check_frame_count() -> int:
    try:
        value = int(os.getenv("IMAGEGUARD_VCAM_CHECK_FRAMES", "3"))
    except ValueError:
        value = 3
    return max(1, min(5, value))


def _vcam_check_timeout_s(sample_frames: int = 1) -> float:
    raw = os.getenv("IMAGEGUARD_VCAM_CHECK_TIMEOUT_S")
    if raw is None:
        # Nạp model lần đầu + hash 606 MB đã tốn ~10–20 s; mỗi khung thêm ~8 s.
        frames = max(1, min(5, int(sample_frames)))
        value = DEFAULT_TIMEOUT_S + 8.0 * (frames - 1)
    else:
        try:
            value = float(raw)
        except ValueError:
            value = DEFAULT_TIMEOUT_S
    return max(10.0, min(180.0, value))


def _vcam_effort_thresholds(cfg: Any) -> tuple[float, float]:
    """``(real_thresh, fake_thresh)`` của Effort từ cfg; fallback đúng default config."""
    try:
        real = float(cfg.value("deepfake_effort", "real_thresh"))
        fake = float(cfg.value("deepfake_effort", "fake_thresh"))
        if math.isfinite(real) and math.isfinite(fake) and 0.0 <= real < fake <= 1.0:
            return real, fake
    except Exception:  # noqa: BLE001 - cfg giả trong test chỉ dùng default
        return 0.55, 0.78
    return 0.55, 0.78


def _vcam_effort_verdict(score: float, thresholds: tuple[float, float]) -> Verdict:
    real_thresh, fake_thresh = thresholds
    if score >= fake_thresh:
        return Verdict.SUSPICIOUS_INDICATION
    if score <= real_thresh:
        return Verdict.NO_INDICATION
    return Verdict.INCONCLUSIVE


def _vcam_aggregate_results(
    results: list[Any],
    *,
    degraded: tuple[str, ...] | list[str] = (),
    readback_detail: str = "",
    fallback_from_readback: bool = False,
    effort_thresholds: tuple[float, float] | None = None,
) -> _VcamCheckResult:
    """Tổng hợp nhiều FrameScanResult: lọc khung không mặt, median điểm, đa số verdict.

    Trên OBS readback (4:2:0) Effort là model quyết định chính; Physics chỉ tham
    khảo, không tự nâng verdict khi Effort đã chấm được. Nếu thiếu Effort thì
    fallback verdict đa số và ghi rõ cảnh báo degraded.
    """
    analyzed = len(results)
    if not results:
        return _VcamCheckResult(
            verdict=Verdict.INCONCLUSIVE,
            outcomes=[],
            frames_used=0,
            frames_analyzed=0,
            notes=["không có khung hợp lệ"],
            degraded=list(degraded),
            readback_detail=readback_detail,
            fallback_from_readback=fallback_from_readback,
        )
    usable_idx = [i for i, res in enumerate(results) if _vcam_frame_usable(res)]
    if len(usable_idx) >= 2:
        sharp = [
            (i, float(getattr(results[i], "sharpness", 0.0) or 0.0))
            for i in usable_idx
        ]
        max_sharp = max(s for _, s in sharp)
        if max_sharp > 0.0:
            kept = [i for i, s in sharp if s >= 0.25 * max_sharp]
            if kept:
                usable_idx = kept
    degraded_list = [str(x) for x in (degraded or ())]
    thresholds = effort_thresholds if effort_thresholds is not None else (0.55, 0.78)
    notes: list[str] = []
    if not usable_idx:
        verdict = _vcam_majority_verdict(
            [getattr(res, "verdict", None) for res in results]
        )
        all_outcomes = [
            o
            for res in results
            for o in (getattr(res, "outcomes", None) or ())
        ]
        all_errors = bool(all_outcomes) and all(
            _vcam_verdict_str(getattr(o, "verdict", None)) == "error"
            for o in all_outcomes
        )
        if all_errors:
            verdict = Verdict.ERROR
            notes.append("model báo lỗi trên các khung — chưa chấm được")
        elif (
            verdict is Verdict.NOT_APPLICABLE
            or all(
                _vcam_verdict_str(getattr(res, "verdict", None))
                in ("", "not_applicable", "error")
                for res in results
            )
        ):
            verdict = Verdict.NOT_APPLICABLE
            notes.append("không thấy mặt rõ")
        outcomes = [
            _VcamCheckOutcome(
                spec=str(getattr(o, "spec", "")),
                verdict=getattr(o, "verdict", None),
                score=None,
            )
            for o in (getattr(results[0], "outcomes", None) or ())
        ]
        return _VcamCheckResult(
            verdict=verdict,
            outcomes=outcomes,
            frames_used=0,
            frames_analyzed=analyzed,
            notes=notes,
            degraded=degraded_list,
            readback_detail=readback_detail,
            fallback_from_readback=fallback_from_readback,
        )

    specs: list[str] = []
    for i in usable_idx:
        for outcome in getattr(results[i], "outcomes", None) or ():
            spec = str(getattr(outcome, "spec", ""))
            if spec and spec not in specs:
                specs.append(spec)
    aggregated: list[_VcamCheckOutcome] = []
    effort_had_error = False
    for spec in specs:
        entries: list[tuple[Any, float | None]] = []
        for i in usable_idx:
            for outcome in getattr(results[i], "outcomes", None) or ():
                if str(getattr(outcome, "spec", "")) == spec:
                    score = getattr(outcome, "score", None)
                    entries.append((getattr(outcome, "verdict", None), score))
        if not entries:
            continue
        raw_verdicts = [_vcam_verdict_str(v) for v, _s in entries]
        if spec == "deepfake_effort" and "error" in raw_verdicts:
            effort_had_error = True
        scores = [
            float(score)
            for verdict, score in entries
            if isinstance(score, (int, float))
            and math.isfinite(float(score))
            and _vcam_verdict_str(verdict) not in ("error", "not_applicable", "")
        ]
        median_score = round(float(statistics.median(scores)), 6) if scores else None
        if spec == "deepfake_effort" and median_score is not None:
            # Verdict Effort phải khớp điểm trung vị hiển thị trên UI; nếu không,
            # đa số verdict cũ có thể mâu thuẫn với điểm (vd 0,50 nhưng "chưa đủ cơ sở").
            aggregated_verdict = _vcam_effort_verdict(median_score, thresholds)
        elif (
            spec == "deepfake_effort"
            and raw_verdicts
            and all(v == "error" for v in raw_verdicts)
        ):
            aggregated_verdict = Verdict.ERROR
        else:
            aggregated_verdict = _vcam_majority_verdict([v for v, _s in entries])
        aggregated.append(
            _VcamCheckOutcome(
                spec=spec,
                verdict=aggregated_verdict,
                score=median_score,
            )
        )
    if len(usable_idx) == 1 and analyzed > 1:
        notes.append("chỉ 1 khung đủ nét — kết quả kém ổn định")

    effort = next((o for o in aggregated if o.spec == "deepfake_effort"), None)
    physics = next((o for o in aggregated if o.spec == "deepfake_physics"), None)
    effort_scored = (
        effort is not None
        and effort.score is not None
        and _vcam_verdict_str(effort.verdict) not in ("not_applicable", "error", "")
    )
    if effort_scored:
        final = Verdict(_vcam_verdict_str(effort.verdict))
        if (
            physics is not None
            and _vcam_verdict_str(physics.verdict) == "suspicious_indication"
            and final is not Verdict.SUSPICIOUS_INDICATION
        ):
            notes.append("Physics nghi vấn chỉ để tham khảo (OBS 4:2:0)")
        if effort_had_error:
            notes.append("một số khung Effort lỗi — đã bỏ qua khi tính trung vị")
    else:
        final = _vcam_majority_verdict(
            [getattr(results[i], "verdict", None) for i in usable_idx]
        )
        if degraded_list or effort is None:
            notes.append("thiếu model Effort — chỉ chấm Physics (kém tin cậy sau nén OBS)")
        elif _vcam_verdict_str(effort.verdict) == "error" or effort_had_error:
            notes.append("Effort báo lỗi — chỉ Physics tham khảo")
        elif _vcam_verdict_str(effort.verdict) == "not_applicable":
            notes.append("Effort không chấm được — chỉ Physics tham khảo")
    return _VcamCheckResult(
        verdict=final,
        outcomes=aggregated,
        frames_used=len(usable_idx),
        frames_analyzed=analyzed,
        notes=notes,
        degraded=degraded_list,
        readback_detail=readback_detail,
        fallback_from_readback=fallback_from_readback,
    )


def _coerce_verdict(value: Any) -> Any:
    if value is None:
        return None
    try:
        return Verdict(str(value))
    except ValueError:
        return value


def result_to_payload(result: _VcamCheckResult) -> dict[str, Any]:
    """Chuyển kết quả thành dict thuần để gửi qua pipe tiến trình con."""
    return {
        "verdict": _vcam_verdict_str(result.verdict) or None,
        "outcomes": [
            {
                "spec": str(o.spec),
                "verdict": _vcam_verdict_str(o.verdict) or None,
                "score": o.score,
            }
            for o in result.outcomes
        ],
        "frames_used": int(result.frames_used),
        "frames_analyzed": int(result.frames_analyzed),
        "notes": [str(n) for n in result.notes],
        "degraded": [str(d) for d in result.degraded],
        "readback_detail": str(result.readback_detail),
        "fallback_from_readback": bool(result.fallback_from_readback),
    }


def result_from_payload(data: dict[str, Any]) -> _VcamCheckResult:
    return _VcamCheckResult(
        verdict=_coerce_verdict(data.get("verdict")),
        outcomes=[
            _VcamCheckOutcome(
                spec=str(o.get("spec", "")),
                verdict=_coerce_verdict(o.get("verdict")),
                score=o.get("score"),
            )
            for o in (data.get("outcomes") or [])
            if isinstance(o, dict)
        ],
        frames_used=int(data.get("frames_used", 0)),
        frames_analyzed=int(data.get("frames_analyzed", 0)),
        notes=[str(n) for n in (data.get("notes") or [])],
        degraded=[str(d) for d in (data.get("degraded") or [])],
        readback_detail=str(data.get("readback_detail", "")),
        fallback_from_readback=bool(data.get("fallback_from_readback", False)),
    )


def _set_below_normal_priority() -> None:
    if sys.platform != "win32":
        return
    with contextlib.suppress(Exception):
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)


def _vcam_self_check_child(conn: Any, request: dict[str, Any]) -> None:
    """Entrypoint child (spawn): readback OBS → chấm Effort+Physics → trả dict."""
    try:
        _set_below_normal_priority()
        # Giới hạn thread/arena trong child để không bóp CPU/RAM của live swap.
        os.environ["IMAGEGUARD_ORT_INTRA_THREADS"] = "2"
        os.environ["IMAGEGUARD_ORT_COMPACT"] = "1"
        from imageguard.core.config import ThresholdSet, load_thresholds
        from imageguard.evaluation.virtual_camera import (
            capture_obs_readback,
            capture_obs_readback_frames,
        )
        from imageguard.forensics.video import FrameAnalyzer

        raw_cfg = request.get("cfg_raw")
        if isinstance(raw_cfg, dict):
            cfg: Any = ThresholdSet(
                raw=raw_cfg, config_hash=str(request.get("cfg_hash", ""))
            )
        else:
            cfg = load_thresholds()

        def progress(message: str) -> None:
            with contextlib.suppress(Exception):
                conn.send(("progress", str(message)))

        frame = request["frame"]
        readback = bool(request.get("readback", False))
        sample_frames = max(1, int(request.get("sample_frames", 3)))
        source = "submitted"
        readback_index: int | None = None
        readback_detail = ""
        fallback_from_readback = False
        frames: list[np.ndarray] = [frame]
        if readback:
            progress("Đang đọc lại OBS Virtual Camera…")
            try:
                if sample_frames <= 1:
                    single, idx, detail = capture_obs_readback(
                        frame,
                        start_index=int(request.get("start_index", 2)),
                        skip_index=request.get("skip_index"),
                        preferred_index=request.get("preferred_index"),
                    )
                    captured = (
                        [single] if single is not None and idx is not None else []
                    )
                else:
                    captured, idx, detail = capture_obs_readback_frames(
                        frame,
                        frames=sample_frames,
                        start_index=int(request.get("start_index", 2)),
                        skip_index=request.get("skip_index"),
                        preferred_index=request.get("preferred_index"),
                    )
            except Exception:  # noqa: BLE001 - fallback khung gửi trước OBS
                captured, idx, detail = [], None, "obs_readback_exception"
            if captured and idx is not None:
                frames = list(captured)
                source = "obs_readback"
                readback_index = int(idx)
            else:
                readback_detail = str(detail or "")
                fallback_from_readback = True

        analyzer = FrameAnalyzer(list(VCAM_CHECK_METHODS), _vcam_check_cfg(cfg))
        results: list[Any] = []
        total = len(frames)
        source_name = (
            "obs-virtual-camera-readback"
            if source == "obs_readback"
            else "virtual-camera-submitted"
        )
        for i, captured_frame in enumerate(frames):
            progress(f"Đang chấm khung {i + 1}/{total} bằng model…")
            results.append(analyzer.analyze(captured_frame, source_name=source_name))
            if i + 1 < total:
                # Nhường CPU một nhịp ngắn giữa các khung để live không khựng.
                time.sleep(0.12)
        result = _vcam_aggregate_results(
            results,
            degraded=tuple(getattr(analyzer, "degraded", ()) or ()),
            readback_detail=readback_detail,
            fallback_from_readback=fallback_from_readback,
            effort_thresholds=_vcam_effort_thresholds(cfg),
        )
        conn.send(
            (
                "done",
                {
                    "result": result_to_payload(result),
                    "source": source,
                    "readback_index": readback_index,
                },
            )
        )
    except BaseException as exc:  # noqa: BLE001 - gửi lỗi gọn; parent sanitize
        with contextlib.suppress(Exception):
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        with contextlib.suppress(Exception):
            conn.close()


def run_vcam_self_check_process(
    frame: np.ndarray,
    cfg: Any,
    *,
    readback: bool = False,
    readback_start_index: int = 2,
    readback_skip_index: int | None = None,
    preferred_readback_index: int | None = None,
    sample_frames: int = 3,
    cancel: Any = None,
    progress: Callable[[str], None] | None = None,
    timeout_s: float | None = None,
) -> tuple[_VcamCheckResult, str, int | None]:
    """Chạy self-check trong tiến trình spawn ngắn hạn, có timeout/cancel/kill.

    Trả ``(result, source, readback_index)``; raise ``VcamCheckCancelled`` khi
    hủy và ``VcamCheckError`` khi lỗi/timeout/dừng bất thường.
    """
    timeout = _vcam_check_timeout_s(sample_frames) if timeout_s is None else float(timeout_s)
    raw_cfg = getattr(cfg, "raw", None)
    request = {
        "frame": np.ascontiguousarray(frame),
        "cfg_raw": raw_cfg if isinstance(raw_cfg, dict) else None,
        "cfg_hash": str(getattr(cfg, "config_hash", "")),
        "readback": bool(readback),
        "start_index": int(readback_start_index),
        "skip_index": readback_skip_index,
        "preferred_index": preferred_readback_index,
        "sample_frames": max(1, int(sample_frames)),
    }
    ctx = mp.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_vcam_self_check_child,
        args=(send_conn, request),
        name="VcamSelfCheck",
        daemon=True,
    )
    try:
        proc.start()
    except Exception as exc:
        with contextlib.suppress(Exception):
            recv_conn.close()
        with contextlib.suppress(Exception):
            send_conn.close()
        raise VcamCheckError(
            f"Không khởi động được tiến trình kiểm tra model: {type(exc).__name__}"
        ) from exc
    send_conn.close()
    try:
        deadline = time.monotonic() + timeout
        while True:
            if cancel is not None and cancel.is_set():
                raise VcamCheckCancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise VcamCheckError(
                    f"Quá thời gian kiểm tra model ({timeout:.0f}s) — hãy thử lại."
                )
            if recv_conn.poll(min(0.05, remaining)):
                try:
                    message = recv_conn.recv()
                except EOFError:
                    message = None
                if isinstance(message, tuple) and len(message) == 2:
                    kind, payload = message
                    if kind == "progress":
                        if progress is not None:
                            with contextlib.suppress(Exception):
                                progress(str(payload))
                        continue
                    if kind == "done" and isinstance(payload, dict):
                        result_data = payload.get("result") or {}
                        result = result_from_payload(result_data)
                        idx = payload.get("readback_index")
                        return (
                            result,
                            str(payload.get("source", "submitted")),
                            int(idx) if idx is not None else None,
                        )
                    if kind == "error":
                        raise VcamCheckError(str(payload))
            if not proc.is_alive() and not recv_conn.poll(0):
                raise VcamCheckError("Tiến trình kiểm tra dừng bất thường.")
    finally:
        with contextlib.suppress(Exception):
            recv_conn.close()
        if proc.is_alive():
            with contextlib.suppress(Exception):
                proc.terminate()
            proc.join(0.5)
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.kill()
                proc.join(0.5)
        else:
            proc.join(0.2)
        with contextlib.suppress(Exception):
            proc.close()
