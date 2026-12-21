"""Profile the real live v2 frame path stage by stage without editing production code.

Timing is wall-clock around the production functions in this process and, for
the model child, through in-process wrappers installed only for this run. No
media is written; JSON output is optional and restricted to safe .json paths.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing
import os
import platform
import re
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
_SRC = ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

DEFAULT_CLIP = (
    "data/live_benchmark/model-dispatch/capture-clock/motion-control/glasses/source.mkv"
)
DEFAULT_DONOR = "data/demo_output/sources/web_portrait_vn_01.png"
PROFILE_STAGE_KEY = "_live_v2_profile_ms"

_SENSITIVE_SUFFIXES = frozenset(
    {".env", ".pem", ".key", ".p12", ".pfx", ".crt", ".cer", ".der", ".kdbx", ".ovpn"}
)
_SENSITIVE_DIRS = frozenset(
    {".git", ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker"}
)
_SENSITIVE_WORDS = ("secret", "credential", "private_key", "id_rsa", "id_ed25519")
_REPO_PROTECTED_DIRS = frozenset(
    {
        "configs",
        "models",
        "src",
        "tests",
        "tools",
        "scripts",
        ".git",
        ".agentkit",
        ".agents",
        ".claude",
        ".codex",
        ".devin",
    }
)
_ENV_SNAPSHOT_KEYS = (
    "IMAGEGUARD_LIVE_3D_PIPELINE",
    "IMAGEGUARD_SWAP_PROVIDER",
    "IMAGEGUARD_LIVE_FIT_ASYNC",
    "IMAGEGUARD_LIVE_SHM",
    "IMAGEGUARD_LIVE_COMPACT_INPUT",
    "IMAGEGUARD_LIVE_COMPACT_CROP",
    "IMAGEGUARD_LIVE_MESH_WINDOW",
    "IMAGEGUARD_LIVE_CHILD_CV_THREADS",
    "IMAGEGUARD_ORT_INTRA_THREADS",
    "IMAGEGUARD_LIVE_DONOR_DETAIL",
    "IMAGEGUARD_LIVE_KERNEL_PREFETCH",
    "IMAGEGUARD_LIVE_SHARPEN",
)
_EFFECTIVE_ENV_KEYS = ("IMAGEGUARD_LIVE_3D_PIPELINE", "IMAGEGUARD_SWAP_PROVIDER")

_SAFE_SWAP_META_KEYS = (
    "face",
    "swapped",
    "conf",
    "ms",
    "fps",
    "engine_selected",
    "engine_effective",
    "model_file",
    "boost",
    "input_size",
    "detect_max_side",
    "providers",
    "generator_ms",
    "r18_xseg_ms",
    "postprocess_ms",
    "composite_ms",
    "generated_fit_ms",
    "fit_wait_ms",
    "organ_sync_ms",
    "surface_fit_ms",
    "organ_sync",
    "gate_ok",
    "gate_reason",
    "yaw_deg",
    "occlusion_frac",
    "alignment_method",
    "alignment_error_px",
    "alignment_fallback",
    "alignment_used_prev",
    "alignment_reuse_streak",
    "cuda_graph",
    "face_id",
    "glasses_rim",
    "mask_cached",
    "restored",
    "crop_only",
)

STAGE_ROWS: tuple[tuple[str, int, str], ...] = (
    ("frame_read", 0, "frame_read (decode/copy)"),
    ("detect", 0, "tracker.detect (hybrid)"),
    ("detect_insightface", 1, "insightface total"),
    ("detect_scrfd_run", 2, "SCRFD session.run"),
    ("detect_1k3d68_run", 2, "1k3d68 session.run"),
    ("detect_2d106det_run", 2, "2d106det session.run"),
    ("detect_insight_prepost", 2, "insight prep/decode (residual)"),
    ("detect_dense_mediapipe", 1, "dense MediaPipe detect"),
    ("detect_hybrid_combine", 1, "hybrid combine/anchors (residual)"),
    ("pose_completeness", 0, "pose matching/completeness"),
    ("pose_fg_accept", 1, "LiveForeground.accept"),
    ("pose_match", 1, "matched_pose"),
    ("pose_glue", 1, "mesh/meta/depth checks & glue (residual)"),
    ("swap_roundtrip", 0, "process.swap (parent RPC)"),
    ("swap_parent_compact_roi", 1, "parent _compact_frame_roi"),
    ("swap_child_total", 1, "child RealtimeFaceSwapper.swap"),
    ("swap_child_align", 2, "child align (_align_face)"),
    ("swap_generator", 2, "child generator_ms (meta)"),
    ("swap_child_mask_call", 2, "child _blend_mask"),
    ("swap_postprocess", 2, "child postprocess_ms (meta)"),
    ("swap_model_composite", 2, "child model composite_ms (meta)"),
    ("swap_generated_fit", 2, "child generated_fit_ms (async; overlaps)"),
    ("swap_fit_wait", 2, "child fit_wait_ms (waits for fit)"),
    ("swap_organ_sync", 2, "child organ_sync_ms (meta)"),
    ("swap_surface_fit", 2, "child surface_fit_ms (meta)"),
    ("swap_child_other", 2, "child other/overhead (residual)"),
    ("swap_r18_xseg", 2, "child r18_xseg_ms (meta, if enabled)"),
    ("swap_meta_ms", 2, "child meta['ms'] (reported)"),
    ("swap_child_handler_overhead", 1, "child handler overhead"),
    ("swap_child_roi_copy", 1, "child ROI canvas copy/handler"),
    ("swap_transport_overhead", 1, "IPC/scheduling/parent transport (residual)"),
    ("update", 0, "compositor.update"),
    ("composite", 0, "compositor.composite"),
    ("total_render", -1, "TOTAL render_metric_frame"),
    ("frame_total", -1, "TOTAL per-frame incl. frame_read"),
)
STAGE_FIELDS: tuple[str, ...] = tuple(name for name, _depth, _label in STAGE_ROWS)
_TOP_LEVEL = (
    "frame_read",
    "detect",
    "pose_completeness",
    "swap_roundtrip",
    "update",
    "composite",
)

# Set before monkeypatching so a forked child can still call the original serve loop.
_ORIGINAL_SERVE: Any = None


def _portable_path(path: Path) -> str:
    """Avoid host paths in printed/JSON reports."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return f"<external>/{path.name}"


def _validate_output_path(raw: str) -> Path:
    if not raw.strip():
        raise ValueError("--output must not be empty")
    path = Path(raw).expanduser()
    resolved = path.resolve(strict=False)
    if resolved.exists() and resolved.is_dir():
        raise ValueError("--output must be a JSON file, not a directory")
    if resolved.suffix.lower() != ".json":
        raise ValueError(
            "--output must end with .json; no media/config files are written"
        )
    for part in resolved.parts:
        low = part.lower()
        if low == ".env" or low.startswith(".env."):
            raise ValueError("Refusing to write JSON to an env-like path")
        if Path(low).suffix in _SENSITIVE_SUFFIXES or low in _SENSITIVE_DIRS:
            raise ValueError("Refusing to write JSON to a sensitive path")
        if any(word in low for word in _SENSITIVE_WORDS):
            raise ValueError("Refusing to write JSON to a sensitive-looking path")
    try:
        relative = resolved.relative_to(ROOT.resolve())
    except ValueError:
        relative = None
    if (
        relative is not None
        and relative.parts
        and relative.parts[0].lower() in _REPO_PROTECTED_DIRS
    ):
        raise ValueError(
            f"Refusing to write JSON inside protected repo directory {relative.parts[0]}/"
        )
    return resolved


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip", default=None, help=f"Input clip (default: {DEFAULT_CLIP})"
    )
    parser.add_argument(
        "--frame",
        default=None,
        help="Optional still PNG replacing --clip; copied for each warmup/measured frame",
    )
    parser.add_argument(
        "--donor", default=None, help=f"Donor portrait (default: {DEFAULT_DONOR})"
    )
    parser.add_argument(
        "--frames", type=int, default=3, help="Steady-state frames after warmup"
    )
    parser.add_argument(
        "--warmup", type=int, default=2, help="Warmup frames excluded from steady state"
    )
    parser.add_argument("--model", default="hyperswap", help="Live swap model name")
    parser.add_argument(
        "--provider",
        choices=("auto", "cpu", "cuda", "tensorrt"),
        default="auto",
        help="ORT execution provider request (default: auto)",
    )
    parser.add_argument(
        "--output", default=None, help="Optional safe .json output path"
    )
    parser.add_argument(
        "--print-json", action="store_true", help="Print the JSON report to stdout"
    )
    return parser


def _resolve_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    if args.frames < 1:
        parser.error("--frames must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    args.model = str(args.model).strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.model):
        parser.error("--model must contain only letters, digits, '_' or '-'")
    clip_path = (
        Path(args.clip).expanduser().resolve()
        if args.clip is not None
        else (ROOT / DEFAULT_CLIP).resolve()
    )
    donor_path = (
        Path(args.donor).expanduser().resolve()
        if args.donor is not None
        else (ROOT / DEFAULT_DONOR).resolve()
    )
    frame_path = (
        Path(args.frame).expanduser().resolve() if args.frame is not None else None
    )
    if frame_path is not None:
        if not frame_path.is_file():
            parser.error(f"Frame image not found: {_portable_path(frame_path)}")
    elif not clip_path.is_file():
        parser.error(f"Clip not found: {_portable_path(clip_path)}")
    if not donor_path.is_file():
        parser.error(f"Donor image not found: {_portable_path(donor_path)}")
    try:
        output_path = (
            _validate_output_path(args.output) if args.output is not None else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.clip_path = clip_path
    args.donor_path = donor_path
    args.frame_path = frame_path
    args.output_path = output_path
    return args


def _add_child_stage(stages: dict[str, float], name: str, started: float) -> None:
    stages[name] = stages.get(name, 0.0) + (time.perf_counter() - started) * 1000.0


def profiled_model_worker(connection: Any) -> None:
    """Run the real child loop with timing wrappers around its production calls."""
    from unittest.mock import patch

    from imageguard.evaluation import live_swap_process, realtime_swap

    stages: dict[str, float] = {}

    def timed(function: Any, name: str) -> Any:
        def invoke(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                _add_child_stage(stages, name, started)

        return invoke

    authoritative_swap = realtime_swap.RealtimeFaceSwapper.swap

    def swap(self: Any, *args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        stages.clear()
        started = time.perf_counter()
        crop, meta = authoritative_swap(self, *args, **kwargs)
        profile = {key: round(float(value), 3) for key, value in stages.items()}
        profile["child_swap_total"] = round((time.perf_counter() - started) * 1000.0, 3)
        return crop, {**meta, PROFILE_STAGE_KEY: profile}

    authoritative_live_swap = live_swap_process._LiveModels.swap_realtime

    def live_swap_realtime(
        self: Any, *args: Any, **kwargs: Any
    ) -> tuple[Any, dict[str, Any]]:
        started = time.perf_counter()
        crop, meta = authoritative_live_swap(self, *args, **kwargs)
        elapsed = (time.perf_counter() - started) * 1000.0
        if isinstance(meta, dict):
            profile = dict(meta.get(PROFILE_STAGE_KEY) or {})
            profile["child_handler"] = round(elapsed, 3)
            meta = {**meta, PROFILE_STAGE_KEY: profile}
        return crop, meta

    authoritative_live_roi = live_swap_process._LiveModels.swap_realtime_roi

    def live_swap_realtime_roi(
        self: Any, *args: Any, **kwargs: Any
    ) -> tuple[Any, dict[str, Any]]:
        started = time.perf_counter()
        crop, meta = authoritative_live_roi(self, *args, **kwargs)
        elapsed = (time.perf_counter() - started) * 1000.0
        if isinstance(meta, dict):
            profile = dict(meta.get(PROFILE_STAGE_KEY) or {})
            profile["child_roi_handler"] = round(elapsed, 3)
            meta = {**meta, PROFILE_STAGE_KEY: profile}
        return crop, meta

    swap_cls = realtime_swap.RealtimeFaceSwapper
    live_cls = live_swap_process._LiveModels
    with (
        patch.object(swap_cls, "swap", swap),
        patch.object(
            swap_cls, "_blend_mask", timed(swap_cls._blend_mask, "model_mask")
        ),
        patch.object(
            realtime_swap,
            "align_face_gated",
            timed(realtime_swap.align_face_gated, "align"),
        ),
        patch.object(
            realtime_swap, "_align_face", timed(realtime_swap._align_face, "align")
        ),
        patch.object(live_cls, "swap_realtime", live_swap_realtime),
        patch.object(live_cls, "swap_realtime_roi", live_swap_realtime_roi),
    ):
        serve = _ORIGINAL_SERVE or live_swap_process._serve
        serve(connection)


def _maybe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round_or_none(value: Any) -> float | None:
    number = _maybe_float(value)
    return round(number, 3) if number is not None else None


def _plain(value: Any, *, depth: int = 0) -> Any:
    """Convert nested meta values to JSON-safe scalars; omit arrays/unknown objects."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.generic):
        return _plain(value.item(), depth=depth)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, dict) and depth < 4:
        return {str(key): _plain(item, depth=depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)) and depth < 4:
        return [_plain(item, depth=depth + 1) for item in value]
    return None


def _array_info(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, np.ndarray):
        return None
    return {"shape": [int(v) for v in value.shape], "dtype": str(value.dtype)}


def _extract_swap_meta(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    result: dict[str, Any] = {}
    for key in _SAFE_SWAP_META_KEYS:
        if key in meta:
            result[key] = _plain(meta[key])
    profile = meta.get(PROFILE_STAGE_KEY)
    if isinstance(profile, dict):
        result["child_profile_ms"] = {
            str(key): _round_or_none(value)
            for key, value in profile.items()
            if _round_or_none(value) is not None
        }
    result["payload_arrays"] = {
        "face_crop": _array_info(meta.get("face_crop")),
        "crop_mask": _array_info(meta.get("crop_mask")),
        "crop_mat": _array_info(meta.get("crop_mat")),
        "generated_mesh": _array_info(meta.get("generated_mesh")),
        "crop_fit_offsets": _array_info(meta.get("crop_fit_offsets")),
        "motion_ref": _array_info(meta.get("motion_ref")),
    }
    return result


class _TimedSession:
    """Transparent proxy that times one InsightFace session.run call."""

    def __init__(self, session: Any, key: str, probe: PipelineProbe) -> None:
        self._session = session
        self._key = key
        self._probe = probe

    def run(self, *args: Any, **kwargs: Any) -> Any:
        return self._probe.call(
            f"detect_{self._key}_run", self._session.run, *args, **kwargs
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


class PipelineProbe:
    """Time production calls in this process; all wrappers are restored on exit."""

    def __init__(
        self,
        *,
        tracker: Any,
        process: Any,
        compositor: Any,
        models: Any,
        dense_tracker: Any,
        live_3d_frame: Any,
        live_swap_process: Any,
    ) -> None:
        self.tracker = tracker
        self.process = process
        self.compositor = compositor
        self.models = models
        self.dense_tracker = dense_tracker
        self.live_3d_frame = live_3d_frame
        self.live_swap_process = live_swap_process
        self.current: dict[str, Any] | None = None
        self._restores: list[Any] = []

    def begin(self) -> dict[str, Any]:
        self.current = {
            "stage_ms": {},
            "swap_meta": None,
            "fg_accept_ok": None,
            "matched_pose_ok": None,
        }
        return self.current

    def end(self) -> dict[str, Any]:
        current = self.current or {
            "stage_ms": {},
            "swap_meta": None,
            "fg_accept_ok": None,
            "matched_pose_ok": None,
        }
        self.current = None
        return current

    def _add(self, name: str, elapsed_ms: float) -> None:
        if self.current is not None:
            stages = self.current["stage_ms"]
            stages[name] = stages.get(name, 0.0) + elapsed_ms

    def call(self, name: str, function: Any, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            self._add(name, (time.perf_counter() - started) * 1000.0)

    def _patch_attr(self, target: Any, name: str, value: Any) -> None:
        namespace = vars(target)
        had_own = name in namespace
        old = namespace.get(name)
        setattr(target, name, value)

        def restore() -> None:
            if had_own:
                setattr(target, name, old)
            else:
                delattr(target, name)

        self._restores.append(restore)

    def __enter__(self) -> Self:
        original_detect = self.tracker.detect

        def detect(frame: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            return self.call("detect", original_detect, frame, *args, **kwargs)

        self._patch_attr(self.tracker, "detect", detect)

        original_insight = self.tracker._run_insight_observation

        def insight(frame: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            return self.call(
                "detect_insightface", original_insight, frame, *args, **kwargs
            )

        self._patch_attr(self.tracker, "_run_insight_observation", insight)

        if self.dense_tracker is not None:
            original_dense = self.dense_tracker.detect

            def dense_detect(frame: np.ndarray, *args: Any, **kwargs: Any) -> Any:
                return self.call(
                    "detect_dense_mediapipe", original_dense, frame, *args, **kwargs
                )

            self._patch_attr(self.dense_tracker, "detect", dense_detect)

        sessions = getattr(self.models, "sessions", None)
        if isinstance(sessions, dict):
            for key in ("scrfd", "1k3d68", "2d106det"):
                original_session = sessions.get(key)
                if original_session is None:
                    continue
                sessions[key] = _TimedSession(original_session, key, self)

                def restore_session(
                    session_key: str = key, session: Any = original_session
                ) -> None:
                    sessions[session_key] = session

                self._restores.append(restore_session)

        original_swap = self.process.swap

        def swap(frame: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                result = original_swap(frame, *args, **kwargs)
            finally:
                self._add("swap_roundtrip", (time.perf_counter() - started) * 1000.0)
            if self.current is not None:
                with contextlib.suppress(Exception):
                    self.current["swap_meta"] = _extract_swap_meta(result[1])
            return result

        self._patch_attr(self.process, "swap", swap)

        original_compact = self.live_swap_process._compact_frame_roi

        def compact(*args: Any, **kwargs: Any) -> Any:
            return self.call(
                "swap_parent_compact_roi", original_compact, *args, **kwargs
            )

        self._patch_attr(self.live_swap_process, "_compact_frame_roi", compact)

        original_accept = self.live_3d_frame.LiveForeground.accept

        def accept(foreground: Any, box: Any, shape: tuple[int, ...]) -> bool:
            started = time.perf_counter()
            try:
                result = original_accept(foreground, box, shape)
            finally:
                self._add("pose_fg_accept", (time.perf_counter() - started) * 1000.0)
            if self.current is not None:
                self.current["fg_accept_ok"] = bool(result)
            return result

        self._patch_attr(self.live_3d_frame.LiveForeground, "accept", accept)

        original_matched = self.live_3d_frame.matched_pose

        def matched(observation: Any, mesh: Any) -> Any:
            started = time.perf_counter()
            try:
                result = original_matched(observation, mesh)
            finally:
                self._add("pose_match", (time.perf_counter() - started) * 1000.0)
            if self.current is not None:
                self.current["matched_pose_ok"] = result is not None
            return result

        self._patch_attr(self.live_3d_frame, "matched_pose", matched)

        original_update = self.compositor.update

        def update(*args: Any, **kwargs: Any) -> Any:
            return self.call("update", original_update, *args, **kwargs)

        self._patch_attr(self.compositor, "update", update)

        original_composite = self.compositor.composite

        def composite(*args: Any, **kwargs: Any) -> Any:
            return self.call("composite", original_composite, *args, **kwargs)

        self._patch_attr(self.compositor, "composite", composite)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.current = None
        while self._restores:
            restore = self._restores.pop()
            with contextlib.suppress(Exception):
                restore()


def _session_providers(session: Any) -> list[str]:
    try:
        return [str(provider) for provider in session.get_providers()]
    except Exception:  # noqa: BLE001 - diagnostic metadata only
        return []


def _tracker_info(tracker: Any, models: Any) -> dict[str, Any]:
    sessions = getattr(models, "sessions", {}) or {}
    paths = getattr(models, "paths", {}) or {}
    ordered = ["scrfd", "3ddfa_v2", "1k3d68", "2d106det"]
    for key in paths:
        if key not in ordered:
            ordered.append(key)
    model_info: dict[str, Any] = {}
    for key in ordered:
        path = paths.get(key)
        model_info[key] = {
            "file": path.name if isinstance(path, Path) else None,
            "loaded": key in sessions,
            "providers": _session_providers(sessions[key]) if key in sessions else [],
        }
    return {
        "backend": tracker.backend,
        "using_fallback": bool(tracker.using_fallback),
        "fallback_reason": tracker.fallback_reason,
        "available": list(getattr(models, "available", ())),
        "missing": list(getattr(models, "missing", ())),
        "onnx_frames": int(getattr(tracker, "onnx_frames", 0)),
        "fallback_frames": int(getattr(tracker, "fallback_frames", 0)),
        "models": model_info,
    }


def _derive_stages(
    total_render_ms: float,
    raw_stages: dict[str, float],
    swap_meta: dict[str, Any] | None,
) -> dict[str, float | None]:
    raw = raw_stages or {}

    def raw_value(name: str) -> float | None:
        return _maybe_float(raw.get(name))

    result: dict[str, float | None] = {field: None for field in STAGE_FIELDS}
    detect = raw_value("detect")
    swap_roundtrip = raw_value("swap_roundtrip")
    update = raw_value("update")
    composite = raw_value("composite")
    accounted = sum(
        value
        for value in (detect, swap_roundtrip, update, composite)
        if value is not None
    )
    pose_completeness = max(0.0, total_render_ms - accounted)
    pose_fg_accept = raw_value("pose_fg_accept")
    pose_match = raw_value("pose_match")
    pose_glue = max(
        0.0, pose_completeness - (pose_fg_accept or 0.0) - (pose_match or 0.0)
    )
    result.update(
        detect=detect,
        pose_completeness=pose_completeness,
        pose_fg_accept=pose_fg_accept,
        pose_match=pose_match,
        pose_glue=pose_glue,
        swap_roundtrip=swap_roundtrip,
        update=update,
        composite=composite,
    )

    dense = raw_value("detect_dense_mediapipe")
    insight = raw_value("detect_insightface")
    runs: list[float] = []
    for key in ("scrfd", "1k3d68", "2d106det"):
        value = raw_value(f"detect_{key}_run")
        result[f"detect_{key}_run"] = value
        if value is not None:
            runs.append(value)
    result["detect_dense_mediapipe"] = dense
    result["detect_insightface"] = insight
    result["detect_insight_prepost"] = (
        max(0.0, insight - sum(runs)) if insight is not None else None
    )
    result["detect_hybrid_combine"] = (
        max(0.0, detect - (dense or 0.0) - (insight or 0.0))
        if detect is not None
        else None
    )

    meta = swap_meta if isinstance(swap_meta, dict) else {}
    compact_roi = raw_value("swap_parent_compact_roi")
    result["swap_parent_compact_roi"] = compact_roi
    child = meta.get("child_profile_ms")
    child = child if isinstance(child, dict) else {}

    def child_value(name: str) -> float | None:
        return _maybe_float(child.get(name))

    def meta_value(name: str) -> float | None:
        return _maybe_float(meta.get(name))

    child_total = child_value("child_swap_total")
    child_handler = child_value("child_handler")
    child_roi_handler = child_value("child_roi_handler")
    child_align = child_value("align")
    child_mask_call = child_value("model_mask")
    generator = meta_value("generator_ms")
    postprocess = meta_value("postprocess_ms")
    model_composite = meta_value("composite_ms")
    generated_fit = meta_value("generated_fit_ms")
    fit_wait = meta_value("fit_wait_ms")
    organ_sync = meta_value("organ_sync_ms")
    surface_fit = meta_value("surface_fit_ms")
    result.update(
        swap_child_total=child_total,
        swap_child_align=child_align,
        swap_generator=generator,
        swap_child_mask_call=child_mask_call,
        swap_postprocess=postprocess,
        swap_model_composite=model_composite,
        swap_generated_fit=generated_fit,
        swap_fit_wait=fit_wait,
        swap_organ_sync=organ_sync,
        swap_surface_fit=surface_fit,
        swap_r18_xseg=meta_value("r18_xseg_ms"),
        swap_meta_ms=meta_value("ms"),
    )
    result["swap_child_handler_overhead"] = (
        max(0.0, child_handler - child_total)
        if child_handler is not None and child_total is not None
        else None
    )
    result["swap_child_roi_copy"] = (
        max(0.0, child_roi_handler - child_handler)
        if child_roi_handler is not None and child_handler is not None
        else None
    )
    entry = child_roi_handler
    if entry is None:
        entry = child_handler
    if entry is None:
        entry = child_total
    result["swap_transport_overhead"] = (
        max(0.0, swap_roundtrip - (entry or 0.0) - (compact_roi or 0.0))
        if swap_roundtrip is not None and entry is not None
        else None
    )
    if child_total is not None:
        wall_parts = (
            child_align,
            generator,
            child_mask_call,
            postprocess,
            model_composite,
            fit_wait,
            organ_sync,
            surface_fit,
        )
        result["swap_child_other"] = max(
            0.0, child_total - sum(value for value in wall_parts if value is not None)
        )
    return {
        field: (_round_or_none(value) if value is not None else None)
        for field, value in result.items()
    }


def _distributions(values: list[Any]) -> dict[str, Any]:
    numbers = [float(value) for value in values if _maybe_float(value) is not None]
    if not numbers:
        return {
            "n": 0,
            "p50": None,
            "p95": None,
            "min": None,
            "max": None,
            "mean": None,
        }
    return {
        "n": len(numbers),
        "p50": round(float(np.percentile(numbers, 50)), 3),
        "p95": round(float(np.percentile(numbers, 95)), 3),
        "min": round(min(numbers), 3),
        "max": round(max(numbers), 3),
        "mean": round(float(np.mean(numbers)), 3),
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage_ms = {
        field: _distributions([row.get("stage_ms", {}).get(field) for row in rows])
        for field in STAGE_FIELDS
    }
    render_total = stage_ms["total_render"]
    frame_total = stage_ms["frame_total"]
    render_fps = (
        round(1000.0 / float(render_total["mean"]), 3)
        if render_total["mean"] not in (None, 0.0)
        else None
    )
    frame_fps = (
        round(1000.0 / float(frame_total["mean"]), 3)
        if frame_total["mean"] not in (None, 0.0)
        else None
    )
    child_profiles = sum(
        1
        for row in rows
        if isinstance((row.get("swap_meta") or {}).get("child_profile_ms"), dict)
    )
    return {
        "frames_attempted": len(rows),
        "frames_pasted": sum(1 for row in rows if row.get("pasted")),
        "child_profile_frames": child_profiles,
        "fps_equivalent_render_only": render_fps,
        "fps_equivalent_including_frame_read": frame_fps,
        "total_render_ms": render_total,
        "frame_total_ms": frame_total,
        "stage_ms": stage_ms,
    }


def _decision_snapshot(decision: Any) -> dict[str, Any]:
    if not isinstance(decision, dict):
        return {}
    result: dict[str, Any] = {}
    for key, value in decision.items():
        plain = _plain(value)
        if plain is not None or value is None:
            result[str(key)] = plain
    return result


def _last_swapped_meta(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in reversed(rows):
        meta = row.get("swap_meta")
        if isinstance(meta, dict) and meta.get("swapped"):
            return meta
    for row in reversed(rows):
        meta = row.get("swap_meta")
        if isinstance(meta, dict):
            return meta
    return {}


def run_profile(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort

    from imageguard.evaluation import live_3d_frame, live_swap_process
    from imageguard.evaluation.face_3dmm import Unified3DTracker
    from imageguard.evaluation.live_3d_frame import LiveForeground, render_metric_frame
    from imageguard.evaluation.live_swap_process import LiveSwapProcess
    from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
    from scripts.send_live_deepfake_camera import tracker_session_factory

    output_path = args.output_path
    clip_path = args.clip_path
    donor_path = args.donor_path
    frame_path = args.frame_path

    previous_env = {key: os.environ.get(key) for key in _EFFECTIVE_ENV_KEYS}
    os.environ["IMAGEGUARD_LIVE_3D_PIPELINE"] = "v2"
    os.environ["IMAGEGUARD_SWAP_PROVIDER"] = args.provider
    effective_env = {key: os.environ.get(key) for key in _EFFECTIVE_ENV_KEYS}
    environment_snapshot = {key: os.environ.get(key) for key in _ENV_SNAPSHOT_KEYS}

    setup: dict[str, float] = {}
    cleanup: dict[str, float] = {}
    cleanup_errors: list[str] = []
    warmup_rows: list[dict[str, Any]] = []
    steady_rows: list[dict[str, Any]] = []
    image_info: dict[str, Any] | None = None
    clip_properties: dict[str, Any] | None = None
    tracker_info: dict[str, Any] = {}
    swap_info: dict[str, Any] = {}

    models = None
    tracker = None
    process = None
    compositor = None
    capture = None
    probe = None
    still_frame = None
    original_serve = None
    serve_patched = False
    dense_tracker = None
    source_kind = "png" if frame_path is not None else "clip"

    def time_setup(
        name: str, function: Any, *call_args: Any, **call_kwargs: Any
    ) -> Any:
        started = time.perf_counter()
        result = function(*call_args, **call_kwargs)
        setup[name] = round((time.perf_counter() - started) * 1000.0, 3)
        return result

    try:
        # Prepare the frame source before loading weights so missing/empty inputs fail fast.
        if frame_path is not None:
            still_frame = time_setup(
                "still_decode",
                lambda: cv2.imdecode(
                    np.fromfile(frame_path, dtype=np.uint8), cv2.IMREAD_COLOR
                ),
            )
            if still_frame is None:
                raise ValueError(
                    f"Cannot decode still frame: {_portable_path(frame_path)}"
                )
        else:
            started = time.perf_counter()
            capture = cv2.VideoCapture(str(clip_path))
            setup["clip_open"] = round((time.perf_counter() - started) * 1000.0, 3)
            if not capture.isOpened():
                raise ValueError(f"Cannot open clip: {_portable_path(clip_path)}")
            clip_properties = {
                "reported_fps": _round_or_none(capture.get(cv2.CAP_PROP_FPS)),
                "reported_frames": _round_or_none(
                    capture.get(cv2.CAP_PROP_FRAME_COUNT)
                ),
                "reported_width": _round_or_none(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "reported_height": _round_or_none(
                    capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
                ),
            }
            needed = args.warmup + args.frames
            reported_frames = clip_properties["reported_frames"]
            if (
                reported_frames is not None
                and reported_frames > 0
                and reported_frames < needed
            ):
                raise ValueError(
                    f"Clip reports {int(reported_frames)} frames, need {needed} "
                    f"(warmup {args.warmup} + steady {args.frames})"
                )

        tracker = time_setup(
            "tracker_init",
            lambda: Unified3DTracker(
                model_dir=None,
                use_insightface=True,
                hybrid_dense=True,
                session_factory=tracker_session_factory,
            ),
        )
        models = tracker.models
        dense_tracker = time_setup("dense_tracker_init", tracker._get_mediapipe_tracker)
        tracker_info = _tracker_info(tracker, models)

        process = time_setup("process_init", LiveSwapProcess)
        original_serve = live_swap_process._serve
        global _ORIGINAL_SERVE
        _ORIGINAL_SERVE = original_serve
        live_swap_process._serve = profiled_model_worker
        serve_patched = True
        provider_choice = getattr(process, "provider_choice", None)
        time_setup(
            "process_prepare_realtime",
            process.prepare_realtime,
            donor_path,
            args.model,
            False,
            1,
        )

        compositor = time_setup(
            "compositor_init",
            lambda: FaceTrackerCompositor(
                coherent_3d_mode=True,
                live_relight=True,
                model_eyes=True,
                fade_seconds=0.0,
            ),
        )
        foreground = LiveForeground()

        probe = PipelineProbe(
            tracker=tracker,
            process=process,
            compositor=compositor,
            models=models,
            dense_tracker=dense_tracker,
            live_3d_frame=live_3d_frame,
            live_swap_process=live_swap_process,
        )
        probe.__enter__()

        def remember_image(frame: np.ndarray) -> None:
            nonlocal image_info
            if image_info is not None:
                return
            height, width = int(frame.shape[0]), int(frame.shape[1])
            channels = int(frame.shape[2]) if frame.ndim == 3 else 1
            image_info = {
                "width": width,
                "height": height,
                "channels": channels,
                "dtype": str(frame.dtype),
                "shape": [int(value) for value in frame.shape],
                "megapixels": round(width * height / 1_000_000.0, 3),
            }

        def read_frame() -> tuple[np.ndarray, float, float]:
            started = time.perf_counter()
            if still_frame is not None:
                frame = still_frame.copy()
                read_ms = (time.perf_counter() - started) * 1000.0
            else:
                ok, frame = capture.read()
                read_ms = (time.perf_counter() - started) * 1000.0
                if not ok or frame is None:
                    raise RuntimeError(
                        "VideoCapture.read() ended before all requested frames"
                    )
            captured_at = time.perf_counter()
            return frame, read_ms, captured_at

        def run_phase(phase: str, count: int, start_index: int) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for offset in range(count):
                frame_index = start_index + offset
                frame, read_ms, captured_at = read_frame()
                remember_image(frame)
                timestamp_ms = round(captured_at * 1000.0)
                probe.begin()
                started = time.perf_counter()
                output = render_metric_frame(
                    frame,
                    tracker,
                    process,
                    compositor,
                    timestamp_ms=timestamp_ms,
                    foreground=foreground,
                )
                total_render_ms = (time.perf_counter() - started) * 1000.0
                captured = probe.end()
                pasted = output is not None
                decision = getattr(compositor, "last_decision", {})
                stages = _derive_stages(
                    total_render_ms,
                    captured.get("stage_ms") or {},
                    captured.get("swap_meta"),
                )
                stages["frame_read"] = round(read_ms, 3)
                stages["total_render"] = round(total_render_ms, 3)
                stages["frame_total"] = round(read_ms + total_render_ms, 3)
                row = {
                    "phase": phase,
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "pasted": pasted,
                    "frame_read_ms": round(read_ms, 3),
                    "total_render_ms": round(total_render_ms, 3),
                    "frame_total_ms": round(read_ms + total_render_ms, 3),
                    "compositor_state": decision.get("state")
                    if isinstance(decision, dict)
                    else None,
                    "compositor_reason": decision.get("reason")
                    if isinstance(decision, dict)
                    else None,
                    "compositor_decision": _decision_snapshot(decision),
                    "pose_checks": {
                        "fg_accept_ok": captured.get("fg_accept_ok"),
                        "matched_pose_ok": captured.get("matched_pose_ok"),
                    },
                    "stage_ms": stages,
                    "swap_meta": captured.get("swap_meta"),
                }
                rows.append(row)
                reason = row["compositor_reason"] or "ok"
                print(
                    f"[profile] {phase} frame {frame_index}: pasted={pasted} "
                    f"total_render={total_render_ms:.1f}ms ({reason})",
                    file=sys.stderr,
                    flush=True,
                )
            return rows

        warmup_rows = run_phase("warmup", args.warmup, 0)
        steady_rows = run_phase("steady", args.frames, args.warmup)

        tracker_info = _tracker_info(tracker, models)
        all_rows = warmup_rows + steady_rows
        last_meta = _last_swapped_meta(all_rows)
        swap_info = {
            "provider_choice": provider_choice,
            "engine_selected": last_meta.get("engine_selected"),
            "engine_effective": last_meta.get("engine_effective"),
            "model_file": last_meta.get("model_file"),
            "providers": last_meta.get("providers"),
            "cuda_graph": last_meta.get("cuda_graph"),
            "alignment_method": last_meta.get("alignment_method"),
            "alignment_error_px": last_meta.get("alignment_error_px"),
            "input_size": last_meta.get("input_size"),
            "boost": last_meta.get("boost"),
            "shared_memory_failed": bool(getattr(process, "_shm_failed", False)),
            "shared_memory_arena_active": getattr(process, "_arena", None) is not None,
            "compact_frame_request": getattr(
                getattr(process, "_transport", None), "compact_frame_request", None
            ),
            "compact_crop_reply": getattr(
                getattr(process, "_transport", None), "compact_crop_reply", None
            ),
        }
    finally:
        if probe is not None:
            with contextlib.suppress(Exception):
                probe.__exit__(None, None, None)
        if capture is not None:
            with contextlib.suppress(Exception):
                capture.release()
        if process is not None:
            started = time.perf_counter()
            try:
                process.close(wait=True)
            except Exception as exc:  # noqa: BLE001 - keep cleaning up
                cleanup_errors.append(f"process_close: {type(exc).__name__}: {exc}")
            finally:
                cleanup["process_close"] = round(
                    (time.perf_counter() - started) * 1000.0, 3
                )
        if compositor is not None:
            started = time.perf_counter()
            try:
                compositor.reset()
            except Exception as exc:  # noqa: BLE001
                cleanup_errors.append(f"compositor_reset: {type(exc).__name__}: {exc}")
            finally:
                cleanup["compositor_reset"] = round(
                    (time.perf_counter() - started) * 1000.0, 3
                )
        if tracker is not None:
            started = time.perf_counter()
            try:
                tracker.close()
            except Exception as exc:  # noqa: BLE001
                cleanup_errors.append(f"tracker_close: {type(exc).__name__}: {exc}")
            finally:
                cleanup["tracker_close"] = round(
                    (time.perf_counter() - started) * 1000.0, 3
                )
        elif models is not None:
            started = time.perf_counter()
            try:
                models.close()
            except Exception as exc:  # noqa: BLE001
                cleanup_errors.append(f"models_close: {type(exc).__name__}: {exc}")
            finally:
                cleanup["models_close"] = round(
                    (time.perf_counter() - started) * 1000.0, 3
                )
        if serve_patched:
            with contextlib.suppress(Exception):
                live_swap_process._serve = original_serve
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    if image_info is None:
        raise RuntimeError("No frame was read")

    runtime_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "ort_available_providers": list(ort.get_available_providers()),
    }
    warmup_summary = _summarize_rows(warmup_rows)
    steady_summary = _summarize_rows(steady_rows)
    report = {
        "schema": "live_v2_profile/v1",
        "generated_utc": datetime.now(UTC).isoformat(),
        "notes": {
            "warmup": "Initial frames after real preparation; excluded from steady-state distributions.",
            "steady_state": "Sequential steady-state frames after warmup; single-call wall clock in ms.",
            "stage_attribution": (
                "Top-level stages sum to total_render: detect + pose_completeness + "
                "swap_roundtrip + update + composite. Residual/glue rows are differences "
                "between wrapped production-call timings, not invented timers."
            ),
            "swap_internals": (
                "child_* rows are wrappers inside the spawned LiveSwapProcess child; "
                "missing *_ms suffix in stage names is not a unit claim. All values are ms. "
                "generated_fit is async and overlaps mask/postprocess/model composite, so "
                "it is not subtracted from child_other."
            ),
            "fps_equivalent": "1000 / mean(ms) sequential single-stream estimate, not live parallelism.",
        },
        "config": {
            "clip": _portable_path(clip_path) if source_kind == "clip" else None,
            "frame": _portable_path(frame_path) if frame_path is not None else None,
            "donor": _portable_path(donor_path),
            "frames": args.frames,
            "warmup": args.warmup,
            "model": args.model,
            "provider_request": args.provider,
            "pipeline": "v2",
            "output_json": _portable_path(output_path)
            if output_path is not None
            else None,
            "effective_env": effective_env,
            "environment_snapshot": environment_snapshot,
        },
        "runtime": runtime_info,
        "image": image_info,
        "source": {
            "kind": "still_png_repeated"
            if source_kind == "png"
            else "clip_sequential_decode",
            "clip_properties": clip_properties,
            "frame_read_semantics": (
                "copy of pre-decoded still PNG"
                if source_kind == "png"
                else "cv2.VideoCapture.read() decode"
            ),
        },
        "setup_ms": setup,
        "cleanup_ms": cleanup,
        "cleanup_errors": cleanup_errors,
        "tracker": tracker_info,
        "swap": swap_info,
        "warmup": {**warmup_summary, "rows": warmup_rows},
        "steady_state": {**steady_summary, "rows": steady_rows},
    }
    return report


def _fmt_num(value: Any) -> str:
    number = _maybe_float(value)
    return "-" if number is None else f"{number:.2f}"


def format_report(report: dict[str, Any]) -> str:
    config = report["config"]
    image = report["image"]
    source = report["source"]
    runtime = report["runtime"]
    tracker = report["tracker"]
    swap = report["swap"]
    warm = report["warmup"]
    steady = report["steady_state"]
    warm_stages = warm["stage_ms"]
    steady_stages = steady["stage_ms"]
    lines = [
        "Live v2 stage profile (real pipeline, sequential single stream)",
        (
            f"Source: {source['kind']} | {image['width']}x{image['height']}x{image['channels']} "
            f"{image['dtype']} | model={config['model']} | provider_request={config['provider_request']}"
        ),
        (
            f"Runtime: Python {runtime['python']} | ONNX Runtime {runtime['onnxruntime']} | "
            f"OpenCV {runtime['opencv']} | ORT available={','.join(runtime['ort_available_providers'])}"
        ),
        (
            f"Tracker: backend={tracker['backend']} | fallback={tracker['using_fallback']} | "
            f"reason={tracker['fallback_reason']} | onnx_frames={tracker['onnx_frames']} "
            f"fallback_frames={tracker['fallback_frames']}"
        ),
    ]
    for key, info in tracker["models"].items():
        if info["loaded"] or key in ("scrfd", "1k3d68", "2d106det"):
            lines.append(
                f"  {key}: loaded={info['loaded']} providers={info['providers']} file={info['file']}"
            )
    lines.append(
        f"Swap: engine={swap.get('engine_effective')} | model_file={swap.get('model_file')} | "
        f"providers={swap.get('providers')} | cuda_graph={swap.get('cuda_graph')} | "
        f"shm_arena={swap.get('shared_memory_arena_active')} shm_failed={swap.get('shared_memory_failed')}"
    )
    setup_parts = [
        f"{key}={_fmt_num(value)}" for key, value in report["setup_ms"].items()
    ]
    lines.append("Setup ms: " + ", ".join(setup_parts))
    lines.append(
        f"Warmup (n={warm['frames_attempted']}, pasted={warm['frames_pasted']}, separate/not steady): "
        f"read={_fmt_num(warm_stages['frame_read']['p50'])} "
        f"detect={_fmt_num(warm_stages['detect']['p50'])} "
        f"pose={_fmt_num(warm_stages['pose_completeness']['p50'])} "
        f"swap={_fmt_num(warm_stages['swap_roundtrip']['p50'])} "
        f"update={_fmt_num(warm_stages['update']['p50'])} "
        f"composite={_fmt_num(warm_stages['composite']['p50'])} "
        f"total_render p50/p95={_fmt_num(warm_stages['total_render']['p50'])}/"
        f"{_fmt_num(warm_stages['total_render']['p95'])} "
        f"frame_total p50/p95={_fmt_num(warm_stages['frame_total']['p50'])}/"
        f"{_fmt_num(warm_stages['frame_total']['p95'])}"
    )
    lines.append("")
    lines.append(
        f"Steady state (n={steady['frames_attempted']}, pasted={steady['frames_pasted']}, "
        f"child_profile_frames={steady['child_profile_frames']}; all values ms):"
    )
    lines.append(
        f"{'Stage':<50} {'n':>2} {'p50':>8} {'p95':>8} {'min':>8} {'max':>8} {'mean':>8} {'%render':>8}"
    )
    lines.append("-" * 104)
    total_mean = _maybe_float(steady_stages["total_render"]["mean"])
    for name, depth, label in STAGE_ROWS:
        dist = steady_stages.get(name) or {}
        if not dist.get("n"):
            continue
        indent = "  " * depth
        prefix = "- " if depth else ""
        share = (
            100.0 * dist["mean"] / total_mean
            if total_mean and dist.get("mean") is not None
            else None
        )
        share_text = "-" if share is None else f"{share:.1f}%"
        lines.append(
            f"{indent + prefix + label:<50} {dist['n']:>2} "
            f"{_fmt_num(dist['p50']):>8} {_fmt_num(dist['p95']):>8} "
            f"{_fmt_num(dist['min']):>8} {_fmt_num(dist['max']):>8} "
            f"{_fmt_num(dist['mean']):>8} {share_text:>8}"
        )
    lines.append("-" * 104)
    lines.append(
        f"FPS equivalent (1000/mean): render-only={steady['fps_equivalent_render_only']} fps | "
        f"including frame_read={steady['fps_equivalent_including_frame_read']} fps"
    )
    hotspots = []
    for name in _TOP_LEVEL:
        dist = steady_stages.get(name) or {}
        if dist.get("mean") is not None and dist.get("mean", 0.0) > 0:
            hotspots.append((dist["mean"], name))
    hotspots.sort(reverse=True)
    if hotspots and total_mean:
        text = ", ".join(
            f"{name}={mean:.1f}ms ({100.0 * mean / total_mean:.0f}% of render)"
            for mean, name in hotspots[:4]
        )
        lines.append("Top hotspots by mean: " + text)
    lines.append(
        f"Plan target: p95 <= 45 ms in 720p; measured frame is {image['width']}x{image['height']}."
    )
    if report["cleanup_errors"]:
        lines.append("Cleanup errors: " + "; ".join(report["cleanup_errors"]))
    return "\n".join(lines)


def _write_json(path: Path, report: dict[str, Any]) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    staged: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            staged = Path(handle.name)
            handle.write(text)
        staged.replace(path)
    finally:
        if staged is not None and staged.exists():
            with contextlib.suppress(OSError):
                staged.unlink()


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    parser = _build_parser()
    args = _resolve_args(parser, parser.parse_args(argv))
    try:
        report = run_profile(args)
    except KeyboardInterrupt:
        print("profile_live_v2: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"profile_live_v2 failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.output_path is not None:
        try:
            _write_json(args.output_path, report)
        except Exception as exc:  # noqa: BLE001
            print(
                f"profile_live_v2: cannot write JSON: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 2
        print(f"JSON written: {_portable_path(args.output_path)}")
    if args.print_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["steady_state"]["frames_pasted"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
