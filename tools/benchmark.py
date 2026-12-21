"""Replay pinned clips through the live Studio and measure its preview.

The capture input and measurement hooks belong to this process. The app still
uses its own detector, spawned model process, compositor, and Qt presentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("benchmark-fixtures.json")
POINT_NAMES = ("eye_left", "eye_right", "nose", "mouth_left", "mouth_right")
STAGE_NAMES = {
    "generator_ms": "generator",
    "postprocess_ms": "model_color",
    "composite_ms": "model_mask_projection",
    # Generated landmarks can run in parallel with model_color. fit_wait
    # measures only the remaining wait, so these stages must not be summed.
    "generated_fit_ms": "generated_fit",
    "fit_wait_ms": "fit_wait",
    "organ_sync_ms": "organ_sync",
    "surface_fit_ms": "surface_fit",
}
BENCH_STAGE = "_benchmark_stage_ms"
ENGINE_CHOICES = ("hyperswap", "facedancer")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def distributions(values: list[float]) -> dict[str, int | float | None]:
    return {
        "n": len(values),
        "p50": round(float(np.percentile(values, 50)), 3) if values else None,
        "p95": round(float(np.percentile(values, 95)), 3) if values else None,
        "max": round(max(values), 3) if values else None,
    }


def pinned_asset(entry: dict[str, str], directory: Path, *, download: bool) -> Path:
    name = entry["file"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Expected an asset file name, got {name!r}")
    path = directory / name
    if not path.is_file() and download and entry.get("url", "").startswith("https://"):
        directory.mkdir(parents=True, exist_ok=True)
        byte_limit = 80 * 1024 * 1024
        received = 0
        staged = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{name}.", suffix=".part", delete=False) as out:
                staged = Path(out.name)
                with urllib.request.urlopen(entry["url"], timeout=30) as response:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        received += len(chunk)
                        if received > byte_limit:
                            raise ValueError(f"Asset exceeds the download limit: {name}")
                        out.write(chunk)
            if sha256(staged) != entry["sha256"]:
                raise ValueError(f"Downloaded bytes differ from the fixed asset: {name}")
            staged.rename(path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
    if not path.is_file():
        raise FileNotFoundError(f"Missing fixed asset {path}. See the manifest or use --download.")
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def decode_clip(
    path: Path, case: dict[str, Any], width: int, height: int,
) -> tuple[list[np.ndarray], float, list[float]]:
    """Prepare the exact frame range before running the real-time measurement."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    decode_ms = []
    hz = float(capture.get(cv2.CAP_PROP_FPS))
    if not capture.isOpened() or not np.isfinite(hz) or hz <= 0:
        capture.release()
        raise ValueError(f"Cannot read a frame rate from {path}")
    count = 1 if "hold_seconds" in case else case["count"]
    if count < 1 or case["first"] < 0:
        capture.release()
        raise ValueError("The fixed frame range must be nonempty")
    gain = case.get("gain", 1.0)
    try:
        # Successful random seeks can start on a different keyframe (Eyeblink8).
        # Count from frame zero so the replay and per-frame labels stay paired.
        for index in range(case["first"]):
            if not capture.grab():
                raise ValueError(f"Could not decode frame {index} in {path.name}")
        for index in range(count):
            started = time.perf_counter()
            ok, frame = capture.read()
            decode_ms.append((time.perf_counter() - started) * 1000)
            if not ok:
                raise ValueError(f"Could not decode frame {case['first'] + index} in {path.name}")
            old_h, old_w = frame.shape[:2]
            scale = min(width / old_w, height / old_h)
            new_w, new_h = round(old_w * scale), round(old_h * scale)
            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            fit = cv2.resize(frame, (new_w, new_h), interpolation=interpolation)
            if gain != 1.0:
                fit = np.rint(np.clip(fit.astype(np.float32) * gain, 0, 255)).astype(np.uint8)
            padded = np.zeros((height, width, 3), dtype=np.uint8)
            x, y = (width - new_w) // 2, (height - new_h) // 2
            padded[y:y + new_h, x:x + new_w] = fit
            frames.append(padded)
    finally:
        capture.release()
    if "hold_seconds" in case:
        frames *= round(case["hold_seconds"] * hz)
    return frames, hz, decode_ms


@dataclass(slots=True)
class FrameMark:
    serial: int
    index: int | None
    captured_at: float
    detector_points: np.ndarray | None = None
    fit_points: np.ndarray | None = None
    fit: dict[str, Any] = field(default_factory=dict)
    exact_mesh: bool = False
    crop_source_serial: int | None = None
    renders: dict[int, FrameMark] = field(default_factory=dict)


class ReplayCapture:
    """A paced VideoCapture substitute with unique owned frames and a warm-up."""

    def __init__(self, frames: list[np.ndarray], fps: float) -> None:
        self.frames = frames
        self.period = 1.0 / fps
        self._lock = threading.Lock()
        self._released = threading.Event()
        self._marks: OrderedDict[int, tuple[weakref.ReferenceType[np.ndarray], FrameMark]] = OrderedDict()
        self._take_at: float | None = None
        self._due = time.perf_counter()
        self._next = 0
        self._serial = 0
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self.read_count = 0

    def isOpened(self) -> bool:
        return not self._released.is_set()

    def start_recording(self, settle_seconds: float) -> None:
        with self._lock:
            self._take_at = time.perf_counter() + settle_seconds

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._released.wait(max(0.0, self._due - time.perf_counter())):
            return False, None
        now = time.perf_counter()
        with self._lock:
            measuring = self._take_at is not None and now >= self._take_at
            if measuring and self._next >= len(self.frames):
                if self.ended_at is None:
                    self.ended_at = now
                return False, None
            index = self._next if measuring else None
        frame = self.frames[index if index is not None else 0].copy()
        now = time.perf_counter()
        self._due = max(self._due + self.period, now + self.period * 0.25)
        with self._lock:
            self._serial += 1
            self._marks[id(frame)] = weakref.ref(frame), FrameMark(self._serial, index, now)
            if len(self._marks) > 128:
                self._marks.popitem(last=False)
            if measuring:
                if self.started_at is None:
                    self.started_at = now
                self.read_count += 1
                self._next += 1
        return True, frame

    def mark(self, frame: np.ndarray) -> FrameMark | None:
        with self._lock:
            entry = self._marks.get(id(frame))
            if entry is not None and entry[0]() is frame:
                return entry[1]
        return None

    def release(self) -> None:
        self._released.set()


def profiled_model_worker(connection: Any) -> None:
    """Time align and mask inside the actual spawned child, through existing metadata."""
    from imageguard.evaluation import live_swap_process, realtime_swap

    stages: dict[str, float] = {}

    def timed(function: Any, name: str) -> Any:
        def invoke(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                stages[name] = stages.get(name, 0.0) + (time.perf_counter() - started) * 1000
        return invoke

    authoritative_swap = realtime_swap.RealtimeFaceSwapper.swap

    def swap(self: Any, *args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        stages.clear()
        started = time.perf_counter()
        crop, meta = authoritative_swap(self, *args, **kwargs)
        return crop, {**meta, BENCH_STAGE: {**stages, "model_child": (time.perf_counter() - started) * 1000}}

    cls = realtime_swap.RealtimeFaceSwapper
    with (
        patch.object(cls, "swap", swap),
        patch.object(cls, "_blend_mask", timed(cls._blend_mask, "model_mask")),
        patch.object(realtime_swap, "align_face_gated", timed(realtime_swap.align_face_gated, "align")),
        patch.object(realtime_swap, "_align_face", timed(realtime_swap._align_face, "align")),
    ):
        live_swap_process._serve(connection)


@dataclass(slots=True)
class QualitySample:
    index: int
    publication: int
    captured_at: float
    raw: np.ndarray
    swapped: np.ndarray


class RunObserver:
    """Instrument one dialog without adding analysis work to its timed stages."""

    def __init__(self, cap: ReplayCapture, quality_every: int, trace: Any = None) -> None:
        self.cap = cap
        self.trace = trace
        self.quality_every = quality_every
        self.stages: dict[str, list[float]] = defaultdict(list)
        self.detections: list[dict[str, Any]] = []
        self.models: list[dict[str, Any]] = []
        # Keep only scalar times, including warm-up captures outside the scored clip.
        self._crop_times: dict[int, tuple[int | None, float, float] | None] = {}
        self._crop_first_seen: dict[int, float] = {}
        self.present: dict[int, dict[str, Any]] = {}
        self.swapped: dict[int, dict[str, Any]] = {}
        self.quality: list[QualitySample] = []
        self.temporal: list[tuple[QualitySample, QualitySample]] = []
        self._last_swap: QualitySample | None = None
        self.adjacent_swap_pairs = 0
        self.ready_at: float | None = None
        self.duplicates = 0
        self.publication = 0

    def crop_clock(self) -> dict[str, Any]:
        """Join first pasted publications to model inputs after the replay drains."""
        ages, waits = [], []
        warmup = 0
        start, end = self.cap.started_at, self.cap.ended_at
        for row in self.swapped.values():
            serial = row["crop_source_serial"]
            timing = self._crop_times.get(serial)
            row.update(crop_source_index=None, crop_from_warmup=None,
                       crop_capture_to_pasted_ms=None, crop_return_to_pasted_ms=None)
            if timing is None:
                continue
            index, captured, returned = timing
            published = row["published_at"]
            if not captured <= returned <= published:
                continue
            ages.append((published - captured) * 1000)
            waits.append((published - returned) * 1000)
            row.update(crop_source_index=index, crop_from_warmup=index is None,
                       crop_capture_to_pasted_ms=ages[-1], crop_return_to_pasted_ms=waits[-1])
            if index is None:
                warmup += 1
        # A refinement can display a newer crop on a previously counted background.
        # Count these for throughput, while keeping the first-paste latency cohort.
        fresh_fps = None
        if start is not None and end is not None and end > start:
            fresh = 0
            matched = False
            for serial, published in self._crop_first_seen.items():
                timing = self._crop_times.get(serial)
                if timing is None:
                    continue
                index, captured, returned = timing
                if captured <= returned <= published:
                    matched = True
                    if index is not None and start <= captured <= published <= end:
                        fresh += 1
            if matched:
                fresh_fps = round(fresh / (end - start), 3)
        return {
            "crop_capture_to_pasted_ms": distributions(ages),
            "crop_return_to_pasted_ms": distributions(waits),
            "crop_warmup_pastes": warmup,
            "crop_unmatched_pastes": len(self.swapped) - len(ages),
            "fresh_crop_fps": fresh_fps,
        }

    def attach(self, dlg: Any) -> None:
        publish_det = dlg._publish_live_detection
        compose_live = dlg._compose_live_frame
        present_live = dlg._present_live_frame_impl
        model_swap = dlg._live_model_process.swap

        def detected(gen: int, seq: int, frame: np.ndarray, det: Any, mesh: Any, **kwargs: Any) -> Any:
            result = publish_det(gen, seq, frame, det, mesh, **kwargs)
            mark = self.cap.mark(frame)
            if mark is not None and mark.index is not None and gen == dlg._live_open_gen:
                if det is not None:
                    mark.detector_points = det[2].copy()
                stats = getattr(dlg, "_det_worker_stats", {})
                if stats.get("generation") != gen or stats.get("seq") != seq:
                    stats = {}
                ms = stats.get("ms")
                if ms is not None:
                    self.stages["detect"].append(ms)
                # Unused detector paths report zero. Only count measured work
                # from the same capture and generation as the publication.
                for stage in ("yunet", "flow", "mesh"):
                    elapsed = stats.get(f"{stage}_ms")
                    if elapsed is not None and elapsed > 0:
                        self.stages[f"detect_{stage}"].append(elapsed)
                view = kwargs.get("mesh_view")
                self.detections.append({
                    "index": mark.index, "face": det is not None, "mesh": mesh is not None,
                    "mesh_status": stats.get("mesh_status"),
                    "ms": ms, "view": view,
                    "points": mark.detector_points.tolist() if mark.detector_points is not None else None,
                })
            return result

        def model(frame: np.ndarray, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
            mark = self.cap.mark(frame)
            started = time.perf_counter()
            result, meta = model_swap(frame, **kwargs)
            returned = time.perf_counter()
            parent_ms = (returned - started) * 1000
            if result is not None and mark is not None:
                # A retry on one capture would make its return time ambiguous.
                timing = mark.index, mark.captured_at, returned
                self._crop_times[mark.serial] = None if mark.serial in self._crop_times else timing
            if self.trace is not None and result is not None and mark is not None:
                self.trace.texture(mark.serial, frame, meta)
            if mark is not None and mark.index is not None:
                stages = {"model_round_trip": parent_ms, **meta.get(BENCH_STAGE, {})}
                if "model_child" in stages:
                    stages["model_transport_and_schedule"] = max(0.0, parent_ms - stages["model_child"])
                for key, name in STAGE_NAMES.items():
                    if meta.get(key) is not None:
                        stages[name] = meta[key]
                for name, elapsed in stages.items():
                    self.stages[name].append(elapsed)
                frame_mask = meta.get("maskf")
                self.models.append({
                    "index": mark.index, "success": result is not None,
                    "gate": meta.get("gate_reason"), "engine": meta.get("engine_effective"),
                    "alignment_method": meta.get("alignment_method"), "yaw_deg": meta.get("yaw_deg"),
                    "alignment_error_px": meta.get("alignment_error_px"),
                    "organ_sync": bool((meta.get("organ_sync") or {}).get("applied")),
                    "organ_error": (meta.get("organ_sync") or {}).get("reason") == "error",
                    "providers": meta.get("providers"), "stage_ms": stages,
                    "input_age_ms": (started - mark.captured_at) * 1000,
                    "frame_mask_bytes": frame_mask.nbytes if isinstance(frame_mask, np.ndarray) else 0,
                })
            return result, meta

        def compose(comp: Any, gen: int, frame: np.ndarray, det: Any, mesh: Any, current: bool,
                    seq: int, *args: Any, **kwargs: Any) -> Any:
            mark = self.cap.mark(frame)
            traced = self.trace is not None and mark is not None and mark.index is not None
            started = time.perf_counter()
            if traced:
                with self.trace.observe(
                    mark.index, seq, frame, det, mesh if current else None,
                    view=args[0] if args else kwargs.get("mesh_view"),
                    depth=args[1] if len(args) > 1 else kwargs.get("mesh_depth"),
                ):
                    result = compose_live(comp, gen, frame, det, mesh, current, seq, *args, **kwargs)
                    self.trace.finish(result)
            else:
                result = compose_live(comp, gen, frame, det, mesh, current, seq, *args, **kwargs)
            if mark is not None and mark.index is not None and result is not None:
                self.stages["paste_live"].append((time.perf_counter() - started) * 1000)
                mark.fit = result[1]
                gap = mark.fit.get("seq_gap")
                mark.crop_source_serial = None
                if (result[0][2] and seq == mark.serial and isinstance(gap, int)
                        and not isinstance(gap, bool) and 0 <= gap < seq):
                    mark.crop_source_serial = seq - gap
                mark.exact_mesh = bool(current and mesh is not None)
                mark.fit_points = comp._last_pts.copy() if result[0][2] and comp._last_pts is not None else None
                # A current mesh can still be discarded in favour of an
                # extrapolated position. Measure before another render runs.
                if mark.exact_mesh and det is not None and mark.fit_points is not None:
                    drift = float(np.linalg.norm(mark.fit_points - det[2], axis=1).mean())
                    if np.isfinite(drift):
                        mark.fit = dict(mark.fit, placement_drift_px=drift)
                # A later refinement can finish before Qt publishes the first
                # render for this capture. Retain its own pose and crop clock.
                mark.renders[id(result[0])] = replace(mark, renders={})
            return result

        def present(frame: np.ndarray, rendered: Any, started_at: float, preview: Any) -> None:
            mark = self.cap.mark(frame)
            previous = dlg.lbl_live.pixmap().cacheKey()
            started = time.perf_counter()
            present_live(frame, rendered, started_at, preview)
            completed = time.perf_counter()
            pixmap = dlg.lbl_live.pixmap()
            if pixmap.isNull() or pixmap.cacheKey() == previous:
                return
            pasted = bool(rendered[2]) and not getattr(dlg, "_live_model_failure", "")
            if pasted and self.ready_at is None:
                self.ready_at = completed
            if mark is None or mark.index is None:
                return
            mark = mark.renders.pop(id(rendered), mark)
            index = mark.index
            self.publication += 1
            row = {
                "index": index, "published_at": completed, "stage": mark.fit.get("compositor_state"),
                "reason": mark.fit.get("reason"), "exact_mesh": mark.exact_mesh,
                "hand_ms": mark.fit.get("hand_ms"), "hand_timeout": bool(mark.fit.get("hand_timeout")),
                "hands": mark.fit.get("hands", 0), "hand_pixels": mark.fit.get("hand_pixels", 0),
                "latency_ms": (completed - mark.captured_at) * 1000,
                "crop_gap_frames": mark.fit.get("seq_gap"),
                "crop_age_from_finish_ms": mark.fit.get("texture_age_ms"),
                "fit_3d": bool(mark.fit.get("fit_3d")),
                "placement_drift_px": mark.fit.get("placement_drift_px"),
                "extrapolated": mark.fit.get("extrapolated"),
                "jump_norm": mark.fit.get("jump_norm"),
                "coherent_3d_mode": bool(mark.fit.get("coherent_3d_mode")),
                "organ_low_alpha_ratio": mark.fit.get("frankenstein_cutout_ratio"),
                "fit_points": mark.fit_points.tolist() if mark.fit_points is not None else None,
                "mesh_current": mark.fit.get("mesh_current"),
                "render_scale": mark.fit.get("render_scale"),
                "blink_eye_detail": bool(mark.fit.get("blink_eye_detail")),
            }
            if index in self.present:
                self.duplicates += 1
            else:
                self.present[index] = row
                self.stages["qt_present"].append((completed - started) * 1000)
                if preview is not None:
                    self.stages["preview_image"].append(preview.image_ms)
            if pasted and mark.crop_source_serial is not None:
                self._crop_first_seen.setdefault(mark.crop_source_serial, completed)
            if pasted and index not in self.swapped:
                self.swapped[index] = dict(row, crop_source_serial=mark.crop_source_serial)
                sample = QualitySample(index, self.publication, mark.captured_at, frame, rendered[0])
                # Preselect source frames so repeat runs can compare their intersection.
                if self.trace is None and index % self.quality_every < 2:
                    self.quality.append(sample)
                # Flicker follows adjacent display publications, even after a capture drop.
                previous = self._last_swap
                if previous is not None and sample.publication == previous.publication + 1:
                    self.adjacent_swap_pairs += 1
                    if self.trace is None and (self.adjacent_swap_pairs - 1) % self.quality_every == 0:
                        self.temporal.append((previous, sample))
                self._last_swap = sample
            elif not pasted:
                self._last_swap = None
            if self.trace is not None and (pasted or row["stage"] == "held"):
                self.trace.publish(index, rendered[0], row["latency_ms"])

        dlg._publish_live_detection = detected
        dlg._compose_live_frame = compose
        dlg._present_live_frame_impl = present
        dlg._live_model_process.swap = model


def flex_jitter(points: list[list[list[float]]]) -> dict[str, Any]:
    if len(points) < 2:
        return {"n": len(points), "keypoints": {}, "rms_px": None}
    sd = np.std(np.asarray(points, dtype=np.float64), axis=0)
    planar = np.linalg.norm(sd, axis=1)
    return {
        "n": len(points), "rms_px": round(float(np.sqrt(np.mean(planar**2))), 3),
        "keypoints": {name: {"sd_x_px": round(float(std[0]), 3), "sd_y_px": round(float(std[1]), 3),
                             "radial_sd_px": round(float(radial), 3)}
                      for name, std, radial in zip(POINT_NAMES, sd, planar, strict=True)},
    }


def expression_scores(mesh: np.ndarray) -> dict[str, float]:
    from imageguard.evaluation.face_mesh import (
        BROW_CONTOURS,
        EYE_CONTOURS,
        INNER_LIP_CONTOUR,
        eye_opening,
        lip_opening,
    )

    result = {"mouth": lip_opening(mesh[list(INNER_LIP_CONTOUR)])[1]}
    for side, eyes, brows in zip(("left", "right"), EYE_CONTOURS, BROW_CONTOURS, strict=True):
        eye = mesh[list(eyes)]
        width, aperture = eye_opening(eye)
        axis = eye[8] - eye[0]
        normal = np.array((-axis[1], axis[0])) / max(1.0, width)
        eye_to_brow = mesh[list(brows)].mean(axis=0) - (eye[0] + eye[8]) * 0.5
        result[f"eye_{side}"] = aperture
        result[f"brow_{side}"] = abs(float(eye_to_brow @ normal)) / max(1.0, width)
    return result


def weighted_error(pairs: list[tuple[float, float]]) -> dict[str, int | float | None]:
    total = sum(abs(a) for a, _ in pairs)
    return {"n": len(pairs), "percent": round(100 * sum(abs(a - b) for a, b in pairs) / total, 3)
            if total > 1e-8 else None}


def face_view_gray(frame: np.ndarray, mesh: np.ndarray) -> np.ndarray:
    from imageguard.evaluation.neural_swap import umeyama_similarity

    points = mesh[[33, 133, 362, 263, 6, 168]]
    dest = np.float32(((25, 42), (47, 42), (81, 42), (103, 42), (64, 60), (64, 40)))
    mat = umeyama_similarity(points, dest)
    aligned = cv2.warpAffine(frame, mat, (128, 128), flags=cv2.INTER_LINEAR)
    return cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)[24:107, 21:107].astype(np.float32)


# Camera anchors, then half-height in units of the distance between the anchors.
_REGION_WINDOWS = {
    "brow_left": (46, 55, 0.22), "brow_right": (285, 276, 0.22),
    "eye_left": (33, 133, 0.20), "eye_right": (362, 263, 0.20),
    "mouth": (61, 291, 0.40),
}


def region_residuals(sample: QualitySample, mesh: np.ndarray) -> dict[str, np.ndarray]:
    """Sample signed output-minus-camera luminance on the same oriented grid."""
    height, width = sample.raw.shape[:2]
    out = {}
    # Keep the grid size independent of face size, roll and distance to camera.
    u = np.linspace(0, 1, 41, dtype=np.float32)[None, :, None]
    v = np.linspace(-1, 1, 21, dtype=np.float32)[:, None, None]
    for name, (start, end, half_height) in _REGION_WINDOWS.items():
        a, b = mesh[[start, end]].astype(np.float32)
        axis = b - a
        if not np.isfinite(axis).all() or np.linalg.norm(axis) < 2:
            continue
        normal = np.float32([-axis[1], axis[0]])
        grid = a + u * axis + v * half_height * normal
        if grid.min() < 0 or grid[..., 0].max() > width - 1 or grid[..., 1].max() > height - 1:
            continue
        raw = cv2.remap(sample.raw, grid, None, cv2.INTER_LINEAR)
        swapped = cv2.remap(sample.swapped, grid, None, cv2.INTER_LINEAR)
        out[name] = (cv2.cvtColor(swapped, cv2.COLOR_BGR2GRAY).astype(np.float32)
                     - cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY))
    return out


def summarize_regions(
    pairs: list[dict[str, Any]], frames: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Separate changes of the validated model input from texture reuse."""
    groups = {group: {name: [] for name in _REGION_WINDOWS} for group in ("reused", "changed", "unknown")}
    for pair in pairs:
        first, second = (frames.get(pair[k], {}) for k in ("first", "second"))
        group = "unknown"
        if all(f.get("crop_capture_to_pasted_ms") is not None and f.get("crop_source_serial") is not None
               for f in (first, second)):
            group = "reused" if first["crop_source_serial"] == second["crop_source_serial"] else "changed"
        pair["crop_transition"] = group
        for name, value in pair.get("region_luma", {}).items():
            groups[group][name].append(value)
    return {group: {name: distributions(values) for name, values in regions.items()}
            for group, regions in groups.items()}


def mesh_zones():
    from imageguard.evaluation.face_mesh import (
        BROW_CONTOURS,
        EYE_CONTOURS,
        FACE_OVAL_CONTOUR,
        INNER_LIP_CONTOUR,
        NOSE_CONTOUR,
        OUTER_LIP_CONTOUR,
    )

    # Explicit indices for the 478-point schema. The module's default is iBUG.
    return {
        "jawline_17": FACE_OVAL_CONTOUR[10:27],
        "forehead_arch": FACE_OVAL_CONTOUR[-4:] + FACE_OVAL_CONTOUR[:5],
        "brows_10": BROW_CONTOURS[0][:5] + BROW_CONTOURS[1][:5],
        "eyes_16": EYE_CONTOURS[0][::2] + EYE_CONTOURS[1][::2],
        "nose_bridge_tip": (1,) + NOSE_CONTOUR,
        "lips_outer_inner": OUTER_LIP_CONTOUR + INNER_LIP_CONTOUR,
    }


def score_quality(
    samples: list[QualitySample], temporal: list[tuple[QualitySample, QualitySample]], donor: np.ndarray,
    quality_every: int,
) -> dict[str, Any]:
    from imageguard.evaluation.face_mesh import (
        FaceMeshTracker,
        matches_foreground_box,
        mesh_anchors,
    )
    from imageguard.evaluation.facefit_3d_metrics import anatomical_zone_nme
    from imageguard.evaluation.swap_goals import measure_identity

    tracker = FaceMeshTracker(still=True, track_view=True)
    errors: dict[str, list[tuple[float, float]]] = defaultdict(list)
    flicker: list[float] = []
    raw_temporal: list[float] = []
    swapped_temporal: list[float] = []
    identity: list[float] = []
    drift: list[float] = []
    zones = mesh_zones()
    zone_errors: dict[str, list[float]] = defaultdict(list)
    face_nme: list[float] = []
    raw_cache: dict[int, Any] = {}
    scored_rows: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    accepted = attempted_identity = missing_raw = missing_swapped = 0

    def read_raw(sample: QualitySample) -> Any:
        if sample.index not in raw_cache:
            raw_cache[sample.index] = tracker.detect(sample.raw)
        return raw_cache[sample.index]

    try:
        for sample in samples:
            raw = read_raw(sample)
            if raw is None:
                missing_raw += 1
                continue
            swapped = tracker.detect(sample.swapped, foreground=raw[0][0])
            if swapped is None or not matches_foreground_box(raw[0][0], swapped[0][0]):
                missing_swapped += 1
                continue
            accepted += 1
            a, b = expression_scores(raw[1]), expression_scores(swapped[1])
            for name, value in a.items():
                errors[name].append((value, b[name]))
            anchors = mesh_anchors(raw[1])
            error = float(np.linalg.norm(anchors - mesh_anchors(swapped[1]), axis=1).mean())
            iod = float(np.linalg.norm(anchors[0] - anchors[1]))
            nme = None
            if iod >= 1.0:
                region = anatomical_zone_nme(raw[1], swapped[1], iod, zone_indices=zones)
                nme = region["overall_nme"]
                face_nme.append(nme)
                for zone, values in region["zones"].items():
                    zone_errors[zone].append(values["mean_px"])
            drift.append(error)
            cosine = None
            identity_attempted = sample.index % (quality_every * 2) == 0
            if identity_attempted:
                attempted_identity += 1
                cosine = measure_identity(sample.swapped, donor, sample.raw)["cos_src"]
                if cosine is not None:
                    identity.append(cosine)
            scored_rows.append({"index": sample.index, "raw": a, "output": b, "identity_attempted": identity_attempted,
                                "arcface_donor_cosine": cosine, "anchor_displacement_px": error,
                                "face_nme": nme})
        for first, second in temporal:
            earlier, later = read_raw(first), read_raw(second)
            row = {"first": first.index, "second": second.index,
                   "capture_interval_ms": (second.captured_at - first.captured_at) * 1000}
            temporal_rows.append(row)
            if earlier is None or later is None:
                continue
            if matches_foreground_box(earlier[0][0], later[0][0]):
                before = region_residuals(first, earlier[1])
                after = region_residuals(second, later[1])
                row["region_luma"] = {
                    name: float(np.mean(np.abs(after[name] - patch)))
                    for name, patch in before.items() if name in after
                }
            raw_change = face_view_gray(second.raw, later[1]) - face_view_gray(first.raw, earlier[1])
            output_change = face_view_gray(second.swapped, later[1]) - face_view_gray(first.swapped, earlier[1])
            raw_temporal.append(float(np.mean(np.abs(raw_change))))
            swapped_temporal.append(float(np.mean(np.abs(output_change))))
            flicker.append(float(np.mean(np.abs(output_change - raw_change))))
            row.update(raw_luma=raw_temporal[-1], swapped_luma=swapped_temporal[-1], excess_luma=flicker[-1])
    finally:
        tracker.close()
    expression = {key: weighted_error(errors[key]) for key in ("mouth", "eye_left", "eye_right", "brow_left", "brow_right")}
    expression["eyes"] = weighted_error(errors["eye_left"] + errors["eye_right"])
    expression["brows"] = weighted_error(errors["brow_left"] + errors["brow_right"])
    return {
        "expression_nmae": expression, "quality_samples": len(samples), "paired_landmarks": accepted,
        "scored_frames": scored_rows, "temporal_pairs": temporal_rows,
        "missing_raw_landmarks": missing_raw, "missing_swap_landmarks": missing_swapped,
        "arcface_attempts": attempted_identity, "arcface_donor_cosine": distributions(identity),
        "anchor_displacement_px": distributions(drift), "flicker_excess_luma": distributions(flicker),
        "face_nme": distributions(face_nme),
        "zone_mean_displacement_px": {key: distributions(zone_errors[key]) for key in zones},
        "temporal_raw_luma": distributions(raw_temporal), "temporal_swapped_luma": distributions(swapped_temporal),
    }


@contextmanager
def _replay_session(dlg: Any, capture: ReplayCapture, app: Any) -> Iterator[None]:
    # Snapshot ownership before any Qt event can return a borrowed worker
    # to the pool or replace the private worker during preview shutdown.
    private_model = None if dlg._live_model_shared else dlg._live_model_process
    try:
        yield
    finally:
        try:
            dlg.stop_live_preview()
            dlg.close()
            capture.release()
            app.processEvents()
        finally:
            if private_model is not None:
                private_model.close(wait=True)


def run_case(args: argparse.Namespace, fixture: dict[str, Any], path: Path, donor: Path, app: Any) -> dict[str, Any]:
    from PySide6.QtCore import QEventLoop, QTimer

    from imageguard.evaluation import live_swap_process
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.storage.artifacts import ArtifactStore
    from imageguard.ui.widgets import live_demo_dialog as live

    frames, fps, decode_ms = decode_clip(path, fixture, *args.size)
    if args.limit_frames:
        frames = frames[: args.limit_frames]
    capture = ReplayCapture(frames, fps)
    trace = getattr(args, "fit_audit", None)
    if args.trace:
        if __package__:
            from .debug_overlay import TraceRecorder
        else:
            from debug_overlay import TraceRecorder
        trace = TraceRecorder(args.output / "overlay" / fixture["id"])
    probe = RunObserver(capture, args.quality_every, trace)
    timer = QTimer()
    loop = QEventLoop()
    warm_started = time.perf_counter()
    problem = None
    scheduled = False

    def poll() -> None:
        nonlocal scheduled, problem
        now = time.perf_counter()
        if dlg._live_model_failure:
            problem = f"Model worker failed: {dlg._live_model_failure}"
            loop.quit()
        elif not scheduled and probe.ready_at is not None:
            capture.start_recording(args.settle_seconds)
            scheduled = True
        elif not scheduled and now - warm_started >= args.warmup_timeout:
            problem = "No swapped preview during warm-up"
            loop.quit()
        elif capture.ended_at is not None and now - capture.ended_at >= args.drain_seconds:
            loop.quit()
        elif scheduled and now - probe.ready_at > len(frames) / fps + args.settle_seconds + 12:
            problem = "Replay did not finish within its bounded capture window"
            loop.quit()

    with (
        patch.object(live, "_open_capture", lambda *_args, **_kwargs: capture),
        patch.object(live, "friendly_camera_names", lambda: ["Fixed replay"]),
        patch.object(live_swap_process, "_serve", profiled_model_worker),
    ):
        store = ArtifactStore(args.output / "runtime_artifacts")
        dlg = live.LiveDemoStudioDialog(AnalysisService(store=store))
        dlg.resize(*args.window_size)
        dlg.cmb_donor.addItem("Fixed benchmark donor", str(donor))
        dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
        engine = dlg.cmb_burst_engine.findData(f"neural_{args.engine}")
        if engine == -1:
            raise RuntimeError(f"The Studio has no {args.engine} engine selection")
        dlg.cmb_burst_engine.setCurrentIndex(engine)
        dlg.chk_live_fast.setChecked(True)
        dlg.chk_live_restore.setChecked(False)
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_hud.setChecked(True)
        probe.attach(dlg)
        if getattr(args, "fit_audit", None) is not None:
            dlg.chk_virtual_cam.setChecked(False)
            trace.watch(dlg._live_model_process)
        with _replay_session(dlg, capture, app):
            dlg.show()
            timer.setInterval(20)
            timer.timeout.connect(poll)
            timer.start()
            try:
                QTimer.singleShot(0, dlg.start_live_preview)
                loop.exec()
            finally:
                timer.stop()
    if trace is not None:
        trace.close()
    if not any(row["success"] and row["engine"] == args.engine for row in probe.models):
        problem = problem or f"No measured {args.engine} crop"
    if any(row["success"] and row["engine"] != args.engine for row in probe.models):
        problem = problem or "The Studio used an engine other than the selected engine"
    complete = capture.ended_at is not None and capture.read_count == len(frames)
    if not complete:
        problem = problem or "Fixed clip replay was incomplete"
    duration = (capture.ended_at - capture.started_at) if complete else None
    crop_metrics = probe.crop_clock()
    for rows in (probe.present.values(), probe.swapped.values()):
        for row in rows:
            row["published_after_start_ms"] = (row.pop("published_at") - capture.started_at) * 1000
    cutoff = duration * 1000 if duration is not None else None
    on_time_preview = sum(row["published_after_start_ms"] <= cutoff for row in probe.present.values()) if duration else 0
    on_time_swap = sum(row["published_after_start_ms"] <= cutoff for row in probe.swapped.values()) if duration else 0
    donor_bgr = cv2.imdecode(np.fromfile(donor, dtype=np.uint8), cv2.IMREAD_COLOR)
    if donor_bgr is None:
        raise ValueError(f"Cannot decode {donor.name}")
    # Quality readback happens after Stop, using a separate CPU evaluator.
    with patch.dict(os.environ, {"IMAGEGUARD_SWAP_PROVIDER": "cpu"}):
        quality = score_quality(probe.quality, probe.temporal, donor_bgr, args.quality_every) if trace is None else None
    if quality is not None:
        quality["region_flicker_luma"] = summarize_regions(quality["temporal_pairs"], probe.swapped)
    static = "hold_seconds" in fixture
    raw_points = [r["points"] for r in probe.detections if r["points"] is not None]
    fit_points = [r["fit_points"] for r in probe.swapped.values() if r["fit_points"] is not None]
    views = [r["view"] for r in probe.detections if r["view"] is not None]
    yaw = [float(np.degrees(np.arctan2(view[0], view[2]))) for view in views]
    pitch = [float(np.degrees(np.arctan2(view[1], view[2]))) for view in views]
    return {
        "case": fixture, "problem": problem, "expected_frames": len(frames), "captured": capture.read_count,
        "source_fps": fps, "capture_seconds": duration, "preview_unique": len(probe.present),
        "pasted_unique": len(probe.swapped), "duplicate_publications": probe.duplicates,
        "adjacent_swap_pairs": probe.adjacent_swap_pairs,
        "preview_unique_fps": round(on_time_preview / duration, 3) if duration else None,
        "pasted_unique_fps": round(on_time_swap / duration, 3) if duration else None,
        "preview_after_capture_window": len(probe.present) - on_time_preview if duration else None,
        "pasted_after_capture_window": len(probe.swapped) - on_time_swap if duration else None,
        "warmup_first_swap_ms": (probe.ready_at - warm_started) * 1000 if probe.ready_at else None,
        "capture_to_preview_ms": distributions([r["latency_ms"] for r in probe.present.values()]),
        "capture_to_pasted_ms": distributions([r["latency_ms"] for r in probe.swapped.values()]),
        **crop_metrics,
        "crop_gap_frames": distributions([r["crop_gap_frames"] for r in probe.swapped.values() if r["crop_gap_frames"] is not None]),
        "yaw_deg": [round(min(yaw), 2), round(max(yaw), 2)] if yaw else None,
        "pitch_deg": [round(min(pitch), 2), round(max(pitch), 2)] if pitch else None,
        "stage_ms": {"decode_before_replay": distributions(decode_ms), **{k: distributions(v) for k, v in probe.stages.items()}},
        "detector_jitter": flex_jitter(raw_points) if static else None,
        "fit_jitter": flex_jitter(fit_points) if static else None,
        "quality": quality, "trace_run": bool(args.trace),
        "models": probe.models, "detections": probe.detections,
        "first_previews": list(probe.present.values()), "first_swaps": list(probe.swapped.values()),
    }


def print_case(row: dict[str, Any]) -> None:
    latency = row["capture_to_preview_ms"]
    print(f"{row['case']['id']}: {row['preview_unique_fps']} preview FPS, {row['pasted_unique_fps']} swapped FPS, "
          f"preview p50/p95 {latency['p50']}/{latency['p95']} ms, "
          f"fresh crops/s {row['fresh_crop_fps']}, crop p95 {row['crop_capture_to_pasted_ms']['p95']} ms, "
          f"unmatched {row['crop_unmatched_pastes']}, status {row['problem'] or 'measured'}", flush=True)


def run_isolated_case(args: argparse.Namespace, fixture: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Use a fresh Qt, MediaPipe, and model lifecycle for each clip in a suite."""
    case_id = fixture["id"]
    directory = args.output / "cases" / case_id
    log = args.output / f"{case_id}.log"
    command = [
        sys.executable, str(Path(__file__).resolve()), "--manifest", str(args.manifest.resolve()),
        "--assets", str(args.assets.resolve()), "--output", str(directory), "--case", case_id,
        "--provider", args.provider, "--engine", args.engine, "--size", *map(str, args.size),
        "--window-size", *map(str, args.window_size), "--limit-frames", str(args.limit_frames),
        "--quality-every", str(args.quality_every), "--warmup-timeout", str(args.warmup_timeout),
        "--settle-seconds", str(args.settle_seconds), "--drain-seconds", str(args.drain_seconds),
    ]
    print(f"Measuring {case_id} in a fresh process", flush=True)
    try:
        with log.open("xb") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                    cwd=ROOT, timeout=args.warmup_timeout + 240, check=False)
    except subprocess.TimeoutExpired:
        return {"case": fixture, "problem": f"Replay process timed out. See {log.name}."}
    path = directory / "baseline.json"
    if not path.is_file():
        return {"case": fixture, "problem": f"Replay process exited {result.returncode} without data. See {log.name}."}
    report = json.loads(path.read_text(encoding="utf-8"))
    for key in ("source_tree_sha256", "model_sha256", "benchmark_sha256", "manifest_sha256",
                "compact_crop_reply", "engine", "closeup_render", "blink_eye_detail"):
        if report[key] != expected[key]:
            return {"case": fixture, "problem": f"Replay identity changed for {key}. See {log.name}."}
    row, = report["cases"]
    row["replay_exit_code"] = result.returncode
    if result.returncode and row["problem"] is None:
        row["problem"] = f"Replay process exited {result.returncode} after writing data. See {log.name}."
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--assets", type=Path, default=ROOT / "data" / "live_benchmark_inputs")
    parser.add_argument("--output", type=Path, required=True, help="New directory for report and optional trace")
    parser.add_argument("--case", action="append", help="Run only this fixture ID, may be repeated")
    parser.add_argument("--download", action="store_true", help="Fetch missing manifest assets and verify SHA-256")
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda", "dml", "tensorrt"), default="auto")
    parser.add_argument("--engine", choices=ENGINE_CHOICES, default="hyperswap")
    parser.add_argument("--size", nargs=2, type=int, default=(1280, 720), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--window-size", nargs=2, type=int, default=(1500, 900), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--trace", action="store_true", help="Save debug images and masks; timing is diagnostic only")
    parser.add_argument("--limit-frames", type=int, default=0, help="Truncate cases for a smoke run")
    parser.add_argument("--quality-every", type=int, default=6, help="Score two adjacent publications in each group")
    parser.add_argument("--warmup-timeout", type=float, default=60.0)
    parser.add_argument("--settle-seconds", type=float, default=1.5)
    parser.add_argument("--drain-seconds", type=float, default=0.4)
    args = parser.parse_args()
    if min(*args.size, *args.window_size) < 64 or args.limit_frames < 0 or args.quality_every < 3:
        parser.error("Unsupported resolution, frame limit, or quality sampling group")
    if args.warmup_timeout <= 0 or min(args.settle_seconds, args.drain_seconds) < 0:
        parser.error("Timing values must be nonnegative and warm-up timeout must be positive")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    fixtures = [item for item in manifest["cases"] if args.case is None or item["id"] in args.case]
    if not fixtures or (args.case and set(args.case) != {item["id"] for item in fixtures}):
        parser.error("Unknown or empty fixture selection")
    identifiers = [fixture["id"] for fixture in fixtures]
    if len(set(identifiers)) != len(identifiers) or any(
        not ident or not all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in ident) for ident in identifiers
    ):
        parser.error("Fixture IDs must be unique and contain only lowercase letters, digits, or hyphens")
    if args.trace and len(fixtures) != 1:
        parser.error("Choose one fixture with --case when recording a debug trace")
    assets = args.assets.resolve()
    donor = pinned_asset(manifest["donor"], assets, download=args.download)
    sources = {key: pinned_asset(manifest["sources"][key], assets, download=args.download)
               for key in dict.fromkeys(fixture["source"] for fixture in fixtures)}
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["IMAGEGUARD_SWAP_PROVIDER"] = args.provider
    from PySide6 import __version__ as pyside_version
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from imageguard.evaluation import face_mesh, neural_swap
    from imageguard.evaluation.live_swap_process import _LiveTransport
    from imageguard.evaluation.tracker_compositor import (
        live_blink_detail_enabled,
        live_closeup_render_enabled,
    )
    from imageguard.forensics.ml.face_detect import YUNET_MODEL_PATH

    source_paths = sorted((ROOT / "src" / "imageguard").rglob("*.py"))
    source_identity = "\n".join(f"{p.relative_to(ROOT).as_posix()} {sha256(p)}" for p in source_paths)
    models = (neural_swap.hyperswap_path(), neural_swap.ARCFACE_PATH, neural_swap.FACEDANCER_PATH,
              neural_swap.FACEDANCER_ARCFACE_PATH, face_mesh.FACE_MESH_PATH,
              YUNET_MODEL_PATH, neural_swap.XSEG_PATH, neural_swap.BISENET_PATH)
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False)
    report = {
        "version": 1, "started_utc": datetime.now(UTC).isoformat(), "manifest_sha256": sha256(args.manifest),
        "git_head": git_head.stdout.strip() or None, "source_tree_sha256": hashlib.sha256(source_identity.encode()).hexdigest(),
        "benchmark_sha256": sha256(Path(__file__)), "manifest": manifest,
        "model_sha256": {path.name: sha256(path) for path in models if path.is_file()},
        "python": platform.python_version(), "platform": platform.platform(), "provider_request": args.provider,
        "engine": args.engine,
        "live_pipeline": os.getenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1"),
        "opencv": cv2.__version__, "qt": pyside_version, "frame_size": args.size, "window_size": args.window_size,
        "warmup_timeout": args.warmup_timeout, "settle_seconds": args.settle_seconds, "drain_seconds": args.drain_seconds,
        "quality_every": args.quality_every, "limit_frames": args.limit_frames, "trace_run": args.trace, "cases": [],
        "process_per_case": True,
        "compact_crop_reply": _LiveTransport.from_environment().compact_crop_reply,
        "closeup_render": live_closeup_render_enabled(),
        "blink_eye_detail": live_blink_detail_enabled(),
    }
    target = args.output / "baseline.json"
    (args.output / "source-sha256.txt").write_text(source_identity + "\n", encoding="utf-8")

    def record(row: dict[str, Any]) -> None:
        report["cases"].append(row)
        staged = target.with_suffix(".tmp")
        staged.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(target)
        if "capture_to_preview_ms" in row:
            print_case(row)
        else:
            print(f"{row['case']['id']}: {row['problem']}", flush=True)

    if len(fixtures) == 1:
        for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
            QSettings.setPath(QSettings.Format.IniFormat, scope, str(args.output / "settings"))
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        app = QApplication([])
        app.setQuitOnLastWindowClosed(False)
        fixture = fixtures[0]
        record(run_case(args, fixture, sources[fixture["source"]], donor, app))
    else:
        for fixture in fixtures:
            record(run_isolated_case(args, fixture, report))
    print(target, flush=True)
    return int(any(row["problem"] for row in report["cases"]))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
