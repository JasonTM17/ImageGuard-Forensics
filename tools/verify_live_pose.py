"""Offline yaw check on three local BU head-tracking recordings. No webcam or downloads."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from imageguard.evaluation.face_mesh import FaceMeshTracker
from imageguard.evaluation.live_metric_pose import matched_pose
from imageguard.evaluation.neural_swap import _generator_template
from imageguard.evaluation.realtime_swap import frame_gate

if __package__:
    from .benchmark import decode_clip, sha256
else:
    from benchmark import decode_clip, sha256


def _default_tracker_session(key: str, path: Path):
    """Prefer fixed CUDA graphs, falling back to an ordinary CUDA session."""
    from imageguard.evaluation.face_3dmm import _create_onnx_session
    from imageguard.evaluation.insight_tracker import tracker_graph_session

    try:
        return tracker_graph_session(key, path)
    except Exception:  # noqa: BLE001 - capture support varies; keep a safe fallback
        return _create_onnx_session(path, prefer_gpu=True)


def measure(
    directory: Path, name: str, *, tracker_models: Path | None = None, landmark_graphs: bool = False,
    tracker_graphs: bool = False,
) -> dict:
    if landmark_graphs and tracker_graphs:
        raise ValueError("Choose one graph capture mode")
    if (landmark_graphs or tracker_graphs) and tracker_models is None:
        raise ValueError("CUDA graphs require the three tracker models")
    video = directory / f"bu-{name}.mov"
    labels = directory / f"bu-{name}.dat"
    sensor = np.loadtxt(labels)
    if (sensor.shape != (200, 7) or not np.isfinite(sensor).all()
            or not np.array_equal(sensor[:, 0], np.arange(1, 201))):
        raise ValueError(f"Unexpected sensor series for {name}")
    frames, fps, _ = decode_clip(video, {"first": 0, "count": len(sensor)}, 1280, 720)
    if tracker_models is not None:
        from imageguard.evaluation.face_3dmm import Unified3DTracker
        from imageguard.evaluation.insight_tracker import (
            landmark_graph_session,
            tracker_graph_session,
        )

        if landmark_graphs:
            factory = landmark_graph_session
        elif tracker_graphs:
            factory = tracker_graph_session
        else:
            factory = _default_tracker_session
        tracker = Unified3DTracker(
            model_dir=tracker_models, use_insightface=True, allow_mediapipe_fallback=False,
            session_factory=factory,
        )
        if tracker.using_fallback or any(
            tracker.models.sessions[key].get_providers()[0] != "CUDAExecutionProvider"
            for key in ("scrfd", "1k3d68", "2d106det")
        ):
            tracker.close()
            raise RuntimeError("Three CUDA tracker sessions required")
    else:
        tracker = FaceMeshTracker(track_view=True)
    elapsed_ms = []
    template = _generator_template("hyperswap", 1)
    angles = np.full((len(sensor), 2), np.nan)
    rejects = [0, 0]
    in_range = 0
    graph_runs = {}
    try:
        for i, frame in enumerate(frames):
            started = time.perf_counter()
            result = tracker.detect(frame, timestamp_ms=round(i * 1000 / fps))
            elapsed_ms.append((time.perf_counter() - started) * 1000.0)
            if result is None:
                continue
            (box, _, points), mesh = result
            observation = tracker.last_observation if tracker_models is not None else tracker.observation_3d
            pose = matched_pose(observation, mesh)
            if pose is None or pose.crop(points, template, 256, frame.shape) is None:
                continue
            controls = frame_gate(points, box), frame_gate(points, box, metric_yaw_deg=pose.gate_yaw)
            for col, (ok, yaw, _, _) in enumerate(controls):
                # Sensor yaw increases in the opposite direction to frame_gate.
                angles[i, col] = -yaw
                if abs(sensor[i, 5]) <= 45:
                    rejects[col] += int(not ok)
            in_range += int(abs(sensor[i, 5]) <= 45)
        if landmark_graphs or tracker_graphs:
            keys = ("scrfd", "1k3d68", "2d106det") if tracker_graphs else ("1k3d68", "2d106det")
            graph_runs = {key: tracker.models.sessions[key].runs for key in keys}
            if tracker.using_fallback or not all(graph_runs.values()):
                raise RuntimeError("Incomplete CUDA tracker graph run")
    finally:
        tracker.close()
    valid = np.isfinite(angles).all(axis=1)
    if not valid[0]:
        raise RuntimeError(f"{name} has no initial pose to compare with the relative sensor")
    errors = np.abs(angles[valid] - angles[0] - (sensor[valid, 5:6] - sensor[0, 5]))
    row = {
        "clip": name, "video_sha256": sha256(video), "labels_sha256": sha256(labels),
        "frames": len(frames), "fps": fps, "matched": int(valid.sum()), "within_45": in_range,
        "legacy_rejected": rejects[0], "metric_rejected": rejects[1],
        "legacy_mae_deg": float(errors[:, 0].mean()), "metric_mae_deg": float(errors[:, 1].mean()),
    }
    if tracker_models is not None:
        row.update(
            backend="insightface_68", provider="CUDAExecutionProvider",
            tracker_p50_ms=float(np.median(elapsed_ms)), tracker_p95_ms=float(np.percentile(elapsed_ms, 95)),
        )
    if landmark_graphs:
        row["landmark_graph_runs"] = graph_runs
    if tracker_graphs:
        row["tracker_graph_runs"] = graph_runs
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--tracker-models", type=Path, help="Use the three buffalo_m ONNX weights on CUDA")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--landmark-graphs", action="store_true", help="Capture both fixed landmark heads on CUDA")
    modes.add_argument("--tracker-graphs", action="store_true", help="Capture SCRFD and both landmark heads on CUDA")
    args = parser.parse_args()
    if (args.landmark_graphs or args.tracker_graphs) and args.tracker_models is None:
        parser.error("CUDA graph capture requires --tracker-models")
    rows = [
        measure(args.assets, name, tracker_models=args.tracker_models,
                landmark_graphs=args.landmark_graphs, tracker_graphs=args.tracker_graphs)
        for name in ("jim9", "ssm8", "llm5")
    ]
    passed = all(r["matched"] == r["frames"] and r["metric_mae_deg"] <= 3.0
                 and r["metric_rejected"] == 0 for r in rows)
    if args.tracker_models is not None:
        passed = passed and all(r["tracker_p50_ms"] <= 4.0 for r in rows)
    print(json.dumps({"clips": rows, "passed": passed}, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
