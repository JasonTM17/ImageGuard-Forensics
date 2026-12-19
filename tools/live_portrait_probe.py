"""Isolated LivePortrait evaluation against ImageGuard's fixed live-swap clips."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from benchmark import (
    MANIFEST,
    ROOT,
    QualitySample,
    decode_clip,
    distributions,
    pinned_asset,
    score_quality,
    sha256,
)

from imageguard.evaluation.face_mesh import (
    FACE_OVAL_CONTOUR,
    INNER_LIP_CONTOUR,
    TEXTURE_ANCHORS,
    FaceMeshTracker,
    generated_face_offsets,
    lip_opening,
    matches_foreground_box,
)
from imageguard.evaluation.neural_swap import _make_session, umeyama_similarity
from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
from imageguard.forensics.ml.face_detect import detect_primary_face_details

# FaceFusion models-3.0.0 use the FFHQ crop convention from its face editor.
FFHQ = 512 * np.array(((.37691676, .46864664), (.62285697, .46912813),
                       (.50123859, .61331904), (.39308822, .72541100),
                       (.61150205, .72490465)), dtype=np.float32)
# The export's reference pipeline expands the face crop 1.5× about the nose.
FFHQ = FFHQ[2] + (FFHQ - FFHQ[2]) / 1.5
PARTS = ("feature_extractor", "motion_extractor", "generator", "stitcher", "eye_retargeter", "lip_retargeter")
RIGID_POINTS = [33, 133, 362, 263, 1, 6, 168]


def input_tensor(crop: np.ndarray) -> np.ndarray:
    small = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small[None, ..., ::-1].transpose(0, 3, 1, 2), dtype=np.float32) / 255


def project(pose: np.ndarray, scale: np.ndarray, offsets: np.ndarray,
            location: np.ndarray, canonical: np.ndarray) -> np.ndarray:
    """Euler pitch/yaw/roll, then expression, scale and planar translation."""
    pitch, yaw, roll = np.deg2rad(pose)
    sx, sy, sz = np.sin((pitch, yaw, roll))
    cx, cy, cz = np.cos((pitch, yaw, roll))
    x = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)), dtype=np.float32)
    y = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)), dtype=np.float32)
    z = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)), dtype=np.float32)
    xy = np.array([location[0], location[1], 0], dtype=np.float32)
    return scale * (canonical @ (z @ y @ x).T + offsets) + xy


def aperture_ratios(mesh: np.ndarray) -> np.ndarray:
    """Analogues of LivePortrait's paired 106-point aperture ratios."""
    def ratio(up: int, low: int, left: int, right: int) -> float:
        return float(np.linalg.norm(mesh[up] - mesh[low]) / max(1.0, np.linalg.norm(mesh[left] - mesh[right])))

    return np.array([ratio(159, 145, 33, 133), ratio(386, 374, 362, 263), ratio(13, 14, 61, 291)], np.float32)


@dataclass(slots=True)
class Motion:
    pose: np.ndarray
    scale: np.ndarray
    location: np.ndarray
    expression: np.ndarray
    canonical: np.ndarray


class LivePortrait:
    def __init__(self, models: Path, donor: np.ndarray, tracker: FaceMeshTracker, *,
                 retarget: bool, fit_paste: bool) -> None:
        verified = json.loads((models / "manifest.json").read_text(encoding="utf-8"))
        paths = {part: models / f"live_portrait_{part}.onnx" for part in PARTS}
        self.digests = {part: sha256(path) for part, path in paths.items()}
        if any(self.digests[part] != verified[part]["sha256"] for part in PARTS):
            raise ValueError("LivePortrait asset digest changed")
        origin = tracker.detect(donor)
        if origin is None:
            raise ValueError("No face in the benchmark donor")
        self.tracker = tracker
        self.fit_paste = fit_paste
        self.motion = _make_session(paths["motion_extractor"])
        self.stitch = _make_session(paths["stitcher"])
        self.eye = _make_session(paths["eye_retargeter"]) if retarget else None
        self.lip = _make_session(paths["lip_retargeter"]) if retarget else None
        matrix = umeyama_similarity(origin[0][2], FFHQ)
        donor_crop = cv2.warpAffine(donor, matrix, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        donor_tensor = input_tensor(donor_crop)
        self.source = self._motion(donor_tensor)
        source = self.source
        self.source_points = project(source.pose, source.scale, source.expression, source.location, source.canonical)
        self.source_ratios = aperture_ratios(origin[1])
        appearance = _make_session(paths["feature_extractor"])
        feature = appearance.run(None, {"input": donor_tensor})[0]
        self.providers = {"feature_extractor": appearance.get_providers()}
        del appearance
        self.generator = _make_session(paths["generator"])
        for key, session in (("motion_extractor", self.motion), ("stitcher", self.stitch),
                             ("eye_retargeter", self.eye), ("lip_retargeter", self.lip), ("generator", self.generator)):
            if session is not None:
                self.providers[key] = session.get_providers()
        self.binding = self.generator.io_binding()
        device = "cuda" if self.providers["generator"][0] == "CUDAExecutionProvider" else "cpu"
        self.feature = ort.OrtValue.ortvalue_from_numpy(feature, device, 0)
        self.binding.bind_ortvalue_input("feature_volume", self.feature)
        # The FaceFusion export labels the points of the appearance image
        # "target" and the driven points "source" in both ONNX graphs.
        self.binding.bind_cpu_input("target", self.source_points)
        self.binding.bind_output(self.generator.get_outputs()[0].name, "cpu")

    def _motion(self, tensor: np.ndarray) -> Motion:
        pitch, yaw, roll, scale, location, expression, canonical = self.motion.run(None, {"input": tensor})
        return Motion(np.float32([pose.item() for pose in (pitch, yaw, roll)]), scale.reshape(1, 1, 1),
                      location.reshape(3), expression.reshape(1, 21, 3), canonical.reshape(1, 21, 3))

    def render(self, frame: np.ndarray, anchors: np.ndarray, mesh: np.ndarray) -> tuple[np.ndarray | None, dict]:
        matrix = umeyama_similarity(anchors, FFHQ)
        driving = input_tensor(cv2.warpAffine(frame, matrix, (512, 512), borderMode=cv2.BORDER_REPLICATE))
        begin = time.perf_counter()
        motion = self._motion(driving)
        # Absolute rotation and expression follow this frame. The donor keeps
        # the identity geometry and the model predicts translation in the common crop.
        target = project(motion.pose, self.source.scale, motion.expression, motion.location, self.source.canonical)
        if self.eye is not None and self.lip is not None:
            eye_left, _, mouth = aperture_ratios(mesh)
            source_features = self.source_points.reshape(1, -1)
            eye_inputs = np.float32([[self.source_ratios[0], self.source_ratios[1], eye_left]])
            lip_inputs = np.float32([[self.source_ratios[2], mouth]])
            target += self.eye.run(None, {"input": np.hstack((source_features, eye_inputs))})[0].reshape(target.shape)
            target += self.lip.run(None, {"input": np.hstack((source_features, lip_inputs))})[0].reshape(target.shape)
        stitched = self.stitch.run(None, {"source": target, "target": self.source_points})[0]
        if stitched.shape == target.shape:
            target = stitched
        else:
            delta = stitched.reshape(1, 65)
            target += delta[:, :63].reshape(target.shape)
            target[..., :2] += delta[:, None, 63:65]
        self.binding.bind_cpu_input("source", np.ascontiguousarray(target))
        self.generator.run_with_iobinding(self.binding)
        pixels, = self.binding.copy_outputs_to_cpu()
        elapsed = (time.perf_counter() - begin) * 1000
        if pixels.shape != (1, 3, 512, 512):
            raise ValueError(f"Unexpected generator output {pixels.shape}")
        crop = np.ascontiguousarray((pixels[0, ::-1].transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8))
        faces = self.tracker.detect(crop)
        if faces is None:
            return None, {"generator_ms": elapsed}
        generated = faces[1]
        if self.fit_paste:
            matrix = umeyama_similarity(mesh[RIGID_POINTS], generated[RIGID_POINTS])
        camera_crop_mesh = cv2.transform(mesh[None], matrix)[0]
        # Paste only the shared face interior. Keep hair and background pixels
        # from the driving image, as in the camera compositor.
        matte = np.zeros(crop.shape[:2], dtype=np.uint8)
        other = np.zeros_like(matte)
        for points, region in ((generated, matte), (camera_crop_mesh, other)):
            cv2.fillConvexPoly(region, cv2.convexHull(np.rint(points[list(FACE_OVAL_CONTOUR)]).astype(np.int32)), 255)
        cv2.bitwise_and(matte, other, dst=matte)
        _, opening = lip_opening(generated[list(INNER_LIP_CONTOUR)])
        return crop, {
            "face_crop": crop, "crop_mat": matrix, "crop_mask": matte.astype(np.float32) / 255,
            "crop_fit_offsets": generated_face_offsets(crop.shape[:2], generated, camera_crop_mesh),
            "generated_lip_opening": opening, "generated_anchors": generated[list(TEXTURE_ANCHORS)],
            "generated_mesh": generated, "generator_ms": elapsed,
        }


def memory_snapshot() -> dict:
    """Read Windows WDDM allocations for this process outside timed intervals."""
    if platform.system() != "Windows":
        return {}
    cmd = ("Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
           f"| Where-Object {{ $_.Name -like 'pid_{os.getpid()}_*' }} "
           "| Select-Object Name,DedicatedUsage,SharedUsage | ConvertTo-Json -Compress")
    ps = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd],
                        text=True, capture_output=True, timeout=15, check=False)
    if ps.returncode != 0 or not ps.stdout.strip():
        return {}
    records = json.loads(ps.stdout)
    if isinstance(records, dict):
        records = [records]
    return {row["Name"]: {"dedicated_mib": round(int(row["DedicatedUsage"]) / 2**20, 1),
                          "shared_mib": round(int(row["SharedUsage"]) / 2**20, 1)} for row in records}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=("hyperswap", "facedancer", "liveportrait", "liveportrait-retarget"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--fit-paste", action="store_true", help="Fit generated eye and nose landmarks before paste")
    parser.add_argument("--case", required=True)
    parser.add_argument("--provider", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stride", default=3, type=int)
    parser.add_argument("--limit", default=0, type=int)
    args = parser.parse_args()
    portrait_engine = args.engine.startswith("liveportrait")
    if args.stride < 1 or args.limit < 0 or (portrait_engine and args.model_dir is None):
        parser.error("Choose a positive stride, a nonnegative limit and weights for LivePortrait")
    os.environ["IMAGEGUARD_SWAP_PROVIDER"] = args.provider
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in manifest["cases"]}
    if args.case not in cases:
        parser.error("Unknown fixed case")
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = cases[args.case]
    assets = ROOT / "data/live_benchmark_inputs"
    donor_file = pinned_asset(manifest["donor"], assets, download=False)
    clip_file = pinned_asset(manifest["sources"][fixture["source"]], assets, download=False)
    donor = cv2.imdecode(np.fromfile(donor_file, dtype=np.uint8), cv2.IMREAD_COLOR)
    if donor is None:
        raise ValueError("Cannot decode the fixed donor")
    frames, fps, _ = decode_clip(clip_file, fixture, 1280, 720)
    tracker = FaceMeshTracker(still=True, track_view=True)
    generated = FaceMeshTracker(still=True) if portrait_engine else None
    if portrait_engine:
        model = LivePortrait(args.model_dir, donor, generated, retarget=args.engine == "liveportrait-retarget",
                             fit_paste=args.fit_paste)
    else:
        from imageguard.evaluation.live_swap_process import _LiveModels

        model = _LiveModels()
        model.prepare_realtime(donor_file, args.engine, False)
    comp = FaceTrackerCompositor(max_jump=1.15, smooth=True, fade_seconds=0.0, live_relight=True)
    samples = []
    rows = []
    control_stills = []
    selected = list(range(0, len(frames), args.stride))
    if args.limit:
        selected = selected[:args.limit]
    try:
        for serial, index in enumerate(selected):
            frame = frames[index]
            start = time.perf_counter()
            detection = detect_primary_face_details(frame, detect_max_side=480)
            observed = tracker.detect(frame, foreground=detection[0]) if detection is not None else None
            if observed is None or not matches_foreground_box(detection[0], observed[0][0]):
                rows.append({"index": index, "state": "no_foreground"})
                continue
            mesh = observed[1]
            detect_ms = (time.perf_counter() - start) * 1000
            if portrait_engine:
                crop, meta = model.render(frame, observed[0][2], mesh)
            else:
                crop, meta = model.swap_realtime(frame, True, mesh, detection)
            after_model = time.perf_counter()
            state = meta.get("gate_reason") or "no_generated_face"
            if crop is not None:
                # Feed the same production renderer and current detector result.
                comp.update(frame, np.asarray(meta.get("landmarks", detection[2]), dtype=np.float32), **{k: meta.get(k) for k in (
                    "face_crop", "crop_mat", "crop_mask", "crop_rim", "motion_ref", "crop_fit_offsets",
                    "generated_lip_opening", "generated_anchors", "generated_mesh",
                )}, mesh_landmarks=mesh, mesh_view=tracker.view_direction, mesh_depth=tracker.depth)
                output, state = comp.composite(frame, detection[2], mesh_landmarks=mesh, mesh_current=True,
                                               mesh_view=tracker.view_direction, mesh_depth=tracker.depth)
            ended = time.perf_counter()
            if state == "pasted":
                samples.append(QualitySample(index, serial, index / fps, frame, output))
                if serial % max(1, len(selected) // 6) == 0:
                    control_stills.append((index, frame, output))
            rows.append({"index": index, "state": state, "detect_ms": detect_ms,
                         "model_ms": (after_model - start) * 1000 - detect_ms,
                         "generator_ms": meta.get("generator_ms"),
                         "paste_ms": (ended - after_model) * 1000, "total_ms": (ended - start) * 1000,
                         "providers": model.providers if portrait_engine else meta.get("providers")})
            if serial % 12 == 0:
                print(f"{args.engine} {args.case} {index}: {state}", flush=True)
        memory = memory_snapshot()
    finally:
        tracker.close()
        if generated is not None:
            generated.close()
        if not portrait_engine:
            model.close()
    os.environ["IMAGEGUARD_SWAP_PROVIDER"] = "cpu"
    quality = score_quality(samples, list(pairwise(samples)), donor, args.stride)
    measured = [r for r in rows[3:] if r["state"] == "pasted"]
    totals = [r["total_ms"] for r in measured]
    report = {"engine": args.engine, "case": args.case, "provider_request": args.provider,
              "fixed_file_sha256": sha256(clip_file), "donor_sha256": sha256(donor_file),
              "probe_sha256": sha256(Path(__file__)), "strided_sample_indices": selected,
              "fit_paste": args.fit_paste, "onnxruntime": ort.__version__,
              "quality": quality, "frames": rows, "steady_serial_throughput_fps": 1000 * len(totals) / sum(totals) if totals else None,
              "gpu_process_memory": memory, "stage_ms": {key: distributions([r[key] for r in measured if r[key] is not None])
                  for key in ("detect_ms", "model_ms", "generator_ms", "paste_ms", "total_ms")},
              "model_sha256": model.digests if portrait_engine else None}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for index, frame, output in control_stills:
        side = np.hstack((frame, output))
        cv2.imwrite(str(args.output / f"frame-{index:04d}.png"), side)
    return int(not samples)


if __name__ == "__main__":
    raise SystemExit(main())
