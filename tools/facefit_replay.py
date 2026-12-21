"""Replay one pinned clip and score displayed swaps offline. No media is written."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.imageguard.evaluation import facefit_3d_metrics as metrics
from tools import benchmark as bm
from tools.facefit_probe import Probe


def gaze_vector(mesh, other=None):
    """Roll-invariant iris displacement proxy, not a calibrated line of sight."""
    from imageguard.evaluation import face_mesh as fm

    vectors = []
    for i, contour in enumerate(fm.EYE_CONTOURS):
        if other is not None and fm.visible_iris(other, i, other[list(contour)]) is None:
            continue
        eye = mesh[list(contour)]
        iris = fm.visible_iris(mesh, i, eye)
        axis = eye[8] - eye[0]
        width2 = float(axis @ axis)
        if iris is not None and width2 > 1:
            delta = iris - (eye[0] + eye[8]) * 0.5
            vectors.append([delta @ axis / width2, delta @ [-axis[1], axis[0]] / width2, 1.0])
    return np.mean(vectors, axis=0) if vectors else None


def telemetry(case, vram):
    swaps = case["first_swaps"]
    gaps = [s["crop_gap_frames"] for s in swaps if s["crop_gap_frames"] is not None]
    points = [s["fit_points"] for s in swaps]
    complete = len(points) >= 4 and all(p is not None for p in points)
    return {
        "fps_unique_pasted": case["pasted_unique_fps"],
        "fresh_crop_fps": case["fresh_crop_fps"],
        "capture_to_present_p95_ms": case["capture_to_pasted_ms"]["p95"],
        "texture_age_p95_ms": case["crop_capture_to_pasted_ms"]["p95"],
        "texture_samples": case["crop_capture_to_pasted_ms"]["n"],
        "seq_gap_p95": float(np.percentile(gaps, 95)) if gaps else None,
        "gap_samples": len(gaps),
        "vram_peak_mib": max(vram, default=None),
        "vram_worker_samples": len(vram),
        "temporal_flicker_hf": metrics.temporal_flicker_hf(np.asarray(points)) if complete else None,
    }


def _read(tracker, image, foreground=None):
    from imageguard.evaluation import face_mesh as fm
    from src.imageguard.evaluation.face_3dmm import extract_pose_from_matrix

    # The original v1 tracker reports view direction but does not retain the matrix.
    with patch.object(fm, "_view_from_face_transform", wraps=fm._view_from_face_transform) as view:
        result = tracker.detect(image, foreground=foreground)
    if result is None or (foreground is not None and not fm.matches_foreground_box(foreground, result[0][0])):
        return None
    matrix = view.call_args.args[0] if view.called else None
    pose = extract_pose_from_matrix(matrix) if matrix is not None else None
    return result[0][0], result[1], np.r_[pose[1], pose[2:]] if pose is not None else None


def _embedding(frame, box=None):
    from imageguard.evaluation.face_mesh import matches_foreground_box
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        _align_face,
        _embedding_from_aligned,
    )
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    det = detect_primary_face_details(frame)
    if det is None or (box is not None and not matches_foreground_box(box, det[0])):
        return None
    aligned, _ = _align_face(frame, det[2], ARC_DST, 112)
    return _embedding_from_aligned(aligned).reshape(-1)


def _expressions(pairs):
    if not pairs:
        return None
    sides = np.array([[[row["eye_left"], row["eye_right"], row["mouth"]]
                       for row in map(bm.expression_scores, pair)] for pair in pairs])
    # EAR and MAR include blinks. Gaze is defined only for a shared visible iris.
    target, output = sides[:, 0], sides[:, 1]
    gaze = []
    for a, b in pairs:
        ga, gb = gaze_vector(a, b), gaze_vector(b, a)
        if ga is not None and gb is not None:
            gaze.append((ga, gb))
    result = metrics.organ_sync_metrics(target[:, :2], output[:, :2], target[:, 2], output[:, 2],
                                        (np.zeros((len(pairs), 3)), np.zeros((len(pairs), 3))))
    for key in list(result):
        if key.startswith("gaze_"):
            del result[key]
    result.update(gaze_samples=len(gaze), gaze_error_deg=None, gaze_proxy="relative iris displacement")
    if gaze:
        a, b = np.asarray(gaze).transpose(1, 0, 2)
        angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))
        result["gaze_error_deg"] = float(angles.mean())
    return result


def score(samples, donor, sensor):
    from imageguard.evaluation import face_mesh as fm

    zones = bm.mesh_zones()
    pairs, poses, contours, warps, cutouts, identities, sensor_yaws = [], [], [], [], [], [], []
    donor_embedding = _embedding(donor)
    with closing(fm.FaceMeshTracker(still=True, track_view=True)) as tracker:
        for sample in samples:
            audit = sample.warp_audit()
            if audit and audit["visible_pixels"]:
                warps.append(audit)
            raw = _read(tracker, sample.raw)
            if raw is None:
                continue
            box, a, pose = raw
            if sample.alpha is not None:
                cutouts.append(metrics.frankenstein_cutout_audit(
                    sample.alpha, a[list(fm.FACE_OVAL_CONTOUR)], sample.occluded,
                ))
            out = _read(tracker, sample.output, box)
            if out is None:
                continue
            _, b, other = out
            pairs.append((a, b))
            left, right = fm.mesh_anchors(a)[:2]
            iod = float(np.linalg.norm(left - right))
            if iod >= 1.0:
                contours.append(metrics.anatomical_zone_nme(a, b, iod, zone_indices=zones)["zones"])
            if pose is None:
                continue
            if other is not None:
                diff = other - pose
                diff[3:] = (diff[3:] + 180) % 360 - 180
                poses.append(np.abs(diff))
                if sensor is not None:
                    sensor_yaws.append([sensor[sample.index, 5], other[4]])
            if donor_embedding is not None:
                target = _embedding(sample.raw, box)
                swapped = _embedding(sample.output, box)
                if target is not None and swapped is not None:
                    identities.append((swapped, target, pose[4]))
    identity = None
    if identities:
        outputs, targets, yaws = zip(*identities, strict=True)
        identity = metrics.yaw_binned_arcface_cosine(
            np.stack(outputs), donor_embedding, yaws, target_embeddings=np.stack(targets),
        )
    eligible = sum(c["eligible_pixels"] for c in cutouts)
    visible = sum(w["visible_pixels"] for w in warps)
    sensor_error = None
    if len(sensor_yaws) >= 2:
        relative = np.asarray(sensor_yaws) - sensor_yaws[0]
        sensor_error = float(np.mean(np.abs(relative[1:, 1] - relative[1:, 0])))
    return {
        "sampled": len(samples), "matched": len(pairs),
        "pose_3d_contour": {
            "pose_samples": len(poses), "contour_samples": len(contours),
            "mae_xyz_pitch_yaw_roll": np.mean(poses, axis=0).tolist() if poses else None,
            "sensor_relative_yaw_mae_deg": sensor_error, "sensor_samples": len(sensor_yaws),
            "nme": {k: float(np.mean([r[k]["nme"] for r in contours])) for k in zones} if contours else None,
        },
        "mesh_topology_jacobian": {
            "samples": len(warps), "visible_pixels": visible,
            "folded_pixels": sum(w["folded_pixels"] for w in warps) if visible else None,
            "nonfinite_pixels": sum(w["nonfinite_pixels"] for w in warps) if visible else None,
            "frames_with_folds": sum(w["folded_pixels"] > 0 for w in warps) if visible else None,
        },
        "expression_sync": _expressions(pairs),
        "frankenstein_cutout": {
            "samples": len(cutouts), "eligible_pixels": eligible,
            "cutout_ratio": sum(c["cutout_pixels"] for c in cutouts) / eligible if eligible else None,
        },
        "identity_multi_yaw": identity,
    }


def _fixture(name, donor_key):
    manifest = json.loads(bm.MANIFEST.read_text(encoding="utf-8"))
    assets = bm.ROOT / "data/live_benchmark_inputs"
    if donor_key == "vn01":
        donor = bm.pinned_asset({
            "file": "web_portrait_vn_01.png",
            "sha256": "6523ae6234bcfe1fe32c95fe0890b3daba9472cfc8bae19847ae78f8a89ce482",
        }, bm.ROOT / "data/demo_output/sources", download=False)
    else:
        donor = bm.pinned_asset(manifest["donor"], assets, download=False)
    if name != "boston-yaw":
        case = next(item for item in manifest["cases"] if item["id"] == name)
        path = bm.pinned_asset(manifest["sources"][case["source"]], assets, download=False)
        return case, path, donor, None
    directory = bm.ROOT / "data/live_benchmark/final-yaw-boundary"
    video, data = [bm.pinned_asset({"file": f"bu-jim9.{suffix}", "sha256": digest}, directory, download=False)
                   for suffix, digest in (
                       ("mov", "18e6660cbb73f4a02f2a77f998b0e4f8206ade5f8cd3065237fbbbae93c85b3d"),
                       ("dat", "e46cc00d41f0b7c9b70fdc8935c96398e7d24419ef22a59f62f30bbc7cd94741"),
                   )]
    sensor = np.loadtxt(data)
    if (sensor.shape != (200, 7) or not np.isfinite(sensor).all()
            or not np.array_equal(sensor[:, 0], np.arange(1, 201))):
        raise ValueError("Unexpected Boston yaw labels")
    return {"id": name, "first": 0, "count": len(sensor)}, video, donor, sensor


def main():
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from imageguard.evaluation import face_mesh

    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("donor", choices=("standard", "vn01"))
    parser.add_argument("limit", type=int)
    args = parser.parse_args()
    if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        parser.error("Requires an isolated offscreen replay directory")
    root = Path.cwd()
    fixture, path, donor, sensor = _fixture(args.case, args.donor)
    runtime = Path(face_mesh.__file__).resolve().parents[2]
    files = sorted((runtime / "imageguard").rglob("*.py"))
    tree = "\n".join(f"{p.relative_to(runtime).as_posix()} {bm.sha256(p)}" for p in files)
    for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
        QSettings.setPath(QSettings.Format.IniFormat, scope, str(root / "settings"))
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    probe = Probe()
    config = argparse.Namespace(
        size=(1280, 720), window_size=(1500, 900), output=root, limit_frames=args.limit,
        quality_every=6, engine="hyperswap", trace=False, warmup_timeout=100.0,
        settle_seconds=1.5, drain_seconds=0.4, fit_audit=probe,
    )
    row = bm.run_case(config, fixture, path, donor, app)
    # Keep post-run CPU analysis from oversubscribing a live Studio on the same host.
    cv2.setNumThreads(1)
    image = cv2.imdecode(np.fromfile(donor, np.uint8), cv2.IMREAD_COLOR)
    # Score with a separate ArcFace session on the requested provider after
    # stopping the replay. Never charge embedding evaluation to live latency.
    with patch.dict(os.environ, {"IMAGEGUARD_ORT_INTRA_THREADS": "2"}):
        result = score(probe.samples, image, sensor)
    providers = {}
    for model in row["models"]:
        if model["success"]:
            for name, chain in (model["providers"] or {}).items():
                providers.setdefault(name, set()).update(chain)
    expected = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}
    observed = expected[os.environ["IMAGEGUARD_SWAP_PROVIDER"]] in providers.get("hyperswap", set())
    result.update(
        case=args.case, donor=donor.name, input_sha256=bm.sha256(path), donor_sha256=bm.sha256(donor),
        probe_sha256=bm.sha256(Path(__file__).with_name("facefit_probe.py")),
        scorer_sha256=bm.sha256(Path(__file__)),
        runtime_sha256=hashlib.sha256(tree.encode()).hexdigest(),
        providers={name: sorted(chain) for name, chain in providers.items()},
        captured=row["captured"], expected=row["expected_frames"], pasted=row["pasted_unique"],
        frame_sync_telemetry=telemetry(row, probe.vram),
        complete=not row["problem"] and observed and bool(result["matched"]),
    )
    with (root / "measurements.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
