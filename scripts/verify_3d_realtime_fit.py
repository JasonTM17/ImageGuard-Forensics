"""6-axis 3D realtime face-fit evaluation harness (Phase 1).

Offline modes. Only replay needs Qt and local model weights.
- ``--replay v1|v2``: measure pinned clips with an isolated offscreen Studio.
- ``--synthetic-suite``: deterministic synthetic sequences that exercise all
  six metric groups and lock the old-architecture baseline where
  ``cutout_ratio > 0.15`` and ``seq_gap_p95 >= 3`` frames. Writes
  ``data/live_benchmark/3d_overhaul/baseline_v1.{json,md}`` by default.
- ``--clips-dir data/live_benchmark``: locates existing clip files and reports
  scenario coverage without launching camera, OBS, GPU inference or Qt. Missing
  directories/clips are skipped gracefully and metric groups are ``NOT_RUN``.

Usage:
    .venv\\Scripts\\python.exe -X utf8 scripts/verify_3d_realtime_fit.py --synthetic-suite
    .venv\\Scripts\\python.exe -X utf8 scripts/verify_3d_realtime_fit.py --clips-dir data/live_benchmark
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC_DIR = REPO / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from imageguard.evaluation.facefit_3d_metrics import (
    CANONICAL_LANDMARK_COUNT,
    ZONE_INDICES,
    anatomical_zone_nme,
    frame_sync_telemetry,
    frankenstein_cutout_audit,
    jacobian_fold_audit,
    organ_sync_metrics,
    yaw_binned_arcface_cosine,
)

SEED = 20261220
SCHEMA = "imageguard.facefit_3d.baseline.v1"
DEFAULT_OUT_DIR = REPO / "data" / "live_benchmark" / "3d_overhaul"
GROUP_NAMES: tuple[str, ...] = (
    "pose_3d_contour",
    "mesh_topology_jacobian",
    "expression_sync",
    "frankenstein_cutout",
    "identity_multi_yaw",
    "frame_sync_telemetry",
)
VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
REQUIRED_SCENARIOS: dict[str, tuple[str, ...]] = {
    "speech-turn": ("speech-turn", "speech_turn"),
    "blink-brow": ("blink-brow", "blink_brow"),
    "glasses": ("glasses",),
    "boston-yaw": ("boston-yaw", "boston_yaw"),
}


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _canonical_landmarks(
    cx: float = 160.0, cy: float = 170.0, iod: float = 64.0
) -> np.ndarray:
    pts = np.zeros((CANONICAL_LANDMARK_COUNT, 2), dtype=np.float64)
    u = iod / 64.0
    half = iod / 2.0
    eye_y = cy - 0.28 * iod

    s = np.linspace(-1.0, 1.0, 17)
    pts[0:17, 0] = cx + (68.0 * u) * s
    pts[0:17, 1] = (cy + 92.0 * u) - (102.0 * u) * (s * s)

    brow_dx = np.array([-20.5, -10.0, 0.0, 10.0, 20.5]) * u
    brow_dy = np.array([2.0, -2.0, -3.0, -2.0, 1.0]) * u
    pts[17:22, 0] = (cx - half) + brow_dx
    pts[17:22, 1] = (eye_y - 22.0 * u) + brow_dy
    pts[22:27, 0] = (cx + half) + brow_dx
    pts[22:27, 1] = (eye_y - 22.0 * u) + brow_dy

    nose_offsets = (
        (0.0, -22.0), (0.0, -14.0), (0.0, -5.0), (-2.0, 4.0), (0.0, 14.0),
        (-10.0, 11.0), (-12.0, 4.0), (10.0, 11.0), (12.0, 4.0),
    )
    pts[27:36] = np.array(nose_offsets, dtype=np.float64) * u + (cx, cy)

    eye_offsets = np.array(
        [(-14.0, 0.0), (-7.0, -5.0), (0.0, -6.0), (7.0, -5.0), (14.0, 0.0), (0.0, 4.0)],
        dtype=np.float64,
    ) * u
    pts[36:42] = eye_offsets + (cx - half, eye_y)
    pts[42:48] = eye_offsets + (cx + half, eye_y)
    pts[76] = (cx - half, eye_y - 7.5 * u)
    pts[77] = (cx - half, eye_y + 5.5 * u)
    pts[78] = (cx + half, eye_y - 7.5 * u)
    pts[79] = (cx + half, eye_y + 5.5 * u)

    mouth_cy = cy + 42.0 * u
    th_out = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    pts[48:60, 0] = cx + 28.0 * u * np.cos(th_out)
    pts[48:60, 1] = mouth_cy + 12.0 * u * np.sin(th_out)
    th_in = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    pts[60:68, 0] = cx + 20.0 * u * np.cos(th_in)
    pts[60:68, 1] = mouth_cy + 5.5 * u * np.sin(th_in)

    fs = np.linspace(-1.0, 1.0, 8)
    pts[68:76, 0] = cx + (58.0 * u) * fs
    pts[68:76, 1] = (cy - 78.0 * u) - (14.0 * u) * (1.0 - fs * fs)
    return pts


def _apply_zone_offsets(base: np.ndarray, zone_px: dict[str, float]) -> np.ndarray:
    out = base.copy()
    for zone, px in zone_px.items():
        idx = np.asarray(ZONE_INDICES[zone], dtype=np.int64)
        angles = np.arange(idx.size, dtype=np.float64) * 2.399963229728653 + 0.37
        out[idx, 0] += px * np.cos(angles)
        out[idx, 1] += px * np.sin(angles)
    return out


def _synthetic_pose_contour() -> tuple[dict[str, Any], dict[str, Any]]:
    base = _canonical_landmarks()
    iod = 64.0
    old_px = {
        "jawline_17": 9.4,
        "forehead_arch": 7.9,
        "brows_10": 4.5,
        "eyes_16": 2.67,
        "nose_bridge_tip": 3.2,
        "lips_outer_inner": 3.0,
    }
    ref_px = {
        "jawline_17": 1.6,
        "forehead_arch": 1.4,
        "brows_10": 1.0,
        "eyes_16": 0.8,
        "nose_bridge_tip": 0.9,
        "lips_outer_inner": 1.0,
    }
    old = anatomical_zone_nme(base, _apply_zone_offsets(base, old_px), iod)
    ref = anatomical_zone_nme(base, _apply_zone_offsets(base, ref_px), iod)
    return old, ref


def _synthetic_jacobian() -> tuple[dict[str, Any], dict[str, Any]]:
    h, w = 160, 144
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = w / 2.0, h / 2.0
    oval = ((xx - cx) / (0.40 * w)) ** 2 + ((yy - cy) / (0.40 * h)) ** 2 <= 1.0
    visibility = np.zeros((h, w), dtype=np.float32)
    visibility[oval] = 1.0

    # Old architecture: 2D displacements around brows/cheeks fold the warp
    # (du/dx turns negative), producing det J <= 0 cells.
    left_brow = -34.0 * np.exp(
        -((xx - (cx - 24.0)) ** 2) / (2.0 * 9.0**2)
        - ((yy - (cy - 18.0)) ** 2) / (2.0 * 7.0**2)
    )
    right_brow = -34.0 * np.exp(
        -((xx - (cx + 24.0)) ** 2) / (2.0 * 9.0**2)
        - ((yy - (cy - 18.0)) ** 2) / (2.0 * 7.0**2)
    )
    mouth = 28.0 * np.exp(
        -((xx - cx) ** 2) / (2.0 * 10.0**2)
        - ((yy - (cy + 36.0)) ** 2) / (2.0 * 6.0**2)
    )
    old_x = xx + left_brow + right_brow + mouth
    old_y = yy
    old = jacobian_fold_audit(old_x, old_y, visibility)
    old["map_kind"] = "inverse_warp_sampling_map"
    old["scenario"] = "synthetic_2d_fold_near_brows_and_mouth"

    # Reference 3D engine: orientation-preserving smooth map (positive det J).
    ref_x = cx + 0.96 * (xx - cx) + 0.03 * (yy - cy)
    ref_y = cy - 0.03 * (xx - cx) + 0.96 * (yy - cy)
    ref = jacobian_fold_audit(ref_x, ref_y, visibility)
    ref["map_kind"] = "inverse_warp_sampling_map"
    ref["scenario"] = "synthetic_orientation_preserving_3d_projection"
    return old, ref


def _dips(
    base: np.ndarray,
    centers: Sequence[float],
    half_width: float,
    depth: float,
) -> np.ndarray:
    out = base.copy()
    t = np.arange(base.size, dtype=np.float64)
    for center in centers:
        dt = t - center
        mask = np.abs(dt) <= half_width
        out[mask] -= depth * 0.5 * (1.0 + np.cos(np.pi * dt[mask] / half_width))
    return np.clip(out, 0.0, None)


def _shift_series(series: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return series.copy()
    out = series.copy()
    out[lag:] = series[:-lag]
    out[:lag] = series[0]
    return out


def _synthetic_organ_sync() -> tuple[dict[str, Any], dict[str, Any]]:
    frames = 90
    t = np.arange(frames, dtype=np.float64)
    ear_left = _dips(np.full(frames, 0.30), (18.0, 42.0), 4.0, 0.25)
    ear_right = _dips(np.full(frames, 0.30), (18.0, 66.0), 4.0, 0.25)
    ear_target = np.column_stack([ear_left, ear_right])
    mar_target = _dips(np.full(frames, 0.03), (10.0, 30.0, 52.0, 74.0), 5.0, 0.28)
    gaze_target = np.column_stack(
        [
            0.35 * np.sin(2.0 * np.pi * t / 45.0),
            0.18 * np.cos(2.0 * np.pi * t / 60.0),
        ]
    )

    rng_old = np.random.default_rng(SEED + 101)
    old_ear = np.column_stack(
        [
            np.clip(
                0.60 * _shift_series(ear_left, 4) + 0.40 * 0.30
                + rng_old.normal(0.0, 0.003, frames),
                0.0,
                1.0,
            ),
            np.clip(
                0.60 * _shift_series(ear_right, 4) + 0.40 * 0.30
                + rng_old.normal(0.0, 0.003, frames),
                0.0,
                1.0,
            ),
        ]
    )
    old_mar = np.clip(
        0.68 * _shift_series(mar_target, 4) + 0.32 * 0.03
        + rng_old.normal(0.0, 0.006, frames),
        0.0,
        1.0,
    )
    old_gaze = (
        0.65 * _shift_series(gaze_target, 4)
        + np.array([0.06, -0.04])
        + rng_old.normal(0.0, 0.01, gaze_target.shape)
    )
    old = organ_sync_metrics(
        ear_target, old_ear, mar_target, old_mar, (gaze_target, old_gaze)
    )

    rng_ref = np.random.default_rng(SEED + 202)
    ref_ear = np.clip(
        ear_target + rng_ref.normal(0.0, 0.0015, ear_target.shape), 0.0, 1.0
    )
    ref_mar = np.clip(
        mar_target + rng_ref.normal(0.0, 0.002, frames), 0.0, 1.0
    )
    ref_gaze = gaze_target + rng_ref.normal(0.0, 0.002, gaze_target.shape)
    ref = organ_sync_metrics(
        ear_target, ref_ear, mar_target, ref_mar, (gaze_target, ref_gaze)
    )
    return old, ref


def _synthetic_cutout() -> tuple[dict[str, Any], dict[str, Any]]:
    h, w = 300, 260
    cx, cy = 130.0, 150.0
    theta = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    oval_poly = np.column_stack([cx + 78.0 * np.cos(theta), cy + 104.0 * np.sin(theta)])
    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(
        oval_mask,
        [np.rint(oval_poly).astype(np.int32).reshape(-1, 1, 2)],
        1,
    )
    base_alpha = np.zeros((h, w), dtype=np.float32)
    base_alpha[oval_mask > 0] = 1.0
    old_alpha = base_alpha.copy()

    def carve(center: tuple[float, float], axes: tuple[int, int], value: float) -> None:
        layer = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            layer,
            (round(center[0]), round(center[1])),
            axes,
            0,
            0,
            360,
            1,
            -1,
        )
        old_alpha[layer > 0] = value

    # Old compositor cutouts: brows, eyes, outer mouth, nose and cheeks.
    carve((cx - 34.0, cy - 48.0), (42, 10), 0.10)
    carve((cx + 34.0, cy - 48.0), (42, 10), 0.10)
    carve((cx, cy + 52.0), (50, 24), 0.15)
    carve((cx, cy + 18.0), (22, 10), 0.25)
    carve((cx - 46.0, cy + 4.0), (16, 22), 0.35)
    carve((cx + 46.0, cy + 4.0), (16, 22), 0.35)
    carve((cx - 32.0, cy - 20.0), (26, 12), 0.0)
    carve((cx + 32.0, cy - 20.0), (26, 12), 0.0)

    eyewear = np.zeros((h, w), dtype=np.uint8)
    for side in (-1.0, 1.0):
        cv2.ellipse(
            eyewear,
            (round(cx + side * 32.0), round(cy - 20.0)),
            (34, 22),
            0,
            0,
            360,
            1,
            -1,
        )
    hand = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        hand,
        (round(cx + 62.0), round(cy + 40.0)),
        (34, 48),
        0,
        0,
        360,
        1,
        -1,
    )
    occlusion = {"eyewear": eyewear, "hand": hand}
    old = frankenstein_cutout_audit(old_alpha, oval_poly, occlusion)
    ref = frankenstein_cutout_audit(base_alpha, oval_poly, occlusion)
    return old, ref


def _unit_embedder(frame: Any) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else np.zeros_like(arr)


def _synthetic_identity() -> tuple[dict[str, Any], dict[str, Any]]:
    dim = 64
    rng = np.random.default_rng(SEED + 303)
    donor = rng.normal(size=dim)
    donor /= np.linalg.norm(donor)
    target = rng.normal(size=dim)
    target -= np.dot(target, donor) * donor
    target /= np.linalg.norm(target)

    noise_basis: list[np.ndarray] = []
    for _ in range(3):
        vec = rng.normal(size=dim)
        vec -= np.dot(vec, donor) * donor
        vec -= np.dot(vec, target) * target
        vec /= np.linalg.norm(vec)
        noise_basis.append(vec)

    yaws = np.array(
        [
            -12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0,
            -28.0, -24.0, -21.0, -18.0, -16.0, 17.0, 20.0, 23.0, 27.0, 30.0,
            -45.0, -40.0, -36.0, -32.0, 31.0, 34.0, 38.0, 42.0, 46.0, 50.0,
        ],
        dtype=np.float64,
    )
    bin_ids = np.array(
        [0 if abs(y) <= 15.0 else (1 if abs(y) <= 30.0 else 2) for y in yaws],
        dtype=np.int64,
    )

    def mix(cos_src: float, cos_tgt: float, noise: np.ndarray) -> np.ndarray:
        perp = math.sqrt(max(0.0, 1.0 - cos_src * cos_src))
        sin_phi = 0.0 if perp <= 1e-12 else float(np.clip(cos_tgt / perp, -1.0, 1.0))
        cos_phi = math.sqrt(max(0.0, 1.0 - sin_phi * sin_phi))
        return cos_src * donor + perp * (sin_phi * target + cos_phi * noise)

    def build_arm(
        src_by_bin: tuple[float, float, float],
        tgt_by_bin: tuple[float, float, float],
        seed_offset: int,
    ) -> dict[str, Any]:
        rng_arm = np.random.default_rng(SEED + seed_offset)
        frames: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for bid in bin_ids:
            vec = mix(
                src_by_bin[int(bid)],
                tgt_by_bin[int(bid)],
                noise_basis[int(bid)],
            )
            vec = vec + rng_arm.normal(0.0, 0.012, dim)
            frames.append(vec)
            tgt_vec = target + rng_arm.normal(0.0, 0.008, dim)
            targets.append(tgt_vec)
        return yaw_binned_arcface_cosine(
            frames,
            donor,
            yaws,
            embed_fn=_unit_embedder,
            target_embeddings=np.vstack(targets),
        )

    old = build_arm((0.82, 0.68, 0.52), (0.28, 0.40, 0.55), 404)
    ref = build_arm((0.86, 0.82, 0.76), (0.08, 0.11, 0.15), 505)
    old["embedding_callable"] = "injected_normalizing_synthetic_embedder"
    ref["embedding_callable"] = "injected_normalizing_synthetic_embedder"
    return old, ref


def _synthetic_landmarks(
    frames: int, seed: int, noise_px: float
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(frames, dtype=np.float64)
    pts_x = np.linspace(-42.0, 42.0, 12)
    base = np.column_stack([pts_x, 0.18 * pts_x * pts_x - 20.0])
    motion = np.column_stack(
        [
            10.0 * np.sin(2.0 * np.pi * t / 45.0),
            4.0 * np.sin(2.0 * np.pi * t / 30.0),
        ]
    )
    seq = base[None, :, :] + motion[:, None, :]
    seq = seq + rng.normal(0.0, noise_px, seq.shape)
    return seq


def _synthetic_frame_sync() -> tuple[dict[str, Any], dict[str, Any]]:
    frames = 90
    period = 1000.0 / 30.0
    i = np.arange(frames, dtype=np.float64)
    present = 1000.0 + i * period

    # Old architecture: textures produced every 3 frames and stale by 3 more
    # frames -> seq_gap cycles 3..5; capture/present queue adds 80..125 ms.
    delay_old = 80.0 + 45.0 * ((np.arange(frames) * 7) % 11) / 10.0
    capture_old = present - delay_old
    last_produced = (np.arange(frames) // 3) * 3
    texture_old = np.maximum(last_produced - 3, 0)
    lm_old = _synthetic_landmarks(frames, SEED + 606, noise_px=2.5)
    old = frame_sync_telemetry(
        present,
        capture_old,
        texture_old,
        vram_mib=3380.0,
        landmarks_seq=lm_old,
    )
    old["scenario"] = "synthetic_stale_texture_seq_gap_3_to_5"

    # Reference frame-sync engine: same-frame texture except five single-frame
    # late slots, 6..12 ms capture-to-present, low landmark jitter.
    delay_ref = 6.0 + 6.0 * ((np.arange(frames) * 5) % 9) / 8.0
    capture_ref = present - delay_ref
    texture_ref = np.arange(frames, dtype=np.int64)
    late = (np.arange(frames) > 0) & (np.arange(frames) % 15 == 0)
    texture_ref[late] -= 1
    lm_ref = _synthetic_landmarks(frames, SEED + 707, noise_px=0.25)
    ref = frame_sync_telemetry(
        present,
        capture_ref,
        texture_ref,
        vram_mib=1680.0,
        landmarks_seq=lm_ref,
    )
    ref["scenario"] = "synthetic_frame_synchronous_seq_gap_0_to_1"
    return old, ref


def _build_synthetic_report() -> dict[str, Any]:
    builders: dict[str, Callable[[], tuple[dict[str, Any], dict[str, Any]]]] = {
        "pose_3d_contour": _synthetic_pose_contour,
        "mesh_topology_jacobian": _synthetic_jacobian,
        "expression_sync": _synthetic_organ_sync,
        "frankenstein_cutout": _synthetic_cutout,
        "identity_multi_yaw": _synthetic_identity,
        "frame_sync_telemetry": _synthetic_frame_sync,
    }
    old_groups: dict[str, Any] = {}
    ref_groups: dict[str, Any] = {}
    for name in GROUP_NAMES:
        old_groups[name], ref_groups[name] = builders[name]()

    checks = {
        "cutout_ratio_gt_0.15": bool(
            old_groups["frankenstein_cutout"]["cutout_ratio"] > 0.15
        ),
        "seq_gap_p95_ge_3": bool(
            old_groups["frame_sync_telemetry"]["seq_gap_p95"] >= 3.0
        ),
        "old_folded_pixels_gt_0": bool(
            old_groups["mesh_topology_jacobian"]["folded_pixels"] > 0
        ),
        "reference_zero_folds": bool(
            ref_groups["mesh_topology_jacobian"]["folded_pixels"] == 0
        ),
        "reference_cutout_ratio_eq_0": bool(
            ref_groups["frankenstein_cutout"]["cutout_ratio"] == 0.0
        ),
        "reference_seq_gap_p95_le_1": bool(
            ref_groups["frame_sync_telemetry"]["seq_gap_p95"] <= 1.0
        ),
    }
    if not all(checks.values()):
        failed = [key for key, ok in checks.items() if not ok]
        raise RuntimeError(f"Synthetic baseline expectations failed: {failed}")

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "synthetic-suite",
        "synthetic": True,
        "seed": SEED,
        "baseline_arm": "old_architecture_v1",
        "reference_arm": "frame_sync_3d_reference",
    }
    report.update(old_groups)
    report["baseline_checks"] = checks
    report["reference_3d"] = ref_groups
    report["limitations"] = [
        (
            "Synthetic maps/signals validate formulas and lock the A/B baseline "
            "shape; they are not measurements on camera hardware or RTX 3060."
        ),
        (
            "No model weights, ArcFace network, GPU, Qt, camera, or OBS runtime "
            "is started; identity embeddings are injected deterministically."
        ),
        (
            "Synthetic VRAM/latency figures are illustrative fixtures, not measured "
            "hardware telemetry."
        ),
    ]
    return report


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _fmt_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    number = float(value)
    if not math.isfinite(number):
        return str(number)
    if abs(number) >= 1000.0:
        return f"{number:.1f}"
    if number != 0.0 and abs(number) < 1e-4:
        return f"{number:.2e}"
    return f"{number:.4f}"


def _synthetic_rows(
    report: dict[str, Any],
) -> list[tuple[str, str, Any, Any]]:
    ref = report["reference_3d"]
    rows: list[tuple[str, str, Any, Any]] = []

    def add(
        group: str,
        metric: str,
        getter: Callable[[dict[str, Any]], Any],
    ) -> None:
        rows.append((group, metric, getter(report), getter(ref)))

    for zone in report["pose_3d_contour"]["zone_order"]:
        add(
            "pose_3d_contour",
            f"zones.{zone}.nme",
            lambda r, z=zone: r["pose_3d_contour"]["zones"][z]["nme"],
        )
    for field in ("overall_nme", "overall_p95_px"):
        add(
            "pose_3d_contour",
            field,
            lambda r, f=field: r["pose_3d_contour"][f],
        )

    for field in (
        "folded_pixels",
        "folded_fraction",
        "visible_pixels",
        "min_det_j",
        "max_det_j",
    ):
        add(
            "mesh_topology_jacobian",
            field,
            lambda r, f=field: r["mesh_topology_jacobian"][f],
        )

    for field in (
        "ear_left_relative_error_pct",
        "ear_right_relative_error_pct",
        "ear_left_blink_agreement",
        "ear_right_blink_agreement",
        "ear_wink_agreement",
        "mar_relative_error_pct",
        "mar_corr",
        "gaze_error_deg",
        "gaze_p95_error_deg",
    ):
        add(
            "expression_sync",
            field,
            lambda r, f=field: r["expression_sync"][f],
        )

    for field in ("cutout_ratio", "cutout_pixels", "eligible_pixels"):
        add(
            "frankenstein_cutout",
            field,
            lambda r, f=field: r["frankenstein_cutout"][f],
        )

    for label in report["identity_multi_yaw"]["bin_labels"]:
        for field in ("cos_src_median", "cos_tgt_median", "cos_delta_median"):
            add(
                "identity_multi_yaw",
                f"{label}.{field}",
                lambda r, lb=label, f=field: r["identity_multi_yaw"]["bins"][lb][f],
            )

    for field in (
        "fps_unique_pasted",
        "capture_to_present_p95_ms",
        "texture_age_p95_ms",
        "seq_gap_p95",
        "vram_peak_mib",
        "temporal_flicker_hf",
    ):
        add(
            "frame_sync_telemetry",
            field,
            lambda r, f=field: r["frame_sync_telemetry"][f],
        )
    return rows


def _render_synthetic_markdown(report: dict[str, Any]) -> str:
    old_label = str(report["baseline_arm"])
    ref_label = str(report["reference_arm"])
    lines = [
        "# 3D Realtime Face-Fit Baseline (Phase 1)",
        "",
        (
            f"- Mode: `{report['mode']}` — deterministic synthetic suite "
            f"(seed `{report['seed']}`)."
        ),
        f"- Baseline arm: `{old_label}` | Reference arm: `{ref_label}`.",
        "",
        f"| Metric group | Metric | {old_label} | {ref_label} |",
        "| --- | --- | ---: | ---: |",
    ]
    for group, metric, old_value, ref_value in _synthetic_rows(report):
        lines.append(
            f"| `{group}` | `{metric}` | {_fmt_metric(old_value)} | "
            f"{_fmt_metric(ref_value)} |"
        )
    cut = report["frankenstein_cutout"]
    sync = report["frame_sync_telemetry"]
    lines += [
        "",
        "## Baseline checks",
        "",
        (
            f"- Old-architecture `cutout_ratio = {cut['cutout_ratio']:.4f}` "
            f"(> 0.15: {'PASS' if report['baseline_checks']['cutout_ratio_gt_0.15'] else 'FAIL'}); "
            f"`cutout_pixels = {cut['cutout_pixels']}`, "
            f"`eligible_pixels = {cut['eligible_pixels']}`."
        ),
        (
            f"- Old-architecture `seq_gap_p95 = {sync['seq_gap_p95']:.4f}` frames "
            f"(>= 3: {'PASS' if report['baseline_checks']['seq_gap_p95_ge_3'] else 'FAIL'}); "
            f"`texture_age_p95_ms = {sync['texture_age_p95_ms']:.1f}`."
        ),
    ]
    for name, ok in report["baseline_checks"].items():
        lines.append(f"- `{name}`: {'PASS' if ok else 'FAIL'}")
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def _render_clips_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 3D Realtime Face-Fit Clips Scan",
        "",
        f"- Mode: `{report['mode']}` — offline clip discovery only.",
        (
            f"- Clips dir: `{report['clips_dir']}` "
            f"(exists: {str(report['clips_dir_exists']).lower()})."
        ),
        f"- Discovered video clips: {report['discovered_total']}.",
        "",
        "| Scenario | Found | Samples |",
        "| --- | --- | --- |",
    ]
    for scenario, info in report["scenario_coverage"].items():
        samples = ", ".join(f"`{item}`" for item in info["samples"]) or "—"
        lines.append(
            f"| `{scenario}` | {str(info['found']).lower()} | {samples} |"
        )
    lines += [
        "",
        "| Metric group | Status | Reason |",
        "| --- | --- | --- |",
    ]
    for name in GROUP_NAMES:
        entry = report[name]
        lines.append(
            f"| `{name}` | `{entry['status']}` | {entry['reason']} |"
        )
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Clips-dir mode
# ---------------------------------------------------------------------------


def _portable_path(path: Path) -> str:
    try:
        resolved = path.resolve()
        return resolved.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return path.name or "."


def _match_scenario(rel_path: str) -> str:
    lowered = rel_path.lower()
    for scenario, tokens in REQUIRED_SCENARIOS.items():
        if any(token in lowered for token in tokens):
            return scenario
    return "unlabeled"


def _build_clips_report(clips_dir: Path) -> dict[str, Any]:
    exists = clips_dir.is_dir()
    discovered: list[dict[str, Any]] = []
    if exists:
        for path in sorted(clips_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            rel = path.relative_to(clips_dir).as_posix()
            discovered.append(
                {
                    "path": rel,
                    "size_bytes": int(path.stat().st_size),
                    "scenario": _match_scenario(rel),
                }
            )
    scenario_coverage: dict[str, dict[str, Any]] = {}
    for scenario in REQUIRED_SCENARIOS:
        samples = [
            item["path"]
            for item in discovered
            if item["scenario"] == scenario
        ][:5]
        scenario_coverage[scenario] = {
            "found": bool(samples),
            "status": "FOUND" if samples else "SKIPPED_MISSING",
            "samples": samples,
        }
    status = "NOT_RUN"
    reason = (
        "clips-dir mode only locates clips; no camera/OBS/GPU/Qt replay is "
        "launched and real-trace inputs are absent."
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "clips-dir",
        "synthetic": False,
        "clips_dir": _portable_path(clips_dir),
        "clips_dir_exists": bool(exists),
        "discovered_total": len(discovered),
        "discovered_clips": discovered[:80],
        "scenario_coverage": scenario_coverage,
    }
    for name in GROUP_NAMES:
        report[name] = {"status": status, "reason": reason}
    report["limitations"] = [
        (
            "Clip discovery is offline and does not decode video frames or run "
            "LiveDemoStudioDialog/LiveSwapProcess."
        ),
        (
            "Missing clips or directories are skipped gracefully; use "
            "--synthetic-suite for deterministic metric evidence."
        ),
    ]
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_outputs(
    out_dir: Path, stem: str, report: dict[str, Any], markdown: str
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    json_path.write_text(json_text + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(markdown, encoding="utf-8", newline="\n")
    return json_path, md_path


def _replay(args: argparse.Namespace) -> int:
    root = args.out_dir.resolve()
    source = args.runtime_src.resolve()
    if not (source / "imageguard/evaluation/face_mesh.py").is_file():
        raise ValueError("Expected a Studio src directory")
    root.mkdir(parents=True, exist_ok=False)
    cases = []
    for name in dict.fromkeys(args.case or REQUIRED_SCENARIOS):
        work = root / name
        work.mkdir()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (source, REPO))),
                   QT_QPA_PLATFORM="offscreen", IMAGEGUARD_SWAP_PROVIDER=args.provider,
                   IMAGEGUARD_LIVE_3D_PIPELINE=args.replay, TMP=str(work), TEMP=str(work))
        try:
            run = subprocess.run(
                [sys.executable, "-B", "-m", "tools.facefit_replay", name, args.donor, str(args.limit_frames)],
                cwd=work, env=env, capture_output=True, timeout=200, check=False,
            )
            if run.returncode:
                # Do not publish provider errors or host paths.
                import re
                sites = re.findall(rb'File "[^"]*[\\/]([\w.-]+\.py)", line (\d+)', run.stderr)
                location = b":".join(sites[-1]).decode() if sites else "worker"
                print(f"{name} failed at {location}", file=sys.stderr)
                cases.append({"case": name, "complete": False})
                continue
            cases.append(json.loads((work / "measurements.json").read_text(encoding="utf-8")))
        except subprocess.TimeoutExpired:
            cases.append({"case": name, "complete": False, "timeout": True})
    report = {"mode": "offscreen", "pipeline": args.replay, "provider": args.provider, "cases": cases}
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    lines = [f"# Studio replay {args.replay}", "",
             "Diagnostic samples only. Gaze is a relative iris proxy. Missing observations are null.", "",
             "| Clip | Captured | Pasted | Matched | Pasted FPS | p95 ms | Folded pixels |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for item in cases:
        timing = item.get("frame_sync_telemetry", {})
        values = [item["case"], item.get("captured"), item.get("pasted"), item.get("matched"),
                  timing.get("fps_unique_pasted"), timing.get("capture_to_present_p95_ms"),
                  item.get("mesh_topology_jacobian", {}).get("folded_pixels")]
        lines.append("| " + " | ".join(str(v) if v is not None else "—" for v in values) + " |")
    markdown = "\n".join(lines) + "\n"
    for suffix, content in (("json", text), ("md", markdown)):
        with (root / f"baseline_{args.replay}.{suffix}").open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(text if args.print_json else markdown)
    return int(any(not item["complete"] for item in cases))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="6-axis 3D realtime face-fit evaluation harness (offline)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--synthetic-suite",
        action="store_true",
        help="Run deterministic synthetic metrics and write baseline_v1.{json,md}.",
    )
    mode.add_argument(
        "--clips-dir",
        type=Path,
        help="Locate existing clips under this directory and skip missing ones.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: data/live_benchmark/3d_overhaul for synthetic).",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print report JSON to stdout instead of the Markdown report.",
    )
    mode.add_argument("--replay", choices=("v1", "v2"), help="Replay locally pinned Studio fixtures.")
    parser.add_argument("--case", action="append", choices=tuple(REQUIRED_SCENARIOS))
    parser.add_argument("--runtime-src", type=Path, default=SRC_DIR)
    parser.add_argument("--provider", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--donor", choices=("standard", "vn01"), default="standard")
    parser.add_argument("--limit-frames", type=int, default=0)
    args = parser.parse_args(argv)
    if args.replay:
        if args.out_dir is None or args.out_dir.exists() or args.limit_frames < 0:
            parser.error("Replay requires a new --out-dir and nonnegative frame limit")
        return _replay(args)

    if args.synthetic_suite:
        report = _build_synthetic_report()
        markdown = _render_synthetic_markdown(report)
        out_dir = args.out_dir if args.out_dir is not None else DEFAULT_OUT_DIR
        json_path, md_path = _write_outputs(out_dir, "baseline_v1", report, markdown)
        if args.print_json:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(markdown, end="")
            print(f"\nWrote: {_portable_path(json_path)}")
            print(f"Wrote: {_portable_path(md_path)}")
        return 0

    clips_dir = Path(args.clips_dir)
    report = _build_clips_report(clips_dir)
    markdown = _render_clips_markdown(report)
    if args.out_dir is not None:
        json_path, md_path = _write_outputs(
            args.out_dir, "clips_scan", report, markdown
        )
    else:
        json_path = md_path = None
    if args.print_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(markdown, end="")
        if json_path is not None and md_path is not None:
            print(f"\nWrote: {_portable_path(json_path)}")
            print(f"Wrote: {_portable_path(md_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
