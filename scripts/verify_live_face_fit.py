"""Harness đo khớp mặt LIVE theo đúng đường realtime (Phase 1 — plan 261210).

Khác ``verify_facefit_physics.py`` (đường ảnh tĩnh ``NeuralFaceSwapper.swap``),
script này tái hiện đúng chuỗi của live demo:

    camera frame → YuNet/MediaPipe detection → ``RealtimeFaceSwapper.swap``
    (crop_only) → ``FaceTrackerCompositor.update`` → ``composite`` trên khung
    render (có thể là khung MỚI HƠN khung inference — texture stale).

Mục tiêu đo (xem phase-01 của plan):

- danh tính nguồn/đích trên crop sinh thô từng stage và trên composite cuối;
- sai số hình học chuẩn hoá theo eye-span (YuNet drift + mesh control points);
- phân tách nguyên nhân: texture stale vs mesh stale vs không có mesh vs
  sai lệch ngay cả trong điều kiện đồng bộ hoàn hảo (seq_gap = 0);
- runtime metadata thật: engine/model file/providers/thời gian từng stage.

Cơ chế mô phỏng chuyển động: warp affine khung target gốc (translation,
rotation ±12°, scale 1.06) — có ground-truth transform cho mọi mốc. Mouth-open
synthetic chưa đáng tin nên chưa nằm trong matrix (ghi NOT_RUN trong report).

Giới hạn đã biết (ghi trong report): mesh detection ở chế độ still thay vì
video-mode của live thật (để mỗi variant độc lập, không nhiễm temporal state);
chuyển động là warp toàn khung chứ không phải chuyển động đầu 3D thật.

Usage:
    .venv/Scripts/python.exe scripts/verify_live_face_fit.py \
        --report plans/<plan>/reports/facefit-baseline
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_TARGET = REPO / "data/demo_samples/demo_live_orig_364d33d2.png"
_SOURCE_DIR = REPO / "data/demo_output/sources"
DEFAULT_DONORS = tuple(
    path if path.is_file() else _SOURCE_DIR / "legacy" / path.name
    for path in (_SOURCE_DIR / "web_portrait_02.jpg", _SOURCE_DIR / "web_portrait_01.jpg")
)

# Tham số realtime giống hệt live_demo_dialog._get_realtime_swapper + compositor.
RT_KWARGS: dict[str, Any] = {
    "boost": 1,
    "mask_every": 10,
    "jump_frac": 0.22,
    "use_xseg": True,
    "use_laplacian": True,
    "detect_max_side": 480,
    "async_mask": True,
    "restore": False,
    "restore_every": 3,
    "max_reproj_px": 5.5,
}
COMP_KWARGS: dict[str, Any] = {
    "max_jump": 1.15,
    "smooth": True,
    "max_missed_frames": 2,
    "hold_grace": 6,
    "fade_seconds": 0.0,
    "live_relight": True,
}

# variant -> (loại warp, tham số). identity luôn đứng đầu.
MOTIONS: tuple[tuple[str, str, float], ...] = (
    ("identity", "identity", 0.0),
    ("shiftx+24", "shiftx", 24.0),
    ("rot+12", "rot", 12.0),
    ("rot-12", "rot", -12.0),
    ("scale1.06", "scale", 1.06),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _imread(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"không giải mã được {path}")
    return img


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=False, cwd=REPO, capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _warp(frame: np.ndarray, kind: str, param: float, center: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Warp affine toàn khung + trả ma trận 2x3 (src → dst)."""
    h, w = frame.shape[:2]
    if kind == "identity":
        mat = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    elif kind == "shiftx":
        mat = np.array([[1.0, 0.0, param], [0.0, 1.0, 0.0]], dtype=np.float64)
    elif kind == "rot":
        mat = cv2.getRotationMatrix2D(center, param, 1.0)
    elif kind == "scale":
        mat = cv2.getRotationMatrix2D(center, 0.0, param)
    else:  # pragma: no cover
        raise ValueError(kind)
    out = cv2.warpAffine(
        frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    return out, mat


def _xform_pts(pts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.transform(p, mat).reshape(-1, 2).astype(np.float32)


def _eye_span(pts5: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(pts5, dtype=np.float64)[0] - np.asarray(pts5, dtype=np.float64)[1]))


@dataclass
class Obs:
    """Detection input cho một variant (precompute, dùng chung mọi engine/donor)."""

    name: str
    frame: np.ndarray
    mat: np.ndarray
    mesh: np.ndarray | None = None  # (478, 2) still-mode
    mesh_det: tuple | None = None  # (bbox, conf, pts5) từ mesh
    yunet_det: tuple | None = None  # detect_primary_face_details(frame, 640)


@dataclass
class Capture:
    """Kết quả một lần inference realtime (texture + metadata)."""

    engine: str
    donor_id: str
    motion: str
    mode: str  # "mesh" | "yunet"
    crop: np.ndarray | None
    meta: dict[str, Any]
    pts_infer: np.ndarray | None  # 5 mốc tại thời điểm inference
    mesh_infer: np.ndarray | None
    stage_cos: dict[str, dict[str, float | None]] = field(default_factory=dict)


def _crop_embedding(crop: np.ndarray) -> np.ndarray | None:
    """Embedding ArcFace của crop generator (đã căn theo template, resize về 112).

    Chẩn đoán tương đối giữa các stage — template generator (ARC128/ARC_DST
    scale) lệch nhỏ so với căn chuẩn detect+align nên trị tuyệt đối là xấp xỉ.
    """
    from imageguard.evaluation.neural_swap import _embedding_from_aligned

    if crop is None or crop.ndim != 3 or min(crop.shape[:2]) < 32:
        return None
    resized = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
    emb = _embedding_from_aligned(resized).reshape(-1)
    norm = float(np.linalg.norm(emb))
    if norm < 1e-9:
        return None
    return emb / norm


def _std_embedding(img: np.ndarray) -> np.ndarray | None:
    """Embedding chuẩn detect + align ARC_DST 112 (giống measure_identity)."""
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        _align_face,
        _embedding_from_aligned,
    )
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    det = detect_primary_face_details(img)
    if det is None:
        return None
    aligned, _ = _align_face(img, det[2], ARC_DST, 112)
    emb = _embedding_from_aligned(aligned).reshape(-1)
    norm = float(np.linalg.norm(emb))
    return None if norm < 1e-9 else emb / norm


def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a @ b), 4)


def _build_observations(base: np.ndarray) -> dict[str, Obs]:
    """Precompute warp variants + detection mesh (still) / YuNet cho từng variant."""
    from imageguard.evaluation.face_mesh import FaceMeshTracker, mesh_anchors
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    tracker = FaceMeshTracker(still=True)
    base_mesh_res = tracker.detect(base)
    if base_mesh_res is None:
        tracker.close()
        raise RuntimeError("không detect được mesh trên khung target gốc")
    anchors = mesh_anchors(base_mesh_res[1])
    center = (float(anchors[2][0]), float(anchors[2][1]))  # nose tip làm tâm xoay/scale

    obs: dict[str, Obs] = {}
    try:
        for name, kind, param in MOTIONS:
            frame, mat = _warp(base, kind, param, center)
            mesh_res = tracker.detect(frame)
            yunet = detect_primary_face_details(frame, 640)
            obs[name] = Obs(
                name=name,
                frame=frame,
                mat=mat,
                mesh=None if mesh_res is None else mesh_res[1],
                mesh_det=None if mesh_res is None else mesh_res[0],
                yunet_det=yunet,
            )
    finally:
        tracker.close()
    return obs


def _make_swapper(engine: str, donor: np.ndarray, *, boost: int = 0):
    from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper

    kwargs = dict(RT_KWARGS)
    if boost:
        kwargs["boost"] = boost
    kwargs["prefer_model_mask"] = engine == "hyperswap"
    kwargs["instrument"] = True
    return RealtimeFaceSwapper(donor, model=engine, **kwargs)


def _capture(rt: Any, engine: str, donor_id: str, obs: Obs, mode: str) -> Capture:
    """Một lần inference realtime đúng đường live: reset state, swap crop_only."""
    rt.reset()
    if mode == "mesh" and obs.mesh is not None and obs.mesh_det is not None:
        crop, meta = rt.swap(
            obs.frame, crop_only=True,
            mesh_landmarks=obs.mesh, face_detection=obs.mesh_det,
        )
        # Anchor semantics YuNet cho cả registration lẫn tracking (plan 261210 —
        # mesh anchors lệch geometry không rigid, gây méo transform global).
        pts = np.asarray(meta["landmarks"], dtype=np.float32) if meta.get("landmarks") else None
        mesh = obs.mesh
    else:
        crop, meta = rt.swap(obs.frame, crop_only=True)
        pts = np.asarray(meta["landmarks"], dtype=np.float32) if meta.get("landmarks") else None
        mesh = None
    return Capture(
        engine=engine, donor_id=donor_id, motion=obs.name, mode=mode,
        crop=crop, meta=meta, pts_infer=pts, mesh_infer=mesh,
    )


def _render_row(
    cap: Capture,
    render: Obs,
    *,
    render_mesh: np.ndarray | None,
    render_pts: np.ndarray | None,
    mesh_current: bool,
    case: str,
    seq_gap: int,
    mesh_age: int | None,
    detector_path: str,
    donor: np.ndarray,
    donor_emb: np.ndarray | None,
    target_emb: np.ndarray | None,
    mesh_metric_tracker: Any,
) -> dict[str, Any]:
    """Composite capture lên khung render đúng đường live + đo metrics."""
    from imageguard.evaluation.face_mesh import MESH_CONTROL_POINTS, mesh_anchors
    from imageguard.evaluation.swap_goals import measure_identity
    from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor

    row: dict[str, Any] = {
        "engine": cap.engine,
        "donor": cap.donor_id,
        "case": case,
        "infer_motion": cap.motion,
        "infer_mode": cap.mode,
        "render_motion": render.name,
        "seq_gap": seq_gap,
        "mesh_age_frames": mesh_age,
        "detector_path": detector_path,
    }
    meta = cap.meta
    for key in (
        "engine_effective", "model_file", "providers", "ms", "generator_ms",
        "postprocess_ms", "composite_ms", "gate_reason", "yaw_deg",
        "occlusion_frac", "alignment_error_px", "alignment_fallback",
        "alignment_used_prev", "glasses_rim", "mask_cached",
    ):
        if key in meta:
            row[key] = meta[key]

    if cap.crop is None or cap.pts_infer is None:
        row["status"] = "BLOCKED"
        row["block_reason"] = "inference thất bại"
        return row
    # render_pts None = fail-closed (correction không tin được → live không paste
    # với mốc cũ): đây là hành vi production HỢP LỆ, đo compositor_state thay vì block.

    comp = FaceTrackerCompositor(**COMP_KWARGS)
    comp.update(
        cap.crop,
        cap.pts_infer,
        mask=meta.get("maskf"),
        face_crop=meta.get("face_crop"),
        crop_mat=meta.get("crop_mat"),
        crop_mask=meta.get("crop_mask"),
        crop_rim=meta.get("crop_rim"),
        motion_ref=meta.get("motion_ref"),
        mesh_landmarks=cap.mesh_infer,
        crop_fit_offsets=meta.get("crop_fit_offsets"),
        generated_lip_opening=meta.get("generated_lip_opening"),
        generated_anchors=meta.get("generated_anchors"),
    )
    t0 = time.perf_counter()
    if render_mesh is not None:
        out, state = comp.composite(
            render.frame, render_pts, mesh_landmarks=render_mesh, mesh_current=mesh_current
        )
    else:
        out, state = comp.composite(render.frame, render_pts)
    row["composite_render_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    row["compositor_state"] = state
    row["status"] = "OK"
    if state != "pasted":
        # Fail-closed/held: không có mặt donor trên khung — các metric hình học và
        # danh tính không áp dụng; chính việc không paste là outcome an toàn.
        row["no_paste"] = True
        return row

    # --- danh tính trên composite cuối (đường chuẩn detect+align) ---
    ident = measure_identity(out, donor, render.frame)
    row["cos_src_final"] = ident["cos_src"]
    row["cos_tgt_final"] = ident["cos_tgt"]

    # --- danh tính tương đối trên crop từng stage (xấp xỉ, cùng một phép đo) ---
    stage_cos: dict[str, dict[str, float | None]] = {}
    for stage, img in (("generator_raw", None), ("after_skin_match", None), ("after_local_shading", None), ("final_crop", meta.get("face_crop"))):
        if stage == "final_crop":
            crop_img = img
        else:
            crop_img = (meta.get("stage_crops") or {}).get(stage)
        emb = _crop_embedding(crop_img) if crop_img is not None else None
        stage_cos[stage] = {"cos_src": _cos(emb, donor_emb), "cos_tgt": _cos(emb, target_emb)}
    row["stage_cos"] = stage_cos

    # --- hình học: YuNet re-detect drift so với mốc render ---
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    redet = detect_primary_face_details(out, 640)
    span = max(_eye_span(render_pts), 1.0)
    if redet is not None:
        drift = np.linalg.norm(np.asarray(redet[2], dtype=np.float64) - np.asarray(render_pts, dtype=np.float64), axis=1)
        row["drift_yunet_px"] = round(float(drift.mean()), 2)
        row["drift_yunet_eye"] = round(float(drift.mean()) / span, 4)
        row["drift_yunet_p95_eye"] = round(float(np.percentile(drift, 95)) / span, 4)
    else:
        row["drift_yunet_px"] = None
        row["redetect_failed"] = True

    # --- hình học: mesh control points output vs mesh ground-truth của khung render ---
    ref_mesh = render.mesh  # mesh thật của khung render (still-mode), độc lập mesh_mode
    if ref_mesh is not None:
        out_mesh_res = mesh_metric_tracker.detect(out)
        if out_mesh_res is not None:
            out_mesh = out_mesh_res[1]
            idx = np.asarray(MESH_CONTROL_POINTS, dtype=int)
            err = np.linalg.norm(out_mesh[idx] - ref_mesh[idx], axis=1)
            anchors = mesh_anchors(ref_mesh)
            mesh_span = max(float(np.linalg.norm(anchors[0] - anchors[1])), 1.0)
            inner = err[: len(idx) - 8]  # trừ 8 điểm perimeter cuối
            row["mesh_err_inner_eye"] = round(float(inner.mean()) / mesh_span, 4)
            row["mesh_err_inner_p95_eye"] = round(float(np.percentile(inner, 95)) / mesh_span, 4)
            row["mesh_err_all_eye"] = round(float(err.mean()) / mesh_span, 4)
        else:
            row["mesh_err_inner_eye"] = None
            row["mesh_redetect_failed"] = True

    # --- SSIM nền (toàn khung xám) ---
    ga = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gb = cv2.cvtColor(render.frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gb, (11, 11), 1.5)
    sa = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu_a * mu_a
    sb = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu_b * mu_b
    sab = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (sa + sb + c2))
    row["ssim_bg"] = round(float(np.clip(s.mean(), 0.0, 1.0)), 4)
    return row


def run_matrix(args: argparse.Namespace) -> dict[str, Any]:
    from imageguard.evaluation.face_mesh import FaceMeshTracker, mesh_anchors
    from imageguard.evaluation.neural_swap import (
        facedancer_available,
        hyperswap_available,
        neural_swap_error,
    )
    from imageguard.evaluation.tracker_compositor import correct_stale_pose_transform

    target = _imread(args.target)
    donors = {p.stem: _imread(p) for p in args.donor}
    if not args.no_self_swap:
        # Control hình học thuần: donor = chính khung target → mọi sai số mesh/drift
        # là lỗi placement của pipeline, không phải khác biệt hình dạng donor.
        donors["SELF_control"] = target.copy()
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    report: dict[str, Any] = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git": _git_sha(),
        "provider_choice": args.provider,
        "swap_provider_env": os.environ.get("IMAGEGUARD_SWAP_PROVIDER", "cpu(default)"),
        "target": {"path": str(args.target), "sha256": _sha256(args.target), "shape": list(target.shape)},
        "donors": [
            {"id": p.stem, "path": str(p), "sha256": _sha256(p), "shape": list(_imread(p).shape)}
            for p in args.donor
        ],
        "method_notes": [
            "mesh input detection ở chế độ still (không phải video-mode của live) để các variant độc lập",
            "chuyển động là warp affine toàn khung, không phải chuyển động đầu 3D thật",
            "mouth-open synthetic: NOT_RUN (chưa có cơ chế warp đáng tin)",
            "cos trên crop stage là tương đối/xấp xỉ (template mismatch), cos final là đường chuẩn",
            "seq_gap là giá trị logic của mô phỏng, không phải đo từ camera thật",
        ],
        "rows": [],
        "blocked_engines": [],
    }

    print(f"[1/4] target {target.shape} — build observations…", flush=True)
    obs = _build_observations(target)
    n_mesh = sum(1 for o in obs.values() if o.mesh is not None)
    n_yunet = sum(1 for o in obs.values() if o.yunet_det is not None)
    print(f"      mesh ok {n_mesh}/{len(obs)}, yunet ok {n_yunet}/{len(obs)}", flush=True)
    report["observations"] = {
        name: {"mesh": o.mesh is not None, "yunet": o.yunet_det is not None}
        for name, o in obs.items()
    }

    base = obs["identity"]
    mesh_metric_tracker = FaceMeshTracker(still=True)
    donor_embs = {did: _std_embedding(img) for did, img in donors.items()}
    target_embs = {name: _std_embedding(o.frame) for name, o in obs.items()}

    try:
        for engine in engines:
            avail_err = None
            if engine == "hyperswap" and not hyperswap_available():
                avail_err = "thiếu hyperswap model"
            elif engine == "facedancer" and not facedancer_available():
                avail_err = "thiếu facedancer model"
            elif engine == "inswapper":
                avail_err = neural_swap_error("inswapper")
            if avail_err:
                report["blocked_engines"].append({"engine": engine, "reason": avail_err})
                report["rows"].append({
                    "engine": engine, "status": "BLOCKED", "block_reason": avail_err,
                })
                print(f"      engine {engine}: BLOCKED — {avail_err}", flush=True)
                continue

            for donor_id, donor_img in donors.items():
                print(f"[engine {engine} / donor {donor_id}]", flush=True)
                t_build = time.perf_counter()
                rt = _make_swapper(engine, donor_img, boost=args.boost)
                try:
                    # warm-up: khởi tạo session/mask pipeline, loại khỏi timing
                    rt.swap(base.frame, crop_only=True)
                    rt.reset()

                    # capture inference nền: mesh + yunet trên khung gốc
                    cap_mesh_base = _capture(rt, engine, donor_id, base, "mesh")
                    cap_yunet_base = _capture(rt, engine, donor_id, base, "yunet")

                    caps_exact: dict[str, Capture] = {}
                    for name in obs:
                        if name == "identity":
                            caps_exact[name] = cap_mesh_base
                        else:
                            caps_exact[name] = _capture(rt, engine, donor_id, obs[name], "mesh")

                    build_ms = (time.perf_counter() - t_build) * 1000.0
                    print(f"      captures done ({build_ms / 1000:.1f}s)", flush=True)

                    tgt_emb = target_embs.get("identity")
                    donor_emb = donor_embs[donor_id]

                    def render(cap, render_obs, _d_img=donor_img, _d_emb=donor_emb, _t_emb=tgt_emb, **kw):
                        return _render_row(
                            cap, render_obs, donor=_d_img, donor_emb=_d_emb,
                            target_emb=_t_emb, mesh_metric_tracker=mesh_metric_tracker, **kw
                        )

                    rows: list[dict[str, Any]] = []

                    # A. static exact: inference+render cùng khung gốc, mesh exact (seq_gap 0)
                    rows.append(render(
                        cap_mesh_base, base,
                        render_mesh=base.mesh,
                        render_pts=None if base.mesh is None else mesh_anchors(base.mesh),
                        mesh_current=True, case="static_mesh_exact", seq_gap=0,
                        mesh_age=0, detector_path="mesh_exact",
                    ))
                    # B. static yunet: không mesh (đường fallback YuNet của live)
                    rows.append(render(
                        cap_yunet_base, base,
                        render_mesh=None,
                        render_pts=None if base.yunet_det is None else np.asarray(base.yunet_det[2], np.float32),
                        mesh_current=False, case="static_yunet", seq_gap=0,
                        mesh_age=None, detector_path="yunet",
                    ))
                    # C. motion exact: inference trên khung đã warp, render cùng khung (đồng bộ hoàn hảo)
                    for name in obs:
                        if name == "identity":
                            continue
                        o = obs[name]
                        rows.append(render(
                            caps_exact[name], o,
                            render_mesh=o.mesh,
                            render_pts=None if o.mesh is None else mesh_anchors(o.mesh),
                            mesh_current=True, case="motion_exact", seq_gap=0,
                            mesh_age=0, detector_path="mesh_exact",
                        ))
                    # D-F. texture stale: inference khung gốc, render khung chuyển động
                    for name in obs:
                        if name == "identity":
                            continue
                        o = obs[name]
                        # D. mesh exact — tách riêng hậu quả texture stale
                        rows.append(render(
                            cap_mesh_base, o,
                            render_mesh=o.mesh,
                            render_pts=None if o.mesh is None else mesh_anchors(o.mesh),
                            mesh_current=True, case="stale_tex_exact_mesh", seq_gap=1,
                            mesh_age=0, detector_path="mesh_exact",
                        ))
                        # E. mesh stale 1 khung + correction similarity (mô phỏng đúng live
                        # sau Phase 3): thành công → mesh + mốc hiệu chỉnh cùng transform;
                        # THẤT BẠI → fail-closed (det=None, compositor hold/none, không paste
                        # với mốc cũ không bù như trước).
                        stale_mesh = None
                        stale_pts = None
                        shift_ok = False
                        det_path = "fail_closed"
                        if base.mesh is not None and base.mesh_det is not None:
                            corrected_pose = correct_stale_pose_transform(
                                base.frame, o.frame, base.mesh_det[0], base.mesh_det[2]
                            )
                            if corrected_pose is not None:
                                _corr_pts, mat_full = corrected_pose
                                stale_mesh = cv2.transform(base.mesh[None], mat_full)[0].astype(np.float32)
                                stale_pts = mesh_anchors(stale_mesh)
                                shift_ok = True
                                det_path = "mesh_stale1_similarity"
                        row_e = render(
                            cap_mesh_base, o,
                            render_mesh=stale_mesh,
                            render_pts=stale_pts,
                            mesh_current=False, case="stale_tex_stale1_mesh", seq_gap=1,
                            mesh_age=1 if shift_ok else None, detector_path=det_path,
                        )
                        row_e["stale_shift_ok"] = shift_ok
                        rows.append(row_e)
                        # F. không mesh — fallback YuNet trên khung render
                        rows.append(render(
                            cap_mesh_base, o,
                            render_mesh=None,
                            render_pts=None if o.yunet_det is None else np.asarray(o.yunet_det[2], np.float32),
                            mesh_current=False, case="stale_tex_no_mesh", seq_gap=1,
                            mesh_age=None, detector_path="yunet",
                        ))

                    report["rows"].extend(rows)
                    print(f"      {len(rows)} rows done", flush=True)
                finally:
                    rt.close()
    finally:
        mesh_metric_tracker.close()

    return report


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_markdown(report: dict[str, Any], path: Path) -> None:
    rows = [r for r in report["rows"] if r.get("status") == "OK"]
    lines = [
        "# Face-fit live-path baseline",
        "",
        (
            f"- git: `{report['git']}` · provider `{report['provider_choice']}` "
            f"(env `{report['swap_provider_env']}`) · {report['created']}"
        ),
        f"- target: `{report['target']['path']}` sha `{report['target']['sha256']}`",
        "- giới hạn phương pháp: " + "; ".join(report["method_notes"]),
        "",
    ]
    if report["blocked_engines"]:
        lines.append("## Engine bị BLOCKED")
        lines.append("")
        for b in report["blocked_engines"]:
            lines.append(f"- `{b['engine']}`: {b['reason']}")
        lines.append("")

    lines += [
        "## Kết quả theo case (median theo engine×donor×case)",
        "",
        "| engine | donor | case | n | cos_src final | cos_tgt final | mesh_err inner p95/eye | drift YuNet/eye | gen ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["engine"], r["donor"], r["case"]), []).append(r)
    for (engine, donor, case), rs in sorted(groups.items()):
        def med(key: str, _rs=rs) -> float | None:
            vals = [x[key] for x in _rs if isinstance(x.get(key), (int, float))]
            return float(np.median(vals)) if vals else None

        lines.append(
            f"| {engine} | {donor} | {case} | {len(rs)} "
            f"| {_fmt(med('cos_src_final'))} | {_fmt(med('cos_tgt_final'))} "
            f"| {_fmt(med('mesh_err_inner_p95_eye'), 3)} | {_fmt(med('drift_yunet_eye'), 3)} "
            f"| {_fmt(med('generator_ms'), 0)} |"
        )
    lines.append("")

    lines += [
        "## Danh tính theo stage crop (median cos_src — xấp xỉ tương đối)",
        "",
        "| engine | donor | case | generator_raw | after_skin_match | after_local_shading | final_crop |",
        "|---|---|---|---|---|---|---|",
    ]
    for (engine, donor, case), rs in sorted(groups.items()):
        stage_keys = ("generator_raw", "after_skin_match", "after_local_shading", "final_crop")
        vals: dict[str, list[float]] = {s: [] for s in stage_keys}
        for x in rs:
            for s in stage_keys:
                v = (x.get("stage_cos") or {}).get(s, {}).get("cos_src")
                if isinstance(v, (int, float)):
                    vals[s].append(float(v))
        cells = [f"{float(np.median(vals[s])):.3f}" if vals[s] else "—" for s in vals]
        lines.append(f"| {engine} | {donor} | {case} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += [
        "## Rows đầy đủ",
        "",
        "| engine | donor | case | infer→render | state | cos_src | cos_tgt | mesh inner p95 | drift YuNet | gate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['engine']} | {r['donor']} | {r['case']} "
            f"| {r['infer_motion']}→{r['render_motion']} | {r.get('compositor_state', '—')} "
            f"| {_fmt(r.get('cos_src_final'))} | {_fmt(r.get('cos_tgt_final'))} "
            f"| {_fmt(r.get('mesh_err_inner_p95_eye'), 3)} | {_fmt(r.get('drift_yunet_eye'), 3)} "
            f"| {_fmt(r.get('gate_reason'))} |"
        )
    blocked_rows = [r for r in report["rows"] if r.get("status") == "BLOCKED" and "case" in r]
    if blocked_rows:
        lines += ["", "## Rows BLOCKED", ""]
        for r in blocked_rows:
            lines.append(f"- {r['engine']}/{r.get('donor', '?')}/{r.get('case')}: {r.get('block_reason')}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="prefix đường dẫn report (.json/.md)")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--donor", type=Path, action="append", default=None)
    parser.add_argument("--engines", default="hyperswap,facedancer,inswapper")
    parser.add_argument("--no-self-swap", action="store_true", help="tắt control donor=target")
    parser.add_argument("--boost", type=int, default=0, help="ghi đè boost realtime swapper (0 = mặc định harness)")
    parser.add_argument(
        "--provider", default="auto",
        choices=["auto", "cpu", "cuda", "dml", "tensorrt"],
        help="IMAGEGUARD_SWAP_PROVIDER cho harness (mặc định auto giống launcher)",
    )
    args = parser.parse_args()

    if args.donor is None:
        args.donor = [p for p in DEFAULT_DONORS if p.is_file()]
    if not args.target.is_file():
        print(f"target thiếu: {args.target}", file=sys.stderr)
        return 2
    missing = [p for p in args.donor if not p.is_file()]
    if missing:
        print(f"donor thiếu: {missing}", file=sys.stderr)
        return 2

    os.environ["IMAGEGUARD_SWAP_PROVIDER"] = args.provider
    args.report.parent.mkdir(parents=True, exist_ok=True)

    report = run_matrix(args)
    json_path = args.report.with_suffix(".json")
    md_path = args.report.with_suffix(".md")
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    write_markdown(report, md_path)
    n_ok = sum(1 for r in report["rows"] if r.get("status") == "OK")
    n_blocked = sum(1 for r in report["rows"] if r.get("status") == "BLOCKED")
    print(f"\nDONE: {n_ok} rows OK, {n_blocked} BLOCKED")
    print(f"  json: {json_path}")
    print(f"  md:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
