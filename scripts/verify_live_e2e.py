"""End-to-end integration verification của live pipeline qua dialog thật (Phase 5).

Chạy nguyên ``LiveDemoStudioDialog`` với camera GIẢ (fake capture) phát chuỗi khung
chuyển động có ground-truth — toàn bộ thread thật: camera reader, det/mesh worker,
neural inference worker, correction, compositor, tick timer. Frame index được stamp
vào góc khung (12 bit) để pairing output<->input chính xác tuyệt đối.

Usage:
    .venv/Scripts/python.exe scripts/verify_live_e2e.py --report <prefix> [--self-control]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_TARGET = REPO / "data/demo_samples/demo_live_orig_364d33d2.png"
DEFAULT_DONOR = REPO / "data/demo_output/sources/web_portrait_01.jpg"
if not DEFAULT_DONOR.is_file():
    DEFAULT_DONOR = DEFAULT_DONOR.parent / "legacy" / DEFAULT_DONOR.name


def _imread(p: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def _stamp_index(frame: np.ndarray, idx: int) -> np.ndarray:
    """Ghi 12 bit index vào góc trên-trái — sống sót composite vì chỉ vùng mặt bị sửa."""
    f = frame.copy()
    for b in range(12):
        v = 255 if (idx >> b) & 1 else 0
        f[2:8, 2 + b * 8 : 2 + b * 8 + 6] = v
    return f


def _read_index(frame: np.ndarray) -> int:
    idx = 0
    for b in range(12):
        v = int(frame[2:8, 2 + b * 8 : 2 + b * 8 + 6].mean())
        if v > 127:
            idx |= 1 << b
    return idx


def _motion_sequence(base: np.ndarray) -> list:
    """270 khung (~9s @30fps): static 60f -> quay vừa ±10° 90f -> quay nhanh ±14° 60f -> shift+scale 60f."""
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    det = detect_primary_face_details(base, 640)
    if det is None:
        raise RuntimeError("không detect được mặt trong target")
    pts = np.asarray(det[2], dtype=np.float32)
    center = (float(pts[2][0]), float(pts[2][1]))
    h, w = base.shape[:2]
    out = []
    for i in range(270):
        if i < 60:
            angle, scale, dx, dy, phase = 0.0, 1.0, 0.0, 0.0, "static"
        elif i < 150:
            tt = (i - 60) / 90.0
            angle = 10.0 * np.sin(tt * 2 * np.pi * 1.5)
            scale, dx, dy, phase = 1.0, 0.0, 0.0, "turn_medium"
        elif i < 210:
            tt = (i - 150) / 60.0
            angle = 14.0 * np.sin(tt * 2 * np.pi * 3.0)
            scale, dx, dy, phase = 1.0, 0.0, 0.0, "turn_fast"
        else:
            tt = (i - 210) / 60.0
            angle = 0.0
            scale = 1.0 + 0.04 * np.sin(tt * 2 * np.pi)
            dx = 20.0 * np.sin(tt * 2 * np.pi)
            dy, phase = 0.0, "shift_scale"
        mat = cv2.getRotationMatrix2D(center, float(angle), float(scale))
        mat[:, 2] += [dx, dy]
        frame = cv2.warpAffine(
            base, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        out.append((_stamp_index(frame, i), phase))
    return out


class FakeCapture:
    """Capture giả phát chuỗi khung theo nhịp fps thật (cycle)."""

    def __init__(self, frames: list, fps: int = 30) -> None:
        self._frames = frames
        self._fps = fps
        self._i = 0
        self._next_t = time.perf_counter()

    def isOpened(self) -> bool:
        return True

    def read(self):
        now = time.perf_counter()
        if now < self._next_t:
            time.sleep(self._next_t - now)
        self._next_t = max(self._next_t + 1.0 / self._fps, time.perf_counter())
        frame = self._frames[self._i % len(self._frames)]
        self._i += 1
        return True, frame.copy()

    def release(self) -> None:
        pass

    def get(self, _prop) -> float:
        return 0.0

    def set(self, *_a) -> bool:
        return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--donor", type=Path, default=DEFAULT_DONOR)
    parser.add_argument("--seconds", type=float, default=11.0)
    parser.add_argument("--perf", action="store_true", help="do UI-thread cost that: 1080p, HUD on, real display path")
    parser.add_argument("--perf1080", action="store_true", help="perf mode upscale input len 1080p")
    parser.add_argument(
        "--no-mesh-refine",
        action="store_true",
        help="ablation: tat mesh interior refinement (mesh_landmarks=None trong composite)",
    )
    parser.add_argument(
        "--self-control",
        action="store_true",
        help="donor = target: đo lỗi placement thuần, loại trừ donor-shape intrinsic",
    )
    args = parser.parse_args(argv)
    if args.self_control:
        args.donor = args.target

    print("[1/5] load assets + motion sequence...", flush=True)
    base = _imread(args.target)
    seq = _motion_sequence(base)
    frames = [f for f, _ in seq]
    if getattr(args, "perf", False) and getattr(args, "perf1080", False):
        frames = [cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_LINEAR) for f in frames]
        print(f"      perf mode: input upscaled {frames[0].shape}", flush=True)
    phases = [p for _, p in seq]

    print("[2/5] Qt offscreen + dialog thật...", flush=True)
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    import imageguard.ui.widgets.live_demo_dialog as dlg_mod
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    args.report.parent.mkdir(parents=True, exist_ok=True)
    analysis, _history = build_services(
        db_path=args.report.parent / "e2e.db", artifacts_root=args.report.parent / "e2e_art"
    )
    dlg = LiveDemoStudioDialog(analysis)

    fake = FakeCapture(frames)
    dlg_mod._open_capture = lambda idx, **kw: fake  # type: ignore[assignment]

    # đo wall-time inference thật trong worker thread
    from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper

    infer_stats: list = []
    orig_swap = RealtimeFaceSwapper.swap
    t0_box = [0.0]

    def timed_swap(self, frame, *a, **kw):
        t_start = time.perf_counter()
        out = orig_swap(self, frame, *a, **kw)
        wall_ms = (time.perf_counter() - t_start) * 1000.0
        meta = out[1] if isinstance(out, tuple) and len(out) > 1 else {}
        infer_stats.append(
            {
                "wall_ms": round(wall_ms, 1),
                "generator_ms": meta.get("generator_ms") if isinstance(meta, dict) else None,
                "postprocess_ms": meta.get("postprocess_ms") if isinstance(meta, dict) else None,
                "t": round(t_start - t0_box[0], 2),
            }
        )
        return out

    RealtimeFaceSwapper.swap = timed_swap

    if args.no_mesh_refine:
        from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor

        orig_composite = FaceTrackerCompositor.composite

        def composite_no_mesh(self, frame_bgr, landmarks, *, mesh_landmarks=None, mesh_current=False):
            return orig_composite(self, frame_bgr, landmarks, mesh_landmarks=None, mesh_current=False)

        FaceTrackerCompositor.composite = composite_no_mesh
        print("  ablation: mesh interior refinement OFF", flush=True)

    outputs: list = []

    def record(_label, frame, *_a, **_kw):
        dbg = dict(getattr(dlg, "_live_fit_debug", {}) or {})
        outputs.append((time.perf_counter(), frame.copy(), dbg))

    if getattr(args, "perf", False):
        orig_display = dlg._set_pixmap_fit

        def record_and_display(label, frame, *a, **kw):
            record(label, frame.copy() if hasattr(frame, "copy") else frame)
            return orig_display(label, frame, *a, **kw)

        dlg._set_pixmap_fit = record_and_display  # type: ignore[assignment]
    else:
        dlg._set_pixmap_fit = record  # type: ignore[assignment]
    dlg.cmb_donor.addItem("donor01", str(args.donor))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg.chk_hud.setChecked(bool(getattr(args, "perf", False)))
    idx = dlg.cmb_burst_engine.findData("neural_hyperswap")
    if idx >= 0:
        dlg.cmb_burst_engine.setCurrentIndex(idx)

    # Đợi mesh prewarm như user thật (vài giây giữa mở dialog và bấm Start) —
    # nếu không, startup contention trong harness nén mọi thứ vào cùng 1-2s và
    # creation không kịp, khác hẳn điều kiện dùng thật.
    t_pw = time.perf_counter()
    while time.perf_counter() - t_pw < 20.0:
        with dlg._mesh_prewarm_lock:
            ready = dlg._mesh_prewarmed_video is not None or dlg._mesh_prewarm_failed
        if ready:
            break
        time.sleep(0.2)
        app.processEvents()
    print(f"      prewarm ready sau {time.perf_counter() - t_pw:.1f}s chờ", flush=True)

    print("[3/5] chạy live pipeline thật (Qt event loop native)...", flush=True)
    t0 = time.perf_counter()
    t0_box[0] = t0
    events: list = []
    det_lag_samples: list = []
    first_pasted_at = None
    state_box = {"last_err": ""}
    det_stats_box = {"last_seq": None, "log": []}

    # Poll bằng QTimer trong event loop native — không spinner chiếm GIL;
    # threading profile gần app thật nhất có thể trong offscreen.
    from PySide6.QtCore import QTimer

    def poll() -> None:
        nonlocal first_pasted_at
        cam_seq = getattr(dlg, "_cam_frame_seq", 0)
        det_obs = getattr(dlg, "_det_latest", None)
        det_seq = det_obs[0] if det_obs else -1
        det_lag_samples.append((time.perf_counter() - t0, cam_seq, det_seq))
        ws = getattr(dlg, "_det_worker_stats", None)
        if ws and ws.get("seq") != det_stats_box.get("last_seq"):
            det_stats_box["last_seq"] = ws.get("seq")
            det_stats_box["log"].append((round(time.perf_counter() - t0, 2), dict(ws)))
        dbg = getattr(dlg, "_live_fit_debug", {}) or {}
        if first_pasted_at is None and dbg.get("compositor_state") == "pasted":
            first_pasted_at = time.perf_counter() - t0
            events.append((first_pasted_at, "first pasted"))
        err = getattr(dlg, "_swap_error_msg", "") or ""
        if err != state_box["last_err"]:
            events.append((time.perf_counter() - t0, f"err: {err[:120]}"))
            state_box["last_err"] = err

    # faulthandler dump giữa run: nhìn trực tiếp det worker bị kẹt ở đâu
    import faulthandler
    _fh_path = Path(str(args.report) + '-threads.txt')
    _fh = _fh_path.open('w', encoding='utf-8')
    faulthandler.dump_traceback_later(8.0, file=_fh)

    poller = QTimer()
    poller.timeout.connect(poll)
    poller.start(20)
    stopper = QTimer()
    stopper.setSingleShot(True)
    stopper.timeout.connect(app.quit)
    stopper.start(int(args.seconds * 1000))
    dlg.start_live_preview()
    app.exec()
    dlg.stop_live_preview()
    elapsed = time.perf_counter() - t0
    print(f"      xong sau {elapsed:.1f}s, outputs={len(outputs)}", flush=True)

    print("[4/5] đo metrics trên output thật...", flush=True)
    from imageguard.evaluation.face_mesh import (
        MESH_CONTROL_POINTS,
        FaceMeshTracker,
        mesh_anchors,
    )
    from imageguard.evaluation.swap_goals import measure_identity

    donor_bgr = _imread(args.donor)
    tracker_in = FaceMeshTracker(still=True)
    tracker_out = FaceMeshTracker(still=True)
    rows = []
    try:
        for ts, out_frame, dbg in outputs:
            i = min(len(frames) - 1, _read_index(out_frame))
            in_frame = frames[i]
            row: dict = {"frame_idx": i, "phase": phases[i], "state": dbg.get("compositor_state")}
            for k in (
                "seq_gap", "texture_age_ms", "reason", "jump_norm",
                "had_landmarks", "mesh_present", "mesh_current", "missed",
            ):
                if k in dbg:
                    row[k] = dbg[k]
            mesh_in_res = tracker_in.detect(in_frame)
            mesh_out_res = tracker_out.detect(out_frame)
            if mesh_in_res is not None and mesh_out_res is not None:
                mi, mo = mesh_in_res[1], mesh_out_res[1]
                idxs = np.asarray(MESH_CONTROL_POINTS, dtype=int)
                err = np.linalg.norm(mo[idxs] - mi[idxs], axis=1)
                anchors = mesh_anchors(mi)
                span = max(float(np.linalg.norm(anchors[0] - anchors[1])), 1.0)
                inner = err[: len(idxs) - 8]
                row["mesh_err_inner_p95"] = round(float(np.percentile(inner, 95)) / span, 4)
            if row["state"] == "pasted":
                ident = measure_identity(out_frame, donor_bgr, in_frame)
                row["cos_src"] = ident.get("cos_src")
                row["cos_tgt"] = ident.get("cos_tgt")
            else:
                row.pop("mesh_err_inner_p95", None)
            rows.append(row)
    finally:
        tracker_in.close()
        tracker_out.close()
        dlg.close()

    print("[5/5] tổng hợp + gates...", flush=True)
    import statistics as st

    n = len(rows)
    states: dict = {}
    for r in rows:
        states[r.get("state") or "?"] = states.get(r.get("state") or "?", 0) + 1
    by_phase: dict = {}
    for r in rows:
        ph = by_phase.setdefault(r["phase"], {"errs": [], "cos": [], "states": {}})
        if r.get("mesh_err_inner_p95") is not None:
            ph["errs"].append(r["mesh_err_inner_p95"])
        if r.get("cos_src") is not None:
            ph["cos"].append(r["cos_src"])
        s = r.get("state") or "?"
        ph["states"][s] = ph["states"].get(s, 0) + 1

    for ts_ev, msg in events[:15]:
        print(f"  event t+{ts_ev:.2f}s {msg}")
    print(f"  first_pasted_at={first_pasted_at}")
    if infer_stats:
        walls = sorted(x["wall_ms"] for x in infer_stats)
        print(
            f"  inference n={len(walls)} wall_ms median={walls[len(walls)//2]:.0f} "
            f"p90={walls[int(len(walls)*0.9)]:.0f} max={walls[-1]:.0f}"
        )
        for x in infer_stats[:14]:
            print(
                f"    t+{x['t']:.2f}s wall={x['wall_ms']:.0f}ms"
                f" gen={x.get('generator_ms')} post={x.get('postprocess_ms')}"
            )

    perf = getattr(dlg, "_live_perf", {}) or {}
    if perf:
        print("  UI-thread perf breakdown (mean/max ms, count):")
        for key in (
            "tick_ui", "present_ui", "tick_total", "apply_swap",
            "correction", "vcam_send", "display", "telemetry",
        ):
            if key in perf:
                tot, mx, cnt = perf[key]
                print(f"    {key}: mean={tot/max(cnt,1):.1f} max={mx:.1f} n={cnt}")
    _pw_at = getattr(dlg, "_mesh_prewarm_done_at", None)
    print(f"  prewarm_done_at={'%.2fs' % (_pw_at - t0) if _pw_at else 'NEVER'} (t0-relative)")
    print(f"  mesh_requested={getattr(dlg, '_live_mesh_requested', '?')} engine={dlg._selected_engine() if hasattr(dlg, '_selected_engine') else '?'} fast={dlg._live_realtime_fast() if hasattr(dlg, '_live_realtime_fast') else '?'}")
    with dlg._mesh_prewarm_lock:
        print(f"  prewarm: video_ready={dlg._mesh_prewarmed_video is not None} failed={dlg._mesh_prewarm_failed}")
    mesh_adopted = sum(1 for _t, ws in det_stats_box["log"] if ws.get("mesh"))
    print(f"  detections with mesh: {mesh_adopted}/{len(det_stats_box['log'])}")
    for t_ev, ws in det_stats_box["log"][:10]:
        print(f"  det t+{t_ev:.2f}s seq={ws.get('seq')} ms={ws.get('ms')} mesh={ws.get('mesh')} cnt={ws.get('count')}")
    if det_lag_samples:
        lags = [c - d for _t, c, d in det_lag_samples if d >= 0]
        if lags:
            import statistics as st2
            print(
                f"  det_lag frames: med={st2.median(lags):.1f} p90={sorted(lags)[int(len(lags)*0.9)]:.1f}"
                f" max={max(lags)} n={len(lags)} trong_window(<=3)={sum(1 for x in lags if x <= 3) * 100 // len(lags)}%"
            )
    summary = {
        "inference_stats": infer_stats,
        "det_lag_samples": [[round(a, 2), b, c] for a, b, c in det_lag_samples[::10]],
        "events": [[round(a, 2), b] for a, b in events],
        "first_pasted_at_s": round(first_pasted_at, 2) if first_pasted_at else None,
        "det_worker_log": [[t_ev, ws] for t_ev, ws in det_stats_box["log"]],
        "elapsed_s": round(elapsed, 2),
        "output_frames": n,
        "output_fps": round(n / max(elapsed, 0.1), 1),
        "state_distribution": states,
        "phases": {},
    }
    print(f"outputs {n} frames ({n / max(elapsed, 0.1):.1f} fps); states={states}")
    for ph, d in sorted(by_phase.items()):
        errs = d["errs"]
        cos_vals = d["cos"]
        entry = {
            "frames": sum(d["states"].values()),
            "mesh_p95_median": round(st.median(errs), 4) if errs else None,
            "mesh_p95_p95": round(sorted(errs)[int(len(errs) * 0.95)], 4) if errs else None,
            "cos_src_median": round(st.median(cos_vals), 4) if cos_vals else None,
            "states": d["states"],
        }
        summary["phases"][ph] = entry
        print(
            f"  {ph:12s} mesh_p95 med={entry['mesh_p95_median']} p95={entry['mesh_p95_p95']}"
            f" cos_src={entry['cos_src_median']} states={d['states']}"
        )

    gates = {}
    # pasted_ratio đo steady-state (sau texture đầu tiên): startup latency đã có
    # metric riêng first_pasted_at; giai đoạn chưa có texture không phản ánh khả
    # năng giữ mặt của compositor khi pipeline đã ấm.
    first_pasted_idx = next(
        (i for i, r in enumerate(rows) if r.get("state") == "pasted"), None
    )
    warm_rows = rows[first_pasted_idx:] if first_pasted_idx is not None else rows
    warm_states: dict = {}
    for r in warm_rows:
        warm_states[r.get("state", "?")] = warm_states.get(r.get("state", "?"), 0) + 1
    pasted_ratio = warm_states.get("pasted", 0) / max(len(warm_rows), 1)
    gates["pasted_ratio>=0.5"] = pasted_ratio >= 0.5
    for ph in ("turn_medium", "static"):
        d = by_phase.get(ph)
        if d and d["errs"]:
            gates[f"geometry {ph} p95<=0.08"] = (
                sorted(d["errs"])[int(len(d["errs"]) * 0.95)] <= 0.08
            )
    all_cos = [c for ph in by_phase.values() for c in ph["cos"]]
    if all_cos:
        gates["identity cos_src median>=0.30"] = st.median(all_cos) >= 0.30
    summary["gates"] = {k: bool(v) for k, v in gates.items()}
    summary["gates_pass"] = all(gates.values()) if gates else False
    for k, v in gates.items():
        print(f"  GATE {k}: {'PASS' if v else 'FAIL'}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    (args.report.parent / (args.report.name + ".json")).write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"  json: {args.report}.json", flush=True)
    return 0 if summary["gates_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
