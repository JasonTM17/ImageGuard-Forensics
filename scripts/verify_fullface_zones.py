"""Kiểm toán "deepfake TOÀN MẶT" theo từng vùng giải phẫu.

Engine neural ghép mặt phải thay đổi pixels trên TRỌN khuôn mặt — trán, lông
mày, từng mắt, mũi, hai má, miệng, viền hàm — đồng thời gần như KHÔNG động
tóc/cổ/nền. Script đo % thay đổi theo 68 mốc 2DFAN-4 và xuất plate
(orig | swap | heatmap) để soi trực tiếp.

Chạy:  .\\.venv\\Scripts\\python.exe scripts\\verify_fullface_zones.py [target.png] [donor.png]
Mặc định: burst live webcam dev0 + burst USB dev1 (PNG capture gốc, lossless).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    refine_landmarks_68,
)
from imageguard.forensics.ml.face_detect import detect_primary_face_details

ZONES = {
    "jaw_line": (0, 17),
    "brows": (17, 27),
    "nose": (27, 36),
    "eye_left": (36, 42),
    "eye_right": (42, 48),
    "mouth": (48, 60),
}

DEFAULT_TARGETS = (
    REPO / "data/camera_demo/dev0/camera_orig_f00.png",
    REPO / "data/camera_demo/dev1/camera_orig_f00.png",
)
DEFAULT_DONOR = REPO / "data/deepfake-coc-pilot/case-04.png"


def _hull_mask(hw, pts, dilate=0):
    m = np.zeros(hw, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.rint(pts).astype(np.int32)), 255)
    if dilate:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate | 1, dilate | 1))
        m = cv2.dilate(m, k)
    return m > 0


def zone_stats(
    orig: np.ndarray, swap: np.ndarray, lm_o: np.ndarray, lm_s: np.ndarray
) -> dict:
    h, w = orig.shape[:2]
    diff = np.abs(orig.astype(np.int16) - swap.astype(np.int16)).mean(axis=2)
    changed = diff > 4.0
    out: dict[str, tuple[float, float]] = {}
    for name, (i0, i1) in ZONES.items():
        m = _hull_mask((h, w), lm_o[i0:i1], max(3, i1 - i0)) | _hull_mask(
            (h, w), lm_s[i0:i1], max(3, i1 - i0)
        )
        out[name] = (float(diff[m].mean()), float(changed[m].mean()) * 100.0)
    eye_y = 0.5 * (lm_o[36:42].mean(0)[1] + lm_o[42:48].mean(0)[1])
    mouth_y = lm_o[48:60].mean(0)[1]
    for cname, pts in (
        (
            "cheek_left",
            np.array(
                [
                    [lm_o[36:42].mean(0)[0] - 20, eye_y + (mouth_y - eye_y) * 0.55],
                    [lm_o[36:42].mean(0)[0] + 8, eye_y + (mouth_y - eye_y) * 0.35],
                    [lm_o[36:42].mean(0)[0] + 2, mouth_y - 6],
                ]
            ),
        ),
        (
            "cheek_right",
            np.array(
                [
                    [lm_o[42:48].mean(0)[0] + 20, eye_y + (mouth_y - eye_y) * 0.55],
                    [lm_o[42:48].mean(0)[0] - 8, eye_y + (mouth_y - eye_y) * 0.35],
                    [lm_o[42:48].mean(0)[0] - 2, mouth_y - 6],
                ]
            ),
        ),
        (
            "forehead",
            np.array(
                [
                    [lm_o[17, 0], lm_o[23, 1] - (mouth_y - eye_y) * 0.65],
                    [lm_o[26, 0], lm_o[23, 1] - (mouth_y - eye_y) * 0.65],
                    [lm_o[23, 0], lm_o[23, 1] - 4],
                ]
            ),
        ),
    ):
        m = _hull_mask((h, w), pts)
        out[cname] = (float(diff[m].mean()), float(changed[m].mean()) * 100.0)
    whole = _hull_mask((h, w), lm_o, 21) | _hull_mask((h, w), lm_s, 21)
    out["FACE_ALL"] = (float(diff[whole].mean()), float(changed[whole].mean()) * 100.0)
    out["OUTSIDE_FACE"] = (
        float(diff[~whole].mean()),
        float(changed[~whole].mean()) * 100.0,
    )
    return out


def audit(
    target: Path, donor: Path, swapper: NeuralFaceSwapper, prep: dict
) -> dict | None:
    orig = cv2.imread(str(target))
    don = cv2.imread(str(donor))
    if orig is None or don is None:
        print(f"Thiếu asset: {target if orig is None else donor}")
        return None
    det = detect_primary_face_details(orig)
    if det is None:
        print(f"{target.name}: không có mặt — bỏ qua")
        return None
    _bbox, _c, pts5 = det
    _, lm68_o = refine_landmarks_68(orig, _bbox, pts5)
    if lm68_o is None:
        print("2DFAN-4 (2dfan4.onnx) chưa tải — không kiểm toán theo vùng được")
        return None

    swap, meta = swapper.swap(orig, prep, boost=2)
    det_s = detect_primary_face_details(swap)
    if det_s is None:
        print(f"{target.name}: MẤT MẶT sau swap — FAIL")
        return None
    _, lm68_s = refine_landmarks_68(swap, det_s[0], det_s[2])
    if lm68_s is None:
        return None

    st = zone_stats(orig, swap, lm68_o, lm68_s)
    print(f"== {target} ==")
    print(f"engine={meta['engine']} semantic_mask={meta['semantic_mask']}")
    print(f"{'zone':14s} {'mean|delta|':>11s} {'%px đổi':>9s}")
    for name in (
        "forehead",
        "brows",
        "eye_left",
        "eye_right",
        "nose",
        "cheek_left",
        "cheek_right",
        "mouth",
        "jaw_line",
        "FACE_ALL",
        "OUTSIDE_FACE",
    ):
        d, p = st[name]
        print(f"{name:14s} {d:11.2f} {p:8.1f}%")

    heat = cv2.applyColorMap(
        np.clip(
            np.abs(orig.astype(np.int16) - swap.astype(np.int16)).mean(axis=2) * 8,
            0,
            255,
        ).astype(np.uint8),
        cv2.COLORMAP_INFERNO,
    )
    plate = np.hstack([orig, swap, heat])
    out_png = target.parent / (
        target.stem.replace("camera_orig", "zone_audit") + "_plate.png"
    )
    ok, buf = cv2.imencode(".png", plate)
    if ok:
        out_png.write_bytes(buf.tobytes())
        print(f"plate: {out_png}")
    return st


def main() -> int:
    args = [a for a in sys.argv[1:]]
    if args:
        targets = [Path(args[0])]
        donor = Path(args[1]) if len(args) > 1 else DEFAULT_DONOR
    else:
        targets = [p for p in DEFAULT_TARGETS if p.is_file()]
        donor = DEFAULT_DONOR
    if not targets or not donor.is_file():
        print("Không có target/donor mặc định — truyền đường dẫn thủ công")
        return 2

    # Dùng preset identity (InSwapper-128, khớp nguồn hơn — đo 03/12 cos_src
    # cao hơn HyperSwap ở 6/6 ca) để kiểm toán đúng engine tốt nhất.
    from imageguard.evaluation.swap_goals import build_swapper

    sw, _boost = build_swapper("identity")
    don = cv2.imread(str(donor))
    prep = sw.prepare_source(don)
    all_st = []
    for t in targets:
        st = audit(t, donor, sw, prep)
        if st is not None:
            all_st.append(st)
    if not all_st:
        return 1
    for st in all_st:
        face_zones = [
            v[1] for k, v in st.items() if k not in {"FACE_ALL", "OUTSIDE_FACE"}
        ]
        assert min(face_zones) > 25.0, "có vùng mặt không đổi — KHÔNG phải toàn mặt"
        assert st["OUTSIDE_FACE"][1] < 10.0, "nền bị xáo >10%"
    print("KẾT LUẬN: mọi vùng giải phẫu khuôn mặt đều bị thay đổi; nền giữ nguyên.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
