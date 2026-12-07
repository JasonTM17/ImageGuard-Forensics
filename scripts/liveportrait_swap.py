"""LivePortrait reenactment trên GPU — "nhìn như người trong ảnh được chọn".

Vì sao cần (đo 04/12, mục 1f docs): InSwapper/HyperSwap là FACE SWAPPER — theo
thiết kế (FaceShifter, SimSwap CVPR22) chỉ chuyển features (lông mày/mắt/miệng/
da), GIỮ nguyên hình khuôn mặt, mũi, cằm, tóc của người trước camera. Người dùng
nhận xét đúng: "chỉ thay đổi vài điểm". LivePortrait (Kuaishou CVPR24) là
REENACTMENT: animate TOÀN BỘ đầu của ảnh nguồn, chuyển động/biểu cảm theo camera
→ danh tính nguồn giữ ~100% (chính là pixels ảnh nguồn được warp).

Cổng pipeline theo đúng warmshao/FasterLivePortrait (master, onnx_infer.yaml):
relative motion + stitching + lip-normalize + pasteback mask_template.
Toán lấy nguyên văn từ src/pipelines/faster_live_portrait_pipeline.py,
src/utils/{crop,utils}.py, src/models/*_model.py.

Chạy:  C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\liveportrait_swap.py --static
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from live_gpu_swap import _gpu_session

from imageguard.evaluation.face_swap_demo import (
    laplacian_pyramid_blend,
)
from imageguard.evaluation.neural_swap import (
    _BISENET_FACE_CLASSES,
    BISENET_MIN_BYTES,
    BISENET_PATH,
    _extract_glasses_rim_512,
    _eye_exclusion_mask_512,
    _match_local_shading,
    _match_pure_skin_lab,
    _restore_eyeglass_glare,
    _transfer_sensor_micrograin,
)
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
)
from imageguard.forensics.ml.liveportrait.engine import WarpDecodeEngine

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

LP_DIR = REPO / "models" / "liveportrait"

# crop_params từ configs/onnx_infer.yaml
SRC_DSIZE, SRC_SCALE, SRC_VY = 512, 2.3, -0.125
DRI_SCALE, DRI_VY = 2.2, -0.1
LIP_NORMALIZE_THRESHOLD = 0.03
MASK_TEMPLATE = LP_DIR / "mask_template.png"


# ---------- crop / transform math (src/utils/crop.py, utils.py) ----------


def _transform_pts(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    return pts @ M[:2, :2].T + M[:2, 2]


def _estimate_similar_transform_from_pts(
    pts: np.ndarray, dsize: int, scale: float, vy_ratio: float, vx_ratio: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """crop_image() LivePortrait: similarity transform từ 106/203-kp về crop vuông."""
    from math import cos, sin

    if pts.shape[0] == 203:
        pt_left_eye = np.mean(pts[[0, 6, 12, 18]], axis=0)
        pt_right_eye = np.mean(pts[[24, 30, 36, 42]], axis=0)
        pt_center_eye = (pt_left_eye + pt_right_eye) / 2
        pt_center_lip = (pts[48] + pts[66]) / 2
        pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    elif pts.shape[0] == 5:
        pt2 = np.stack([(pts[0] + pts[1]) / 2, (pts[3] + pts[4]) / 2], axis=0)
    else:
        raise ValueError(f"pts không hỗ trợ: {pts.shape}")

    uy = pt2[1] - pt2[0]
    l = np.linalg.norm(uy)
    uy = np.array([0, 1], np.float32) if l <= 1e-3 else uy / l
    ux = np.array((uy[1], -uy[0]), np.float32)
    angle = np.arccos(np.clip(ux[0], -1.0, 1.0))
    if ux[1] < 0:
        angle = -angle
    M = np.array([ux, uy])
    center0 = np.mean(pts, axis=0)
    rpts = (pts - center0) @ M.T
    lt, rb = np.min(rpts, axis=0), np.max(rpts, axis=0)
    center1 = (lt + rb) / 2
    size = rb - lt
    m = max(size[0], size[1])
    size = np.array([m, m], np.float32) * scale
    center = center0 + ux * center1[0] + uy * center1[1]
    center = center + ux * (vx_ratio * size) + uy * (vy_ratio * size)
    s = dsize / size[0]
    tcx, tcy = dsize / 2, dsize / 2
    cx, cy = center
    c, si = cos(angle), sin(angle)
    M_INV = np.array(
        [
            [s * c, s * si, tcx - s * (c * cx + si * cy)],
            [-s * si, s * c, tcy - s * (-si * cx + c * cy)],
        ],
        np.float32,
    )
    M_INV_H = np.vstack([M_INV, np.array([0, 0, 1], np.float32)])
    M_c2o = np.linalg.inv(M_INV_H)
    return M_INV, M_c2o[:2]


def crop_image(
    img_rgb: np.ndarray, pts: np.ndarray, dsize: int, scale: float, vy_ratio: float
):
    M_INV, M_c2o = _estimate_similar_transform_from_pts(pts, dsize, scale, vy_ratio)
    img_crop = cv2.warpAffine(img_rgb, M_INV, (dsize, dsize), flags=cv2.INTER_LINEAR)
    pt_crop = _transform_pts(pts, M_INV)
    return img_crop, pt_crop, M_c2o


def parse_bbox_from_landmark(
    pts: np.ndarray, scale: float, vy_ratio: float
) -> np.ndarray:
    """bbox_rot 4x2 (global) từ 203-kp — crop_image_by_bbox(flag_rot=False) dùng."""
    if pts.shape[0] != 203:
        raise ValueError(f"pts phải 203, nhận {pts.shape}")
    pt_left_eye = np.mean(pts[[0, 6, 12, 18]], axis=0)
    pt_right_eye = np.mean(pts[[24, 30, 36, 42]], axis=0)
    pt_center_eye = (pt_left_eye + pt_right_eye) / 2
    pt_center_lip = (pts[48] + pts[66]) / 2
    pt2 = np.stack([pt_center_eye, pt_center_lip], axis=0)
    uy = pt2[1] - pt2[0]
    l = np.linalg.norm(uy)
    uy = np.array([0, 1], np.float32) if l <= 1e-3 else uy / l
    ux = np.array((uy[1], -uy[0]), np.float32)
    angle = np.arccos(np.clip(ux[0], -1.0, 1.0))
    if ux[1] < 0:
        angle = -angle
    M = np.array([ux, uy])
    center0 = np.mean(pts, axis=0)
    rpts = (pts - center0) @ M.T
    lt, rb = np.min(rpts, axis=0), np.max(rpts, axis=0)
    center1 = (lt + rb) / 2
    size = rb - lt
    m = max(size[0], size[1])
    size = np.array([m, m], np.float32) * scale
    center = center0 + ux * center1[0] + uy * center1[1]
    center = center + ux * (0.0 * size) + uy * (vy_ratio * size)
    cx, cy = center
    w, h = size
    bbox = np.array(
        [
            [cx - w / 2, cy - h / 2],
            [cx + w / 2, cy - h / 2],
            [cx + w / 2, cy + h / 2],
            [cx - w / 2, cy + h / 2],
        ],
        np.float32,
    )
    from math import cos, sin

    R = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]], np.float32)
    return (bbox - center) @ R.T + center


def crop_image_by_bbox(
    img_rgb: np.ndarray, bbox: np.ndarray, lmk: np.ndarray, dsize: int
):
    left, top, right, bot = bbox
    size = right - left
    src_center = np.array([(left + right) / 2, (top + bot) / 2], np.float32)
    s = dsize / size
    M_o2c = np.array(
        [[s, 0, dsize / 2 - s * src_center[0]], [0, s, dsize / 2 - s * src_center[1]]],
        np.float32,
    )
    img_crop = cv2.warpAffine(img_rgb, M_o2c, (dsize, dsize), flags=cv2.INTER_LINEAR)
    lmk_crop = _transform_pts(lmk, M_o2c)
    M_o2c_h = np.vstack([M_o2c, np.array([0, 0, 1], np.float32)])
    M_c2o = np.linalg.inv(M_o2c_h)
    return img_crop, lmk_crop, M_c2o


def get_rotation_matrix(
    pitch: np.ndarray, yaw: np.ndarray, roll: np.ndarray
) -> np.ndarray:
    pitch, yaw, roll = np.deg2rad(pitch), np.deg2rad(yaw), np.deg2rad(roll)
    bs = pitch.shape[0]
    ones, zeros = np.ones([bs, 1], np.float32), np.zeros([bs, 1], np.float32)
    rot_x = np.concatenate(
        [
            ones,
            zeros,
            zeros,
            zeros,
            np.cos(pitch),
            -np.sin(pitch),
            zeros,
            np.sin(pitch),
            np.cos(pitch),
        ],
        axis=1,
    ).reshape([bs, 3, 3])
    rot_y = np.concatenate(
        [
            np.cos(yaw),
            zeros,
            np.sin(yaw),
            zeros,
            ones,
            zeros,
            -np.sin(yaw),
            zeros,
            np.cos(yaw),
        ],
        axis=1,
    ).reshape([bs, 3, 3])
    rot_z = np.concatenate(
        [
            np.cos(roll),
            -np.sin(roll),
            zeros,
            np.sin(roll),
            np.cos(roll),
            zeros,
            zeros,
            zeros,
            ones,
        ],
        axis=1,
    ).reshape([bs, 3, 3])
    return np.transpose(rot_z @ rot_y @ rot_x, (0, 2, 1))


def headpose_pred_to_degree(pred: np.ndarray) -> np.ndarray:
    if pred.ndim > 1 and pred.shape[1] == 66:
        p = np.exp(pred - pred.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return np.sum(p * np.arange(66, dtype=np.float32), axis=1) * 3 - 97.5
    return pred


def calc_eye_close_ratio(lmk: np.ndarray) -> np.ndarray:
    le = np.linalg.norm(lmk[:, 6] - lmk[:, 18], axis=1, keepdims=True) / (
        np.linalg.norm(lmk[:, 0] - lmk[:, 12], axis=1, keepdims=True) + 1e-6
    )
    re = np.linalg.norm(lmk[:, 30] - lmk[:, 42], axis=1, keepdims=True) / (
        np.linalg.norm(lmk[:, 24] - lmk[:, 36], axis=1, keepdims=True) + 1e-6
    )
    return np.concatenate([le, re], axis=1)


def calc_lip_close_ratio(lmk: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lmk[:, 90] - lmk[:, 102], axis=1, keepdims=True) / (
        np.linalg.norm(lmk[:, 48] - lmk[:, 66], axis=1, keepdims=True) + 1e-6
    )


def transform_keypoint(pitch, yaw, roll, t, exp, scale, kp) -> np.ndarray:
    rot = get_rotation_matrix(pitch, yaw, roll)
    kp = kp.reshape(kp.shape[0], 21, 3)
    out = kp @ rot + exp.reshape(exp.shape[0], 21, 3)
    out *= scale[..., None]
    out[:, :, 0:2] += t[:, None, 0:2]
    return out


def concat_feat(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    bs = x.shape[0]
    return np.concatenate([x.reshape(bs, -1), y.reshape(bs, -1)], axis=1)


# ---------- engine ----------


class LivePortraitReenactor:
    """Animate ảnh nguồn theo camera (relative motion, ảnh nguồn tĩnh)."""

    def __init__(
        self, source_bgr: np.ndarray, *, expression_mode: str = "absolute"
    ) -> None:
        """expression_mode: 'absolute' (MẶC ĐỊNH, đổi 04/12 sau phản hồi plate
        'quá tệ') = deepfake NHÁY/CƯỜI theo camera tức thì — người camera trung
        tính thì mặt ghép trung tính, nhất quán với cơ thể/cảnh; 'relative' =
        giữ biểu cảm nền của ảnh chọn, camera thêm/bớt quanh nền đó."""
        if expression_mode not in ("relative", "absolute"):
            raise ValueError(f"expression_mode không hỗ trợ: {expression_mode!r}")
        self.expression_mode = expression_mode
        for f in (
            "appearance_feature_extractor.onnx",
            "motion_extractor.onnx",
            "landmark.onnx",
            "stitching.onnx",
            "stitching_lip.onnx",
            "warping_module.pth",
            "spade_generator.pth",
            "mask_template.png",
        ):
            if not (LP_DIR / f).is_file():
                raise FileNotFoundError(f"thiếu {f} trong models/liveportrait/")
        self._app = _gpu_session(LP_DIR / "appearance_feature_extractor.onnx")
        self._mot = _gpu_session(LP_DIR / "motion_extractor.onnx")
        self._lmk = _gpu_session(LP_DIR / "landmark.onnx")
        self._stitch = _gpu_session(LP_DIR / "stitching.onnx")
        self._lip = _gpu_session(LP_DIR / "stitching_lip.onnx")
        # W+G chạy torch CUDA: ORT CUDA GridSample chỉ hỗ trợ 4-D trong khi dense
        # motion sample feature volume 5-D (xem liveportrait/engine.py).
        self._wd = WarpDecodeEngine(LP_DIR)
        self._mask_crop = cv2.imread(str(MASK_TEMPLATE), cv2.IMREAD_COLOR)
        self._bisenet = (
            _gpu_session(BISENET_PATH)
            if BISENET_PATH.is_file()
            and BISENET_PATH.stat().st_size >= BISENET_MIN_BYTES
            else None
        )
        self.src_lmk_pre: np.ndarray | None = None
        self.R_d_0: np.ndarray | None = None
        self.x_d_0_info: dict[str, np.ndarray] | None = None
        self._T_fixed: np.ndarray | None = None
        self._src = self._prepare_source(source_bgr)

    # ONNX helpers -----------------------------------------------------------
    @staticmethod
    def _blob(img_rgb_256: np.ndarray) -> np.ndarray:
        x = img_rgb_256.astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def _run_session(self, sess, arr: np.ndarray) -> list[np.ndarray]:
        name = sess.get_inputs()[0].name
        return [np.asarray(o) for o in sess.run(None, {name: arr})]

    def _motion(self, img_rgb_256: np.ndarray) -> dict[str, np.ndarray]:
        pitch, yaw, roll, t, exp, scale, kp = self._run_session(
            self._mot, self._blob(img_rgb_256)
        )
        bs = kp.shape[0]
        return {
            "pitch": headpose_pred_to_degree(pitch)[:, None].astype(np.float32),
            "yaw": headpose_pred_to_degree(yaw)[:, None].astype(np.float32),
            "roll": headpose_pred_to_degree(roll)[:, None].astype(np.float32),
            "t": t.astype(np.float32),
            "exp": exp.reshape(bs, -1, 3).astype(np.float32),
            "scale": scale.astype(np.float32),
            "kp": kp.reshape(bs, -1, 3).astype(np.float32),
        }

    def _landmark(self, img_rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """203-kp toạ độ ảnh đầy đủ (LandmarkModel dsize=224, scale1.5, vy-0.1)."""
        img_crop, _, M_c2o = crop_image(img_rgb, pts, 224, 1.5, -0.1)
        out = self._run_session(self._lmk, self._blob(img_crop))[2]
        return (out.reshape(-1, 2) * 224) @ M_c2o[:2, :2].T + M_c2o[:2, 2]

    # source -----------------------------------------------------------------
    def _prepare_source(self, source_bgr: np.ndarray) -> dict[str, Any]:
        img_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
        det = detect_primary_face_details(source_bgr, 640)
        if det is None:
            raise ValueError("Không phát hiện mặt trên ảnh nguồn.")
        pts5 = np.asarray(det[2], dtype=np.float32)
        source_lmk = self._landmark(img_rgb, pts5)
        img_crop, pt_crop, M_c2o = crop_image(
            img_rgb, source_lmk, SRC_DSIZE, SRC_SCALE, SRC_VY
        )
        img_256 = cv2.resize(img_crop, (256, 256), interpolation=cv2.INTER_AREA)
        info = self._motion(img_256)
        R_s = get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
        f_s = self._run_session(self._app, self._blob(img_256))[0].astype(np.float32)
        x_s = transform_keypoint(
            info["pitch"],
            info["yaw"],
            info["roll"],
            info["t"],
            info["exp"],
            info["scale"],
            info["kp"],
        )
        lip_delta = None
        c_s_lip = calc_lip_close_ratio(source_lmk[None])
        combined = np.concatenate([c_s_lip, np.array([[0.05]], np.float32)], axis=1)
        if float(combined[0][0]) >= LIP_NORMALIZE_THRESHOLD:
            lip_delta = self._run_session(
                self._lip,
                np.ascontiguousarray(concat_feat(x_s, combined).astype(np.float32)),
            )[0].astype(np.float32)
        return {
            "img_rgb": img_rgb,
            "x_s_info": info,
            "source_lmk": source_lmk,
            "R_s": R_s,
            "f_s": f_s,
            "x_s": x_s,
            "x_c_s": info["kp"],
            "lip_delta": lip_delta,
            "M_c2o": M_c2o,
            # 203-kp trong KHÔNG GIAN CROP NGUỒN — dùng để canh chỉnh crop nguồn
            # → crop driving khi dán ngược vào khung camera.
            "P_s": pt_crop,
        }

    # per-frame --------------------------------------------------------------
    def reset(self) -> None:
        self.src_lmk_pre = None
        self.R_d_0 = None
        self.x_d_0_info = None
        self._T_fixed = None

    @staticmethod
    def _match_scene_tone(
        res_bgr: np.ndarray, frame_bgr: np.ndarray, m: np.ndarray, alpha: float = 0.8
    ) -> np.ndarray:
        """Reinhard (mean/std LAB) trên VÙNG MASK: mặt nguồn quay ngoài trời sáng
        hơn cảnh trong nhà → dán nguyên văn bị 'mặt nổi lên'. Kéo tông vùng mặt
        ghép về tông da mặt gốc của chính khung (đúng vùng mask), blend alpha.
        Cùng triết lý _match_pure_skin_lab của pipeline inswapper nhưng ở không
        gian khung (không có aligned-crop ở đây)."""
        skin = cv2.erode((m > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        if int(skin.sum()) < 400:
            return res_bgr
        lab_r = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_o = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        mu_r, sd_r = cv2.meanStdDev(lab_r, mask=skin.astype(np.uint8))
        mu_o, sd_o = cv2.meanStdDev(lab_o, mask=skin.astype(np.uint8))
        adjusted = (lab_r - mu_r.T) * (sd_o.T / (sd_r.T + 1e-6)) + mu_o.T
        w = (alpha * m)[..., None]
        lab_mix = lab_r * (1 - w) + adjusted.astype(np.float32) * w
        return cv2.cvtColor(
            np.clip(lab_mix, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR
        )

    def _stitching(self, x_s: np.ndarray, x_d: np.ndarray) -> np.ndarray:
        delta = self._run_session(
            self._stitch, np.ascontiguousarray(concat_feat(x_s, x_d).astype(np.float32))
        )[0].astype(np.float32)
        bs, num_kp = x_s.shape[:2]
        x_d = x_d.copy()
        x_d += delta[..., : 3 * num_kp].reshape(bs, num_kp, 3)
        x_d[..., :2] += delta[..., 3 * num_kp : 3 * num_kp + 2].reshape(bs, 1, 2)
        return x_d

    @staticmethod
    def _hp(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g - cv2.GaussianBlur(g, (0, 0), 2.0)

    @staticmethod
    def _anchors_5pt(pts203: np.ndarray) -> np.ndarray:
        """5 điểm neo cứng (2 mắt, chóp mũi, 2 khóe miệng) từ 203-kp."""
        le = np.mean(pts203[[0, 6, 12, 18]], axis=0)
        re = np.mean(pts203[[24, 30, 36, 42]], axis=0)
        nose = pts203[201]
        ml = pts203[48]
        mr = pts203[66]
        return np.stack([le, re, nose, ml, mr], axis=0).astype(np.float32)

    def _parse_bisenet_512(self, img_rgb_512: np.ndarray) -> np.ndarray | None:
        """Chạy BiSeNet-19 trên ảnh RGB 512×512 (đúng thứ tự kênh RGB)."""
        if self._bisenet is None:
            return None
        inp = np.ascontiguousarray(
            (
                (img_rgb_512.astype(np.float32) / 255.0 - _IMAGENET_MEAN)
                / _IMAGENET_STD
            ).transpose(2, 0, 1)[None]
        )
        in_name = self._bisenet.get_inputs()[0].name
        try:
            logits = np.asarray(self._bisenet.run(["output"], {in_name: inp})[0])[0]
        except Exception:  # noqa: BLE001 - bản export dùng tên output dạng số
            logits = np.asarray(self._bisenet.run(None, {in_name: inp})[0])[0]
        return logits.argmax(axis=0).astype(np.uint8)

    def _roi_semantics(
        self, img_bgr: np.ndarray, bbox, lmk_frame: np.ndarray | None = None
    ):
        """Phân tách ngữ nghĩa ROI camera (skin, neck, hair, glasses rim & lens)."""
        if self._bisenet is None:
            return None
        fh, fw = img_bgr.shape[:2]
        x, y, w, h = (int(v) for v in bbox)
        pad = int(0.9 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(fw, x + w + pad), min(fh, y + h + pad)
        roi = img_bgr[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        if rh < 16 or rw < 16:
            return None
        c512_bgr = cv2.resize(roi, (512, 512), interpolation=cv2.INTER_LINEAR)
        cls512 = self._parse_bisenet_512(c512_bgr[:, :, ::-1])
        if cls512 is None:
            return None

        eye_excl = None
        if lmk_frame is not None and lmk_frame.shape[0] == 203:
            le_f = np.mean(lmk_frame[[0, 6, 12, 18]], axis=0)
            re_f = np.mean(lmk_frame[[24, 30, 36, 42]], axis=0)
            sx, sy = 512.0 / float(rw), 512.0 / float(rh)
            le_512 = np.array([(le_f[0] - x0) * sx, (le_f[1] - y0) * sy], np.float32)
            re_512 = np.array([(re_f[0] - x0) * sx, (re_f[1] - y0) * sy], np.float32)
            eye_excl = _eye_exclusion_mask_512(
                cls512, 512, eye_centers_512=(le_512, re_512)
            )
        rim_512 = _extract_glasses_rim_512(c512_bgr, cls512, eye_excl)
        if rim_512 is None or float(rim_512.max()) < 0.05:
            # ROI rộng (pad 0.9) khiến mặt nhỏ trong 512×512; fallback trích
            # gọng tối trực tiếp trong vùng cls==6 (đã loại trừ hình học 2 mắt).
            g_mask = (cls512 == 6).astype(np.uint8)
            if int(g_mask.sum()) >= 50:
                g_band = cv2.dilate(
                    g_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                )
                gray = cv2.cvtColor(c512_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                skin_px = gray[cls512 == 1]
                skin_med = (
                    float(np.median(skin_px))
                    if skin_px.size >= 50
                    else float(np.median(gray))
                )
                dark = np.clip((skin_med - 22.0 - gray) / 45.0, 0.0, 1.0)
                rim_raw = dark * g_band.astype(np.float32)
                if eye_excl is not None:
                    rim_raw[eye_excl] = 0.0
                rim_512 = cv2.GaussianBlur(rim_raw, (0, 0), 1.0).astype(np.float32)
            else:
                rim_512 = np.zeros((512, 512), dtype=np.float32)
        lens_512 = ((cls512 == 6).astype(np.float32) * (1.0 - rim_512)).astype(
            np.float32
        )

        cls = cv2.resize(
            cls512.astype(np.float32), (rw, rh), interpolation=cv2.INTER_NEAREST
        ).astype(np.uint8)
        rim = cv2.resize(rim_512, (rw, rh), interpolation=cv2.INTER_LINEAR)
        lens = cv2.resize(lens_512, (rw, rh), interpolation=cv2.INTER_LINEAR)
        k = np.ones((7, 7), np.uint8)
        skin = cv2.erode((cls == 1).astype(np.uint8), k) > 0
        neck = cv2.erode(((cls == 14) | (cls == 15)).astype(np.uint8), k) > 0
        hair = (cls == 17).astype(np.float32)
        if int(skin.sum()) < 150 and float(rim.max()) < 0.05:
            return None
        return (x0, y0, x1, y1), skin, neck, hair, rim, lens

    def _match_texture(
        self,
        res: np.ndarray,
        frame: np.ndarray,
        sem: tuple[
            tuple[int, int, int, int],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
        m: np.ndarray,
    ) -> np.ndarray:
        """Khớp tỉ lệ cao-tần mặt/cổ về khung gốc khi ROI có đủ vùng cổ."""
        (x0, y0, x1, y1), skin, neck, _hair, _rim, _lens = sem
        if int(skin.sum()) < 200 or int(neck.sum()) < 200:
            return res
        roi_o = frame[y0:y1, x0:x1]
        hp_o = self._hp(roi_o)
        tgt = float(hp_o[skin].std()) / (float(hp_o[neck].std()) + 1e-6)
        if tgt < 1e-4:
            return res
        mm = cv2.GaussianBlur((m[y0:y1, x0:x1] > 0.5).astype(np.float32), (0, 0), 2.0)[
            ..., None
        ]
        res = res.copy()
        for _ in range(5):
            roi_r = res[y0:y1, x0:x1]
            hp_r = self._hp(roi_r)
            cur = float(hp_r[skin].std()) / (float(hp_r[neck].std()) + 1e-6)
            if cur < 1e-4:
                break
            g = float(np.clip(tgt / cur, 0.50, 1.80))
            if abs(g - 1.0) < 0.02:
                break
            rf = roi_r.astype(np.float32)
            hp3 = rf - cv2.GaussianBlur(rf, (0, 0), 2.0)
            res[y0:y1, x0:x1] = np.clip(rf + (g - 1.0) * hp3 * mm, 0.0, 255.0).astype(
                np.uint8
            )
        return res

    def _crop_face_mask(
        self, crop_rgb_u8: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Mask mặt (da/mày/mắt/mũi/miệng — tuyệt đối không tóc/kính) và skin thuần."""
        cls = self._parse_bisenet_512(crop_rgb_u8)
        if cls is None:
            return None
        face = np.isin(cls, [c for c in _BISENET_FACE_CLASSES if c != 6]).astype(
            np.uint8
        )
        if int(face.sum()) < 2000:
            return None
        span = float(max(np.ptp(np.nonzero(face)[0]), np.ptp(np.nonzero(face)[1])))
        # Erode nhẹ (~2%) để cắt sạch viền tóc mảnh ở thái dương/má ảnh nguồn
        ek = max(3, int(span * 0.02) | 1)
        face = cv2.erode(face, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)))
        maskf = cv2.GaussianBlur(face.astype(np.float32), (0, 0), max(3.0, span * 0.03))
        skin_bin = (cls == 1).astype(np.uint8)
        return maskf, skin_bin

    def reenact(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        t0 = time.perf_counter()
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.src_lmk_pre is None:
            det = detect_primary_face_details(frame_bgr, 640)
            if det is None:
                self.reset()
                return None, {"face": False}
            face_bbox = det[0]
            lmk = self._landmark(img_rgb, np.asarray(det[2], np.float32))
        else:
            lmk = self._landmark(img_rgb, self.src_lmk_pre)
            drift = float(np.mean(np.linalg.norm(lmk - self.src_lmk_pre, axis=1)))
            span_prev = float(np.max(self.src_lmk_pre.max(0) - self.src_lmk_pre.min(0)))
            if drift > 0.5 * max(20.0, span_prev):
                # Tracking rơi (người/cảnh mới hoàn toàn) → detect lại từ đầu,
                # không dán bằng crop rác.
                det = detect_primary_face_details(frame_bgr, 640)
                if det is None:
                    self.reset()
                    return None, {"face": False}
                face_bbox = det[0]
                lmk = self._landmark(img_rgb, np.asarray(det[2], np.float32))
                self.R_d_0 = None
                self.x_d_0_info = None
                self._T_fixed = None
            else:
                lmin, lmax = lmk.min(axis=0), lmk.max(axis=0)
                face_bbox = (lmin[0], lmin[1], lmax[0] - lmin[0], lmax[1] - lmin[1])
        self.src_lmk_pre = lmk
        sem = self._roi_semantics(frame_bgr, face_bbox, lmk_frame=lmk)
        bbox = parse_bbox_from_landmark(lmk, scale=DRI_SCALE, vy_ratio=DRI_VY)
        # như pipeline gốc: [left, top, right, bot] từ 4 góc bbox_rot
        global_bbox = [bbox[0, 0], bbox[0, 1], bbox[2, 0], bbox[2, 1]]
        img_crop, lmk_crop, M_c2o = crop_image_by_bbox(img_rgb, global_bbox, lmk, 512)
        img_256 = cv2.resize(img_crop, (256, 256))
        d = self._motion(img_256)
        R_d_i = get_rotation_matrix(d["pitch"], d["yaw"], d["roll"])
        if self.R_d_0 is None:
            self.R_d_0, self.x_d_0_info = R_d_i.copy(), d
        R_d_0, x_d_0 = self.R_d_0, self.x_d_0_info
        s = self._src

        # absolute (mặc định): biểu cảm/pose của camera áp thẳng lên đầu nguồn
        # để miệng/mắt/góc mặt khớp ngay cả trên khung tĩnh.
        if self.expression_mode == "absolute":
            R_new = R_d_i
            delta_new = d["exp"]
            scale_new = s["x_s_info"]["scale"]
            t_new = d["t"]
        else:
            R_new = (R_d_i @ np.transpose(R_d_0, (0, 2, 1))) @ s["R_s"]
            delta_new = s["x_s_info"]["exp"] + (d["exp"] - x_d_0["exp"])
            scale_new = s["x_s_info"]["scale"] * (d["scale"] / x_d_0["scale"])
            t_new = s["x_s_info"]["t"] + (d["t"] - x_d_0["t"])
        t_new = t_new.copy()
        t_new[..., 2] = 0
        x_d = scale_new * (s["x_c_s"] @ R_new + delta_new) + t_new
        if self.expression_mode == "relative" and s["lip_delta"] is not None:
            x_d = self._stitching(s["x_s"], x_d) + s["lip_delta"].reshape(-1, 21, 3)
        else:
            x_d = self._stitching(s["x_s"], x_d)

        # W+G torch CUDA: trả 512x512x3 RGB 0..255, ở KHÔNG GIAN CROP NGUỒN
        out_img = self._wd.decode(s["f_s"], s["x_s"], x_d.astype(np.float32))
        out_u8 = np.clip(out_img, 0, 255).astype(np.uint8)
        lmk_out = self._landmark(out_u8, s["P_s"])
        parsed = self._crop_face_mask(out_u8)
        if parsed is not None:
            face_m, src_skin_512 = parsed
        else:
            span = float(np.max(lmk_out.max(axis=0) - lmk_out.min(axis=0)))
            hull = cv2.convexHull(np.rint(lmk_out).astype(np.int32))
            face_m = np.zeros(out_u8.shape[:2], np.float32)
            cv2.fillConvexPoly(face_m, hull, 1.0)
            face_m = cv2.GaussianBlur(face_m, (0, 0), max(3.0, span * 0.03))
            src_skin_512 = (face_m > 0.5).astype(np.uint8)

        # Canh chỉnh trực tiếp lmk_out (mốc thực của ảnh đã animate) → lmk_crop
        # bằng 5 điểm neo cứng (2 mắt, chóp mũi, 2 khóe miệng) để khóa chặt trục
        # mắt–mũi–miệng và triệt tiêu lỗi tụt mặt / hai trán.
        T, _inl = cv2.estimateAffinePartial2D(
            self._anchors_5pt(lmk_out), self._anchors_5pt(lmk_crop), method=cv2.LMEDS
        )
        if T is None:
            T = np.array([[1.0, 0, 0], [0, 1.0, 0]], np.float32)
        T_h = np.vstack([T.astype(np.float32), np.array([0, 0, 1], np.float32)])
        M_full = (M_c2o @ T_h)[:2]
        fh, fw = img_rgb.shape[:2]
        back_bgr = cv2.warpAffine(
            out_u8[:, :, ::-1],
            M_full,
            (fw, fh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        m = cv2.warpAffine(face_m, M_full, (fw, fh), flags=cv2.INTER_LINEAR)
        src_skin_full = cv2.warpAffine(
            src_skin_512 * 255, M_full, (fw, fh), flags=cv2.INTER_NEAREST
        )

        # Trừ tóc mái và gọng kính thật của người camera khỏi mask dán để tóc
        # mái phủ tự nhiên lên trán và gọng kính sắc nét không bị lem màu.
        has_rim = False
        rim_full = None
        lens_full = None
        if sem is not None:
            (gx0, gy0, gx1, gy1), _sk, _nk, hair_roi, rim_roi, lens_roi = sem
            hair_soft = cv2.GaussianBlur(hair_roi, (0, 0), 2.0)
            m[gy0:gy1, gx0:gx1] *= 1.0 - 0.90 * hair_soft
            if float(rim_roi.max()) > 0.05:
                has_rim = True
                rim_full = np.zeros((fh, fw), np.float32)
                rim_full[gy0:gy1, gx0:gx1] = rim_roi
                m = np.clip(m - 0.95 * rim_full, 0.0, 1.0)
            if float(lens_roi.max()) > 0.05:
                lens_full = np.zeros((fh, fw), np.float32)
                lens_full[gy0:gy1, gx0:gx1] = lens_roi

        ys, xs = np.where(m > 0.01)
        if ys.size < 64:
            return frame_bgr.copy(), {
                "face": True,
                "engine": "liveportrait",
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        pad_roi = 24
        ry0 = max(0, int(ys.min()) - pad_roi)
        ry1 = min(fh, int(ys.max()) + pad_roi)
        rx0 = max(0, int(xs.min()) - pad_roi)
        rx1 = min(fw, int(xs.max()) + pad_roi)
        orig_roi = frame_bgr[ry0:ry1, rx0:rx1]
        swap_roi = back_bgr[ry0:ry1, rx0:rx1]
        m_roi = np.clip(m[ry0:ry1, rx0:rx1], 0.0, 1.0).astype(np.float32)

        # Khớp màu da thuần (CIELab) + ánh sáng tần số thấp + nâng mức đen
        # (veiling glare) theo sương mờ webcam TRƯỚC khi hòa trộn Laplacian.
        pure_skin_roi = (src_skin_full[ry0:ry1, rx0:rx1] > 127).astype(np.uint8) * 255
        if sem is not None:
            (gx0, gy0, gx1, gy1), sk_roi, _nk, _hr, _rm, _ln = sem
            tgt_skin_full = np.zeros((fh, fw), np.uint8)
            tgt_skin_full[gy0:gy1, gx0:gx1] = sk_roi.astype(np.uint8) * 255
            pure_skin_roi = cv2.bitwise_and(
                pure_skin_roi, tgt_skin_full[ry0:ry1, rx0:rx1]
            )
        swap_roi = _match_pure_skin_lab(
            swap_roi,
            orig_roi,
            pure_skin_roi,
            (m_roi > 0.25).astype(np.uint8) * 255,
            alpha=0.82,
        )
        # Đồng bộ mức đen (veiling glare) trên camera có sương mờ (dev0) để
        # lông mày/mắt/môi không bị quá đen & tương phản gắt hơn cảnh thật.
        valid_px = m_roi > 0.35
        if int(valid_px.sum()) > 200:
            blk_o = float(np.percentile(orig_roi[valid_px], 5))
            blk_s = float(np.percentile(swap_roi[valid_px], 5))
            if blk_o > blk_s + 8.0:
                lift = float(np.clip((blk_o - blk_s) / 255.0, 0.0, 0.28))
                sf = swap_roi.astype(np.float32)
                swap_roi = np.clip(sf * (1.0 - lift) + blk_o * lift, 0.0, 255.0).astype(
                    np.uint8
                )
        swap_roi = _match_local_shading(swap_roi, orig_roi, m_roi, strength=0.60)
        if lens_full is not None:
            swap_roi = _restore_eyeglass_glare(
                swap_roi, orig_roi, lens_full[ry0:ry1, rx0:rx1]
            )
        m_roi = cv2.GaussianBlur(
            m_roi, (0, 0), max(1.5, 0.012 * min(rx1 - rx0, ry1 - ry0))
        )
        blended_roi = laplacian_pyramid_blend(orig_roi, swap_roi, m_roi, levels=3)
        blended_roi = _transfer_sensor_micrograin(
            blended_roi, orig_roi, m_roi, strength=0.45
        )
        # Đặt lại viền gọng kính thật (đã loại trừ hai mắt) lên trên sau
        # Laplacian để gọng đen sắc nét, không bị bạc trắng bởi tầng tần số thấp.
        if rim_full is not None:
            rim_roi_c = cv2.GaussianBlur(
                np.clip(rim_full[ry0:ry1, rx0:rx1], 0.0, 1.0), (0, 0), 0.7
            )[..., None]
            blended_roi = np.clip(
                blended_roi.astype(np.float32) * (1.0 - 0.95 * rim_roi_c)
                + orig_roi.astype(np.float32) * (0.95 * rim_roi_c),
                0.0,
                255.0,
            ).astype(np.uint8)
        res = frame_bgr.copy()
        res[ry0:ry1, rx0:rx1] = blended_roi
        if sem is not None:
            res = self._match_texture(res, frame_bgr, sem, m)
        ms = (time.perf_counter() - t0) * 1000.0
        return res, {
            "face": True,
            "engine": "liveportrait",
            "glasses_rim": has_rim,
            "ms": round(ms, 1),
        }


def _run_live(rp: LivePortraitReenactor) -> int:
    """Đo fps live trên camera thật — CẦN người ngồi trước camera (0 mặt sẽ
    báo 0 khung gắn) và nên cắm sạc (pin kéo xung CPU/GPU, số phình ~3 lần)."""
    for idx, name in ((0, "laptop"), (1, "usb")):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(name, "không mở được")
            continue
        for _ in range(5):
            cap.read()
        rp.reset()
        frames = swapped = 0
        times: list[float] = []
        last = None
        t_end = time.time() + 8.0
        while time.time() < t_end:
            ok, frame = cap.read()
            if not ok:
                continue
            frames += 1
            out, meta = rp.reenact(frame)
            if out is not None:
                swapped += 1
                times.append(meta["ms"])
                last = out
        cap.release()
        med = float(np.median(times)) if times else 0.0
        print(
            f"{name:6s}: {frames} khung / 8 s = {frames / 8:.1f} fps | gắn "
            f"{swapped}/{frames} | median {med:.0f} ms"
        )
        if last is not None:
            p = REPO / f"data/demo_output/lp_live_{name}.png"
            cv2.imwrite(str(p), last)
            print(f"       saved={p.relative_to(REPO)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="LivePortrait reenactment (CUDA).")
    ap.add_argument(
        "--source", type=Path, default=REPO / "data/demo_output/sources/portrait_02.jpg"
    )
    ap.add_argument(
        "--expression",
        choices=("relative", "absolute"),
        default="absolute",
        help="absolute (mặc định): deepfake nháy/cười theo camera tức thì. "
        "relative: giữ biểu cảm nền của ảnh chọn, camera thêm/bớt quanh nền đó.",
    )
    ap.add_argument(
        "--static",
        action="store_true",
        help="dev0/dev1 f00 -> data/demo_output/lp_static_{dev}.png",
    )
    ap.add_argument(
        "--live",
        action="store_true",
        help="8 s/camera (0 laptop, 1 USB) -> fps + lp_live_{name}.png",
    )
    args = ap.parse_args(argv)
    donor = cv2.imread(str(args.source))
    if donor is None:
        print("thiếu ảnh nguồn", args.source)
        return 2
    rp = LivePortraitReenactor(donor, expression_mode=args.expression)
    if args.live:
        return _run_live(rp)
    for dev in ("dev0", "dev1"):
        frame = cv2.imread(str(REPO / f"data/camera_demo/{dev}/camera_orig_f00.png"))
        if frame is None:
            print(f"[SKIP] thiếu {dev}")
            continue
        rp.reset()
        out, meta = rp.reenact(frame)  # warmup
        rp.reset()
        times = []
        for _ in range(3):
            out, meta = rp.reenact(frame)
            times.append(meta["ms"])
        if out is None:
            print(f"[WARN] mất mặt {dev}")
            continue
        dest = REPO / f"data/demo_output/lp_static_{dev}.png"
        cv2.imwrite(str(dest), out)
        print(
            f"lp {dev}: saved={dest.relative_to(REPO)} | median {np.median(times):.0f} ms/khung"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
