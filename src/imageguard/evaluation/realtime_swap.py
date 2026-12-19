"""Realtime face swap cho camera live (03/12) — tối ưu theo profile đo thật.

Profile một lần ``NeuralFaceSwapper.swap`` đầy đủ trên 720p (CPU 16 lõi):
~1,5 s (HyperSwap) tới ~5,4 s (InSwapper boost 2), trong đó generator là nút
cổ chai (HyperSwap-256 ≈ 417 ms), tiếp đến BiSeNet ≈ 240 ms, 2DFAN-4 ≈ 230 ms,
XSeg ≈ 160 ms, YuNet ≈ 68 ms.

Chiến lược của lớp này (mỗi lựa chọn đều có số đo ở ``scripts/verify_realtime.py``):

1. **Generator HyperSwap-256** — nhanh hơn InSwapper 2,7× và vẫn mang danh
   tính nguồn tốt (cos_src ≈ 0,72–0,82).
2. **Bỏ các bước chậm mà đo cho thấy KHÔNG giúp khớp nguồn**: TPS, 2DFAN-4 lặp,
   micrograin. Trên thực đo, bỏ chúng còn làm ``cos_src`` TĂNG (0,765 → 0,908
   trên dev0) vì chúng kéo mặt về phía ảnh đích.
3. **Cache mask ngữ nghĩa (BiSeNet)** — phân vùng da/tóc/cổ thay đổi rất chậm
   giữa các frame; chạy lại mỗi ``mask_every`` frame hoặc khi mặt dịch nhiều.
4. **One-Euro filter** cho 5 mốc → mặt không rung khi đứng yên, bám khi quay.
5. **Detect trên frame thu nhỏ** (YuNet 640px ≈ 20 ms thay vì 68 ms), crop vẫn
   lấy pixel gốc.

W1 (12/2026) bổ sung lớp ổn định đo được (tất cả có test synthetic riêng):
cổng khung ``frame_gate`` (yaw solvePnP + che khuất) từ chối khung méo,
``IouFaceTracker`` giữ id mặt ổn định, ``TemporalSwapState`` làm mượt
mask/bbox/màu LAB theo thời gian và ``align_face_gated`` (Umeyama + cổng sai
số tái chiếu 3 px) thay ma trận khi mốc méo đột ngột.

Kết quả: ~0,45–0,5 s/lần trên CPU (so với 5,4 s) tức ~2 fps cập nhật mặt;
phần nền hiển thị full fps do caller (live demo) vẽ đè mặt đã swap.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Self

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    INNER_LIP_CONTOUR,
    TEXTURE_ANCHORS,
    FaceDetection,
    FaceMeshTracker,
    generated_face_offsets,
    lip_opening,
    mesh_anchors,
)
from imageguard.evaluation.face_swap_demo import laplacian_pyramid_blend
from imageguard.evaluation.neural_swap import (
    ALIGN_MAX_REPROJ_PX,
    FACEDANCER_PATH,
    NeuralFaceSwapper,
    OneEuroLandmarkFilter,
    _align_face,
    _facedancer_session,
    _generator_template,
    _hyper_session,
    _inswapper_session,
    _match_local_shading,
    _match_pure_skin_lab,
    _resolve_pure_skin_region,
    _restore_eyeglass_glare,
    _run_facedancer,
    _run_hyperswap,
    _run_inswapper,
    _taper_laplacian_below_face,
    _warp_crop_roi_bounds,
    active_session_providers,
    align_face_gated,
    enhance_face,
    facedancer_available,
    gfpgan_available,
    hyperswap_available,
    hyperswap_path,
    inswapper_path,
    neural_swap_error,
)
from imageguard.evaluation.tracker_compositor import live_motion_reference
from imageguard.forensics.ml.face_detect import detect_primary_face_details

DETECT_MAX_SIDE = 640

# ---------------------------------------------------------------------------
# W1 (12/2026): frame gate / IoU tracking / làm mượt theo thời gian.
# Không thêm phụ thuộc ngoài (chỉ cv2 + numpy) và không đổi hành vi caller cũ
# không chọn đường mới.
# ---------------------------------------------------------------------------

# Ngưỡng cổng khung (frame gate).
GATE_YAW_DEG = 60.0
# Tỉ lệ lệch mũi theo khoảng cách hai mắt của mẫu arcface_128.
_NOSE_OFFSET_RATIO = 0.62
_MAX_HORIZONTAL_OFFSET = _NOSE_OFFSET_RATIO * math.sin(math.radians(GATE_YAW_DEG))
GATE_OCCLUSION = 0.40
# Advisor 12/2026: mặt nhỏ hơn ngưỡng này không đủ chi tiết cho generator 128/256
# → abstention thay vì phóng to ảnh đoán. Ngưỡng 96 px là UNVERIFIED policy,
# đo thật trên vật liệu hiện có: bbox nhỏ nhất 115 px nên không loại oan ca nào.
GATE_MIN_FACE_SIDE = 96.0
# W4 (12/2026): tái dùng ma trận tốt khung trước quá nhiều lần liên tiếp sẽ áp
# một ma trận cũ lên mặt đã dịch/quay → crop sai mà trông vẫn "hợp lý". Giới hạn
# số lần reuse liên tiếp; hết lượt thì dùng best-fit và gắn cờ cho caller biết.
MAX_REUSE_STREAK = 3


def _sharpen_live_crop(
    face_bgr: np.ndarray,
    target_lab: np.ndarray,
    maskf: np.ndarray,
) -> np.ndarray:
    """Khôi phục độ nét vi mô trên kênh độ sáng L (LAB) cho crop 256×256 realtime.

    Tránh hiện tượng mặt ghép bị nhòe/nhựa khi tắt GFPGAN:
    1) Unsharp luminance giới hạn biên độ (chống halo quanh gọng kính/lông mày).
    2) Truyền một phần rất nhỏ vân nhiễu cao tần của cảm biến camera thật để da
       ghép khớp kết cấu quang học với nền video (~1,2 ms trên 256×256).
    """
    if (
        face_bgr.ndim != 3
        or target_lab.ndim != 3
        or face_bgr.shape[:2] != target_lab.shape[:2]
        or maskf.shape[:2] != face_bgr.shape[:2]
    ):
        return face_bgr
    lab_f = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_f = lab_f[:, :, 0]
    l_t = target_lab[:, :, 0]
    # W6 (18/12/2026): A/B trên clip speech-turn (trace 5 khung) cho thấy mức
    # cũ 0,48/0,22 chỉ nâng Laplacian mặt ghép từ 0,34–0,51 lên 0,49–0,66 lần
    # camera gốc; 0,72/0,30 đạt 0,85 khi align còn LINEAR và ~0,97 khi align
    # CUBIC, nhưng mặt thật 720p vẫn hơi mềm. Tăng lên 0,90/0,34 (sigma
    # 1,02/0,82, kẹp ±24/±7) đưa tỉ lệ CUBIC lên ~1,10 với halo trung bình
    # 0,32 mức L và chỉ ~3,8% pixel vượt biên >2 mức — không tạo quầng rõ.
    blur_f = cv2.GaussianBlur(l_f, (0, 0), 1.02)
    detail_f = np.clip(l_f - blur_f, -24.0, 24.0)
    blur_t = cv2.GaussianBlur(l_t, (0, 0), 0.82)
    hf_t = np.clip(l_t - blur_t, -7.0, 7.0)
    m = np.clip(maskf, 0.0, 1.0)
    delta = (0.90 * detail_f + 0.34 * hf_t) * m
    if float(np.max(np.abs(delta))) < 0.5:
        return face_bgr
    lab_f[:, :, 0] = np.clip(l_f + delta, 0.0, 255.0)
    return cv2.cvtColor(np.rint(lab_f).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _translate_mask(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Dịch mask theo tịnh tiến bbox để BÙ CHUYỂN ĐỘNG giữa hai khung.

    Không bù thì proxy occlusion đo cả độ lệch bbox do mặt/người camera dịch
    chuyển, chứ không phải che khuất thật (advisor 12/2026). Phần dịch ra ngoài
    khung được lấp 0 (coi như không có mask ở đó).
    """
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    h, w = m.shape[:2]
    mat = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(
        m, mat, (w, h), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )

# Mô hình 3D "generic face" 5 điểm (đơn vị mm) cho cv2.solvePnP: gốc tại đỉnh
# mũi, x sang phải theo ảnh, y hướng XUỐNG theo ảnh, z lùi INTO mặt (mũi gần
# camera nhất → z nhỏ; mắt sâu hơn → z lớn). Thứ tự khớp mốc YuNet đã sắp xếp
# theo x: mắt-trái-ảnh, mắt-phải-ảnh, mũi, khóe miệng-trái-ảnh, khóe phải.
POSE_MODEL_3D_5 = np.array(
    [
        [-34.0, -38.0, 26.0],
        [34.0, -38.0, 26.0],
        [0.0, 0.0, 0.0],
        [-26.0, 52.0, 10.0],
        [26.0, 52.0, 10.0],
    ],
    dtype=np.float64,
)
# Tiêu cự ước lượng cho solvePnP khi không biết nội tham camera (khung live
# không có K): tiêu cự ≈ hệ số × cạnh lớn bbox mặt. Hệ số 1,5 cân bằng giữa
# độ nhạy với nghiêng đầu và độ ổn định trên webcam thường.
POSE_FOCAL_FACTOR = 1.5


def _yaw_solvepnp(pts5: np.ndarray, bbox: tuple[int, int, int, int]) -> float | None:
    """Yaw (độ) qua cv2.solvePnP trên mô hình 3D 5 điểm; ``None`` nếu không giải được."""
    x, y, w, h = (float(v) for v in bbox)
    if min(w, h) <= 1.0:
        return None
    f = max(w, h) * POSE_FOCAL_FACTOR
    k_mat = np.array(
        [
            [f, 0.0, x + w / 2.0],
            [0.0, f, y + h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    try:
        # ITERATIVE khởi tạo bằng DLT cần ít nhất 6 điểm không đồng phẳng.
        # SQPnP giải trực tiếp với đúng 5 mốc của khung hiện tại.
        ok, r_vec, t_vec = cv2.solvePnP(
            POSE_MODEL_3D_5,
            np.asarray(pts5, dtype=np.float64).reshape(5, 2),
            k_mat,
            np.zeros((4, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if not ok or not np.isfinite(r_vec).all() or not np.isfinite(t_vec).all():
            return None
        rot = np.asarray(cv2.Rodrigues(r_vec)[0], dtype=np.float64)
        if not np.all(POSE_MODEL_3D_5 @ rot[2] + t_vec[2, 0] > 0):
            return None
    except cv2.error:
        return None
    # R = Rz(roll)·Ry(yaw)·Rx(pitch) → yaw từ hàng thứ 3 của R.
    return math.degrees(math.atan2(-rot[2, 0], math.hypot(rot[2, 1], rot[2, 2])))


def _yaw_geometric_proxy(pts5: np.ndarray) -> float:
    """Proxy hình học khi solvePnP không khả dụng (thiếu/bị lỗi/gãy).

    Độ lệch của mũi dọc theo trục hai mắt, chuẩn hoá theo khoảng cách
    hai mắt (hệ số 0,62 đo trên template arcface_128) → ``asin ∈ [-90°, 90°]``.
    Xấp xỉ thô, chỉ dùng làm phương án dự phòng — đã tài liệu hoá ở đây.
    """
    pts = np.asarray(pts5, dtype=np.float64).reshape(5, 2)
    eye_mid = (pts[0] + pts[1]) / 2.0
    axis = pts[1] - pts[0]
    # Yaw dương đẩy hai mắt sang phải so với mũi trong POSE_MODEL_3D_5.
    asym = float((eye_mid - pts[2]) @ axis) / (_NOSE_OFFSET_RATIO * max(float(axis @ axis), 1e-12))
    return math.degrees(math.asin(float(np.clip(asym, -1.0, 1.0))))


def frame_gate(
    pts5: np.ndarray,
    bbox: tuple[int, int, int, int],
    semantic_mask: np.ndarray | None = None,
) -> tuple[bool, float, float, str]:
    """Cổng khung cho realtime swap (W1 12/2026; sửa theo advisor 12/2026).

    Trả ``(ok, yaw_deg, occlusion_frac, reason)``:

    - ``yaw_deg``: ``cv2.solvePnP`` trên mô hình 3D generic 5 điểm
      (``POSE_MODEL_3D_5``); solvePnP không khả dụng → proxy hình học
      ``_yaw_geometric_proxy`` (đã tài liệu hoá).
    - ``occlusion_frac``: **QUALITY PROXY, không phải tỉ lệ che khuất đã hiệu
      chuẩn.** Nó đo phần bbox mặt không được ``semantic_mask`` che phủ, nên lẫn
      cả hình dạng mặt, tịnh tiến giữa hai khung và lỗi tracking. Đo thật trên 6
      khung camera mà mặt KHÔNG bị che vẫn cho 0,252–0,281 (nền ≈ 0,26), nên
      ngưỡng 0,40 chỉ hơn nền ~1,5×. Caller phải bù chuyển động cho mask khung
      trước (xem ``_translate_mask``) và không được diễn giải con số này như
      "40% mặt bị che". ``semantic_mask`` nhận mask nguyên khung (crop theo bbox)
      hoặc mask đúng cỡ bbox; không truyền → 0.0 với reason ``"no_mask"``.
    - Từ chối khi ``min(w, h) < GATE_MIN_FACE_SIDE`` (96 px — mặt quá nhỏ để
      generator 128/256 tạo chi tiết thật), ``|yaw| > GATE_YAW_DEG`` (60°),
      mũi lệch ngang quá giới hạn căn ảnh cũ (cũng trả lý do ``yaw``) hoặc
      ``occlusion > GATE_OCCLUSION`` (0,40). Chuỗi reason ổn định:
      ``"ok" | "no_mask" | "small_face" | "yaw" | "occlusion" | "yaw+occlusion"
      | "degenerate"``.
    """
    x, y, w, h = (float(v) for v in bbox)
    has_mask = semantic_mask is not None
    occ = 0.0
    if has_mask:
        m_arr = np.asarray(semantic_mask)
        if m_arr.ndim == 3:
            m_arr = m_arr[:, :, 0]
        mh, mw = int(m_arr.shape[0]), int(m_arr.shape[1])
        if (mh, mw) == (max(1, int(h)), max(1, int(w))):
            sub = m_arr.astype(np.float32)
        else:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(mw, int(x + w)), min(mh, int(y + h))
            sub = (
                m_arr[y0:y1, x0:x1].astype(np.float32)
                if (x1 > x0 and y1 > y0)
                else None
            )
        if sub is not None and sub.size > 0:
            occ = 1.0 - float(np.mean(sub > 0.5))
        else:
            occ = 1.0  # bbox nằm ngoài mask: coi như toàn bộ bị che

    pts = np.asarray(pts5, dtype=np.float64).reshape(-1, 2)
    d_eyes = (
        float(np.linalg.norm(pts[1] - pts[0]))
        if pts.shape[0] >= 2 and np.isfinite(pts[:2]).all()
        else 0.0
    )
    if (
        pts.shape[0] < 5
        or not np.isfinite(pts).all()
        or w <= 1.0
        or h <= 1.0
        or d_eyes < 1.0  # mặt "sụp" — không ước lượng yaw được
    ):
        return False, 0.0, float(occ), "degenerate"
    # Mặt quá nhỏ: abstention (ưu tiên SAU degenerate — dữ liệu hỏng phải báo trước).
    if min(w, h) < GATE_MIN_FACE_SIDE:
        return False, 0.0, float(occ), "small_face"
    yaw = _yaw_solvepnp(pts, bbox)
    if yaw is None:
        yaw = _yaw_geometric_proxy(pts)
    # Keep the crop boundary independent of the reported 3D angle. A far
    # eye can be hidden even when the generic face model estimates modest yaw.
    nose_dx = abs(float(pts[2, 0] - (pts[0, 0] + pts[1, 0]) * 0.5))
    bad_yaw = abs(yaw) > GATE_YAW_DEG or nose_dx > _MAX_HORIZONTAL_OFFSET * d_eyes
    bad_occ = has_mask and float(occ) > GATE_OCCLUSION
    if bad_yaw and bad_occ:
        return False, float(yaw), float(occ), "yaw+occlusion"
    if bad_yaw:
        return False, float(yaw), float(occ), "yaw"
    if bad_occ:
        return False, float(yaw), float(occ), "occlusion"
    return True, float(yaw), float(occ), ("no_mask" if not has_mask else "ok")


def _bbox_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """IoU của hai bbox (x, y, w, h); 0.0 nếu bbox suy biến."""
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    if min(aw, ah, bw, bh) <= 0.0:
        return 0.0
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


class IouFaceTracker:
    """Gán id nguyên ổn định cho các bbox mặt qua các khung (W1 12/2026).

    Không phụ thuộc ngoài. Luật:

    - Giữ nguyên id khi IoU với track hiện tại ``>= iou_keep`` (0,3).
    - Đổi id CHỈ khi IoU ``< iou_keep`` VÀ khoảng cách tâm tới track gần nhất
      ``> 0.5 × max(rộng, cao)`` của bbox MỚI — mặt lướt nhanh nhưng tâm còn
      gần thì vẫn giữ id.
    - ``face_id_hint``: caller đã biết đây là mặt nào (vd. sau khi mất dấu rồi
      tìm lại) thì ép dùng id đó, đăng ký nếu chưa có.
    """

    def __init__(self, *, iou_keep: float = 0.3, switch_dist_frac: float = 0.5):
        self.iou_keep = float(iou_keep)
        self.switch_dist_frac = float(switch_dist_frac)
        self._tracks: dict[int, tuple[float, float, float, float]] = {}
        self._next_id = 1

    def update(
        self, bbox: tuple[int, int, int, int], face_id_hint: int | None = None
    ) -> int:
        """Cập nhật track với bbox khung hiện tại; trả id ổn định."""
        cur = tuple(float(v) for v in bbox)
        if face_id_hint is not None:
            track_id = int(face_id_hint)
            self._tracks[track_id] = cur
            if track_id >= self._next_id:
                self._next_id = track_id + 1
            return track_id
        best_id: int | None = None
        best_iou = 0.0
        for tid, tb in self._tracks.items():
            iou = _bbox_iou(cur, tb)
            if iou > best_iou:
                best_id, best_iou = tid, iou
        if best_id is not None and best_iou >= self.iou_keep:
            self._tracks[best_id] = cur
            return best_id
        cx, cy = cur[0] + cur[2] / 2.0, cur[1] + cur[3] / 2.0
        near_id: int | None = None
        near_d = math.inf
        for tid, tb in self._tracks.items():
            d = math.hypot(cx - (tb[0] + tb[2] / 2.0), cy - (tb[1] + tb[3] / 2.0))
            if d < near_d:
                near_id, near_d = tid, d
        if near_id is not None and near_d <= self.switch_dist_frac * max(
            cur[2], cur[3]
        ):
            self._tracks[near_id] = cur
            return near_id
        new_id = self._next_id
        self._next_id += 1
        self._tracks[new_id] = cur
        return new_id

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1


def ema_update(prev: np.ndarray | None, cur: np.ndarray, alpha: float) -> np.ndarray:
    """EMA thuần: ``prev`` là None → trả bản sao ``cur``; ngược lại
    ``alpha·cur + (1 − alpha)·prev``. Shape khác nhau → khởi động lại từ ``cur``."""
    c = np.asarray(cur, dtype=np.float32)
    if prev is None or np.shape(prev) != c.shape:
        return c.copy()
    a = float(np.clip(alpha, 0.0, 1.0))
    return (a * c + (1.0 - a) * np.asarray(prev, dtype=np.float32)).astype(np.float32)


def lab_color_stats(
    face_bgr: np.ndarray,
    maskf: np.ndarray,
    *,
    lab_img: np.ndarray | None = None,
) -> np.ndarray:
    """Thống kê màu LAB bên trong mask: mảng ``(3, 2)`` = [mean, std] mỗi kênh.

    Mask rỗng → lấy toàn crop (đã tài liệu hoá: crop mặt gần như luôn có da).
    """
    m = np.asarray(maskf, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    sel = m > 0.5
    if not np.any(sel):
        sel = np.ones(m.shape, dtype=bool)
    lab = (
        np.asarray(lab_img, dtype=np.float32)
        if lab_img is not None
        else cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    )
    out = np.zeros((3, 2), dtype=np.float32)
    for ch in range(3):
        vals = lab[:, :, ch][sel]
        out[ch] = (float(vals.mean()), float(vals.std()))
    return out


def jitter_std(points_seq: np.ndarray) -> float:
    """Độ rung của chuỗi mốc (px): trung bình std theo trục thời gian.

    ``points_seq`` shape ``(F, N, 2)``; trả mean của std từng toạ độ của từng
    điểm qua ``F`` khung — càng thấp chuỗi càng ổn.

    **Giới hạn (đo 12/2026):** chỉ số này gộp cả CHUYỂN ĐỘNG THẬT của mặt. Với
    chuỗi tịnh tiến 12 px/khung, ``jitter_std`` của mốc thô lên tới 104,9 px dù
    nhiễu chỉ 2 px, nên phần trăm "giảm rung" gần như không đổi khi bật lọc.
    Chỉ dùng cho cảnh tĩnh; với mặt chuyển động phải dùng ``jitter_hf``.
    """
    arr = np.asarray(points_seq, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[-1] != 2:
        raise ValueError("points_seq phải có shape (F, N, 2) với F >= 2.")
    return float(np.mean(np.std(arr, axis=0)))


def jitter_hf(points_seq: np.ndarray) -> float:
    """Độ rung TẦN SỐ CAO (px): std của sai phân bậc hai theo thời gian.

    ``x[t+1] - 2·x[t] + x[t-1]`` triệt tiêu chuyển động đều và nhanh dần đều,
    nên chỉ còn nhiễu giữa các khung — đúng đại lượng bộ lọc One-Euro phải dập.
    Đây là chỉ số dùng để nghiệm thu "giảm jitter ≥ 30 %" trên video có chuyển
    động thật (``jitter_std`` không dùng được cho trường hợp đó).

    Với nhiễu trắng σ, ``jitter_hf ≈ σ·sqrt(6)`` — hệ số cố định nên việc so sánh
    before/after vẫn đúng tỉ lệ.
    """
    arr = np.asarray(points_seq, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 3 or arr.shape[-1] != 2:
        raise ValueError("points_seq phải có shape (F, N, 2) với F >= 3.")
    d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    return float(np.mean(np.std(d2, axis=0)))


class TemporalSwapState:
    """Trạng thái làm mượt theo thời gian cho realtime swap (W1 12/2026).

    - ``smooth_landmarks`` / ``smooth_bbox``: One-Euro (tái dùng semantics
      ``OneEuroLandmarkFilter`` — lọc mạnh khi đứng yên, bám nhanh khi chuyển).
    - ``smooth_mask`` / ``smooth_color_stats``: EMA (``ema_update``).

    Tất cả state là nội bộ; ``reset()`` đưa về trắng.
    """

    def __init__(
        self,
        *,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
        fps: float = 24.0,
        mask_alpha: float = 0.7,
        color_alpha: float = 0.6,
    ) -> None:
        self._lm = OneEuroLandmarkFilter(
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
            fps=fps,
        )
        self._bbox_lm = OneEuroLandmarkFilter(
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
            fps=fps,
        )
        self.mask_alpha = float(mask_alpha)
        self.color_alpha = float(color_alpha)
        self._mask_ema: np.ndarray | None = None
        self._lab_ema: np.ndarray | None = None

    def smooth_landmarks(self, pts: np.ndarray) -> np.ndarray:
        return self._lm.filter(np.asarray(pts, dtype=np.float32))

    def smooth_bbox(self, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """One-Euro trên 2 góc bbox → trả bbox int ổn định (w/h >= 1)."""
        x, y, w, h = (float(v) for v in bbox)
        corners = np.asarray([[x, y], [x + w, y + h]], dtype=np.float32)
        sm = self._bbox_lm.filter(corners)
        return (
            round(float(sm[0, 0])),
            round(float(sm[0, 1])),
            max(1, round(float(sm[1, 0] - sm[0, 0]))),
            max(1, round(float(sm[1, 1] - sm[0, 1]))),
        )

    def smooth_mask(self, maskf: np.ndarray) -> np.ndarray:
        self._mask_ema = ema_update(self._mask_ema, maskf, self.mask_alpha)
        return self._mask_ema.copy()

    def smooth_color_stats(
        self,
        face_bgr: np.ndarray,
        maskf: np.ndarray,
        *,
        lab_img: np.ndarray | None = None,
    ) -> np.ndarray:
        cur = lab_color_stats(face_bgr, maskf, lab_img=lab_img)
        self._lab_ema = ema_update(self._lab_ema, cur, self.color_alpha)
        return self._lab_ema.copy()

    def reset(self) -> None:
        self._lm.reset()
        self._bbox_lm.reset()
        self._mask_ema = None
        self._lab_ema = None


@dataclass
class RealtimeStats:
    """Số đo realtime để hiển thị HUD / kiểm chứng."""

    frames: int = 0
    swaps: int = 0
    last_swap_ms: float = 0.0
    avg_swap_ms: float = 0.0
    mask_refreshes: int = 0
    times: list[float] = field(default_factory=list)

    def record(self, ms: float) -> None:
        self.swaps += 1
        self.last_swap_ms = ms
        self.times.append(ms)
        if len(self.times) > 30:
            self.times.pop(0)
        self.avg_swap_ms = float(np.mean(self.times)) if self.times else 0.0

    @property
    def fps(self) -> float:
        return 1000.0 / self.avg_swap_ms if self.avg_swap_ms > 0 else 0.0


def _gfpgan_restore(
    swapped: np.ndarray, pts: np.ndarray, ref_bgr: np.ndarray
) -> tuple[np.ndarray, bool]:
    """GFPGAN 1.4 phục hồi chi tiết mặt sau khi ghép; trả ``(frame, False)`` nếu thiếu model/lỗi.

    ``pts`` là 5 điểm mốc YuNet (đúng tham số của ``enhance_face``); ``ref_bgr`` là
    khung camera gốc — dùng làm tham chiếu màu để mặt ghép không bị ám xám.
    """
    if not gfpgan_available():
        return swapped, False
    try:
        out, ok = enhance_face(
            swapped, np.asarray(pts, dtype=np.float32), blend=0.62, target_ref_bgr=ref_bgr
        )
        return np.ascontiguousarray(out), bool(ok)
    except Exception:  # noqa: BLE001 - phục hồi là tuỳ chọn, không phá luồng live
        return swapped, False


def _gfpgan_restore_crop(
    crop_bgr: np.ndarray, template_pts: np.ndarray, ref_aligned: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Phục hồi GFPGAN trực tiếp trên crop sinh 256px đã căn template.

    W6 (18/12/2026): đường ``restore=True`` cũ bỏ ``crop_only``, ghép full-frame
    qua Laplacian nửa phân giải rồi chạy GFPGAN trên khung đã mờ, trong khi
    compositor vẫn lấy ``meta["face_crop"]`` chưa phục hồi → độ nét giảm
    0,807→0,513 kèm ~446 ms giật mỗi lần. Chạy GFPGAN trên chính crop đã căn
    (``template_pts`` = 5 mốc template của generator) giữ nguyên đường crop
    nhanh, không đụng khung đầy đủ và trả texture đã phục hồi cho compositor.
    """
    if not gfpgan_available():
        return crop_bgr, False
    try:
        out, ok = enhance_face(
            crop_bgr,
            np.asarray(template_pts, dtype=np.float32),
            blend=0.62,
            target_ref_bgr=ref_aligned,
        )
        return np.ascontiguousarray(out), bool(ok)
    except Exception:  # noqa: BLE001 - phục hồi là tuỳ chọn, không phá luồng live
        return crop_bgr, False


def _reapply_glasses_rim(
    swapped: np.ndarray,
    ref_bgr: np.ndarray,
    mat: np.ndarray,
    rim_mask: np.ndarray,
) -> np.ndarray:
    """Khôi phục lại vành gọng kính gốc sau khi GFPGAN làm nét (tránh mờ/mất gọng)."""
    if swapped.shape[:2] != ref_bgr.shape[:2]:
        return swapped
    inv = cv2.invertAffineTransform(mat)
    h, w = swapped.shape[:2]
    bounds = _warp_crop_roi_bounds(rim_mask.shape[0], rim_mask.shape[1], inv, (h, w), 8)
    if bounds is None:
        return swapped
    x0, y0, x1, y1 = bounds
    rw, rh = x1 - x0, y1 - y0
    inv_roi = inv.copy()
    inv_roi[0, 2] -= float(x0)
    inv_roi[1, 2] -= float(y0)
    warped_rim = cv2.warpAffine(rim_mask, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR)
    soft_rim = np.clip(cv2.GaussianBlur(warped_rim, (0, 0), 0.85), 0.0, 1.0)
    if float(np.max(soft_rim)) <= 0.05:
        return swapped
    out = swapped.copy()
    out[y0:y1, x0:x1] = cv2.blendLinear(
        ref_bgr[y0:y1, x0:x1], swapped[y0:y1, x0:x1], soft_rim, 1.0 - soft_rim
    )
    return out


class RealtimeFaceSwapper:
    """Gắn mặt nguồn vào khung camera với nhịp cập nhật nhanh nhất có thể trên CPU.

    W1 (12/2026) thêm: cổng khung ``frame_gate`` (yaw + che khuất), tracker
    ``IouFaceTracker``, làm mượt ``TemporalSwapState`` và căn chỉnh Umeyama có
    cổng sai số tái chiếu (``align_face_gated``). Khung bị cổng từ chối trả
    ``(None, meta)`` — caller giữ nguyên khung gốc, không swap mặt méo.
    """

    def __init__(
        self,
        source_bgr: np.ndarray,
        *,
        mask_every: int = 8,
        jump_frac: float = 0.08,
        alignment_gate: bool = True,
        model: str = "hyperswap",
        boost: int = 1,
        use_xseg: bool = False,
        use_laplacian: bool = True,
        detect_max_side: int = DETECT_MAX_SIDE,
        async_mask: bool = False,
        restore: bool = False,
        restore_every: int = 1,
        max_reproj_px: float = ALIGN_MAX_REPROJ_PX,
        prefer_model_mask: bool = False,
        instrument: bool = False,
        source_embedding: np.ndarray | None = None,
    ) -> None:
        if model not in {"hyperswap", "inswapper", "facedancer"}:
            raise ValueError(f"model không hỗ trợ: {model!r}")
        if model == "hyperswap":
            if not hyperswap_available():
                raise ValueError(
                    "thiếu hyperswap_1a_256.onnx — chạy scripts/download_neural_swap.py"
                )
        elif model == "facedancer":
            if not facedancer_available():
                raise ValueError(
                    "thiếu facedancer_c_hq.onnx / facedancer_arcface_r50.onnx"
                )
        elif neural_swap_error("inswapper") is not None:
            raise ValueError(
                "thiếu inswapper_128.onnx / emap — chạy scripts/download_neural_swap.py"
            )
        use_cached_emb = (
            source_embedding is not None
            and np.asarray(source_embedding).size == 512
            and bool(np.isfinite(source_embedding).all())
        )
        if use_cached_emb:
            try:
                base = NeuralFaceSwapper(model=model, load_arcface=False)
            except TypeError:
                base = NeuralFaceSwapper(model=model)
        else:
            base = NeuralFaceSwapper(model=model)
        self._model = model
        self._boost = max(1, min(int(boost), 2))
        self._use_xseg = bool(use_xseg)
        self._use_laplacian = bool(use_laplacian)
        self._detect_max_side = max(256, int(detect_max_side))
        if use_cached_emb:
            self._embedding = np.asarray(source_embedding, dtype=np.float32).reshape(1, 512).copy()
        elif (
            model == "hyperswap" and prefer_model_mask and not restore
            and os.environ.get("IMAGEGUARD_LIVE_EMBEDDING_ONLY", "1") == "1"
        ):
            # Fast live blending uses the camera's eyewear and the model mask.
            # Keep the semantic camera fallback independent of donor parsing.
            self._embedding, _ = base.source_identity(source_bgr)
        else:
            self._embedding = base.prepare_source(source_bgr)["embedding"]
        self._filter = OneEuroLandmarkFilter(min_cutoff=1.4, beta=0.05)
        self._mask_every = max(1, mask_every)
        self._jump_frac = float(jump_frac)
        self._mask_cache: dict[str, Any] | None = None
        self._frames_since_mask = 0
        self._prev_pts: np.ndarray | None = None
        # --- W1: gate / tracking / temporal / alignment state ---
        self.alignment_gate = bool(alignment_gate)
        self._tracker = IouFaceTracker()
        self._temporal = TemporalSwapState(min_cutoff=1.4, beta=0.05)
        self._prev_good_mat: np.ndarray | None = None
        self._reuse_streak = 0
        self._prev_mask_full: np.ndarray | None = None
        self._prev_bbox: tuple[int, int, int, int] | None = None
        self._prev_face_id: int | None = None
        self._prev_occ: float | None = None
        self.stats = RealtimeStats()
        self._lock = threading.Lock()
        self._async_mask = bool(async_mask)
        self._restore = bool(restore)
        self._restore_every = max(1, int(restore_every))
        self._max_reproj_px = float(max_reproj_px)
        self._prefer_model_mask = bool(prefer_model_mask)
        self._instrument = bool(instrument)
        self._swap_index = 0
        self._mask_gen = 0
        self._mask_lock = threading.Lock()
        self._mask_thread: threading.Thread | None = None
        self._mask_closing = False
        self._generated_mesh: FaceMeshTracker | None = None
        self._generated_mesh_unavailable = False
        self._generated_fit_errors = 0

    def _ensure_mask_lock(self) -> threading.Lock:
        lock = getattr(self, "_mask_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._mask_lock = lock
        return lock

    def close(self, timeout: float = 2.0) -> None:
        """Dừng luồng nền cập nhật BiSeNet (nếu đang chạy) trước khi đóng."""
        with self._ensure_mask_lock():
            self._mask_closing = True
            t = getattr(self, "_mask_thread", None)
            self._mask_thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)
        if self._lock.acquire(timeout=timeout):
            try:
                mesh = getattr(self, "_generated_mesh", None)
                self._generated_mesh = None
                if mesh is not None:
                    mesh.close()
            finally:
                self._lock.release()

    def _fit_current_crop(
        self, face: np.ndarray, target_mesh: np.ndarray, matrix: np.ndarray
    ) -> tuple[np.ndarray | None, float | None, np.ndarray | None, np.ndarray | None]:
        if (
            getattr(self, "_generated_mesh_unavailable", False)
            or target_mesh.shape not in ((468, 2), (478, 2))
        ):
            return None, None, None, None
        try:
            target = cv2.transform(target_mesh[None], matrix)[0]
            eyes = mesh_anchors(target)[:2]
            if not np.isfinite(eyes).all() or np.linalg.norm(eyes[0] - eyes[1]) < 20.0:
                return None, None, None, None
            tracker = getattr(self, "_generated_mesh", None)
            if tracker is None:
                tracker = FaceMeshTracker(still=True)
                self._generated_mesh = tracker
            detected = tracker.detect(face)
            if detected is not None:
                generated = detected[1]
                offsets = generated_face_offsets(face.shape[:2], generated, target)
                width, opening = lip_opening(np.take(generated, INNER_LIP_CONTOUR, axis=0))
                self._generated_fit_errors = 0
                return (
                    offsets,
                    opening if width >= 10.0 else None,
                    np.take(generated, TEXTURE_ANCHORS, axis=0),
                    generated,
                )
        except Exception:
            # Một lỗi MediaPipe thoáng qua không được khóa fit 3D cả phiên.
            errors = int(getattr(self, "_generated_fit_errors", 0)) + 1
            self._generated_fit_errors = errors
            if errors >= 5:
                self._generated_mesh_unavailable = True
            logging.getLogger(__name__).debug("Generated face landmark fit unavailable", exc_info=True)
        return None, None, None, None

    # ----------------------------------------------------------------- public
    def reset(self) -> None:
        self._reset_face_lost()
        self._generated_mesh_unavailable = False
        self._generated_fit_errors = 0
        self.stats = RealtimeStats()

    def _reset_face_lost(self) -> None:
        self._clear_face_history()
        tracker = getattr(self, "_tracker", None)
        if tracker is not None:
            tracker.reset()

    def _clear_face_history(self) -> None:
        """Discard the old face's filters while retaining the current track assignment."""
        self._filter.reset()
        # An outstanding parser may finish after a new face has filled the cache.
        with self._ensure_mask_lock():
            self._mask_gen = getattr(self, "_mask_gen", 0) + 1
            self._mask_cache = None
        self._frames_since_mask = 0
        self._prev_pts = None
        temporal = getattr(self, "_temporal", None)
        if temporal is not None:
            temporal.reset()
        self._prev_good_mat = None
        self._reuse_streak = 0
        self._prev_mask_full = None
        self._prev_bbox = None
        self._prev_face_id = None
        self._prev_occ = None
        self._last_filter_ts: float | None = None

    def swap(
        self,
        frame_bgr: np.ndarray,
        *,
        crop_only: bool = False,
        mesh_landmarks: np.ndarray | None = None,
        face_detection: FaceDetection | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Trả ``(frame đã gắn mặt, meta)``; ``(None, meta)`` nếu không có mặt
        HOẶC khung bị cổng từ chối (yaw/che khuất — W1 12/2026).

        ``crop_only=True`` trả riêng crop mặt sinh trong ``meta["face_crop"]``
        cho caller tự ghép với khung đích (kể cả khi bật phục hồi GFPGAN:
        crop trả về đã được phục hồi, không rơi về full-frame).
        ``face_detection`` is optional and must belong to ``frame_bgr``, as must its mesh.
        """
        with self._lock:
            t0 = time.perf_counter()
            self.stats.frames += 1
            is_fd = getattr(self, "_model", "hyperswap") == "facedancer"
            has_live_det = crop_only and face_detection is not None
            exact_mesh = has_live_det and mesh_landmarks is not None
            det = face_detection if has_live_det else None
            if det is None:
                det_max = int(getattr(self, "_detect_max_side", DETECT_MAX_SIDE))
                det = (
                    self._detect(frame_bgr)
                    if det_max == DETECT_MAX_SIDE
                    else self._detect(frame_bgr, detect_max_side=det_max)
                )
            if det is None:
                self._reset_face_lost()
                return None, {"face": False, "ms": 0.0}
            bbox, conf, pts = det
            face_id = self._tracker.update(bbox)
            prev_face_id = getattr(self, "_prev_face_id", None)
            if prev_face_id is not None and face_id != prev_face_id:
                self._clear_face_history()
            # Own the filter state even if inference fails before a crop is returned.
            self._prev_face_id = face_id
            raw_pts = np.asarray(pts, dtype=np.float32)
            prev_f_ts = getattr(self, "_last_filter_ts", None)
            elapsed = t0 - prev_f_ts if prev_f_ts is not None else 0.0
            if elapsed >= 0.35:
                self._filter.reset()
            self._last_filter_ts = t0
            if exact_mesh:
                # Exact-frame MediaPipe anchors: avoid One-Euro crop lag during fast turns.
                # Đồng bộ luôn state One-Euro về pose exact để nếu mesh rớt ở frame sau,
                # fallback không trộn pose hiện tại với pose cũ trước chuỗi exact.
                self._filter.reset()
                self._filter.filter(raw_pts)
                pts_f = raw_pts
            else:
                # The live crop worker runs independently of the camera and often
                # receives fewer updates than the filter's nominal 24 FPS.
                dt = elapsed if crop_only and 0.0 < elapsed < 0.35 else None
                pts_f = self._filter.filter(raw_pts, dt=dt)
            jumped = self._jumped(pts_f)
            bbox_s = self._temporal.smooth_bbox(bbox)
            # Che khuất đo trên mask ngữ nghĩa KHUNG TRƯỚC (chỉ slice vùng bbox
            # cũ tương ứng với bbox mới thay vì warpAffine cả khung 720p/1080p).
            gate_mask = None
            if (
                self._prev_mask_full is not None
                and self._prev_bbox is not None
                and _bbox_iou(
                    tuple(float(v) for v in bbox),
                    tuple(float(v) for v in self._prev_bbox),
                )
                >= 0.3
            ):
                px, py, _pw, _ph = (int(v) for v in self._prev_bbox)
                bw_i, bh_i = max(1, int(bbox[2])), max(1, int(bbox[3]))
                mh_f, mw_f = self._prev_mask_full.shape[:2]
                sub_m = np.zeros((bh_i, bw_i), dtype=np.float32)
                sx0, sy0 = max(0, px), max(0, py)
                sx1, sy1 = min(mw_f, px + bw_i), min(mh_f, py + bh_i)
                if sx1 > sx0 and sy1 > sy0:
                    dx0, dy0 = sx0 - px, sy0 - py
                    sub_m[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = (
                        self._prev_mask_full[sy0:sy1, sx0:sx1]
                    )
                gate_mask = sub_m
            gate_ok, yaw_deg, occ_frac, gate_reason = frame_gate(pts_f, bbox, gate_mask)
            # W5 (12/2026): proxy occlusion đo trên mask composite có nền ~0,45
            # (cao hơn ngưỡng tuyệt đối 0,40) nên khung hợp lệ vẫn bị từ chối.
            # Chuyển sang ngưỡng TƯƠNG ĐỐI: chỉ từ chối khi occlusion nhảy vọt
            # so với khung liền trước (tay/vật che đột ngột); khung đầu vẫn
            # fail-closed như cũ.
            prev_occ = getattr(self, "_prev_occ", None)
            if (
                not gate_ok
                and gate_reason == "occlusion"
                and prev_occ is not None
                and occ_frac <= prev_occ + 0.25
            ):
                gate_ok = True
                gate_reason = "ok"
            self._prev_occ = float(occ_frac)
            if not gate_ok:
                # Từ chối có kiểm soát: giữ _prev_mask_full khi cùng mặt bị từ chối
                # tạm thời (yaw/occlusion); chỉ xoá khi tracking lỗi/degenerate.
                if gate_reason == "degenerate":
                    self._prev_mask_full = None
                    self._prev_bbox = None
                ms = (time.perf_counter() - t0) * 1000.0
                return None, {
                    "face": True,
                    "swapped": False,
                    "gate_ok": False,
                    "gate_reason": gate_reason,
                    "yaw_deg": round(float(yaw_deg), 1),
                    "occlusion_frac": round(float(occ_frac), 3),
                    "face_id": face_id,
                    "bbox": [int(v) for v in bbox],
                    "ms": round(ms, 1),
                    "restored": False,
                }
            model_name = getattr(self, "_model", "hyperswap")
            boost = int(getattr(self, "_boost", 1))
            use_xseg = bool(getattr(self, "_use_xseg", False))
            is_hyper = model_name == "hyperswap"
            size = (256 if (is_hyper or is_fd) else 128) * boost
            dst_tpl = _generator_template(model_name, boost)
            align_meta: dict[str, Any] = {}
            if self.alignment_gate:
                # W4: không tái dùng ma trận cũ quá MAX_REUSE_STREAK lần liên tiếp,
                # và không tái dùng ma trận cũ khi đã có detection MediaPipe đúng khung.
                reuse_ok = (self._reuse_streak < MAX_REUSE_STREAK) and not exact_mesh
                try:
                    aligned, mat, align_meta = align_face_gated(
                        frame_bgr,
                        pts_f,
                        dst_tpl,
                        size,
                        max_reproj_px=float(
                            getattr(self, "_max_reproj_px", ALIGN_MAX_REPROJ_PX)
                        ),
                        prev_matrix=self._prev_good_mat if reuse_ok else None,
                    )
                    if align_meta.get("alignment_used_prev"):
                        self._reuse_streak += 1
                    else:
                        self._reuse_streak = 0
                    if not align_meta["alignment_fallback"]:
                        self._prev_good_mat = mat.copy()
                    align_meta["alignment_reuse_streak"] = int(self._reuse_streak)
                    align_meta["alignment_reuse_exhausted"] = bool(
                        not reuse_ok and align_meta["alignment_fallback"]
                    )
                except ValueError:
                    # mốc suy biến (trùng nhau/NaN): Umeyama không định nghĩa
                    # được — đi đường ước lượng cũ, đánh dấu fallback.
                    aligned, mat = _align_face(frame_bgr, pts_f, dst_tpl, size)
                    align_meta = {
                        "alignment_error_px": None,
                        "alignment_fallback": True,
                        "alignment_used_prev": False,
                    }
            else:
                aligned, mat = _align_face(frame_bgr, pts_f, dst_tpl, size)

            instrumented = bool(getattr(self, "_instrument", False))
            stage_crops: dict[str, np.ndarray] = {}
            if instrumented:
                stage_crops["aligned_input"] = aligned.copy()

            def _infer_tile(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
                if is_hyper:
                    return _run_hyperswap(_hyper_session(), self._embedding, tile)
                if is_fd:
                    return _run_facedancer(_facedancer_session(), self._embedding, tile), None
                return _run_inswapper(_inswapper_session(), self._embedding, tile), None

            infer_t0 = time.perf_counter()
            if boost == 1:
                face_bgr, model_mask = _infer_tile(aligned)
            else:
                face_bgr = np.zeros((size, size, 3), np.uint8)
                mask_buf = np.zeros((size, size), np.float32) if is_hyper else None
                saw_mask = False
                for ty in range(boost):
                    for tx in range(boost):
                        sub_bgr, sub_mask = _infer_tile(aligned[ty::boost, tx::boost])
                        face_bgr[ty::boost, tx::boost] = sub_bgr
                        if mask_buf is not None and sub_mask is not None:
                            mask_buf[ty::boost, tx::boost] = sub_mask
                            saw_mask = True
                model_mask = mask_buf if saw_mask else None
            generator_ms = (time.perf_counter() - infer_t0) * 1000.0
            if instrumented:
                stage_crops["generator_raw"] = face_bgr.copy()

            # W6 (18/12/2026): MediaPipe trên crop sinh (~27 ms CPU) là bước đắt
            # nhất sau generator. Chạy nó trên luồng riêng SONG SONG với mask +
            # khớp màu + sharpen + composite (CPU) thay vì chặn tuần tự: đo thực
            # tế 31,3 → 21,1 ms cho cặp (fit + postprocess) trên 256×256.
            # Chỉ đọc `face_bgr` gốc vì các bước sau trả mảng mới, không sửa nó.
            fit_offsets = generated_lip_opening = generated_anchors = generated_mesh = None
            fit_worker: threading.Thread | None = None
            fit_result: dict[str, Any] = {}
            if (
                crop_only
                and mesh_landmarks is not None
                and not getattr(self, "_generated_mesh_unavailable", False)
            ):
                fit_input = face_bgr
                fit_mesh = mesh_landmarks
                fit_matrix = mat

                def _run_generated_fit(
                    _face: np.ndarray = fit_input,
                    _mesh: np.ndarray = fit_mesh,
                    _matrix: np.ndarray = fit_matrix,
                ) -> None:
                    try:
                        fit_result["value"] = self._fit_current_crop(_face, _mesh, _matrix)
                    except Exception:  # noqa: BLE001 - fit là tuỳ chọn, không làm hỏng swap
                        fit_result["value"] = (None, None, None, None)

                if os.environ.get("IMAGEGUARD_LIVE_FIT_ASYNC", "1") == "1":
                    fit_worker = threading.Thread(
                        target=_run_generated_fit, name="LiveGeneratedFit", daemon=True
                    )
                    try:
                        fit_worker.start()
                    except RuntimeError:
                        fit_worker = None
                        fit_result["value"] = self._fit_current_crop(
                            fit_input, fit_mesh, fit_matrix
                        )
                else:
                    # A/B đối chứng (mặc định vẫn bật luồng song song).
                    fit_result["value"] = self._fit_current_crop(
                        fit_input, fit_mesh, fit_matrix
                    )

            ones = np.ones((2, 1), dtype=np.float32)
            pts2_crop = np.hstack([pts_f[:2], ones]) @ mat.T
            scale_512 = 512.0 / float(size)
            eye_centers_512 = (pts2_crop[0] * scale_512, pts2_crop[1] * scale_512)
            use_direct_model_mask = (
                bool(getattr(self, "_prefer_model_mask", False))
                and model_mask is not None
                and float(np.mean(model_mask > 0.3)) >= 0.08
            )
            maskf, pure_skin, lens, rim = self._blend_mask(
                aligned,
                model_mask,
                size,
                jumped,
                eye_centers_512=eye_centers_512,
                use_xseg=use_xseg,
            )
            # EMA mask alpha: dập nhấp nháy biên mask giữa các lần refresh mask
            # ngữ nghĩa (mask_every); bỏ qua khi dùng per-frame model_mask để không tạo bóng mờ khi quay.
            if not use_direct_model_mask:
                maskf = self._temporal.smooth_mask(maskf)
            mask_u8 = (maskf > 0.2).astype(np.uint8) * 255
            synced_skin: np.ndarray | None = pure_skin
            if pure_skin is not None and np.asarray(pure_skin).shape[:2] == aligned.shape[:2]:
                masked_skin = np.asarray(pure_skin, dtype=bool) & (maskf > 0.2)
                if int(np.count_nonzero(masked_skin)) >= 128:
                    synced_skin = masked_skin
            skin_region = _resolve_pure_skin_region(aligned, synced_skin, mask_u8)
            aligned_lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
            stats_mask = skin_region if skin_region is not None else maskf
            lab_stats = self._temporal.smooth_color_stats(
                aligned, stats_mask, lab_img=aligned_lab
            )
            blend_skin = (
                skin_region
                if skin_region is not None and int(np.count_nonzero(skin_region)) >= 128
                else synced_skin
            )
            postprocess_t0 = time.perf_counter()
            face_bgr = _match_pure_skin_lab(
                face_bgr,
                aligned,
                blend_skin,
                mask_u8,
                alpha=0.80 if is_hyper else 0.90,
                target_stats=lab_stats,
                target_lab=aligned_lab,
                use_lut=True,
            )
            if instrumented:
                stage_crops["after_skin_match"] = face_bgr.copy()
            face_bgr = _match_local_shading(
                face_bgr, aligned, maskf, strength=0.60, target_lab=aligned_lab
            )
            if (
                is_hyper
                and os.getenv("IMAGEGUARD_LIVE_SHARPEN", "1") == "1"
            ):
                face_bgr = _sharpen_live_crop(face_bgr, aligned_lab, maskf)
            if instrumented:
                stage_crops["after_local_shading"] = face_bgr.copy()
            postprocess_ms = (time.perf_counter() - postprocess_t0) * 1000.0
            # The live renderer puts back the current glasses rim. A clean
            # crop must not carry reflections from the older inference frame.
            if not crop_only:
                face_bgr = _restore_eyeglass_glare(face_bgr, aligned, lens)
            has_rim = bool(rim is not None and float(np.max(rim)) > 0.05)

            motion_ref = live_motion_reference(aligned) if crop_only else None
            composite_t0 = time.perf_counter()
            swapped, maskf_full = self._composite(
                frame_bgr,
                face_bgr,
                mat,
                bbox_s,
                maskf,
                rim_mask=rim if has_rim else None,
                use_laplacian=bool(getattr(self, "_use_laplacian", True)),
                crop_only=crop_only,
            )
            composite_ms = (time.perf_counter() - composite_t0) * 1000.0
            if fit_worker is not None:
                fit_worker.join()
            if "value" in fit_result:
                fit_offsets, generated_lip_opening, generated_anchors, generated_mesh = (
                    fit_result["value"] or (None, None, None, None)
                )
            if swapped is None:
                self._prev_mask_full = None
                self._prev_bbox = None
                ms = (time.perf_counter() - t0) * 1000.0
                return None, {
                    "face": True,
                    "swapped": False,
                    "gate_ok": False,
                    "gate_reason": "outside_frame",
                    "face_id": face_id,
                    "ms": round(ms, 1),
                }
            restored = False
            if self._should_restore():
                if crop_only:
                    # Live fast path: restore the clean aligned crop itself so
                    # the renderer actually displays it (previously the restored
                    # full frame was discarded and the unsharpened crop shown).
                    face_bgr, restored = _gfpgan_restore_crop(face_bgr, dst_tpl, aligned)
                    if restored:
                        swapped = face_bgr
                else:
                    # GFPGAN 1.4 phục hồi chi tiết da/mắt của generator 256px —
                    # mặt ghép không còn mờ/xám; tham chiếu màu lấy từ khung gốc.
                    # Trên CPU mỗi lần ~3s nên mặc định chạy theo nhịp restore_every.
                    swapped, restored = _gfpgan_restore(swapped, pts_f, frame_bgr)
                    if restored and has_rim and rim is not None:
                        swapped = _reapply_glasses_rim(swapped, frame_bgr, mat, rim)
            self._prev_mask_full = maskf_full
            self._prev_bbox = bbox
            ms = (time.perf_counter() - t0) * 1000.0
            self.stats.record(ms)
            self._prev_pts = pts_f
            if model_name == "hyperswap":
                model_file = hyperswap_path().name
            elif model_name == "inswapper":
                model_file = inswapper_path().name
            else:
                model_file = FACEDANCER_PATH.name
            return swapped, {
                "face": True,
                "swapped": True,
                "conf": round(float(conf), 3),
                "ms": round(ms, 1),
                "fps": round(self.stats.fps, 2),
                "engine_selected": model_name,
                "engine_effective": model_name,
                "model_file": model_file,
                "boost": boost,
                "input_size": size,
                "detect_max_side": int(getattr(self, "_detect_max_side", DETECT_MAX_SIDE)),
                "providers": active_session_providers(),
                "generator_ms": round(generator_ms, 1),
                "postprocess_ms": round(postprocess_ms, 1),
                "composite_ms": round(composite_ms, 1),
                **({"stage_crops": stage_crops} if instrumented else {}),
                "bbox": [int(v) for v in bbox],
                "bbox_smooth": [int(v) for v in bbox_s],
                "face_id": face_id,
                "gate_ok": True,
                "gate_reason": gate_reason,
                "yaw_deg": round(float(yaw_deg), 1),
                "occlusion_frac": round(float(occ_frac), 3),
                "landmarks": np.asarray(pts_f, dtype=np.float32).tolist(),
                "maskf": maskf_full,
                "face_crop": face_bgr,
                "crop_mat": mat,
                "crop_mask": maskf,
                "crop_rim": rim if has_rim else None,
                **({"motion_ref": motion_ref} if motion_ref is not None else {}),
                **({"crop_fit_offsets": fit_offsets} if fit_offsets is not None else {}),
                "generated_lip_opening": generated_lip_opening,
                "generated_anchors": generated_anchors,
                "generated_mesh": generated_mesh,
                "glasses_rim": has_rim,
                "mask_cached": self._mask_cache is not None,
                "restored": restored,
                **({"crop_only": True} if crop_only else {}),
                **align_meta,
                "lab_stats": [[round(float(v), 2) for v in row] for row in lab_stats],
            }

    def _should_restore(self) -> bool:
        """Quyết định lần swap này có chạy GFPGAN không (theo nhịp ``restore_every``).

        Lần swap đầu luôn phục hồi để người dùng thấy ngay chất lượng; sau đó
        cách nhau ``restore_every`` lần (ví dụ 3) để giữ nhịp live trên CPU.
        Dùng ``getattr`` để các instance dựng bằng ``__new__`` (test) vẫn an toàn.
        """
        if not getattr(self, "_restore", False):
            return False
        self._swap_index = getattr(self, "_swap_index", 0) + 1
        every = max(1, int(getattr(self, "_restore_every", 1)))
        return self._swap_index == 1 or self._swap_index % every == 0

    # ---------------------------------------------------------------- internal
    @staticmethod
    def _detect(frame_bgr: np.ndarray, *, detect_max_side: int = DETECT_MAX_SIDE):
        h, w = frame_bgr.shape[:2]
        if max(h, w) > detect_max_side:
            s = detect_max_side / max(h, w)
            small = cv2.resize(
                frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA
            )
            det = detect_primary_face_details(small, detect_max_side)
            if det is None:
                return None
            bbox, conf, pts = det
            inv = 1.0 / s
            bbox = tuple(round(v * inv) for v in bbox)  # type: ignore[assignment]
            return bbox, conf, np.asarray(pts, dtype=np.float64) * inv
        return detect_primary_face_details(frame_bgr, detect_max_side)

    def _jumped(self, pts: np.ndarray) -> bool:
        if self._prev_pts is None:
            return True
        d = float(np.mean(np.linalg.norm(pts - self._prev_pts, axis=1)))
        eye = float(np.linalg.norm(pts[1] - pts[0])) or 1.0
        return d > self._jump_frac * eye

    def _blend_mask(
        self,
        aligned: np.ndarray,
        model_mask: np.ndarray | None,
        size: int,
        jumped: bool,
        eye_centers_512: tuple[np.ndarray, np.ndarray] | None = None,
        *,
        use_xseg: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Mask ngữ nghĩa (BiSeNet) cache; ưu tiên ``model_mask`` trực tiếp nếu được bật."""
        if (
            getattr(self, "_prefer_model_mask", False)
            and model_mask is not None
            and float(np.mean(model_mask > 0.3)) >= 0.08
        ):
            m = np.clip(np.asarray(model_mask, dtype=np.float32), 0.0, 1.0).copy()
            m[:2, :] = 0.0
            m[-2:, :] = 0.0
            m[:, :2] = 0.0
            m[:, -2:] = 0.0
            return m, None, None, None
        mask_lock = self._ensure_mask_lock()
        with mask_lock:
            cached = self._mask_cache
        need = (
            cached is None
            or jumped
            or self._frames_since_mask >= self._mask_every
        )
        if need:
            if (
                getattr(self, "_async_mask", False)
                and cached is not None
                and not getattr(self, "_mask_closing", False)
            ):
                with mask_lock:
                    cur_thread = getattr(self, "_mask_thread", None)
                    running = cur_thread is not None and cur_thread.is_alive()
                    if not running:
                        aligned_copy = aligned.copy()
                        eyes_copy = (
                            (eye_centers_512[0].copy(), eye_centers_512[1].copy())
                            if eye_centers_512 is not None
                            else None
                        )
                        mask_gen_now = getattr(self, "_mask_gen", 0)

                        def _bg_parse() -> None:
                            try:
                                from imageguard.evaluation.neural_swap import (
                                    _parse_crop_semantics,
                                )

                                sem, pure_skin, lens, rim = _parse_crop_semantics(
                                    aligned_copy,
                                    pts68_crop=None,
                                    eye_centers_512=eyes_copy,
                                    use_xseg=use_xseg,
                                )
                                if sem is not None:
                                    with mask_lock:
                                        if (
                                            not getattr(self, "_mask_closing", False)
                                            and getattr(self, "_mask_gen", 0)
                                            == mask_gen_now
                                        ):
                                            self._mask_cache = {
                                                "mask": sem,
                                                "pure_skin": pure_skin,
                                                "lens": lens,
                                                "rim": rim,
                                            }
                                            self.stats.mask_refreshes += 1
                            except Exception:  # noqa: BLE001, S110 - mask ngữ nghĩa là tuỳ chọn
                                pass

                        t = threading.Thread(
                            target=_bg_parse,
                            name="BiSeNetAsyncMask",
                            daemon=True,
                        )
                        self._mask_thread = t
                        t.start()
                self._frames_since_mask = 0
            else:
                try:
                    from imageguard.evaluation.neural_swap import _parse_crop_semantics

                    sem, pure_skin, lens, rim = _parse_crop_semantics(
                        aligned,
                        pts68_crop=None,
                        eye_centers_512=eye_centers_512,
                        use_xseg=use_xseg,
                    )
                    if sem is not None:
                        with mask_lock:
                            self._mask_cache = {
                                "mask": sem,
                                "pure_skin": pure_skin,
                                "lens": lens,
                                "rim": rim,
                            }
                            self.stats.mask_refreshes += 1
                except Exception:  # noqa: BLE001 - mask ngữ nghĩa là tuỳ chọn
                    with mask_lock:
                        self._mask_cache = None
                self._frames_since_mask = 0
        self._frames_since_mask += 1
        with mask_lock:
            cached_now = self._mask_cache
        if cached_now is not None:
            return (
                cached_now["mask"],
                cached_now["pure_skin"],
                cached_now["lens"],
                cached_now["rim"],
            )
        if model_mask is not None:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            return (
                np.maximum(model_mask, cv2.dilate(model_mask, k) * 0.85),
                None,
                None,
                None,
            )
        m = np.zeros((size, size), np.uint8)
        cv2.ellipse(
            m,
            (size // 2, round(size * 0.51)),
            (round(size * 0.47), round(size * 0.55)),
            0,
            0,
            360,
            255,
            -1,
        )
        return m.astype(np.float32) / 255.0, None, None, None

    @staticmethod
    def _composite(
        frame_bgr,
        face_bgr,
        mat,
        bbox,
        maskf_crop,
        *,
        rim_mask: np.ndarray | None = None,
        use_laplacian: bool = True,
        crop_only: bool = False,
    ):
        inv = cv2.invertAffineTransform(mat)
        h, w = frame_bgr.shape[:2]
        sigma = max(2.0, 0.015 * float(min(bbox[2], bbox[3])))
        pad = max(24 if use_laplacian else 16, math.ceil(4.5 * sigma) + 4)
        bounds = _warp_crop_roi_bounds(
            maskf_crop.shape[0], maskf_crop.shape[1], inv, (h, w), pad
        )
        if bounds is None:
            return (None if crop_only else frame_bgr.copy()), np.zeros((h, w), dtype=np.float32)
        x0, y0, x1, y1 = bounds
        rw, rh = x1 - x0, y1 - y0
        inv_roi = inv.copy()
        inv_roi[0, 2] -= float(x0)
        inv_roi[1, 2] -= float(y0)
        mask_roi = cv2.warpAffine(maskf_crop, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR)
        if not use_laplacian and max(rw, rh) > 160 and sigma >= 2.5:
            # Blur mask tần số thấp trên lưới 1/2 giúp tiết kiệm ~60% thời gian CPU.
            mw, mh = max(16, rw // 2), max(16, rh // 2)
            m_half = cv2.resize(mask_roi, (mw, mh), interpolation=cv2.INTER_AREA)
            m_half = cv2.GaussianBlur(m_half, (0, 0), sigma * 0.5)
            mask_roi = np.clip(
                cv2.resize(m_half, (rw, rh), interpolation=cv2.INTER_LINEAR), 0.0, 1.0
            )
        else:
            mask_roi = np.clip(cv2.GaussianBlur(mask_roi, (0, 0), sigma), 0.0, 1.0)
        maskf = np.zeros((h, w), dtype=np.float32)
        maskf[y0:y1, x0:x1] = mask_roi
        if crop_only:
            # The live tracker pastes the clean crop itself. Keep the projected mask
            # for the next occlusion check and skip reconstructing the same BGR frame.
            return face_bgr, maskf

        roi_frame = frame_bgr[y0:y1, x0:x1]
        warp_flag = cv2.INTER_CUBIC if use_laplacian else cv2.INTER_LINEAR
        warped_roi = cv2.warpAffine(
            face_bgr,
            inv_roi,
            (rw, rh),
            flags=warp_flag,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if use_laplacian:
            if min(rw, rh) >= 256:
                # W5 (12/2026): pha Laplacian trên lưới 1/2 rồi nội suy lại — biên
                # mask là thành phần tần số thấp nên chất lượng biên gần như không
                # đổi, chi phí giảm ~4 lần (đo cProfile 64 ms → ~16 ms mỗi swap).
                hw, hh = max(64, rw // 2), max(64, rh // 2)
                roi_h = cv2.resize(roi_frame, (hw, hh), interpolation=cv2.INTER_AREA)
                warp_h = cv2.resize(warped_roi, (hw, hh), interpolation=cv2.INTER_AREA)
                mask_h = cv2.resize(mask_roi, (hw, hh), interpolation=cv2.INTER_AREA)
                blend_h = laplacian_pyramid_blend(roi_h, warp_h, mask_h, levels=2)
                blend_h = _taper_laplacian_below_face(roi_h, blend_h, mask_h, width=sigma)
                blended_roi = cv2.resize(
                    blend_h, (rw, rh), interpolation=cv2.INTER_LINEAR
                )
            else:
                blended_roi = laplacian_pyramid_blend(
                    roi_frame, warped_roi, mask_roi, levels=2
                )
                blended_roi = _taper_laplacian_below_face(
                    roi_frame, blended_roi, mask_roi, width=2.0 * sigma
                )
            if rim_mask is not None:
                warped_rim = cv2.warpAffine(rim_mask, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR)
                soft_rim = np.clip(cv2.GaussianBlur(warped_rim, (0, 0), 0.85), 0.0, 1.0)
                if float(np.max(soft_rim)) > 0.05:
                    blended_roi = cv2.blendLinear(
                        roi_frame, blended_roi, soft_rim, 1.0 - soft_rim
                    )
        else:
            eff_mask = mask_roi
            if rim_mask is not None:
                warped_rim = cv2.warpAffine(rim_mask, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR)
                soft_rim = np.clip(cv2.GaussianBlur(warped_rim, (0, 0), 0.85), 0.0, 1.0)
                if float(np.max(soft_rim)) > 0.05:
                    eff_mask = np.ascontiguousarray(mask_roi * (1.0 - soft_rim), dtype=np.float32)
            blended_roi = cv2.blendLinear(
                warped_roi, roi_frame, eff_mask, 1.0 - eff_mask
            )
        out = frame_bgr.copy()
        out[y0:y1, x0:x1] = blended_roi
        return out, maskf


class AsyncRealtimeSwapper:
    """Pipeline 2 luồng bất đồng bộ (producer/consumer) bọc ``RealtimeFaceSwapper``.

    Luồng chính (camera/UI) gọi ``submit(frame)`` không bị chặn (chỉ giữ khung
    mới nhất để độ trễ luôn tối thiểu — không tích hàng đợi) và đọc kết quả mới
    nhất qua ``latest()``. Luồng nền giữ GPU bão hòa liên tục.
    """

    def __init__(self, swapper: RealtimeFaceSwapper) -> None:
        self._swapper = swapper
        self._cond = threading.Condition()
        self._pending: np.ndarray | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_meta: dict[str, Any] = {}
        self._processed: int = 0
        self._dropped: int = 0
        self._busy: bool = False
        self._stop = False
        self._worker = threading.Thread(
            target=self._loop, name="AsyncRealtimeSwapper", daemon=True
        )
        self._worker.start()

    def submit(self, frame_bgr: np.ndarray) -> None:
        """Đưa khung mới vào khe chờ; nếu khung cũ chưa kịp chạy thì thay bằng khung mới."""
        with self._cond:
            if self._stop:
                return
            if self._pending is not None:
                self._dropped += 1
            self._pending = frame_bgr
            self._cond.notify()

    def latest(self) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Lấy khung đã ghép mới nhất cùng metadata (không chặn luồng hiển thị)."""
        with self._cond:
            return self._latest_frame, dict(self._latest_meta)

    def flush(self, timeout: float = 5.0) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Chờ luồng nền xử lý xong khung đang chờ và khung đang chạy (dùng cho test/benchmark)."""
        deadline = time.perf_counter() + float(timeout)
        with self._cond:
            while (self._pending is not None or self._busy) and not self._stop:
                if not self._worker.is_alive():
                    break
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            return self._latest_frame, dict(self._latest_meta)

    @property
    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "processed": self._processed,
                "dropped": self._dropped,
                "avg_swap_ms": round(self._swapper.stats.avg_swap_ms, 2),
                "fps": round(self._swapper.stats.fps, 2),
            }

    def close(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        self._worker.join(timeout=timeout)
        close_swapper = getattr(self._swapper, "close", None)
        if callable(close_swapper):
            close_swapper(timeout=timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _loop(self) -> None:
        try:
            while True:
                out: np.ndarray | None = None
                meta: dict[str, Any] = {}
                with self._cond:
                    while self._pending is None and not self._stop:
                        self._cond.wait()
                    if self._stop:
                        return
                    frame = self._pending
                    self._pending = None
                    self._busy = True
                try:
                    if frame is not None:
                        out, meta = self._swapper.swap(frame)
                except Exception as exc:  # noqa: BLE001 - giữ worker sống khi lỗi 1 khung
                    out = None
                    meta = {"error": type(exc).__name__, "swapped": False}
                finally:
                    with self._cond:
                        self._busy = False
                        if out is not None:
                            self._latest_frame = out
                        self._latest_meta = meta
                        self._processed += 1
                        self._cond.notify_all()
        finally:
            with self._cond:
                self._stop = True
                self._busy = False
                self._cond.notify_all()
