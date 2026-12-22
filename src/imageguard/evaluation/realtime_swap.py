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
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Self

import cv2
import numpy as np

from imageguard.evaluation.eye_detail import (
    apply_donor_eye_detail_crop,
    prepare_donor_eye_detail,
)
from imageguard.evaluation.face_mesh import (
    INNER_LIP_CONTOUR,
    TEXTURE_ANCHORS,
    FaceDetection,
    FaceMeshTracker,
    generated_face_offsets,
    generated_face_offsets_status,
    lip_opening,
    mesh_anchors,
)
from imageguard.evaluation.face_swap_demo import laplacian_pyramid_blend
from imageguard.evaluation.live_metric_pose import (
    LiveMetricPose,
    donor_neutralization_enabled,
    metric_pose_enabled,
)
from imageguard.evaluation.neural_swap import (
    ALIGN_MAX_REPROJ_PX,
    FACEDANCER_PATH,
    GHOST2_PATH,
    GHOST3_PATH,
    HIFI_PATH,
    RESWAPPER_PATH,
    SWAP_PROVIDER_ENV,
    NeuralFaceSwapper,
    OneEuroLandmarkFilter,
    _align_face,
    _facedancer_session,
    _generator_template,
    _ghost2_session,
    _ghost3_session,
    _gpen_session,
    _hifi_session,
    _hyper_session,
    _inswapper_session,
    _match_local_shading,
    _match_pure_skin_lab,
    _resolve_pure_skin_region,
    _restore_eyeglass_glare,
    _reswapper_session,
    _run_facedancer,
    _run_ghost,
    _run_gpen_256,
    _run_hififace,
    _run_hyperswap,
    _run_inswapper,
    _run_reswapper,
    _taper_laplacian_below_face,
    _warp_crop_roi_bounds,
    active_session_providers,
    align_face_gated,
    enhance_face,
    facedancer_available,
    gfpgan_available,
    gpen_available,
    hyperswap_available,
    hyperswap_path,
    inswapper_path,
    neural_swap_error,
    normalize_swap_model,
)
from imageguard.evaluation.tracker_compositor import live_motion_reference
from imageguard.forensics.ml.face_detect import detect_primary_face_details

DETECT_MAX_SIDE = 640
_DEFAULT_GENERATED_FACE_OFFSETS = generated_face_offsets


def _donor_bank_embedding(bank: Any, yaw_deg: float) -> np.ndarray:
    """Return a validated ``(1, 512)`` embedding from a donor bank query."""
    if not math.isfinite(float(yaw_deg)):
        raise ValueError("yaw_deg không hữu hạn")
    emb = np.asarray(bank.query(float(yaw_deg)), dtype=np.float32).reshape(1, -1)
    if emb.shape != (1, 512) or not np.isfinite(emb).all():
        raise ValueError(f"donor_bank trả embedding không hợp lệ: shape={emb.shape}")
    return np.ascontiguousarray(emb)


def _fit_crop_offsets(
    shape: tuple[int, int], generated_mesh: np.ndarray, target_mesh: np.ndarray
) -> np.ndarray | None:
    """Return a warp field, using zeros when the generated mesh is already aligned.

    ``generated_face_offsets`` returns ``None`` both for an already-aligned face
    (error < 1.25 px) and for a rejected fit. Callers need to distinguish the
    two: the aligned case is valid geometry and must keep ``crop_fit_offsets``
    so the Studio v2 completeness gate does not discard the crop.
    """
    if generated_face_offsets is not _DEFAULT_GENERATED_FACE_OFFSETS:
        # Respect test/override hooks that replace the public function.
        return generated_face_offsets(shape, generated_mesh, target_mesh)
    offsets, reason = generated_face_offsets_status(shape, generated_mesh, target_mesh)
    if offsets is None and reason == "aligned":
        return np.zeros((*shape, 2), dtype=np.float32)
    return offsets

# ---------------------------------------------------------------------------
# W1 (12/2026): frame gate / IoU tracking / làm mượt theo thời gian.
# Không thêm phụ thuộc ngoài (chỉ cv2 + numpy) và không đổi hành vi caller cũ
# không chọn đường mới.
# ---------------------------------------------------------------------------

# Ngưỡng cổng khung (frame gate).
GATE_YAW_DEG = 60.0
# Crop safety limit for the legacy template only. It does not measure yaw.
_MAX_HORIZONTAL_OFFSET = 0.62 * math.sin(math.radians(GATE_YAW_DEG))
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
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Khôi phục độ nét vi mô trên kênh độ sáng L (LAB) cho crop realtime.

    Tránh hiện tượng mặt ghép bị nhòe/nhựa khi tắt GFPGAN:
    1) Unsharp luminance giới hạn biên độ (chống halo quanh gọng kính/lông mày).
    2) Giảm truyền hạt từ camera vào da phẳng, giữ nét ở cạnh rõ trên mặt sinh.
    """
    if (
        strength <= 0.0
        or face_bgr.ndim != 3
        or target_lab.ndim != 3
        or face_bgr.shape[:2] != target_lab.shape[:2]
        or maskf.shape[:2] != face_bgr.shape[:2]
    ):
        return face_bgr
    lab_f = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    if not _sharpen_live_lab(lab_f, target_lab, maskf, strength=strength):
        return face_bgr
    return cv2.cvtColor(cv2.convertScaleAbs(lab_f), cv2.COLOR_LAB2BGR)


def _local_shading_lab_live(
    face_bgr: np.ndarray,
    target_bgr: np.ndarray,
    maskf: np.ndarray,
    strength: float,
    *,
    target_lab: np.ndarray | None,
) -> np.ndarray | None:
    """Same low-frequency Lab shading as ``neural_swap._local_shading_lab``.

    Uses OpenCV in-place multiplies/divides instead of NumPy channel
    broadcasts on the 64x64 field and keeps every operand bit-identical.
    """
    if strength <= 0.0:
        return None
    size = int(face_bgr.shape[0])
    m = np.clip(np.asarray(maskf, dtype=np.float32), 0.0, 1.0)
    if m.ndim == 3:
        m = m[:, :, 0]
    m_bin = (m > 0.15).astype(np.float32)
    if float(m_bin.sum()) < 64.0:
        return None
    sigma = max(12.0, size * 0.14)
    f_lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    t_lab = (
        np.asarray(target_lab, dtype=np.float32)
        if target_lab is not None
        else cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    )
    h_in, w_in = face_bgr.shape[:2]
    max_dim = max(h_in, w_in)
    if max_dim > 64:
        sc = 64.0 / float(max_dim)
        sw = max(8, round(w_in * sc))
        sh = max(8, round(h_in * sc))
        sigma_s = max(2.0, sigma * sc)
        m_s = cv2.resize(m_bin, (sw, sh), interpolation=cv2.INTER_AREA)
        den_s = cv2.GaussianBlur(m_s, (0, 0), sigma_s) + 1e-4
        f_s = cv2.resize(f_lab, (sw, sh), interpolation=cv2.INTER_AREA)
        t_s = cv2.resize(t_lab, (sw, sh), interpolation=cv2.INTER_AREA)
        m_s3 = cv2.merge((m_s, m_s, m_s))
        delta_s = cv2.multiply(cv2.subtract(t_s, f_s), m_s3)
        delta_s = cv2.GaussianBlur(delta_s, (0, 0), sigma_s)
        den_s3 = cv2.merge((den_s, den_s, den_s))
        cv2.divide(delta_s, den_s3, dst=delta_s)
        cv2.multiply(
            delta_s, (strength, 0.55 * strength, 0.55 * strength), dst=delta_s
        )
        delta = cv2.resize(delta_s, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        cv2.multiply(delta, cv2.merge((m, m, m)), dst=delta)
        cv2.add(f_lab, delta, dst=f_lab)
        np.clip(f_lab, 0.0, 255.0, out=f_lab)
    else:
        den = cv2.GaussianBlur(m_bin, (0, 0), sigma) + 1e-4
        for ch, gain in ((0, strength), (1, 0.55 * strength), (2, 0.55 * strength)):
            f_low = cv2.GaussianBlur(f_lab[:, :, ch] * m_bin, (0, 0), sigma) / den
            t_low = cv2.GaussianBlur(t_lab[:, :, ch] * m_bin, (0, 0), sigma) / den
            f_lab[:, :, ch] = np.clip(
                f_lab[:, :, ch] + gain * (t_low - f_low) * m,
                0.0,
                255.0,
            )
    return f_lab


def _sharpen_live_lab(
    lab_f: np.ndarray,
    target_lab: np.ndarray,
    maskf: np.ndarray,
    *,
    strength: float = 1.0,
) -> bool:
    """Restore lightness micro-structure and suppress speckle only on noisy flat skin."""
    l_f, a_f, b_f = cv2.split(lab_f)
    l_t = cv2.extractChannel(target_lab, 0)
    blur_fine = cv2.GaussianBlur(l_f, (0, 0), 0.68)
    blur_f = cv2.GaussianBlur(l_f, (0, 0), 1.15)

    detail_f = np.subtract(l_f, blur_f)
    np.clip(detail_f, -24.0, 24.0, out=detail_f)
    speckle = np.subtract(l_f, blur_fine)
    np.abs(speckle, out=speckle)
    speckle_energy = cv2.blur(speckle, (5, 5), dst=speckle)

    # blur_fine is no longer needed: reuse its storage for coherent_mid.
    np.subtract(blur_fine, blur_f, out=blur_fine)
    np.clip(blur_fine, -18.0, 18.0, out=blur_fine)

    blur_t = cv2.GaussianBlur(l_t, (0, 0), 0.82)
    np.subtract(l_t, blur_t, out=l_t)
    np.clip(l_t, -7.0, 7.0, out=l_t)
    tmp = blur_t  # free buffer: blur_t is dead once hf_t is in l_t

    m = np.clip(maskf, 0.0, 1.0)
    span = cv2.morphologyEx(blur_f, cv2.MORPH_GRADIENT, None, dst=blur_f)

    flat = np.subtract(6.5, span)
    flat *= 0.25
    np.clip(flat, 0.0, 1.0, out=flat)
    speckle_energy -= 0.55
    speckle_energy *= 0.85
    np.clip(speckle_energy, 0.0, 1.0, out=speckle_energy)
    flat *= speckle_energy

    # span is no longer needed after flat: reuse its storage for edge.
    span -= 1.5
    span /= 5.5
    np.clip(span, 0.0, 1.0, out=span)
    edge = span

    # Keep the original operation order so the float32 result stays bit-exact.
    np.multiply(edge, 1.10, out=speckle_energy)
    gain_edge = speckle_energy
    delta = np.multiply(gain_edge, detail_f)

    np.subtract(1.0, flat, out=tmp)
    tmp *= 0.52
    np.multiply(edge, 0.5, out=gain_edge)
    np.subtract(1.0, gain_edge, out=gain_edge)
    np.multiply(tmp, gain_edge, out=tmp)
    gain_edge[:] = tmp
    gain_edge *= blur_fine
    np.add(delta, gain_edge, out=delta)

    np.multiply(flat, 0.68, out=gain_edge)
    gain_edge *= detail_f
    np.subtract(delta, gain_edge, out=delta)

    np.multiply(edge, 0.30, out=tmp)
    np.multiply(flat, 0.5, out=gain_edge)
    np.subtract(1.0, gain_edge, out=gain_edge)
    gain_edge *= 0.04
    np.add(tmp, gain_edge, out=tmp)
    tmp *= l_t
    np.add(delta, tmp, out=delta)
    delta *= m
    if strength < 1.0:
        delta *= float(strength)

    if max(float(delta.max()), -float(delta.min())) < 0.35:
        return False
    np.add(l_f, delta, out=l_f)
    np.clip(l_f, 0.0, 255.0, out=l_f)

    np.multiply(flat, m, out=m)
    m *= 0.75 * float(strength) if strength < 1.0 else 0.75
    weight = m

    factor = tmp
    for chroma in (a_f, b_f):
        # Protect colour boundaries even when they have little luma contrast.
        # The exact 1:2:1 kernel preserves constant colour planes.
        residual = cv2.GaussianBlur(chroma, (3, 3), 0)
        residual -= chroma
        np.abs(residual, out=factor)
        np.subtract(12.0, factor, out=factor)
        factor *= 0.2
        np.clip(factor, 0.0, 1.0, out=factor)
        residual *= weight
        residual *= factor
        chroma += residual

    lab_f[:] = cv2.merge((l_f, a_f, b_f))
    return True


def _shade_and_sharpen_live_crop(
    face: np.ndarray,
    aligned: np.ndarray,
    target_lab: np.ndarray,
    mask: np.ndarray,
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Keep live lighting and texture in Lab until both adjustments are done."""
    lab = _local_shading_lab_live(face, aligned, mask, 0.60, target_lab=target_lab)
    if lab is None:
        return _sharpen_live_crop(face, target_lab, mask, strength=strength)
    _sharpen_live_lab(lab, target_lab, mask, strength=strength)
    return cv2.cvtColor(cv2.convertScaleAbs(lab), cv2.COLOR_LAB2BGR)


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


def _yaw_solvepnp(
    pts5: np.ndarray, bbox: tuple[int, int, int, int], *, backup: bool = False,
) -> float | None:
    """Estimate yaw on the five-point camera model when no dense pose is available."""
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
        points = np.ascontiguousarray(pts5, dtype=np.float64).reshape(5, 2)
        if backup:
            # Refit the same five projections on this frame. Nose offset
            # alone confuses pitch and roll with a large horizontal turn.
            count, rotations, translations, _ = cv2.solvePnPGeneric(
                POSE_MODEL_3D_5, points, k_mat, None, flags=cv2.SOLVEPNP_EPNP,
            )
            if not count:
                return None
            r_vec, t_vec = cv2.solvePnPRefineLM(
                POSE_MODEL_3D_5, points, k_mat, None, rotations[0], translations[0],
            )
        else:
            ok, r_vec, t_vec = cv2.solvePnP(
                POSE_MODEL_3D_5, points, k_mat, None, flags=cv2.SOLVEPNP_SQPNP,
            )
            if not ok:
                return None
        if not np.isfinite(r_vec).all() or not np.isfinite(t_vec).all():
            return None
        rot = np.asarray(cv2.Rodrigues(r_vec)[0], dtype=np.float64)
        if not np.all(POSE_MODEL_3D_5 @ rot[2] + t_vec[2, 0] > 0):
            return None
    except cv2.error:
        return None
    # R = Rz(roll)·Ry(yaw)·Rx(pitch) → yaw từ hàng thứ 3 của R.
    return math.degrees(math.atan2(-rot[2, 0], math.hypot(rot[2, 1], rot[2, 2])))


def frame_gate(
    pts5: np.ndarray,
    bbox: tuple[int, int, int, int],
    semantic_mask: np.ndarray | None = None,
    *,
    metric_yaw_deg: float | None = None,
) -> tuple[bool, float, float, str]:
    """Cổng khung cho realtime swap (W1 12/2026; sửa theo advisor 12/2026).

    Trả ``(ok, yaw_deg, occlusion_frac, reason)``:

    - ``yaw_deg``: ưu tiên góc của tư thế 3D đã kiểm tra trên cùng khung.
      Khi thiếu tư thế, dùng SQPnP với mô hình 3D năm điểm.
      Nếu SQPnP thất bại, thử EPnP và tinh chỉnh sai số chiếu lại.
      Nếu cả hai thất bại, bỏ qua khung với lý do ``degenerate``.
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
            sub = m_arr
        else:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(mw, int(x + w)), min(mh, int(y + h))
            sub = (
                m_arr[y0:y1, x0:x1]
                if (x1 > x0 and y1 > y0)
                else None
            )
        if sub is not None and sub.size > 0:
            # A prepared gate may be a strided view. Compare it in place
            # without packing float32 rows or summing booleans as doubles.
            covered = np.count_nonzero(sub.astype(np.float32, copy=False) > 0.5)
            occ = 1.0 - covered / sub.size
        else:
            occ = 1.0  # bbox nằm ngoài mask: coi như toàn bộ bị che

    pts = np.asarray(pts5, dtype=np.float64).reshape(-1, 2)
    d_eyes = (
        float(np.linalg.norm(pts[1] - pts[0]))
        if pts.shape[0] >= 2 and np.isfinite(pts[:2]).all()
        else 0.0
    )
    if (
        pts.shape[0] != 5
        or not np.isfinite(pts).all()
        or w <= 1.0
        or h <= 1.0
        or d_eyes < 1.0  # mặt "sụp" — không ước lượng yaw được
    ):
        return False, 0.0, float(occ), "degenerate"
    # Mặt quá nhỏ: abstention (ưu tiên SAU degenerate — dữ liệu hỏng phải báo trước).
    if min(w, h) < GATE_MIN_FACE_SIDE:
        return False, 0.0, float(occ), "small_face"
    if metric_yaw_deg is not None and math.isfinite(metric_yaw_deg):
        yaw = metric_yaw_deg
        bad_yaw = abs(yaw) > GATE_YAW_DEG
    else:
        yaw = _yaw_solvepnp(pts, bbox)
        if yaw is None:
            yaw = _yaw_solvepnp(pts, bbox, backup=True)
            if yaw is None:
                return False, 0.0, float(occ), "degenerate"
        # The generic 5-point crop has no depth information for the far eye.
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
    m = np.asarray(maskf)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.dtype == np.bool_:
        sel_u8 = m.astype(np.uint8)
    elif m.dtype == np.float32:
        sel_u8 = cv2.compare(m, 0.5, cv2.CMP_GT)
    else:
        sel_u8 = (np.asarray(m, dtype=np.float32) > 0.5).astype(np.uint8)
    if not np.any(sel_u8):
        sel_u8 = np.ones(m.shape[:2], dtype=np.uint8)
    lab = (
        np.asarray(lab_img, dtype=np.float32)
        if lab_img is not None
        else cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    )
    means, deviations = cv2.meanStdDev(lab, mask=sel_u8)
    return np.hstack((means, deviations)).astype(np.float32)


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


def _restore_live_detail(crop: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """Recover mid-scale edge contrast without reusing an older pose or its rims."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Suppress fine noise and limit halos on strong edges. Add one signed
    # correction to all channels to keep the local skin colour stable.
    fine = cv2.GaussianBlur(gray, (5, 5), 0.85)
    detail = cv2.subtract(fine, cv2.GaussianBlur(fine, (11, 11), 2.1))
    weight = np.clip((np.abs(detail) - 1.0) * 0.25, 0.0, 1.0)
    weight *= np.clip(mask, 0.0, 1.0)
    detail *= weight * 0.65
    np.clip(detail, -8.0, 8.0, out=detail)
    if cv2.norm(detail, cv2.NORM_INF) < 0.5:
        return crop, False
    return cv2.add(crop, cv2.merge((detail, detail, detail)), dtype=cv2.CV_8U), True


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
            blend=0.35,
            target_ref_bgr=ref_aligned,
        )
        return np.ascontiguousarray(out), bool(ok)
    except Exception:  # noqa: BLE001 - phục hồi là tuỳ chọn, không phá luồng live
        return crop_bgr, False


def _gpen_restore_crop(crop_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """GPEN-BFR-256 crop enhancer (fast live path) — fail-closed like GFPGAN."""
    if not gpen_available():
        return crop_bgr, False
    try:
        out = _run_gpen_256(_gpen_session(), crop_bgr)
        return np.ascontiguousarray(out), True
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


@dataclass(frozen=True, slots=True)
class _ProjectedGateMask:
    """Owned mask in camera coordinates. The next detection determines its read area."""

    pixels: np.ndarray
    left: int
    top: int
    sigma: float
    prepared: tuple[int, int, np.ndarray] | None = None

    def prepare(self, bbox: tuple[int, int, int, int]) -> _ProjectedGateMask:
        """Use pending mesh time for the next gate, always tied to this projection."""
        x, y, w, h = map(int, bbox)
        # The gate keeps this origin but uses the NEXT detection's size.
        # Allow small changes without allocating for a spurious large box.
        if min(w, h) <= 0 or (w + 8) * (h + 8) > 512 * 1024:
            return self
        patch = self.sample(x, y, w + 8, h + 8)
        # A different row length can change SIMD rounding. Near the binary
        # threshold always blur the original, exact request instead.
        if cv2.countNonZero(cv2.inRange(patch, 0.5 - 2e-6, 0.5 + 2e-6)):
            return self
        return _ProjectedGateMask(self.pixels, self.left, self.top, self.sigma, (x, y, patch))

    def sample(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        """Return only the gate's translated bbox, zero outside the projected ROI."""
        if self.prepared is not None:
            px, py, patch = self.prepared
            if (x, y) == (px, py) and height <= patch.shape[0] and width <= patch.shape[1]:
                return patch[:height, :width]
        x -= self.left
        y -= self.top
        rows, cols = self.pixels.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(cols, x + width), min(rows, y + height)
        if x1 <= x0 or y1 <= y0:
            return np.zeros((height, width), np.float32)
        if self.sigma:
            # Include the entire Gaussian kernel (float32 support up to 4 sigma)
            # so reflection occurs only at the original projected boundaries.
            pad = math.ceil(4 * self.sigma) + 1
            bx, by = max(0, x0 - pad), max(0, y0 - pad)
            area = self.pixels[by:y1 + pad, bx:x1 + pad]
            blurred = cv2.GaussianBlur(area, (0, 0), self.sigma)
            patch = blurred[y0 - by:y1 - by, x0 - bx:x1 - bx]
            np.clip(patch, 0.0, 1.0, out=patch)
        else:
            patch = self.pixels[y0:y1, x0:x1]
        if patch.shape == (height, width):
            return patch
        result = np.zeros((height, width), np.float32)
        result[y0 - y:y1 - y, x0 - x:x1 - x] = patch
        return result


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
        live_detail_restore: bool = False,
        max_reproj_px: float = ALIGN_MAX_REPROJ_PX,
        prefer_model_mask: bool = False,
        instrument: bool = False,
        source_embedding: np.ndarray | None = None,
        neutralize_donor: bool | None = None,
        compact_gate: bool = False,
        donor_bank: Any | None = None,
    ) -> None:
        model = normalize_swap_model(model)
        if model not in {
            "hyperswap", "inswapper", "facedancer",
            "hififace", "ghost3", "ghost2", "reswapper",
        }:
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
        elif model == "inswapper":
            if neural_swap_error("inswapper") is not None:
                raise ValueError(
                    "thiếu inswapper_128.onnx / emap — chạy scripts/download_neural_swap.py"
                )
        else:
            err = neural_swap_error(model)
            if err is not None:
                raise ValueError(
                    f"thiếu model {model}: {err} — chạy scripts/download_neural_swap.py"
                )
        use_cached_emb = (
            source_embedding is not None
            and np.asarray(source_embedding).size == 512
            and bool(np.isfinite(source_embedding).all())
        )
        if donor_bank is not None:
            if not callable(getattr(donor_bank, "query", None)):
                raise TypeError("donor_bank phải có phương thức query(yaw_deg)")
            use_cached_emb = False
        if neutralize_donor is None:
            neutralize_donor = donor_neutralization_enabled()
        self._donor_bank = donor_bank
        self._cacheable_embedding = not neutralize_donor and donor_bank is None
        if neutralize_donor and donor_bank is None and not use_cached_emb:
            try:
                from imageguard.evaluation.expression_sync import (
                    neutralize_donor_mouth_liveportrait,
                )

                source_bgr, _neutral_meta = neutralize_donor_mouth_liveportrait(source_bgr)
                self._cacheable_embedding = bool(
                    _neutral_meta.get("neutralized") or _neutral_meta.get("reason") == "already_closed"
                )
            except Exception:  # noqa: BLE001 - neutralization is best-effort
                logging.getLogger(__name__).debug("Donor mouth neutralization unavailable")
        if use_cached_emb or donor_bank is not None:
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
        if donor_bank is not None:
            self._embedding = _donor_bank_embedding(donor_bank, 0.0)
        elif use_cached_emb:
            self._embedding = np.asarray(source_embedding, dtype=np.float32).reshape(1, 512).copy()
        elif (
            model == "hyperswap" and prefer_model_mask and (not restore or live_detail_restore)
            and os.environ.get("IMAGEGUARD_LIVE_EMBEDDING_ONLY", "1") == "1"
        ):
            # Fast live blending uses the camera's eyewear and the model mask.
            # Keep the semantic camera fallback independent of donor parsing.
            self._embedding, _ = base.source_identity(source_bgr)
        else:
            self._embedding = base.prepare_source(source_bgr)["embedding"]
        self._organ_sync = metric_pose_enabled() or (
            os.environ.get("IMAGEGUARD_LIVE_ORGAN_SYNC", "0") == "1"
        )
        self._gaze_state: dict[str, Any] = {}
        self._filter = OneEuroLandmarkFilter(min_cutoff=1.4, beta=0.05)
        self._anchor_offset: np.ndarray | None = None
        self._last_anchor_capture: float | None = None
        self._live_r18 = (
            model == "hyperswap" and prefer_model_mask and self._use_xseg
            and metric_pose_enabled() and os.getenv("IMAGEGUARD_LIVE_R18", "0") == "1"
            and os.getenv(SWAP_PROVIDER_ENV, "cpu").strip().lower() == "cuda"
        )
        self._mask_every = 1 if self._live_r18 else max(1, mask_every)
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
        self._compact_gate = compact_gate
        self._prev_mask_full: np.ndarray | _ProjectedGateMask | None = None
        self._prev_bbox: tuple[int, int, int, int] | None = None
        self._prev_face_id: int | None = None
        self._prev_occ: float | None = None
        self.stats = RealtimeStats()
        self._lock = threading.Lock()
        self._async_mask = bool(async_mask) and not self._live_r18
        self._restore = bool(restore)
        self._live_detail_restore = live_detail_restore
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
        self._generated_mesh_video: FaceMeshTracker | None = None
        self._generated_clock: tuple[int, int | None, int] | None = None
        self._fit_pool: ThreadPoolExecutor | None = None
        self._generated_mesh_unavailable = False
        self._generated_fit_errors = 0
        self._donor_eye_detail: np.ndarray | None = None
        if (
            self._boost == 1
            and model in {
                "hyperswap", "inswapper", "hififace",
                "ghost3", "ghost2", "reswapper", "facedancer",
            }
            and os.environ.get("IMAGEGUARD_LIVE_DONOR_DETAIL", "1") == "1"
            and isinstance(source_bgr, np.ndarray)
            and source_bgr.ndim == 3
            and min(source_bgr.shape[:2]) >= 64
        ):
            try:
                detail_size = (128 if model == "inswapper" else 256) * self._boost
                tpl_detail = _generator_template(model, self._boost)
                self._donor_eye_detail = prepare_donor_eye_detail(
                    source_bgr, tpl_detail, size=detail_size
                )
            except Exception:  # donor iris detail is optional
                logging.getLogger(__name__).debug(
                    "Donor eye detail precompute skipped", exc_info=True
                )

    def _ensure_mask_lock(self) -> threading.Lock:
        lock = getattr(self, "_mask_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._mask_lock = lock
        return lock

    def close(self, timeout: float = 2.0) -> None:
        """Stop the mask and generated-face workers before releasing their trackers."""
        with self._ensure_mask_lock():
            self._mask_closing = True
            t = getattr(self, "_mask_thread", None)
            self._mask_thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)
        self._release_generated_fit(timeout)

    def _release_generated_fit(self, timeout: float) -> None:
        if self._lock.acquire(timeout=timeout):
            try:
                pool = getattr(self, "_fit_pool", None)
                if pool is not None:
                    self._fit_pool = None
                    # swap drains its only pending fit before releasing _lock.
                    pool.shutdown(wait=True)
                mesh = getattr(self, "_generated_mesh", None)
                self._generated_mesh = None
                if mesh is not None:
                    mesh.close()
                video_mesh = getattr(self, "_generated_mesh_video", None)
                self._generated_mesh_video = None
                if video_mesh is not None:
                    video_mesh.close()
            finally:
                self._lock.release()

    @contextmanager
    def _locked_swap(self) -> Iterator[ExitStack]:
        try:
            with self._lock, ExitStack() as pending_fit:
                yield pending_fit
        finally:
            # close(timeout) may have returned during this fit. Check *after*
            # unlocking so a concurrent close cannot miss both cleanup paths.
            if getattr(self, "_mask_closing", False):
                self._release_generated_fit(timeout=0.0)

    def _generated_timestamp_ms(self, captured_at: float | None) -> int:
        """Advance the video tracker by camera time, independent of inference jitter."""
        wall = time.monotonic_ns() // 1_000_000
        capture = (
            round(captured_at * 1000)
            if captured_at is not None and 0.0 < captured_at < 2**33 else None
        )
        previous = getattr(self, "_generated_clock", None)
        if previous is None:
            stamp = capture if capture is not None else wall
        else:
            last_wall, last_capture, last_stamp = previous
            # Missing, repeated or rewound captures need a positive step.
            # Never subtract two different clock domains.
            step = wall - last_wall
            if capture is not None and last_capture is not None and capture > last_capture:
                step = capture - last_capture
            stamp = last_stamp + max(1, step)
        self._generated_clock = wall, capture, stamp
        return stamp

    def _fit_current_crop(
        self, face: np.ndarray, target_mesh: np.ndarray, matrix: np.ndarray,
        captured_at: float | None = None,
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
            still_tracker = getattr(self, "_generated_mesh", None)
            detected = None
            use_fast_video = (
                os.environ.get("IMAGEGUARD_LIVE_FAST_CROP_MESH", "1") == "1"
                and (still_tracker is None or isinstance(still_tracker, FaceMeshTracker))
            )
            if use_fast_video:
                video_tracker = getattr(self, "_generated_mesh_video", None)
                if video_tracker is None:
                    try:
                        video_tracker = FaceMeshTracker(still=False, track_view=False)
                        self._generated_mesh_video = video_tracker
                    except Exception:  # noqa: BLE001
                        video_tracker = None
                if video_tracker is not None:
                    ts = self._generated_timestamp_ms(captured_at)
                    try:
                        detected = video_tracker.detect(face, timestamp_ms=ts)
                    except Exception:  # noqa: BLE001
                        detected = None
            if detected is None:
                tracker = still_tracker
                if tracker is None:
                    tracker = FaceMeshTracker(still=True)
                    self._generated_mesh = tracker
                detected = tracker.detect(face)
            if detected is not None:
                generated = detected[1]
                # In v2 the eyes and lips can still move after detection. Fit
                # the surface once, after the final changes to these landmarks.
                offsets = (
                    None if getattr(self, "_organ_sync", False)
                    else _fit_crop_offsets(face.shape[:2], generated, target)
                )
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
        self._anchor_offset = None
        self._last_anchor_capture = None
        if getattr(self, "_generated_clock", None) is not None:
            wall, _, stamp = self._generated_clock
            self._generated_clock = wall, None, stamp
        self._gaze_state = {}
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

    def _steady_crop_points(self, points: np.ndarray, mesh: np.ndarray, elapsed: float) -> np.ndarray:
        """Follow live mesh movement immediately, filtering only YuNet's residual jitter."""
        previous = getattr(self, "_anchor_offset", None)
        self._anchor_offset = None
        if mesh.shape not in ((468, 2), (478, 2)) or points.shape != (5, 2):
            return points
        current = mesh_anchors(mesh).astype(np.float32, copy=False)
        axis = current[1] - current[0]
        span = float(np.linalg.norm(axis))
        offset = points - current
        if not math.isfinite(span) or span < 12.0 or not np.isfinite(offset).all():
            return points
        # Store detector bias in eye-span units along and across the eye line.
        # A change of distance or head roll then moves the entire bias with
        # this frame's face, instead of pulling it towards the last screen pose.
        dx, dy = axis
        basis = np.float32([[dx, -dy], [dy, dx]])
        local = offset @ basis / (span * span)
        residual = np.linalg.norm(local, axis=1, keepdims=True)
        if np.max(residual[:3]) > 0.22:
            return points
        if previous is not None and 0.0 < elapsed < 0.35:
            # Suppress small detector oscillations at ~15 model updates/s.
            # Release each point independently for perspective or expression.
            shift = np.linalg.norm(local - previous, axis=1, keepdims=True)
            history = min(0.93, math.exp(-elapsed / 0.70))
            trust = np.clip((0.30 - residual) / 0.08, 0.0, 1.0)
            local += (previous - local) * (history * trust * np.clip((0.09 - shift) / 0.055, 0.0, 1.0))
            points = current + local @ basis.T
        self._anchor_offset = local
        return points

    def swap(
        self,
        frame_bgr: np.ndarray,
        *,
        crop_only: bool = False,
        mesh_landmarks: np.ndarray | None = None,
        face_detection: FaceDetection | None = None,
        metric_pose: LiveMetricPose | None = None,
        captured_at: float | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Trả ``(frame đã gắn mặt, meta)``; ``(None, meta)`` nếu không có mặt
        HOẶC khung bị cổng từ chối (yaw/che khuất — W1 12/2026).

        ``crop_only=True`` trả riêng crop mặt sinh trong ``meta["face_crop"]``
        cho caller tự ghép với khung đích (kể cả khi bật phục hồi GFPGAN:
        crop trả về đã được phục hồi, không rơi về full-frame).
        ``face_detection`` is optional and must belong to ``frame_bgr``, as must its mesh.
        """
        with self._locked_swap() as pending_fit:
            t0 = time.perf_counter()
            # Carry gaze across consecutive usable fits only. Any early return
            # or skipped fit must leave the next observation with a clean slate.
            previous_gaze = getattr(self, "_gaze_state", {})
            self._gaze_state = {}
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
            raw_pts = np.asarray(pts, dtype=np.float32)
            model_name = normalize_swap_model(getattr(self, "_model", "hyperswap"))
            boost = int(getattr(self, "_boost", 1))
            is_hyper = model_name == "hyperswap"
            is_3d_gen = model_name in {"hififace", "ghost3", "ghost2", "reswapper"}
            size = (256 if (is_hyper or is_fd or is_3d_gen) else 128) * boost
            dst_tpl = _generator_template(model_name, boost)
            metric_crop = None
            if exact_mesh and metric_pose is not None and self.alignment_gate:
                # A mismatched pose is neither a profile nor a new track. Reject
                # it before touching the accepted landmarks or mask history.
                metric_crop = metric_pose.crop(raw_pts, dst_tpl, size, frame_bgr.shape)
                if metric_crop is None:
                    return None, {
                        "face": True, "swapped": False, "gate_ok": False,
                        "gate_reason": "invalid_metric_pose", "restored": False,
                        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    }
            face_id = self._tracker.update(bbox)
            prev_face_id = getattr(self, "_prev_face_id", None)
            if prev_face_id is not None and face_id != prev_face_id:
                self._clear_face_history()
            # Own the filter state even if inference fails before a crop is returned.
            self._prev_face_id = face_id
            prev_f_ts = getattr(self, "_last_filter_ts", None)
            elapsed = t0 - prev_f_ts if prev_f_ts is not None else 0.0
            if elapsed >= 0.35:
                self._filter.reset()
            if face_id != prev_face_id or prev_f_ts is None or elapsed >= 0.35:
                previous_gaze = {}
            self._last_filter_ts = t0
            previous_capture = getattr(self, "_last_anchor_capture", None)
            self._last_anchor_capture = None
            if not exact_mesh or metric_pose is not None:
                self._anchor_offset = None
            elif captured_at is not None and math.isfinite(captured_at) and captured_at > 0.0:
                # The worker can run late or drain two jobs back to back.
                # Never subtract timestamps from different clocks.
                elapsed = captured_at - previous_capture if previous_capture is not None else 0.0
                self._last_anchor_capture = captured_at
            elif previous_capture is not None or captured_at is not None:
                elapsed = 0.0
            if exact_mesh:
                # Keep exact metric anchors intact. In v1 the detector points
                # can wobble independently of the synchronized surface.
                pts_f = (
                    raw_pts if metric_pose is not None
                    else self._steady_crop_points(raw_pts, mesh_landmarks, elapsed)
                )
                self._filter.reset()
                self._filter.filter(pts_f)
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
                previous = self._prev_mask_full
                if isinstance(previous, np.ndarray):
                    previous = _ProjectedGateMask(previous, 0, 0, 0.0)
                gate_mask = previous.sample(px, py, bw_i, bh_i)
            if metric_crop is not None:
                gate_ok, yaw_deg, occ_frac, gate_reason = frame_gate(
                    pts_f, bbox, gate_mask, metric_yaw_deg=metric_pose.gate_yaw,
                )
            else:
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
            use_xseg = bool(getattr(self, "_use_xseg", False))
            align_meta: dict[str, Any] = {}
            if metric_crop is not None:
                mat, error = metric_crop
                aligned, mat = _align_face(frame_bgr, pts_f, dst_tpl, size, matrix=mat)
                self._reuse_streak = 0
                self._prev_good_mat = None
                align_meta = {
                    "alignment_method": "3d_metric",
                    "alignment_error_px": error,
                    "alignment_fallback": False,
                    "alignment_used_prev": False,
                    "alignment_reuse_streak": 0,
                    "alignment_reuse_exhausted": False,
                }
            elif self.alignment_gate:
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

            frame_embedding = self._embedding
            donor_bank_meta: dict[str, Any] = {"used": False}
            bank = getattr(self, "_donor_bank", None)
            if bank is not None:
                bank_yaw = (
                    float(metric_pose.gate_yaw)
                    if metric_pose is not None
                    else float(yaw_deg)
                )
                try:
                    frame_embedding = _donor_bank_embedding(bank, bank_yaw)
                    donor_bank_meta = {
                        "used": True,
                        "yaw_deg": round(bank_yaw, 2),
                    }
                except Exception as exc:  # noqa: BLE001 - bank lỗi thì giữ embedding gốc
                    donor_bank_meta = {
                        "used": False,
                        "reason": type(exc).__name__,
                    }

            def _infer_tile(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
                if is_hyper:
                    return _run_hyperswap(_hyper_session(), frame_embedding, tile)
                if is_fd:
                    return _run_facedancer(_facedancer_session(), frame_embedding, tile), None
                if model_name == "hififace":
                    return _run_hififace(_hifi_session(), frame_embedding, tile)
                if model_name == "ghost3":
                    return _run_ghost(_ghost3_session(), frame_embedding, tile)
                if model_name == "ghost2":
                    return _run_ghost(_ghost2_session(), frame_embedding, tile)
                if model_name == "reswapper":
                    return _run_reswapper(_reswapper_session(), frame_embedding, tile)
                return _run_inswapper(_inswapper_session(), frame_embedding, tile), None

            infer_t0 = time.perf_counter()
            if boost == 1:
                face_bgr, model_mask = _infer_tile(aligned)
            else:
                face_bgr = np.zeros((size, size, 3), np.uint8)
                mask_buf = (
                    np.zeros((size, size), np.float32)
                    if (is_hyper or is_3d_gen) else None
                )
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
            donor_eye_detail = getattr(self, "_donor_eye_detail", None)
            if donor_eye_detail is not None and face_bgr.shape[:2] == donor_eye_detail.shape[:2]:
                face_bgr = apply_donor_eye_detail_crop(
                    face_bgr, donor_eye_detail, strength=0.32 if size <= 128 else 0.48
                )

            # W6 (18/12/2026): MediaPipe trên crop sinh (~27 ms CPU) là bước đắt
            # nhất sau generator. Chạy nó trên luồng riêng SONG SONG với mask +
            # khớp màu + sharpen + composite (CPU) thay vì chặn tuần tự: đo thực
            # tế 31,3 → 21,1 ms cho cặp (fit + postprocess) trên 256×256.
            # Chỉ đọc `face_bgr` gốc vì các bước sau trả mảng mới, không sửa nó.
            fit_offsets = generated_lip_opening = generated_anchors = generated_mesh = None
            fit_job: Future[None] | None = None
            fit_result: dict[str, Any] = {}
            fit_timings: dict[str, float] = {}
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
                    started = time.perf_counter()
                    try:
                        fit_result["value"] = (
                            self._fit_current_crop(_face, _mesh, _matrix, captured_at)
                            if captured_at is not None
                            else self._fit_current_crop(_face, _mesh, _matrix)
                        )
                    except Exception:  # noqa: BLE001 - fit là tuỳ chọn, không làm hỏng swap
                        fit_result["value"] = (None, None, None, None)
                    finally:
                        fit_timings["generated_fit_ms"] = round((time.perf_counter() - started) * 1000, 2)

                fit_timings["fit_wait_ms"] = 0.0
                if (
                    os.environ.get("IMAGEGUARD_LIVE_FIT_ASYNC", "1") == "1"
                    and not getattr(self, "_mask_closing", False)
                ):
                    pool = getattr(self, "_fit_pool", None)
                    if pool is None:
                        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LiveGeneratedFit")
                        self._fit_pool = pool
                    try:
                        fit_job = pool.submit(_run_generated_fit)
                    except RuntimeError:
                        # Thread creation can fail after submit queues the work.
                        # Never replay that frame on the next successful start.
                        self._fit_pool = None
                        pool.shutdown(wait=False, cancel_futures=True)
                        _run_generated_fit()
                    else:
                        # Covers failures anywhere in masking, colour or projection.
                        # The next frame and close() must see an idle tracker.
                        pending_fit.callback(fit_job.result)
                else:
                    _run_generated_fit()

            ones = np.ones((2, 1), dtype=np.float32)
            pts2_crop = np.hstack([pts_f[:2], ones]) @ mat.T
            scale_512 = 512.0 / float(size)
            eye_centers_512 = (pts2_crop[0] * scale_512, pts2_crop[1] * scale_512)
            use_direct_model_mask = (
                bool(getattr(self, "_prefer_model_mask", False))
                and model_mask is not None
                and float(np.mean(model_mask > 0.3)) >= 0.08
            )
            mask_start = time.perf_counter()
            maskf, pure_skin, lens, rim = self._blend_mask(
                aligned,
                model_mask,
                size,
                jumped,
                eye_centers_512=eye_centers_512,
                use_xseg=use_xseg,
            )
            mask_ms = (time.perf_counter() - mask_start) * 1000
            live_r18 = getattr(self, "_live_r18", False)
            if live_r18 and crop_only:
                # Passing an inference-time rim disables current_rims on the
                # display frame. Keep the current camera rim on late crops.
                rim = None
            # EMA mask alpha: dập nhấp nháy biên mask giữa các lần refresh mask
            # ngữ nghĩa (mask_every); bỏ qua khi dùng per-frame model_mask để không tạo bóng mờ khi quay.
            if not use_direct_model_mask:
                maskf = self._temporal.smooth_mask(maskf)
            mask_arr = np.asarray(maskf)
            if mask_arr.dtype in (np.float32, np.float64) and mask_arr.ndim == 2:
                mask_u8 = cv2.compare(mask_arr, 0.2, cv2.CMP_GT)
            else:
                mask_u8 = (mask_arr > 0.2).astype(np.uint8) * 255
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
            sharpen = os.getenv("IMAGEGUARD_LIVE_SHARPEN", "1") == "1"
            sharp_strength = 0.42 if size <= 128 else 1.0
            if sharpen and crop_only and (exact_mesh or metric_pose_enabled()):
                if sharp_strength < 1.0:
                    face_bgr = _shade_and_sharpen_live_crop(
                        face_bgr, aligned, aligned_lab, maskf, strength=sharp_strength
                    )
                else:
                    face_bgr = _shade_and_sharpen_live_crop(face_bgr, aligned, aligned_lab, maskf)
            else:
                face_bgr = _match_local_shading(
                    face_bgr, aligned, maskf, strength=0.60, target_lab=aligned_lab
                )
                if sharpen:
                    if sharp_strength < 1.0:
                        face_bgr = _sharpen_live_crop(
                            face_bgr, aligned_lab, maskf, strength=sharp_strength
                        )
                    else:
                        face_bgr = _sharpen_live_crop(face_bgr, aligned_lab, maskf)
            if instrumented:
                stage_crops["after_local_shading"] = face_bgr.copy()
            postprocess_ms = (time.perf_counter() - postprocess_t0) * 1000.0
            # The live renderer puts back the current glasses rim. A clean
            # crop must not carry reflections from the older inference frame.
            if not crop_only:
                face_bgr = _restore_eyeglass_glare(face_bgr, aligned, lens)
            has_rim = bool(rim is not None and float(np.max(rim)) > 0.05)

            # A generated fit only runs in crop-only mode. In that mode _composite
            # projects the gate mask but never pastes the face. Do this independent
            # work while MediaPipe is reading the unmodified generator output.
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
                compact_gate=getattr(self, "_compact_gate", False),
            )
            if (
                metric_crop is not None and isinstance(maskf_full, _ProjectedGateMask)
                and fit_job is not None and not fit_job.done()
            ):
                maskf_full = maskf_full.prepare(bbox)
            composite_ms = (time.perf_counter() - composite_t0) * 1000.0
            if fit_job is not None:
                wait_start = time.perf_counter()
                pending_fit.close()
                fit_timings["fit_wait_ms"] = round((time.perf_counter() - wait_start) * 1000, 2)

            organ_meta: dict[str, Any] = {"applied": False}
            if crop_only and getattr(self, "_organ_sync", False):
                fit_val = fit_result.get("value")
                if (
                    isinstance(fit_val, tuple) and len(fit_val) == 4
                    and fit_val[3] is not None and mesh_landmarks is not None
                ):
                    gen_mesh = np.asarray(fit_val[3], dtype=np.float32)
                    target_mesh = cv2.transform(mesh_landmarks[None], mat)[0].astype(np.float32)
                    organ_start = time.perf_counter()
                    try:
                        from imageguard.evaluation.expression_sync import (
                            sync_eyelid_and_gaze_3d,
                            sync_mouth_expression_gated,
                        )

                        moved = gen_mesh
                        if metric_crop is not None:
                            # generated_face_offsets already fits lid pairs and
                            # visible iris disks. Keep the texture and its mesh
                            # together for the current-frame UV correction. A
                            # baked blink survives for the entire crop lifetime.
                            face_synced = face_bgr
                            eye_meta = {"applied": False, "reason": "deferred_to_uv"}
                        else:
                            face_synced, eye_meta = sync_eyelid_and_gaze_3d(
                                face_bgr,
                                landmarks=gen_mesh,
                                target_landmarks=target_mesh,
                                gaze_state=previous_gaze,
                                track_target_gaze=True,
                                live_eye_crop=True,
                                include_maps=False,
                            )
                            if eye_meta.get("applied"):
                                moved = eye_meta["output_landmarks"]
                        face_synced, mouth_meta = sync_mouth_expression_gated(
                            face_synced,
                            aligned,
                            None,
                            target_landmarks=target_mesh,
                            swapped_landmarks=moved,
                            zero_cutout_mode=True,
                            include_maps=False,
                        )
                        if mouth_meta.get("applied"):
                            moved = mouth_meta["output_landmarks"]
                        if moved.shape != gen_mesh.shape or not np.isfinite(moved).all():
                            raise ValueError("Invalid expression geometry")
                        face_bgr = face_synced
                        # Only scalar diagnostics cross the process boundary.
                        organ_meta = {
                            "applied": bool(eye_meta.get("applied") or mouth_meta.get("applied")),
                            "eyes": {k: eye_meta[k] for k in ("applied", "reason", "min_jacobian", "gaze_count")
                                     if k in eye_meta},
                            "mouth": {k: mouth_meta[k] for k in ("applied", "reason", "mar_after")
                                      if k in mouth_meta},
                        }
                    except Exception:  # noqa: BLE001 - organ retarget is best-effort
                        organ_meta = {"applied": False, "reason": "error"}
                        moved = gen_mesh
                    surface_start = time.perf_counter()
                    fit_timings["organ_sync_ms"] = round((surface_start - organ_start) * 1000, 2)
                    try:
                        width, opening = lip_opening(np.take(moved, INNER_LIP_CONTOUR, axis=0))
                        fit_result["value"] = (
                            _fit_crop_offsets(face_bgr.shape[:2], moved, target_mesh),
                            opening if width >= 10.0 else None,
                            np.take(moved, TEXTURE_ANCHORS, axis=0),
                            moved,
                        )
                    except (ValueError, IndexError, cv2.error):
                        # Never apply a pre-warp field to a post-warp crop.
                        fit_result["value"] = (None, None, None, None)
                    fit_timings["surface_fit_ms"] = round((time.perf_counter() - surface_start) * 1000, 2)

                if swapped is not None:
                    # Return the final eyes and lips, retaining a failed projection.
                    swapped = face_bgr
            if "value" in fit_result:
                fit_offsets, generated_lip_opening, generated_anchors, generated_mesh = (
                    fit_result["value"] or (None, None, None, None)
                )
            if metric_crop is not None and "eyes" in organ_meta:
                if fit_offsets is None:
                    organ_meta["eyes"]["reason"] = "no_surface_fit"
            elif swapped is not None and fit_offsets is not None and "eyes" in organ_meta:
                self._gaze_state = previous_gaze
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
            live_detail = crop_only and getattr(self, "_live_detail_restore", False) and self._restore
            if live_detail:
                restore_start = time.perf_counter()
                face_bgr, restored = _restore_live_detail(face_bgr, maskf)
                restore_ms = (time.perf_counter() - restore_start) * 1000
                swapped = face_bgr
            elif self._should_restore():
                if crop_only:
                    # Live fast path: prefer the fast GPEN-BFR-256 enhancer on
                    # the clean aligned crop; fall back to GFPGAN 1.4 when GPEN
                    # is missing or fails. Restore the crop itself so the
                    # renderer actually displays the enhanced texture.
                    if gpen_available():
                        face_bgr, restored = _gpen_restore_crop(face_bgr)
                    if not restored:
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
            elif model_name == "facedancer":
                model_file = FACEDANCER_PATH.name
            elif model_name == "hififace":
                model_file = HIFI_PATH.name
            elif model_name == "ghost3":
                model_file = GHOST3_PATH.name
            elif model_name == "ghost2":
                model_file = GHOST2_PATH.name
            elif model_name == "reswapper":
                model_file = RESWAPPER_PATH.name
            else:
                model_file = model_name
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
                **({"r18_xseg_ms": round(mask_ms, 2)} if live_r18 else {}),
                "postprocess_ms": round(postprocess_ms, 1),
                "composite_ms": round(composite_ms, 1),
                **fit_timings,
                "organ_sync": organ_meta,
                **({"stage_crops": stage_crops} if instrumented else {}),
                "bbox": [int(v) for v in bbox],
                "bbox_smooth": [int(v) for v in bbox_s],
                "face_id": face_id,
                "gate_ok": True,
                "gate_reason": gate_reason,
                "donor_bank": donor_bank_meta,
                "yaw_deg": round(float(yaw_deg), 1),
                "occlusion_frac": round(float(occ_frac), 3),
                "landmarks": np.asarray(pts_f, dtype=np.float32).tolist(),
                "maskf": None if isinstance(maskf_full, _ProjectedGateMask) else maskf_full,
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
                **({"restore_method": "local_detail", "restore_ms": round(restore_ms, 2)}
                   if live_detail else {}),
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
        """Apply current semantics for the opt-in R18 path, otherwise retain the legacy cache."""
        live_r18 = getattr(self, "_live_r18", False)
        if live_r18 and model_mask is not None and (
            model_mask.shape != (size, size) or not np.isfinite(model_mask).all()
        ):
            raise ValueError("Mặt nạ HyperSwap không hợp lệ")
        direct = (
            getattr(self, "_prefer_model_mask", False)
            and model_mask is not None
            and float(np.mean(model_mask > 0.3)) >= 0.08
        )
        if live_r18 and not direct:
            raise ValueError("BiSeNet R18 cần mặt nạ HyperSwap hợp lệ")
        if direct and model_mask is not None:
            m = np.clip(np.asarray(model_mask, dtype=np.float32), 0.0, 1.0)
            skin = lens = rim = None
            if live_r18:
                from imageguard.evaluation.neural_swap import _parse_crop_semantics

                sem, skin, lens, rim = _parse_crop_semantics(
                    aligned, eye_centers_512=eye_centers_512, use_xseg=use_xseg, live_r18=True,
                )
                if sem is None or sem.shape != m.shape or not np.isfinite(sem).all():
                    raise ValueError("Mặt nạ BiSeNet R18 và XSeg không hợp lệ")
                np.minimum(m, sem, out=m)
                self.stats.mask_refreshes += 1
            m[:2, :] = 0.0
            m[-2:, :] = 0.0
            m[:, :2] = 0.0
            m[:, -2:] = 0.0
            return m, skin, lens, rim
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
        compact_gate: bool = False,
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
        if crop_only and compact_gate and use_laplacian:
            # Studio composites using crop_mask. The full-size projection
            # would be discarded before sending the response to the parent.
            return face_bgr, _ProjectedGateMask(mask_roi, x0, y0, sigma)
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
                # Full-resolution two-band blend avoids the half-resolution
                # downscale/upscale blur that softened camera hair and glasses.
                from imageguard.evaluation.face_renderer_3d import (
                    fast_two_band_blend_roi,
                )

                blended_roi = fast_two_band_blend_roi(warped_roi, roi_frame, mask_roi)
                blended_roi = _taper_laplacian_below_face(
                    roi_frame, blended_roi, mask_roi, width=2.0 * sigma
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
