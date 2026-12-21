"""Tổng hợp ảnh gắn khuôn mặt Deepfake (Face-Swap) phục vụ kiểm chứng và trình diễn.

Mô-đun thuần xử lý ảnh (tuyệt đối không phụ thuộc Qt), cô lập trong ``evaluation/``
tương tự ``synthforge.py`` và ``modelforge.py``. Khi trình diễn hoặc kiểm thử khép
kín, hàm ghép mặt nguồn vào ảnh đích (ví dụ khung hình Webcam/USB) bằng căn chỉnh
5 điểm mốc YuNet, khớp màu không gian Lab, làm mịn song phương tùy chọn và hòa trộn
Poisson Seamless Cloning (``cv2.seamlessClone``). Kết quả chỉ phục vụ mô phỏng kịch
bản đầu vào cho bộ dò kiểm chứng — hoàn toàn không can thiệp vào logic suy luận.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from imageguard.core.io import safe_open
from imageguard.core.paths import data_root, model_root
from imageguard.evaluation.face_mesh import FaceDetection
from imageguard.evaluation.face_occlusion import apply_glasses_overlay
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
    yunet_integrity_error,
)

BlendMode = Literal["poisson", "feather"]


@dataclass(frozen=True)
class PreparedSourceFace:
    """Khuôn mặt nguồn đã tách sẵn 5 mốc YuNet để tái sử dụng cho nhiều khung."""

    bgr: np.ndarray
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    label: str = ""


def _read_bgr_image(path: Path, role_label: str) -> np.ndarray:
    """Đọc tệp ảnh BGR an toàn qua ``safe_open`` (chặn image bomb, hỗ trợ Unicode)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Không tìm thấy tệp {role_label}.")
    doc = safe_open(p)
    if hasattr(doc, "code"):
        raise ValueError(f"Không giải mã được tệp {role_label}: {doc.message}")
    return doc.array


def _match_lab_color(
    warped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """Chuyển phân bố màu Lab (mean/std) của vùng ghép theo vùng mặt đích."""
    t_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    w_lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    region = mask_u8 > 0
    if not np.any(region):
        return warped_bgr.copy()
    for ch in range(3):
        t_mean = float(t_lab[:, :, ch][region].mean())
        t_std = float(t_lab[:, :, ch][region].std()) + 1e-5
        w_mean = float(w_lab[:, :, ch][region].mean())
        w_std = float(w_lab[:, :, ch][region].std()) + 1e-5
        w_lab[:, :, ch] = np.clip(
            (w_lab[:, :, ch] - w_mean) * (t_std / w_std) + t_mean,
            0.0,
            255.0,
        )
    return cv2.cvtColor(w_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _match_skin_tone(
    warped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray:
    """Khớp tông da bằng MEDIAN trên pixel da — bền vững với kính/tóc/nền.

    ``_match_lab_color`` dùng mean/std trên toàn mask; khi mask chứa gọng kính
    đen, tóc và cổ áo, mean L bị kéo xuống ~40 đơn vị và mặt donor bị tối/ghost.
    Hàm này chỉ lấy trung vị trên vùng da sáng (Y > 100 + ngưỡng YCrCb) và dịch
    đều 3 kênh Lab; nếu không đủ pixel da thì fallback mask đầy đủ. Không co
    giãn phương sai để giữ tương phản/chi tiết tự nhiên của donor.
    """
    t_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    w_lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    region = mask_u8 > 0
    ycc = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[:, :, 1], ycc[:, :, 2]
    gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    skin = (cr >= 126) & (cr <= 185) & (cb >= 72) & (cb <= 135) & (gray > 100)
    skin_region = region & skin
    if skin_region.sum() >= max(64, 0.20 * region.sum()):
        region = skin_region
    out = w_lab.copy()
    for ch in range(3):
        t_med = float(np.median(t_lab[:, :, ch][region]))
        w_med = float(np.median(w_lab[:, :, ch][region]))
        shift = float(np.clip(t_med - w_med, -45.0, 45.0))
        out[:, :, ch] = w_lab[:, :, ch] + shift
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def laplacian_pyramid_blend(
    target_bgr: np.ndarray,
    warped_bgr: np.ndarray,
    alpha_1ch: np.ndarray,
    *,
    levels: int = 4,
) -> np.ndarray:
    """Hòa trộn đa băng tần Laplacian Pyramid (Burt & Adelson, ACM TOG 1983).

    Chỉ xử lý trên bounding box vùng mask (+ lề) để giữ tốc độ cao trên khung
    720p/1080p: tần số thấp chuyển màu/sáng mượt, tần số cao giữ sắc nét chi tiết.
    """
    ys, xs = np.where(alpha_1ch > 0.002)
    if ys.size == 0:
        return target_bgr.copy()
    h, w = target_bgr.shape[:2]
    pad = 1 << (levels + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    rh, rw = y1 - y0, x1 - x0
    min_dim = 1 << levels
    if rh < min_dim or rw < min_dim:
        a = np.clip(alpha_1ch, 0.0, 1.0)[:, :, None]
        blended = (
            target_bgr.astype(np.float32) * (1.0 - a)
            + warped_bgr.astype(np.float32) * a
        )
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    ph = (min_dim - rh % min_dim) % min_dim
    pw = (min_dim - rw % min_dim) % min_dim
    t_roi = cv2.copyMakeBorder(
        target_bgr[y0:y1, x0:x1].astype(np.float32),
        0,
        ph,
        0,
        pw,
        cv2.BORDER_REFLECT_101,
    )
    s_roi = cv2.copyMakeBorder(
        warped_bgr[y0:y1, x0:x1].astype(np.float32),
        0,
        ph,
        0,
        pw,
        cv2.BORDER_REFLECT_101,
    )
    a_roi = cv2.copyMakeBorder(
        np.clip(alpha_1ch[y0:y1, x0:x1], 0.0, 1.0).astype(np.float32),
        0,
        ph,
        0,
        pw,
        cv2.BORDER_CONSTANT,
        value=0.0,
    )

    gp_a = [a_roi[:, :, None]]
    gp_t = [t_roi]
    gp_s = [s_roi]
    for _ in range(levels):
        nxt_a = cv2.pyrDown(gp_a[-1])
        gp_a.append(nxt_a[:, :, None] if nxt_a.ndim == 2 else nxt_a)
        gp_t.append(cv2.pyrDown(gp_t[-1]))
        gp_s.append(cv2.pyrDown(gp_s[-1]))

    lp_t = [gp_t[-1]]
    lp_s = [gp_s[-1]]
    for i in range(levels - 1, -1, -1):
        up_t = cv2.pyrUp(gp_t[i + 1], dstsize=(gp_t[i].shape[1], gp_t[i].shape[0]))
        up_s = cv2.pyrUp(gp_s[i + 1], dstsize=(gp_s[i].shape[1], gp_s[i].shape[0]))
        lp_t.append(gp_t[i] - up_t)
        lp_s.append(gp_s[i] - up_s)

    ls = []
    for l_t, l_s, m_a in zip(lp_t, lp_s, gp_a[::-1], strict=True):
        if m_a.ndim == 2:
            m_a = m_a[:, :, None]
        ls.append(l_t * (1.0 - m_a) + l_s * m_a)

    acc = ls[0]
    for i in range(1, len(ls)):
        acc = cv2.pyrUp(acc, dstsize=(ls[i].shape[1], ls[i].shape[0])) + ls[i]

    out = target_bgr.copy()
    out[y0:y1, x0:x1] = np.clip(np.rint(acc[:rh, :rw]), 0, 255).astype(np.uint8)
    return out


def prepare_source_face(
    source_bgr: np.ndarray,
    *,
    label: str = "",
    detect_max_side: int = 1280,
) -> PreparedSourceFace:
    """Kiểm tra và trích xuất trước vùng mặt + 5 mốc landmark trên ảnh nguồn."""
    yunet_err = yunet_integrity_error()
    if yunet_err is not None:
        raise ValueError(f"Mô hình YuNet chưa sẵn sàng ({yunet_err}).")
    if source_bgr.ndim != 3 or source_bgr.shape[2] != 3:
        raise ValueError("Ảnh mặt nguồn không đúng định dạng BGR 3 kênh.")
    det_source = detect_primary_face_details(
        source_bgr, detect_max_side=detect_max_side
    )
    if det_source is None:
        raise ValueError(
            "Không phát hiện được khuôn mặt đủ điều kiện trên ảnh mặt nguồn."
        )
    source_bbox, _, src_pts = det_source
    return PreparedSourceFace(
        bgr=np.ascontiguousarray(source_bgr),
        bbox=tuple(int(v) for v in source_bbox),  # type: ignore[arg-type]
        landmarks=np.asarray(src_pts, dtype=np.float32),
        label=str(label),
    )


def _build_geometric_swap_mask(
    h: int,
    w: int,
    sh: int,
    sw: int,
    source_bbox: tuple[int, int, int, int],
    target_bbox: tuple[int, int, int, int],
    dst_pts: np.ndarray,
    mat: np.ndarray,
    warped: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Tạo mặt nạ oval giải phẫu sạch nền/cổ áo cho bản ghép cổ điển."""
    sbx, sby, sbw, sbh = source_bbox
    src_valid = np.zeros((sh, sw), dtype=np.uint8)
    cv2.ellipse(
        src_valid,
        (round(sbx + sbw * 0.5), round(sby + sbh * 0.5)),
        (max(8, round(sbw * 0.45)), max(10, round(sbh * 0.50))),
        0,
        0,
        360,
        255,
        -1,
    )
    src_margin = max(2, min(sh, sw) // 32)
    if sh > 2 * src_margin and sw > 2 * src_margin:
        src_valid[:src_margin, :] = 0
        src_valid[-src_margin:, :] = 0
        src_valid[:, :src_margin] = 0
        src_valid[:, -src_margin:] = 0
    warped_valid = cv2.warpAffine(
        src_valid,
        mat,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    _, _, tw, th = target_bbox
    dst_f = np.asarray(dst_pts, dtype=np.float32)
    eye_mid = 0.5 * (dst_f[0] + dst_f[1])
    mouth_mid = 0.5 * (dst_f[3] + dst_f[4])
    eye_dist = float(np.linalg.norm(dst_f[1] - dst_f[0]))
    face_h = float(np.linalg.norm(mouth_mid - eye_mid))
    angle_deg = float(
        np.degrees(np.arctan2(dst_f[1, 1] - dst_f[0, 1], dst_f[1, 0] - dst_f[0, 0]))
    )
    center_pt = eye_mid + 0.48 * (mouth_mid - eye_mid)
    cx = max(0, min(w - 1, round(float(center_pt[0]))))
    cy = max(0, min(h - 1, round(float(center_pt[1]))))
    ax = max(16, round(max(tw * 0.54, eye_dist * 1.30)))
    ay = max(20, round(max(th * 0.64, face_h * 1.62)))

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (ax, ay), angle_deg, 0, 360, 255, -1)
    mask = cv2.bitwise_and(mask, warped_valid)

    # Loại pixel không phải da (cổ áo) ở phần dưới miệng.
    ycrcb = cv2.cvtColor(warped, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin = ((cr >= 126) & (cr <= 185) & (cb >= 72) & (cb <= 135)).astype(np.uint8) * 255
    skin_dil = cv2.dilate(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mouth_cut_y = round(float(mouth_mid[1]) + 0.12 * face_h)
    if 0 <= mouth_cut_y < h:
        chin_band = np.zeros_like(mask)
        chin_band[mouth_cut_y:, :] = 255
        non_skin_chin = cv2.bitwise_and(chin_band, cv2.bitwise_not(skin_dil))
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(non_skin_chin))

    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0
    area = int(np.count_nonzero(mask))
    if area == 0:
        raise ValueError("Vùng mặt nạ ghép nằm ngoài biên ảnh đích.")
    return mask, area


def _enhance_swap_realism(
    warped_matched: np.ndarray,
    target_bgr: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Khôi phục vi kết cấu unsharp nhẹ và khớp hạt nhiễu cảm biến vùng đích."""
    out = cv2.addWeighted(
        warped_matched,
        1.35,
        cv2.GaussianBlur(warped_matched, (0, 0), 1.1),
        -0.35,
        0,
    )
    tgt_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    resid = tgt_gray.astype(np.float32) - cv2.medianBlur(tgt_gray, 5).astype(np.float32)
    region = mask > 0
    sigma = float(resid[region].std()) if np.any(region) else 0.0
    sigma = min(max(sigma, 0.0), 6.0)
    if sigma > 0.0:
        seed = int.from_bytes(
            hashlib.sha256(np.ascontiguousarray(target_bgr)).digest()[:4],
            "big",
        )
        noise = (
            np.random.default_rng(seed)
            .normal(0.0, sigma * 0.7, out.shape)
            .astype(np.float32)
        )
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def _validate_classical_swap_inputs(
    target_bgr: np.ndarray,
    blend_mode: BlendMode,
    detect_max_side: int,
    face_detection: FaceDetection | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray, int, int]:
    """Kiểm tra tiền điều kiện ảnh đích + YuNet cho ghép mặt cổ điển."""
    if blend_mode not in ("poisson", "feather"):
        raise ValueError(f"Chế độ hòa trộn không hợp lệ: {blend_mode!r}")
    yunet_err = yunet_integrity_error()
    if yunet_err is not None:
        raise ValueError(f"Mô hình YuNet chưa sẵn sàng ({yunet_err}).")
    if target_bgr.ndim != 3 or target_bgr.shape[2] != 3:
        raise ValueError("Ảnh đích không đúng định dạng BGR 3 kênh.")

    h, w = target_bgr.shape[:2]
    if h < 32 or w < 32:
        raise ValueError("Ảnh đích quá nhỏ để ghép khuôn mặt.")

    det_target = (
        face_detection
        if face_detection is not None
        else detect_primary_face_details(target_bgr, detect_max_side=detect_max_side)
    )
    if det_target is None:
        raise ValueError("Không phát hiện được khuôn mặt đủ điều kiện trên ảnh đích.")
    target_bbox, _, dst_pts = det_target
    return target_bbox, dst_pts, h, w


def synthesize_face_swap_prepared(
    target_bgr: np.ndarray,
    prepared: PreparedSourceFace,
    *,
    blend_mode: BlendMode = "poisson",
    smooth_skin: bool = False,
    detect_max_side: int = 640,
    enhance_realism: bool = False,
    preserve_glasses: bool = False,
    glasses_mode: str = "dark",
    face_detection: FaceDetection | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ghép khuôn mặt từ ``prepared`` vào ``target_bgr`` không phải dò lại ảnh nguồn."""
    target_bbox, dst_pts, h, w = _validate_classical_swap_inputs(
        target_bgr, blend_mode, detect_max_side, face_detection
    )

    source_bgr = prepared.bgr
    source_bbox = prepared.bbox
    from imageguard.evaluation.neural_swap import umeyama_similarity

    try:
        mat = umeyama_similarity(
            np.asarray(prepared.landmarks, dtype=np.float32),
            np.asarray(dst_pts, dtype=np.float32),
        )
    except ValueError as exc:
        raise ValueError(
            "Không ước lượng được phép biến đổi hình học 5 mốc khuôn mặt."
        ) from exc

    warped = cv2.warpAffine(
        source_bgr,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    mask, mask_area = _build_geometric_swap_mask(
        h,
        w,
        source_bgr.shape[0],
        source_bgr.shape[1],
        source_bbox,
        target_bbox,
        dst_pts,
        mat,
        warped,
    )

    warped_matched = _match_skin_tone(warped, target_bgr, mask)
    if smooth_skin:
        warped_matched = cv2.bilateralFilter(
            warped_matched, d=9, sigmaColor=55, sigmaSpace=55
        )
    if enhance_realism:
        warped_matched = _enhance_swap_realism(warped_matched, target_bgr, mask)

    _, _, tw, th = target_bbox
    if blend_mode == "poisson":
        sigma_f = max(6.0, 0.06 * float(min(tw, th)))
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigma_f)
    else:
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (21, 21), 7.0)
    swapped = laplacian_pyramid_blend(target_bgr, warped_matched, alpha, levels=4)

    overlay_meta: dict[str, object] = {}
    if preserve_glasses:
        if glasses_mode == "full":
            # Giữ TOÀN BỘ class 6 (gọng sáng + tròng), không chỉ pixel tối.
            from imageguard.evaluation.face_occlusion_full import (
                apply_full_glasses_overlay,
            )

            swapped, overlay_meta = apply_full_glasses_overlay(
                swapped, target_bgr, source_bgr=source_bgr, face_detection=face_detection,
            )
        else:
            swapped, overlay_meta = apply_glasses_overlay(
                swapped, target_bgr, source_bgr=source_bgr
            )

    metadata: dict[str, Any] = {
        "target_bbox": [int(v) for v in target_bbox],
        "source_bbox": [int(v) for v in source_bbox],
        "blend_mode": blend_mode,
        "smooth_skin": bool(smooth_skin),
        "enhance_realism": bool(enhance_realism),
        "preserve_glasses_requested": bool(preserve_glasses),
        "mask_area_frac": round(float(mask_area) / float(h * w), 6),
        **overlay_meta,
    }
    return swapped, metadata


def synthesize_face_swap(
    target_bgr: np.ndarray,
    source_bgr: np.ndarray,
    *,
    blend_mode: BlendMode = "poisson",
    smooth_skin: bool = False,
    detect_max_side: int = 1280,
    preserve_glasses: bool = False,
    glasses_mode: str = "dark",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ghép khuôn mặt từ ``source_bgr`` vào vùng mặt trên ``target_bgr``.

    Trả về ``(swapped_bgr, metadata)`` hoặc ném ``ValueError`` nếu thiếu YuNet hoặc
    không phát hiện đủ 5 mốc landmark ở một trong hai ảnh.
    """
    if target_bgr.ndim != 3 or target_bgr.shape[2] != 3:
        raise ValueError("Ảnh đích không đúng định dạng BGR 3 kênh.")
    prepared = prepare_source_face(source_bgr, detect_max_side=detect_max_side)
    return synthesize_face_swap_prepared(
        target_bgr,
        prepared,
        blend_mode=blend_mode,
        smooth_skin=smooth_skin,
        detect_max_side=detect_max_side,
        preserve_glasses=preserve_glasses,
        glasses_mode=glasses_mode,
    )


def synthesize_face_swap_file(
    target_path: Path,
    source_path: Path,
    out_dir: Path,
    *,
    blend_mode: BlendMode = "poisson",
    smooth_skin: bool = False,
    preserve_glasses: bool = False,
    glasses_mode: str = "dark",
) -> tuple[Path, dict[str, Any]]:
    """Đọc ảnh đích/nguồn từ đĩa, ghép khuôn mặt và lưu thành PNG không nén."""
    target_bgr = _read_bgr_image(Path(target_path), "ảnh đích")
    source_bgr = _read_bgr_image(Path(source_path), "ảnh mặt nguồn")
    swapped, meta = synthesize_face_swap(
        target_bgr,
        source_bgr,
        blend_mode=blend_mode,
        smooth_skin=smooth_skin,
        preserve_glasses=preserve_glasses,
        glasses_mode=glasses_mode,
    )
    ok, buf = cv2.imencode(".png", swapped)
    if not ok:
        raise ValueError("Không mã hóa được tệp PNG kết quả ghép mặt.")
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"demo_faceswap_{secrets.token_hex(4)}.png"
    out_path.write_bytes(buf.tobytes())
    return out_path, meta


def default_demo_face_paths(
    base_dir: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Tìm nhanh ảnh Webcam mặc định và ảnh khuôn mặt nguồn có sẵn trên máy."""
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(Path(base_dir))
    else:
        roots.extend([data_root(), model_root() / "data"])

    target_path: Path | None = None
    source_path: Path | None = None
    for root in roots:
        if target_path is None:
            captures = sorted((root / "captures").glob("camera_dev0_*.png"))
            if captures:
                target_path = captures[-1]
        if source_path is None:
            # Ưu tiên donor frontal (case-04) — donor 3/4 như case-03 làm mask
            # không phủ hết má bên kia khi ghép lên mặt chính diện.
            for name in ("case-04.png", "case-03.png"):
                cand = root / "deepfake-coc-pilot" / name
                if cand.is_file():
                    source_path = cand
                    break
    if source_path is None or target_path is None:
        fallback_faces = [p for _lbl, p in list_demo_source_faces(base_dir)]
        if source_path is None and fallback_faces:
            source_path = fallback_faces[0]
        if target_path is None:
            src_resolved = None
            if source_path is not None:
                try:
                    src_resolved = source_path.resolve()
                except OSError:
                    src_resolved = source_path
            for cand in fallback_faces:
                try:
                    cand_resolved = cand.resolve()
                except OSError:
                    cand_resolved = cand
                if src_resolved is None or cand_resolved != src_resolved:
                    target_path = cand
                    break
            if target_path is None and fallback_faces:
                target_path = fallback_faces[0]
            if target_path is None and base_dir is None:
                ev_target = (
                    model_root() / "docs" / "evidence" / "case1_portrait_p11_target.png"
                )
                if ev_target.is_file():
                    target_path = ev_target
    return target_path, source_path


_AI_PORTRAITS = {
    "web_portrait_vn_01.png": "Nam Việt Nam · Ảnh AI (VN 01)",
    "web_portrait_vn_02.png": "Nam Việt Nam · Ảnh AI (VN 02)",
    "web_portrait_vn_03.png": "Nữ Việt Nam · Ảnh AI (VN 03)",
    "web_portrait_vn_04.png": "Nam Việt Nam · Ảnh AI (VN 04)",
    "web_portrait_kr_01.png": "Nam Hàn Quốc · Ảnh AI (KR 01)",
    "web_portrait_jp_01.png": "Nữ Nhật Bản · Ảnh AI (JP 01)",
}


def _collect_sources_from_root(
    root: Path,
    add_fn: Callable[[str, Path], None],
) -> None:
    """Thu thập ảnh chân dung mẫu theo thứ tự ưu tiên từ một thư mục gốc."""
    add_fn(
        "CoC Deepfake mẫu frontal (case-04)",
        root / "deepfake-coc-pilot" / "case-04.png",
    )
    add_fn("CoC Deepfake mẫu (case-03)", root / "deepfake-coc-pilot" / "case-03.png")
    sources_dir = root / "demo_output" / "sources"
    if sources_dir.is_dir():
        add_fn("Chân dung sắc nét (portrait_p15)", sources_dir / "portrait_p15.jpg")
        for p in sorted(sources_dir.glob("*")):
            if p.name not in _AI_PORTRAITS and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                add_fn(f"Chân dung mẫu ({p.stem})", p)
        for name, label in _AI_PORTRAITS.items():
            add_fn(label, sources_dir / name)
    for p in sorted((root / "deepfake_real_samples").glob("*")):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            add_fn(f"Deepfake thực tế ({p.stem})", p)
    ff_dir = root / "deepfake" / "faceforensics"
    if ff_dir.is_dir():
        for p in sorted(ff_dir.glob("**/0017_fake.*")):
            add_fn(f"FaceForensics++ ({p.stem})", p)
        for p in sorted(ff_dir.glob("**/0048_fake.*")):
            add_fn(f"FaceForensics++ ({p.stem})", p)
    add_fn(
        "CoC Ảnh thật đối chứng (case-01)",
        root / "deepfake-coc-pilot" / "case-01.png",
    )
    pilot_dir = root / "deepfake-coc-pilot"
    if pilot_dir.is_dir():
        for p in sorted(pilot_dir.glob("*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                add_fn(f"CoC Pilot ({p.stem})", p)


def list_demo_source_faces(base_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Liệt kê các ảnh chân dung mẫu phục vụ trình diễn gắn khuôn mặt Deepfake."""
    roots = (
        [Path(base_dir)]
        if base_dir is not None
        else [data_root(), model_root() / "data"]
    )
    seen: set[Path] = set()
    items: list[tuple[str, Path]] = []

    def _add(label: str, cand: Path) -> None:
        if not cand.is_file():
            return
        try:
            key = cand.resolve()
        except OSError:
            key = cand
        if key in seen:
            return
        seen.add(key)
        items.append((label, cand))

    for root in roots:
        _collect_sources_from_root(root, _add)
    return items


def _load_plate_font(
    size: int, *, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "tahomabd.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "tahoma.ttf"]
    )
    font_dirs = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")]
    for d in font_dirs:
        for name in candidates:
            fp = d / name
            if fp.is_file():
                try:
                    return ImageFont.truetype(str(fp), size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _build_diagnostic_panel_bgr(
    orig_bgr: np.ndarray,
    swapped_bgr: np.ndarray,
    heatmap: np.ndarray | None,
) -> tuple[np.ndarray, str]:
    """Tạo khung thứ 3: bản đồ nhiệt CFA/SRM hoặc bản đồ vùng đổi pixel INFERNO."""
    if heatmap is not None and heatmap.shape[:2] == swapped_bgr.shape[:2]:
        hm = np.nan_to_num(
            np.asarray(heatmap, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
        )
        hm_u8 = np.clip(hm * 255.0, 0, 255).astype(np.uint8)
        hm_col = cv2.applyColorMap(hm_u8, cv2.COLORMAP_INFERNO)
        vis = cv2.addWeighted(swapped_bgr, 0.45, hm_col, 0.55, 0.0)
        return vis, "Bản đồ dấu hiệu"
    if orig_bgr.shape[:2] == swapped_bgr.shape[:2]:
        diff = np.abs(orig_bgr.astype(np.int16) - swapped_bgr.astype(np.int16)).mean(
            axis=2
        )
        diff_u8 = np.clip(diff * 7.5, 0, 255).astype(np.uint8)
        vis = cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO)
        return vis, "Bản đồ sai khác"
    return swapped_bgr, "Vùng ghép thử nghiệm"


def _paste_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    bgr: np.ndarray,
    x0: int,
    y0: int,
    panel_w: int,
    panel_h: int,
) -> None:
    ih, iw = bgr.shape[:2]
    scale = min(panel_w / max(iw, 1), panel_h / max(ih, 1))
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    resized = cv2.resize(
        bgr,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    pil_img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    draw.rectangle(
        [x0 - 1, y0 - 1, x0 + panel_w + 1, y0 + panel_h + 1],
        outline=(203, 213, 225),
        fill=(15, 23, 42),
    )
    canvas.paste(pil_img, (x0 + (panel_w - nw) // 2, y0 + (panel_h - nh) // 2))


def _draw_metric_bars(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    width: int,
    metric_bars: list[tuple[str, float | None, float | None]],
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    """Vẽ thanh so sánh trực quan điểm trước/sau cho từng bộ dò trong [0, 1]."""
    label_w = 166
    val_w = 104
    bar_w = max(60, width - label_w - val_w - 12)
    for idx, (label, v_orig, v_fake) in enumerate(metric_bars[:5]):
        ry = y0 + idx * 32
        lbl_txt = label if len(label) <= 23 else f"{label[:22]}…"
        draw.text((x0, ry + 2), lbl_txt, fill=(30, 41, 59), font=font_small)
        bx = x0 + label_w
        # Thanh gốc (xám xanh)
        draw.rectangle([bx, ry + 2, bx + bar_w, ry + 11], fill=(226, 232, 240))
        if v_orig is not None:
            w0 = round(float(np.clip(v_orig, 0.0, 1.0)) * bar_w)
            draw.rectangle([bx, ry + 2, bx + w0, ry + 11], fill=(100, 116, 139))
        # Thanh deepfake (cam hổ phách)
        draw.rectangle([bx, ry + 14, bx + bar_w, ry + 23], fill=(226, 232, 240))
        if v_fake is not None:
            w1 = round(float(np.clip(v_fake, 0.0, 1.0)) * bar_w)
            fill_c = (217, 119, 6) if v_fake >= 0.6 else (180, 130, 60)
            draw.rectangle([bx, ry + 14, bx + w1, ry + 23], fill=fill_c)
        t0 = "—" if v_orig is None else f"{v_orig:.2f}".replace(".", ",")
        t1 = "—" if v_fake is None else f"{v_fake:.2f}".replace(".", ",")
        draw.text(
            (bx + bar_w + 8, ry + 5),
            f"{t0} → {t1}",
            fill=(15, 23, 42),
            font=font_small,
        )


def _format_fit_strip(fit_metrics: dict[str, Any]) -> str:
    parts: list[str] = []
    if fit_metrics.get("engine"):
        parts.append(f"Engine: {fit_metrics['engine']}")
    cs = fit_metrics.get("cos_src")
    ct = fit_metrics.get("cos_tgt")
    if cs is not None:
        ct_txt = "—" if ct is None else f"{ct:.3f}".replace(".", ",")
        parts.append(f"ArcFace cos_src={cs:.3f} / cos_tgt={ct_txt}".replace(".", ","))
    if fit_metrics.get("drift_px") is not None:
        pct = fit_metrics.get("drift_pct")
        pct_s = f" ({pct:.1f}%)" if pct is not None else ""
        parts.append(
            f"Trôi mốc: {fit_metrics['drift_px']:.1f}px{pct_s}".replace(".", ",")
        )
    if fit_metrics.get("ssim") is not None:
        parts.append(f"SSIM nền: {fit_metrics['ssim']:.3f}".replace(".", ","))
    if fit_metrics.get("glasses_rim_preserved") or fit_metrics.get(
        "glasses_frame_preserved"
    ):
        parts.append("Gọng kính: Giữ nguyên (BiSeNet)")
    elif fit_metrics.get("semantic_mask"):
        parts.append("Mask: BiSeNet/XSeg")
    return "  ·  ".join(parts)


def _compute_panel_size(orig_bgr: np.ndarray, *, rich_mode: bool) -> tuple[int, int]:
    """Tính kích thước khung ảnh theo tỉ lệ đầu vào trong biên an toàn."""
    ih, iw = orig_bgr.shape[:2]
    aspect_hw = ih / max(iw, 1)
    if rich_mode:
        panel_w = 480 if aspect_hw <= 0.65 else 440
        min_h, max_h = 220, 440
    else:
        panel_w = 580 if aspect_hw <= 0.65 else 540
        min_h, max_h = 270, 540
    panel_h = int(np.clip(round(panel_w * aspect_hw), min_h, max_h))
    return panel_w, panel_h


def _paste_donor_thumb(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    donor_bgr: np.ndarray | None,
    *,
    canvas_w: int,
    pad: int,
    header_h: int,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    if donor_bgr is None or donor_bgr.ndim != 3 or donor_bgr.size == 0:
        return
    thumb_sz = 54
    dh, dw = donor_bgr.shape[:2]
    side = min(dh, dw)
    cy0, cx0 = (dh - side) // 2, (dw - side) // 2
    d_sq = donor_bgr[cy0 : cy0 + side, cx0 : cx0 + side]
    d_res = cv2.resize(d_sq, (thumb_sz, thumb_sz), interpolation=cv2.INTER_AREA)
    d_pil = Image.fromarray(cv2.cvtColor(d_res, cv2.COLOR_BGR2RGB))
    dx = canvas_w - pad - thumb_sz
    dy = (header_h - thumb_sz) // 2
    draw.rectangle(
        [dx - 2, dy - 2, dx + thumb_sz + 1, dy + thumb_sz + 1],
        outline=(148, 163, 184),
    )
    canvas.paste(d_pil, (dx, dy))
    draw.text(
        (dx - 86, dy + 18),
        "Mặt nguồn:",
        fill=(203, 213, 225),
        font=font_small,
    )


def _apply_swapped_overlay(
    swapped_bgr: np.ndarray,
    swapped_mask: np.ndarray | None,
    *,
    rich_mode: bool,
    heatmap: np.ndarray | None,
) -> np.ndarray:
    from imageguard.forensics.localize.heatmap import overlay_mask

    if swapped_mask is None or swapped_mask.shape[:2] != swapped_bgr.shape[:2]:
        return swapped_bgr
    try:
        if rich_mode and heatmap is not None:
            contours, _ = cv2.findContours(
                (swapped_mask > 0).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            out = swapped_bgr.copy()
            cv2.drawContours(out, contours, -1, (0, 60, 240), 2, cv2.LINE_AA)
            return out
        return overlay_mask(swapped_bgr, swapped_mask, color=(0, 0, 255), alpha=0.38)
    except ValueError:
        return swapped_bgr


def _truncate_plate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: int,
) -> str:
    if max_w <= 24 or draw.textlength(text, font=font) <= max_w:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ell


def _draw_panel_footer(
    draw: ImageDraw.ImageDraw,
    *,
    x0: int,
    ty: int,
    panel_w: int,
    subtitle: str,
    sub_color: tuple[int, int, int],
    lines: list[str] | None,
    metric_bars: list[tuple[str, float | None, float | None]] | None,
    font_sub: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_body: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    draw.text(
        (x0, ty),
        _truncate_plate_text(draw, subtitle, font_sub, panel_w),
        fill=sub_color,
        font=font_sub,
    )
    if lines is not None:
        for li, line in enumerate(lines):
            draw.text(
                (x0, ty + 26 + li * 24),
                _truncate_plate_text(draw, str(line), font_body, panel_w),
                fill=(30, 41, 59),
                font=font_body,
            )
        return
    if metric_bars:
        draw.text(
            (x0, ty + 24),
            "So sánh điểm bộ dò (Xám = Gốc · Cam = Deepfake):",
            fill=(71, 85, 105),
            font=font_small,
        )
        _draw_metric_bars(draw, x0, ty + 44, panel_w, metric_bars, font_small)
        return
    draw.text(
        (x0, ty + 28),
        "Màu sáng biểu thị giá trị cao hơn.",
        fill=(71, 85, 105),
        font=font_small,
    )
    draw.text(
        (x0, ty + 50),
        "Đối chiếu vị trí với ảnh gốc.",
        fill=(71, 85, 105),
        font=font_small,
    )


def render_before_after_comparison_plate(
    orig_bgr: np.ndarray,
    swapped_bgr: np.ndarray,
    orig_lines: list[str],
    swapped_lines: list[str],
    *,
    swapped_mask: np.ndarray | None = None,
    title: str = "ImageGuard Forensics — Đối chứng Khép kín (Ảnh gốc vs Gắn Deepfake)",
    donor_bgr: np.ndarray | None = None,
    heatmap: np.ndarray | None = None,
    fit_metrics: dict[str, Any] | None = None,
    metric_bars: list[tuple[str, float | None, float | None]] | None = None,
) -> np.ndarray:
    """Dựng ảnh đối chiếu 2 hoặc 3 cột (gốc | gắn mặt | bản đồ pháp y) tiếng Việt."""
    from imageguard.evaluation.synth_disclosure import apply_deepfake_disclosure

    # Sản phẩm trình bày: nửa ảnh ghép luôn mang nhãn công bố deepfake.
    swapped_bgr = apply_deepfake_disclosure(swapped_bgr)
    rich_mode = any(
        x is not None for x in (donor_bgr, heatmap, fit_metrics, metric_bars)
    )
    panel_w, panel_h = _compute_panel_size(orig_bgr, rich_mode=rich_mode)
    n_panels = 3 if rich_mode else 2
    pad, header_h, disc_h = 22, 64, 12
    bar_rows = len(metric_bars[:5]) if metric_bars else 0
    footer_lines = max(len(orig_lines), len(swapped_lines), 1)
    body_h = max(36 + footer_lines * 25 + 16, 56 + bar_rows * 32 + 12)
    strip_txt = _format_fit_strip(fit_metrics) if fit_metrics else ""
    fit_h = 38 if strip_txt else 0
    canvas_w = pad * (n_panels + 1) + panel_w * n_panels
    canvas_h = header_h + pad // 2 + panel_h + body_h + fit_h + disc_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_plate_font(19, bold=True)
    font_sub = _load_plate_font(15, bold=True)
    font_body = _load_plate_font(14, bold=False)
    font_small = _load_plate_font(12, bold=False)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(15, 23, 42))
    has_donor = donor_bgr is not None and donor_bgr.ndim == 3 and donor_bgr.size > 0
    title_max_w = canvas_w - pad * 2 - (154 if has_donor else 0)
    draw.text(
        (pad, 20),
        _truncate_plate_text(draw, title, font_title, title_max_w),
        fill=(248, 250, 252),
        font=font_title,
    )
    _paste_donor_thumb(
        canvas,
        draw,
        donor_bgr,
        canvas_w=canvas_w,
        pad=pad,
        header_h=header_h,
        font_small=font_small,
    )

    right_bgr = _apply_swapped_overlay(
        swapped_bgr, swapped_mask, rich_mode=rich_mode, heatmap=heatmap
    )
    panels: list[tuple[np.ndarray, str, tuple[int, int, int], list[str] | None]] = [
        (orig_bgr, "Ảnh gốc", (51, 65, 85), orig_lines),
        (
            right_bgr,
            "Ảnh ghép thử nghiệm",
            (180, 83, 9),
            swapped_lines,
        ),
    ]
    if rich_mode:
        diag_bgr, diag_title = _build_diagnostic_panel_bgr(
            orig_bgr, swapped_bgr, heatmap
        )
        panels.append((diag_bgr, diag_title, (30, 58, 138), None))

    box_y0 = header_h + pad // 2
    for idx, (bgr, subtitle, sub_color, lines) in enumerate(panels):
        x0 = pad + idx * (panel_w + pad)
        _paste_panel(canvas, draw, bgr, x0, box_y0, panel_w, panel_h)
        _draw_panel_footer(
            draw,
            x0=x0,
            ty=box_y0 + panel_h + 10,
            panel_w=panel_w,
            subtitle=subtitle,
            sub_color=sub_color,
            lines=lines,
            metric_bars=metric_bars,
            font_sub=font_sub,
            font_body=font_body,
            font_small=font_small,
        )

    y_cur = box_y0 + panel_h + body_h
    if strip_txt:
        draw.rectangle(
            [pad, y_cur, canvas_w - pad, y_cur + 30],
            fill=(226, 232, 240),
            outline=(203, 213, 225),
        )
        fit_line = _truncate_plate_text(
            draw,
            f"Định lượng khớp mặt: {strip_txt}",
            font_small,
            canvas_w - pad * 2 - 20,
        )
        draw.text((pad + 10, y_cur + 7), fit_line, fill=(15, 23, 42), font=font_small)
        y_cur += fit_h

    out_rgb = np.asarray(canvas, dtype=np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
