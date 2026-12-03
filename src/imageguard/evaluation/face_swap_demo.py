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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from imageguard.core.paths import data_root, model_root
from imageguard.evaluation.face_occlusion import apply_glasses_overlay
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
    yunet_integrity_error,
)

BlendMode = Literal["poisson", "feather"]


@dataclass(frozen=True)
class PreparedSourceFace:
    """Thông tin khuôn mặt nguồn đã chuẩn bị sẵn 5 mốc YuNet để tái sử dụng nhiều khung hình."""

    bgr: np.ndarray
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    label: str = ""


def _read_bgr_image(path: Path, role_label: str) -> np.ndarray:
    """Đọc tệp ảnh BGR hỗ trợ đường dẫn Unicode trên Windows."""
    if not path.is_file():
        raise ValueError(f"Không tìm thấy tệp {role_label}.")
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Không giải mã được tệp {role_label}.")
    return bgr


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


def synthesize_face_swap_prepared(
    target_bgr: np.ndarray,
    prepared: PreparedSourceFace,
    *,
    blend_mode: BlendMode = "poisson",
    smooth_skin: bool = False,
    detect_max_side: int = 640,
    enhance_realism: bool = False,
    preserve_glasses: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ghép khuôn mặt từ ``prepared`` vào ``target_bgr`` mà không phải dò lại ảnh nguồn.

    ``enhance_realism=True``: chế độ "khó" cho kiểm chứng — khôi phục vi kết
    cấu sau warp (unsharp nhẹ, chống mảng da mờ) và cộng hạt nhiễu khớp σ
    nhiễu cảm biến vùng mặt đích (chống "da láng" bất thường). Mục đích là
    làm deepfake trông tự nhiên hơn để kiểm tra bộ dò có bắt được tín hiệu
    tinh vi hơn hay không — không thay đổi logic suy luận.
    """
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

    det_target = detect_primary_face_details(
        target_bgr, detect_max_side=detect_max_side
    )
    if det_target is None:
        raise ValueError("Không phát hiện được khuôn mặt đủ điều kiện trên ảnh đích.")
    target_bbox, _, dst_pts = det_target

    source_bgr = prepared.bgr
    source_bbox = prepared.bbox
    src_pts = prepared.landmarks

    mat, _ = cv2.estimateAffinePartial2D(
        np.asarray(src_pts, dtype=np.float32),
        np.asarray(dst_pts, dtype=np.float32),
        method=cv2.LMEDS,
    )
    if mat is None:
        raise ValueError("Không ước lượng được phép biến đổi hình học 5 mốc khuôn mặt.")

    warped = cv2.warpAffine(
        source_bgr,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # 1) Mặt nạ phần khuôn mặt hợp lệ của ảnh nguồn sau warp (loại nền/tường/áo
    #    ngoài source_bbox và tránh vệt phản chiếu cạnh ảnh).
    sh, sw = source_bgr.shape[:2]
    sbx, sby, sbw, sbh = source_bbox
    src_valid = np.zeros((sh, sw), dtype=np.uint8)
    scx = round(sbx + sbw * 0.5)
    scy = round(sby + sbh * 0.5)
    sax = max(8, round(sbw * 0.45))
    say = max(10, round(sbh * 0.50))
    cv2.ellipse(src_valid, (scx, scy), (sax, say), 0, 0, 360, 255, -1)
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

    # 2) Oval giải phẫu xoay theo góc nghiêng hai mắt (tránh tràn xuống cổ/áo).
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

    # 3) Loại pixel không phải da (như cổ áo trắng của ảnh nguồn) ở vùng dưới miệng.
    ycrcb = cv2.cvtColor(warped, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin = ((cr >= 126) & (cr <= 185) & (cb >= 72) & (cb <= 135)).astype(np.uint8) * 255
    skin_dil = cv2.dilate(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mouth_cut_y = round(float(mouth_mid[1]) + 0.12 * face_h)
    if 0 <= mouth_cut_y < h:
        chin_band = np.zeros_like(mask)
        chin_band[mouth_cut_y:, :] = 255
        non_skin_chin = cv2.bitwise_and(chin_band, cv2.bitwise_not(skin_dil))
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(non_skin_chin))

    # Giữ vùng mặt nạ cách viền tối thiểu 2 px để blend/seamlessClone an toàn.
    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Vùng mặt nạ ghép nằm ngoài biên ảnh đích.")

    warped_matched = _match_skin_tone(warped, target_bgr, mask)
    if smooth_skin:
        warped_matched = cv2.bilateralFilter(
            warped_matched, d=9, sigmaColor=55, sigmaSpace=55
        )
    if enhance_realism:
        # 1) Khôi phục vi kết cấu: warp + scale làm da phẳng; unsharp nhẹ
        #    trả lại chi tiết lỗ chân lông/nếp gấp thay vì mảng láng giả.
        warped_matched = cv2.addWeighted(
            warped_matched,
            1.35,
            cv2.GaussianBlur(warped_matched, (0, 0), 1.1),
            -0.35,
            0,
        )
        # 2) Khớp hạt nhiễu cảm biến: đo σ residual trong vùng mặt đích rồi
        #    cộng noise cùng cỡ vào bản warp (seed theo nội dung khung → tái
        #    lập được, vẫn khác nhau giữa các khung).
        tgt_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
        resid = tgt_gray.astype(np.float32) - cv2.medianBlur(tgt_gray, 5).astype(
            np.float32
        )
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
                .normal(
                    0.0,
                    sigma * 0.7,
                    warped_matched.shape,
                )
                .astype(np.float32)
            )
            warped_matched = np.clip(
                warped_matched.astype(np.float32) + noise,
                0,
                255,
            ).astype(np.uint8)

    if blend_mode == "poisson":
        # Laplacian Pyramid blend cho chuyển tiếp gradient tự nhiên (tránh bệt trắng
        # khi seamlessClone chạm tóc/gọng kính), giữ tương thích tên mode 'poisson'.
        sigma_f = max(6.0, 0.06 * float(min(tw, th)))
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigma_f)
        swapped = laplacian_pyramid_blend(target_bgr, warped_matched, alpha, levels=4)
    else:
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (21, 21), 7.0)
        swapped = laplacian_pyramid_blend(target_bgr, warped_matched, alpha, levels=4)

    overlay_meta: dict[str, object] = {}
    if preserve_glasses:
        # The geometric mask stops at the cheek; glasses temples stick out.
        # Restore only the target frame (BiSeNet class 6 + dark pixels) so the
        # result keeps a complete pair of glasses instead of a cut frame.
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
        "mask_area_frac": round(float(ys.size) / float(h * w), 6),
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
    )


def synthesize_face_swap_file(
    target_path: Path,
    source_path: Path,
    out_dir: Path,
    *,
    blend_mode: BlendMode = "poisson",
    smooth_skin: bool = False,
    preserve_glasses: bool = False,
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
    return target_path, source_path


def list_demo_source_faces(base_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Liệt kê các ảnh chân dung mẫu phục vụ trình diễn gắn khuôn mặt Deepfake."""
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(Path(base_dir))
    else:
        roots.extend([data_root(), model_root() / "data"])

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
        _add(
            "CoC Deepfake mẫu frontal (case-04)",
            root / "deepfake-coc-pilot" / "case-04.png",
        )
        _add("CoC Deepfake mẫu (case-03)", root / "deepfake-coc-pilot" / "case-03.png")
        for p in sorted((root / "deepfake_real_samples").glob("*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                _add(f"Deepfake thực tế ({p.stem})", p)
        ff_dir = root / "deepfake" / "faceforensics"
        if ff_dir.is_dir():
            for p in sorted(ff_dir.glob("**/0017_fake.*")):
                _add(f"FaceForensics++ ({p.stem})", p)
            for p in sorted(ff_dir.glob("**/0048_fake.*")):
                _add(f"FaceForensics++ ({p.stem})", p)
        _add(
            "CoC Ảnh thật đối chứng (case-01)",
            root / "deepfake-coc-pilot" / "case-01.png",
        )
        pilot_dir = root / "deepfake-coc-pilot"
        if pilot_dir.is_dir():
            for p in sorted(pilot_dir.glob("*")):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    _add(f"CoC Pilot ({p.stem})", p)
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


def render_before_after_comparison_plate(
    orig_bgr: np.ndarray,
    swapped_bgr: np.ndarray,
    orig_lines: list[str],
    swapped_lines: list[str],
    *,
    swapped_mask: np.ndarray | None = None,
    title: str = "ImageGuard Forensics — Đối chứng Khép kín (Ảnh gốc vs Gắn Deepfake)",
) -> np.ndarray:
    """Dựng ảnh đối chiếu hai cột (trước và sau gắn Deepfake) kèm chỉ số tiếng Việt."""
    from imageguard.forensics.localize.heatmap import overlay_mask

    panel_w, panel_h = 540, 405
    pad = 24
    header_h = 60
    footer_lines = max(len(orig_lines), len(swapped_lines), 1)
    footer_h = 34 + footer_lines * 28 + 20
    canvas_w = pad * 3 + panel_w * 2
    canvas_h = header_h + panel_h + footer_h

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_plate_font(20, bold=True)
    font_sub = _load_plate_font(16, bold=True)
    font_body = _load_plate_font(15, bold=False)

    draw.text((pad, 16), title, fill=(17, 24, 39), font=font_title)
    draw.line(
        [(pad, header_h - 8), (canvas_w - pad, header_h - 8)],
        fill=(209, 213, 219),
        width=2,
    )

    right_bgr = swapped_bgr
    if swapped_mask is not None and swapped_mask.shape[:2] == swapped_bgr.shape[:2]:
        try:
            right_bgr = overlay_mask(
                swapped_bgr, swapped_mask, color=(0, 0, 255), alpha=0.38
            )
        except ValueError:
            right_bgr = swapped_bgr

    for idx, (bgr, x0, subtitle, lines) in enumerate(
        [
            (orig_bgr, pad, "1. Ảnh gốc từ Camera", orig_lines),
            (
                right_bgr,
                pad * 2 + panel_w,
                "2. Ảnh sau gắn Deepfake (Face-Swap)",
                swapped_lines,
            ),
        ]
    ):
        ih, iw = bgr.shape[:2]
        scale = min(panel_w / max(iw, 1), panel_h / max(ih, 1))
        nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
        resized = cv2.resize(
            bgr,
            (nw, nh),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        box_y0 = header_h
        draw.rectangle(
            [x0 - 1, box_y0 - 1, x0 + panel_w + 1, box_y0 + panel_h + 1],
            outline=(209, 213, 219),
            fill=(249, 250, 251),
        )
        ox = x0 + (panel_w - nw) // 2
        oy = box_y0 + (panel_h - nh) // 2
        canvas.paste(pil_img, (ox, oy))

        ty = box_y0 + panel_h + 10
        sub_color = (22, 101, 52) if idx == 0 else (185, 28, 28)
        draw.text((x0, ty), subtitle, fill=sub_color, font=font_sub)
        for li, line in enumerate(lines):
            draw.text(
                (x0, ty + 28 + li * 26), str(line), fill=(31, 41, 55), font=font_body
            )

    out_rgb = np.asarray(canvas, dtype=np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
