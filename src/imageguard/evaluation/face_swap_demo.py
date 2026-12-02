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
    det_source = detect_primary_face_details(source_bgr, detect_max_side=detect_max_side)
    if det_source is None:
        raise ValueError("Không phát hiện được khuôn mặt đủ điều kiện trên ảnh mặt nguồn.")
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

    det_target = detect_primary_face_details(target_bgr, detect_max_side=detect_max_side)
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

    _, _, tw, th = target_bbox
    # Tâm ellipse theo trung bình 5 mốc; bán trục rộng hơn bản cũ để phủ
    # gần trọn khuôn mặt (má/cằm/trán) thay vì chỉ vùng giữa — người xem
    # trước đây thấy "không bao quát mặt".
    cx = round(float(np.mean(dst_pts[:, 0])))
    cy = round(float(np.mean(dst_pts[:, 1])) + 0.02 * th)
    ax = max(16, round(tw * 0.50))
    ay = max(20, round(th * 0.60))

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
    # Giữ vùng mặt nạ cách viền tối thiểu 1 px để cv2.seamlessClone không lỗi biên.
    mask[0, :] = 0
    mask[-1, :] = 0
    mask[:, 0] = 0
    mask[:, -1] = 0
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Vùng mặt nạ ghép nằm ngoài biên ảnh đích.")

    warped_matched = _match_lab_color(warped, target_bgr, mask)
    if smooth_skin:
        warped_matched = cv2.bilateralFilter(
            warped_matched, d=9, sigmaColor=55, sigmaSpace=55
        )
    if enhance_realism:
        # 1) Khôi phục vi kết cấu: warp + scale làm da phẳng; unsharp nhẹ
        #    trả lại chi tiết lỗ chân lông/nếp gấp thay vì mảng láng giả.
        warped_matched = cv2.addWeighted(
            warped_matched, 1.35,
            cv2.GaussianBlur(warped_matched, (0, 0), 1.1), -0.35, 0,
        )
        # 2) Khớp hạt nhiễu cảm biến: đo σ residual trong vùng mặt đích rồi
        #    cộng noise cùng cỡ vào bản warp (seed theo nội dung khung → tái
        #    lập được, vẫn khác nhau giữa các khung).
        tgt_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
        resid = tgt_gray.astype(np.float32) - cv2.medianBlur(tgt_gray, 5).astype(np.float32)
        region = mask > 0
        sigma = float(resid[region].std()) if np.any(region) else 0.0
        sigma = min(max(sigma, 0.0), 6.0)
        if sigma > 0.0:
            seed = int.from_bytes(
                hashlib.sha256(np.ascontiguousarray(target_bgr)).digest()[:4], "big",
            )
            noise = np.random.default_rng(seed).normal(
                0.0, sigma * 0.7, warped_matched.shape,
            ).astype(np.float32)
            warped_matched = np.clip(
                warped_matched.astype(np.float32) + noise, 0, 255,
            ).astype(np.uint8)

    if blend_mode == "poisson":
        center_x = max(1, min(w - 2, int((xs.min() + xs.max()) // 2)))
        center_y = max(1, min(h - 2, int((ys.min() + ys.max()) // 2)))
        swapped = cv2.seamlessClone(
            warped_matched, target_bgr, mask, (center_x, center_y), cv2.NORMAL_CLONE
        )
    else:
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (21, 21), 7.0)[:, :, None]
        blended = (
            target_bgr.astype(np.float32) * (1.0 - alpha)
            + warped_matched.astype(np.float32) * alpha
        )
        swapped = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    metadata: dict[str, Any] = {
        "target_bbox": [int(v) for v in target_bbox],
        "source_bbox": [int(v) for v in source_bbox],
        "blend_mode": blend_mode,
        "smooth_skin": bool(smooth_skin),
        "enhance_realism": bool(enhance_realism),
        "mask_area_frac": round(float(ys.size) / float(h * w), 6),
    }
    return swapped, metadata


def synthesize_face_swap(
    target_bgr: np.ndarray,
    source_bgr: np.ndarray,
    *,
    blend_mode: BlendMode = "poisson",
    smooth_skin: bool = False,
    detect_max_side: int = 1280,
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
    )


def synthesize_face_swap_file(
    target_path: Path,
    source_path: Path,
    out_dir: Path,
    *,
    blend_mode: BlendMode = "poisson",
    smooth_skin: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Đọc ảnh đích/nguồn từ đĩa, ghép khuôn mặt và lưu thành PNG không nén."""
    target_bgr = _read_bgr_image(Path(target_path), "ảnh đích")
    source_bgr = _read_bgr_image(Path(source_path), "ảnh mặt nguồn")
    swapped, meta = synthesize_face_swap(
        target_bgr,
        source_bgr,
        blend_mode=blend_mode,
        smooth_skin=smooth_skin,
    )
    ok, buf = cv2.imencode(".png", swapped)
    if not ok:
        raise ValueError("Không mã hóa được tệp PNG kết quả ghép mặt.")
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"demo_faceswap_{secrets.token_hex(4)}.png"
    out_path.write_bytes(buf.tobytes())
    return out_path, meta


def default_demo_face_paths(base_dir: Path | None = None) -> tuple[Path | None, Path | None]:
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
            cand = root / "deepfake-coc-pilot" / "case-03.png"
            if cand.is_file():
                source_path = cand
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
        _add("CoC Ảnh thật đối chứng (case-01)", root / "deepfake-coc-pilot" / "case-01.png")
        pilot_dir = root / "deepfake-coc-pilot"
        if pilot_dir.is_dir():
            for p in sorted(pilot_dir.glob("*")):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    _add(f"CoC Pilot ({p.stem})", p)
    return items


def _load_plate_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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
    draw.line([(pad, header_h - 8), (canvas_w - pad, header_h - 8)], fill=(209, 213, 219), width=2)

    right_bgr = swapped_bgr
    if swapped_mask is not None and swapped_mask.shape[:2] == swapped_bgr.shape[:2]:
        try:
            right_bgr = overlay_mask(swapped_bgr, swapped_mask, color=(0, 0, 255), alpha=0.38)
        except ValueError:
            right_bgr = swapped_bgr

    for idx, (bgr, x0, subtitle, lines) in enumerate(
        [
            (orig_bgr, pad, "1. Ảnh gốc từ Camera", orig_lines),
            (right_bgr, pad * 2 + panel_w, "2. Ảnh sau gắn Deepfake (Face-Swap)", swapped_lines),
        ]
    ):
        ih, iw = bgr.shape[:2]
        scale = min(panel_w / max(iw, 1), panel_h / max(ih, 1))
        nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        box_y0 = header_h
        draw.rectangle([x0 - 1, box_y0 - 1, x0 + panel_w + 1, box_y0 + panel_h + 1], outline=(209, 213, 219), fill=(249, 250, 251))
        ox = x0 + (panel_w - nw) // 2
        oy = box_y0 + (panel_h - nh) // 2
        canvas.paste(pil_img, (ox, oy))

        ty = box_y0 + panel_h + 10
        sub_color = (22, 101, 52) if idx == 0 else (185, 28, 28)
        draw.text((x0, ty), subtitle, fill=sub_color, font=font_sub)
        for li, line in enumerate(lines):
            draw.text((x0, ty + 28 + li * 26), str(line), fill=(31, 41, 55), font=font_body)

    out_rgb = np.asarray(canvas, dtype=np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
