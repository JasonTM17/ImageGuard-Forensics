"""Tổng hợp giả mạo Copy-Move trực tiếp trên ảnh chụp thật phục vụ trình diễn.

Mô-đun thuần xử lý ảnh (Qt-free) nằm trong ``evaluation/``. Cho phép chọn tự
động một vùng giàu gradient kết cấu trên ảnh vừa chụp từ Camera USB / Webcam,
nhân bản sang một vùng có độ sáng tương đồng ở khoảng cách an toàn rồi trả về
ảnh giả mạo cùng mặt nạ chuẩn ``uint8`` để ``SIFT Keypoint`` và ``Block-DCT``
kiểm chứng trực tiếp ngay trên bục trình bày.
"""

from __future__ import annotations

import math
import secrets
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _read_bgr_image(path: Path, role_label: str) -> np.ndarray:
    if not path.is_file():
        raise ValueError(f"Không tìm thấy tệp {role_label}.")
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Không giải mã được tệp {role_label}.")
    return bgr


def _stamp_fallback_texture(patch: np.ndarray) -> np.ndarray:
    """Bổ sung vài chi tiết hình học nhỏ nếu nền chụp quá trơn để SIFT/DCT khóa ổn định."""
    out = patch.copy()
    ph, pw = out.shape[:2]
    cx, cy = pw // 2, ph // 2
    r = max(8, min(pw, ph) // 5)
    mean_c = tuple(int(v) for v in np.clip(np.mean(out, axis=(0, 1)), 40, 210))
    accent_a = tuple(max(10, min(245, c + (45 if c < 180 else -45))) for c in mean_c)
    accent_b = tuple(max(10, min(245, c - (55 if c > 80 else -55))) for c in mean_c)
    cv2.circle(out, (cx, cy), r, accent_a, 2)
    cv2.rectangle(out, (max(4, cx - r), max(4, cy - r)), (min(pw - 5, cx + r), min(ph - 5, cy + r)), accent_b, 2)
    cv2.line(out, (4, 4), (pw - 5, ph - 5), accent_a, 1)
    return out


def synthesize_live_copymove(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Tạo một cặp sao chép–dán (Copy-Move) ngay trên ảnh thật ``bgr``.

    Trả về ``(forged_bgr, gt_mask, metadata)``.
    """
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải là ảnh màu BGR 3 kênh uint8.")
    h, w = bgr.shape[:2]
    if min(h, w) < 128:
        raise ValueError("Kích thước ảnh quá nhỏ (cần tối thiểu 128×128 px).")

    patch_side = max(48, min(112, min(h, w) // 4))
    margin = max(8, min(24, min(h, w) // 20))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    step = max(16, patch_side // 2)
    candidates: list[tuple[float, float, int, int]] = []
    for y in range(margin, h - margin - patch_side + 1, step):
        for x in range(margin, w - margin - patch_side + 1, step):
            g_win = grad[y : y + patch_side, x : x + patch_side]
            p_win = gray[y : y + patch_side, x : x + patch_side]
            energy = float(np.mean(g_win) + 0.5 * np.std(p_win))
            mean_luma = float(np.mean(p_win))
            candidates.append((energy, mean_luma, x, y))

    if not candidates:
        raise ValueError("Không đủ không gian ảnh để chọn vùng Copy-Move.")

    # Chọn vùng nguồn có mật độ biên/kết cấu cao nhất
    src_energy, src_luma, sx, sy = max(candidates, key=lambda c: c[0])
    min_dist = 1.6 * float(patch_side)

    dest_choices = [
        (abs(c[1] - src_luma), math.hypot(c[2] - sx, c[3] - sy), c[2], c[3])
        for c in candidates
        if math.hypot(c[2] - sx, c[3] - sy) >= min_dist
    ]
    if not dest_choices:
        dest_choices = [
            (abs(c[1] - src_luma), math.hypot(c[2] - sx, c[3] - sy), c[2], c[3])
            for c in candidates
            if (c[2], c[3]) != (sx, sy)
        ]
    if not dest_choices:
        raise ValueError("Không tìm được vị trí đích tách biệt cho vùng sao chép.")

    _, dist, dx, dy = min(dest_choices, key=lambda item: (item[0], -item[1]))

    forged = bgr.copy()
    patch = forged[sy : sy + patch_side, sx : sx + patch_side].copy()
    textured_boost = False
    if float(np.std(grad[sy : sy + patch_side, sx : sx + patch_side])) < 4.0:
        patch = _stamp_fallback_texture(patch)
        forged[sy : sy + patch_side, sx : sx + patch_side] = patch
        textured_boost = True

    forged[dy : dy + patch_side, dx : dx + patch_side] = patch
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[sy : sy + patch_side, sx : sx + patch_side] = 255
    mask[dy : dy + patch_side, dx : dx + patch_side] = 255

    meta: dict[str, Any] = {
        "source_box": [int(sx), int(sy), int(patch_side), int(patch_side)],
        "dest_box": [int(dx), int(dy), int(patch_side), int(patch_side)],
        "patch_side": int(patch_side),
        "displacement": round(float(dist), 2),
        "source_energy": round(float(src_energy), 2),
        "textured_boost": textured_boost,
    }
    return forged, mask, meta


def synthesize_live_copymove_file(src_path: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Đọc ảnh từ ``src_path``, tạo bản Copy-Move tự động và lưu PNG lossless."""
    bgr = _read_bgr_image(Path(src_path), "ảnh gốc Camera/mẫu")
    forged, _mask, meta = synthesize_live_copymove(bgr)
    ok, buf = cv2.imencode(".png", forged)
    if not ok:
        raise ValueError("Không mã hóa được tệp PNG kết quả Copy-Move.")
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"demo_live_copymove_{secrets.token_hex(4)}.png"
    out_path.write_bytes(buf.tobytes())
    return out_path, meta
