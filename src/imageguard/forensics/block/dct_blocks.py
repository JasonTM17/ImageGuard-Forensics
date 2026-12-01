"""Trích feature DCT của mọi block overlap B×B, stride 1.

DCT-II: F(u,v) = α(u)α(v) ΣΣ f(x,y)·cos[(2x+1)uπ/2B]·cos[(2y+1)vπ/2B]
Tách được thành F = D·block·Dᵀ → vector hoá theo hàng (RAM vừa phải).

Feature = `n_coeffs` hệ số zigzag đầu, LƯỢNG TỬ HOÁ (round(F/Q)) — lượng tử
hoá làm feature bất biến nhẹ với nhiễu/JPEG: hai block giống nhau sau nén
vẫn rơi cùng bin. Q tăng dần theo tần số (hệ số cao kém tin cậy hơn).
"""

from __future__ import annotations

import threading

import numpy as np

from imageguard.forensics.base import cancelled


def dct_basis(B: int) -> np.ndarray:
    """Ma trận cơ sở DCT-II (loại 2) kích thước B×B, trực giao.

    Mỗi hàng u là một cosin theo tọa độ không gian; nhân D @ block @ Dᵀ
    tương đương biến đổi DCT 2D từng block (chủ đề khóa: DCT / JPEG).

    Tham số:
        B: cạnh block (px), thường 8 hoặc 16.

    Trả về:
        ndarray float (B, B) — ma trận D dùng trong F = D @ block @ D.T.
    """
    n = np.arange(B)
    u = n[:, None]
    alpha = np.where(u == 0, np.sqrt(1.0 / B), np.sqrt(2.0 / B))
    return alpha * np.cos((2 * n[None, :] + 1) * u * np.pi / (2 * B))


def zigzag_indices(B: int, k: int) -> np.ndarray:
    """Chỉ số phẳng (u·B+v) của k hệ số DCT đầu theo quét zigzag.

    Zigzag ưu tiên tần số thấp (góc trên-trái ma trận DCT) — cùng thứ tự
    lượng tử trong JPEG (chủ đề: DCT / JPEG).

    Tham số:
        B: cạnh block; k: số hệ số giữ lại làm feature (≤ B²).

    Trả về:
        ndarray int độ dài k — chỉ số cột trong vector hoá B² chiều.
    """
    if k < 0 or k > B * B:
        # Config sai (n_coeffs vượt B², hoặc âm) sẽ tạo feature matrix lệch
        # độ rộng — fail sớm với thông điệp rõ, method-isolation chuyển thành
        # verdict error kèm thông điệp trong limitations thay vì crash mờ.
        # k == 0 giữ semantics course-lock "0 hệ số → mảng rỗng".
        raise ValueError(f"n_coeffs phải trong [0, {B * B}] với B={B}: nhận {k}")
    order = sorted(
        ((u, v) for u in range(B) for v in range(B)),
        key=lambda p: (p[0] + p[1], -p[0] if (p[0] + p[1]) % 2 else p[0]),
    )
    return np.array([u * B + v for u, v in order[:k]])


def block_std_map(gray: np.ndarray, B: int) -> np.ndarray:
    """Độ lệch chuẩn cục bộ mỗi vị trí top-left block B×B (stride 1).

    Dùng lọc hộp (box filter) tính E[x] và E[x²] rồi var = E[x²]−E[x]²
    (chủ đề: spatial filtering / thống kê cửa sổ). Block phẳng (std≈0)
    bị loại sau vì DCT giống nhau nhưng không chứng minh copy-move.

    Tham số:
        gray: ảnh xám (H, W); B: kích thước block.

    Trả về:
        ndarray float (H−B+1, W−B+1) — σ mỗi cửa sổ trượt.
    """
    import cv2

    g = gray.astype(np.float32)
    H, W = g.shape
    # anchor=(0,0): giá trị tại (r,c) = thống kê block top-left (r,c) —
    # align đúng vị trí sliding_window_view.
    mean = cv2.boxFilter(g, -1, (B, B), anchor=(0, 0), normalize=True)
    mean2 = cv2.boxFilter(g * g, -1, (B, B), anchor=(0, 0), normalize=True)
    var = np.clip(mean2 - mean * mean, 0, None)
    return np.sqrt(var)[: H - B + 1, : W - B + 1]


def extract_features(
    gray: np.ndarray,
    B: int,
    n_coeffs: int = 24,
    flat_std_eps: float = 5.0,
    cancel: threading.Event | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vector feature DCT đã lượng tử cho mọi block chồng lấn stride 1.

    Tối ưu: chỉ nhân chiếu trực tiếp trên đúng ``n_coeffs`` hàm cơ sở 2D zigzag
    thay vì tính đủ ``B²`` hệ số rồi vứt bỏ, giúp nhanh gấp ~4× và hỗ trợ ``cancel``.
    """
    if n_coeffs == 0:
        stds = block_std_map(gray, B)
        pos = np.argwhere(stds >= flat_std_eps).astype(np.int32)
        return np.empty((len(pos), 0), dtype=np.int32), pos

    D = dct_basis(B).astype(np.float32)
    zz = zigzag_indices(B, n_coeffs)
    uu, vv = np.divmod(zz, B)
    q = (1.0 + (uu + vv) / 4.0).astype(np.float32)
    # basis_flat: (B*B, n_coeffs) — F_k = sum_{x,y} D[u_k,x] * block[x,y] * D[v_k,y]
    basis_flat = np.ascontiguousarray(
        (D[uu, :, None] * D[vv, None, :]).reshape(n_coeffs, B * B).T,
        dtype=np.float32,
    )

    win = np.lib.stride_tricks.sliding_window_view(gray.astype(np.float32), (B, B))
    n_rows = win.shape[0]
    stds = block_std_map(gray, B)  # (H-B+1, W-B+1) align với top-left
    keep_mask = stds >= flat_std_eps
    pos = np.argwhere(keep_mask).astype(np.int32)
    if len(pos) == 0:
        return np.empty((0, n_coeffs), dtype=np.int32), pos

    feats = np.empty((len(pos), n_coeffs), np.int32)
    offset = 0
    for r in range(n_rows):
        if r & 63 == 0 and cancelled(cancel):
            return np.empty((0, n_coeffs), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
        keep_r = keep_mask[r]
        cnt = int(keep_r.sum())
        if cnt == 0:
            continue
        blocks = win[r][keep_r].reshape(cnt, B * B)
        proj = blocks @ basis_flat
        feats[offset : offset + cnt] = np.rint(proj / q).astype(np.int32)
        offset += cnt
    return feats, pos
