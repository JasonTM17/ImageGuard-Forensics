"""Đọc EXIF/metadata qua Pillow. Trả dict chuẩn hoá; missing tags ghi rõ —
thiếu metadata cũng là một quan sát (không phải lỗi)."""

from __future__ import annotations

import struct
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

# Các tag quan trọng cho forensic — thiếu/bất thường đều đáng ghi nhận.
KEY_TAGS = ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "Orientation")

# Bảng lượng tử hóa chuẩn JPEG IJG Annex K (Luminance 8x8 zig-zag/row-major flattened).
_IJG_STD_LUMA_Q50 = np.array(
    [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ],
    dtype=np.float32,
)
_MAX_THUMB_BYTES = 2 * 1024 * 1024
_MAX_THUMB_PIXELS = 4_000_000


def _detect_c2pa_marker(raw: bytes) -> dict[str, Any]:
    """Quét thuần Python dấu hiệu hộp/chunk JUMBF/C2PA (chỉ kiểm tra marker cấu trúc)."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and b"caBX" in raw:
        return {"present": True, "container": "png_caBX"}
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP" and (b"C2PA" in raw or b"c2pa" in raw):
        return {"present": True, "container": "webp_c2pa"}
    if raw.startswith(b"\xff\xd8") and b"\xff\xeb" in raw and b"jumb" in raw and (
        b"c2pa" in raw or b"c2ma" in raw
    ):
        return {"present": True, "container": "jpeg_app11_jumbf"}
    if b"jumb" in raw and b"c2pa" in raw:
        return {"present": True, "container": "jumbf_c2pa"}
    return {"present": False, "container": None}


def _extract_jpeg_dqt(im: Image.Image) -> dict[str, Any] | None:
    """Trích thống kê bảng lượng tử hóa DQT của JPEG từ Pillow ``im.quantization``."""
    if (im.format or "").upper() != "JPEG":
        return None
    quant = getattr(im, "quantization", None)
    if not isinstance(quant, dict) or not quant:
        return None
    tbl0 = quant.get(0)
    if tbl0 is None:
        first_key = next(iter(quant))
        tbl0 = quant[first_key]
    arr0 = np.asarray(list(tbl0), dtype=np.float32)
    if arr0.size == 0:
        return None
    luma_mean = round(float(arr0.mean()), 2)
    chroma_mean: float | None = None
    if 1 in quant:
        arr1 = np.asarray(list(quant[1]), dtype=np.float32)
        if arr1.size > 0:
            chroma_mean = round(float(arr1.mean()), 2)
    non_standard = False
    if arr0.size == 64:
        ratios = arr0 / _IJG_STD_LUMA_Q50
        pos = ratios[arr0 > 1.0]
        if pos.size >= 8:
            med = float(np.median(pos))
            if med > 0.0:
                rel_spread = float(np.percentile(np.abs(pos - med) / med, 90))
                non_standard = rel_spread > 0.35
    return {
        "table_count": len(quant),
        "luma_mean": luma_mean,
        "chroma_mean": chroma_mean,
        "non_standard": non_standard,
    }


def _extract_exif_thumbnail_bytes(raw: bytes) -> bytes | None:
    """Trích JPEG thumbnail nhúng trong IFD1 của segment APP1 Exif."""
    idx = raw.find(b"Exif\x00\x00", 0, min(len(raw), 262144))
    if idx < 0:
        return None
    tiff = raw[idx + 6 :]
    if len(tiff) < 8:
        return None
    endian = "<" if tiff[:2] == b"II" else (">" if tiff[:2] == b"MM" else "")
    if not endian:
        return None
    try:
        magic, ifd0_off = struct.unpack(endian + "HI", tiff[2:8])
    except struct.error:
        return None
    if magic != 42 or ifd0_off + 2 > len(tiff):
        return None
    try:
        n0 = struct.unpack(endian + "H", tiff[ifd0_off : ifd0_off + 2])[0]
        next_ptr_pos = ifd0_off + 2 + 12 * n0
        if next_ptr_pos + 4 > len(tiff):
            return None
        ifd1_off = struct.unpack(endian + "I", tiff[next_ptr_pos : next_ptr_pos + 4])[0]
        if ifd1_off <= 0 or ifd1_off + 2 > len(tiff):
            return None
        n1 = struct.unpack(endian + "H", tiff[ifd1_off : ifd1_off + 2])[0]
        thumb_off = None
        thumb_len = None
        for i in range(n1):
            ent_pos = ifd1_off + 2 + i * 12
            if ent_pos + 12 > len(tiff):
                break
            tag, _typ, _cnt, val = struct.unpack(endian + "HHII", tiff[ent_pos : ent_pos + 12])
            if tag == 0x0201:
                thumb_off = val
            elif tag == 0x0202:
                thumb_len = val
        if (
            thumb_off is not None
            and thumb_len is not None
            and 0 < thumb_len <= _MAX_THUMB_BYTES
            and thumb_off + thumb_len <= len(tiff)
        ):
            blob = tiff[thumb_off : thumb_off + thumb_len]
            if blob.startswith(b"\xff\xd8"):
                return blob
    except struct.error:
        return None
    return None


def _audit_embedded_thumbnail(raw: bytes, main_bgr: np.ndarray | None) -> dict[str, Any]:
    """Đối chiếu ảnh thu nhỏ nhúng trong EXIF IFD1 với pixel ảnh chính."""
    blob = _extract_exif_thumbnail_bytes(raw)
    if blob is None:
        return {"present": False, "ncc": None, "aspect_diff": None, "mismatch": False}
    try:
        with Image.open(BytesIO(blob)) as tim:
            tw, th = tim.size
            if tw <= 0 or th <= 0 or tw * th > _MAX_THUMB_PIXELS:
                return {"present": False, "ncc": None, "aspect_diff": None, "mismatch": False}
            thumb_gray = np.asarray(tim.convert("L"), dtype=np.float32)
    except Exception:  # noqa: BLE001 - thumbnail hỏng không làm crash extract_exif
        return {"present": False, "ncc": None, "aspect_diff": None, "mismatch": False}

    if main_bgr is None or main_bgr.size == 0:
        return {"present": True, "ncc": None, "aspect_diff": None, "mismatch": False}

    mh, mw = main_bgr.shape[:2]
    main_aspect = mw / float(max(mh, 1))
    thumb_aspect = tw / float(max(th, 1))
    aspect_diff = abs(thumb_aspect - main_aspect) / max(main_aspect, 1e-6)

    main_gray = (
        cv2.cvtColor(main_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if main_bgr.ndim == 3
        else main_bgr.astype(np.float32)
    )
    t_small = cv2.resize(thumb_gray, (64, 64), interpolation=cv2.INTER_AREA)
    m_small = cv2.resize(main_gray, (64, 64), interpolation=cv2.INTER_AREA)
    t_z = t_small - float(t_small.mean())
    m_z = m_small - float(m_small.mean())
    denom = float(np.linalg.norm(t_z) * np.linalg.norm(m_z))
    ncc = float(np.sum(t_z * m_z) / denom) if denom > 1e-6 else 1.0
    mismatch = bool(ncc < 0.75 or aspect_diff > 0.15)
    return {
        "present": True,
        "ncc": round(ncc, 4),
        "aspect_diff": round(aspect_diff, 4),
        "mismatch": mismatch,
    }


def extract_exif(
    source: Path | str | bytes,
    *,
    main_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Đọc EXIF, C2PA marker, DQT JPEG & EXIF thumbnail audit.

    Không raise — ảnh không có EXIF vẫn là input hợp lệ.
    """
    result: dict[str, Any] = {
        "present": {},
        "missing": [],
        "tag_count": 0,
        "c2pa_marker": {"present": False, "container": None},
        "jpeg_dqt": None,
        "thumbnail_audit": {"present": False, "ncc": None, "aspect_diff": None, "mismatch": False},
    }
    try:
        raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    except OSError:
        result["missing"] = list(KEY_TAGS)
        return result

    result["c2pa_marker"] = _detect_c2pa_marker(raw)
    result["thumbnail_audit"] = _audit_embedded_thumbnail(raw, main_bgr)

    try:
        with Image.open(BytesIO(raw)) as im:
            result["jpeg_dqt"] = _extract_jpeg_dqt(im)
            exif = im.getexif()
            result["tag_count"] = len(exif)
            named = {TAGS.get(tag_id, str(tag_id)): str(val) for tag_id, val in exif.items()}
    except Exception:  # noqa: BLE001 - ranh giới metadata: EXIF hỏng không được crash, ghi nhận missing
        # Ảnh hợp lệ pixel nhưng EXIF hỏng → ghi nhận như missing toàn bộ.
        result["missing"] = list(KEY_TAGS)
        return result

    for tag in KEY_TAGS:
        if tag in named:
            result["present"][tag] = named[tag]
        else:
            result["missing"].append(tag)
    # IFD lồng (ExifOffset) — Pillow đã flatten một phần; DateTimeOriginal thường nằm đây.
    if "DateTimeOriginal" not in result["present"] and "ExifOffset" in named:
        try:
            with Image.open(BytesIO(raw)) as im:
                ifd = im.getexif().get_ifd(0x8769)
                for tag_id, val in ifd.items():
                    name = TAGS.get(tag_id, str(tag_id))
                    if name in KEY_TAGS and name not in result["present"]:
                        result["present"][name] = str(val)
                        result["missing"].remove(name)
        except Exception:  # noqa: BLE001, S110 - IFD EXIF tùy chọn: lỗi đọc bỏ qua có chủ đích, không crash
            pass
    return result
