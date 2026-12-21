"""Ngân hàng latent nguồn đa góc Yaw + trung tính hoá (DonorLatentBank).

Phục vụ Phase 4: giữ embedding danh tính nguồn (ArcFace 512-D hoặc embedder
tiêm vào) ổn định theo góc quay đầu, nội suy cầu SLERP trên mặt cầu đơn vị
``S^511`` giữa các khoá yaw ``[-30, -15, 0, +15, +30]`` độ, cache đĩa nguyên
tử ``.npz`` dưới ``data/cache/`` khoá bằng SHA-256 nội dung các ảnh nguồn.

Nguyên tắc trung thực:
- **Không tự tải model / không bịa kết quả.** ArcFace ``w600k_r50.onnx`` chỉ
  dùng nếu có sẵn trong ``models/``; nếu không, phải truyền ``embedder=``.
- **Không âm thầm nhận đã trung tính hoá.** Hook trung tính hoá mặc định dùng
  LivePortrait 4D-ONNX nếu model + các file phụ trợ cùng tồn tại; thiếu bất kỳ
  thành phần nào thì ảnh giữ nguyên và metadata ghi rõ
  ``neutralized=False`` + ``neutralization_reason``.
- **Tổng hợp 5 góc nhìn:** dùng ``view_synthesizer=`` nếu caller cung cấp; nếu
  không, mọi khoá yaw dùng chung embedding nguồn và metadata ghi
  ``yaw_views_synthesized=False`` kèm lý do (không giả vờ đã tổng hợp góc).
- **Truy vấn nhẹ:** embedding đã chuẩn hoá nằm sẵn trong RAM; ``query(yaw)``
  chỉ cắt khoảng + SLERP ~vài chục micro-giây, không đọc đĩa/không gọi model.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import itertools
import json
import math
import os
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.core.paths import data_root

YAW_KEYS: tuple[float, ...] = (-30.0, -15.0, 0.0, 15.0, 30.0)
EMBEDDING_DIM = 512
BANK_SCHEMA = "donor_latent_bank_v1"
DEFAULT_NEUTRAL_MAR_THRESH = 0.10
_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
_ARC_FACE_CACHE_ID = "arcface_w600k_r50_v1"
_ORT_4D_MODULE_NAME = "_imageguard_liveportrait_ort_4d_engine"
_LP4D_AUX_FILES = (
    "appearance_feature_extractor.onnx",
    "motion_extractor.onnx",
    "landmark.onnx",
    "stitching_lip.onnx",
)
_LP4D_AUX_LOCK = threading.Lock()
_LP4D_AUX_SESSIONS: tuple[tuple[Path, str], dict[str, Any]] | None = None
_LP4D_ENGINE_LOCK = threading.Lock()
_LP4D_ENGINE_CACHE: tuple[tuple[str, ...], Any] | None = None
_LP4D_ENGINE_ENV_KEYS = (
    "IMAGEGUARD_LIVEPORTRAIT_DIR",
    "IMAGEGUARD_LP_4D_ONNX",
    "IMAGEGUARD_ML_PROVIDER",
    "IMAGEGUARD_LP4D_PROVIDER",
)
_LP4D_VIEW_SESSION_KEYS = (
    "landmark.onnx",
    "motion_extractor.onnx",
    "appearance_feature_extractor.onnx",
)


# ---------------------------------------------------------------------------
# Toán học embedding / SLERP
# ---------------------------------------------------------------------------


def normalize_embedding(embedding: Any) -> np.ndarray:
    """L2-chuẩn hoá vector embedding về mặt cầu đơn vị; từ chối zero/NaN/Inf."""
    arr = np.asarray(embedding, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("embedding rỗng")
    if not np.isfinite(arr).all():
        raise ValueError("embedding chứa giá trị không hữu hạn")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("embedding có chuẩn bằng 0 — không thể chuẩn hoá")
    return (arr / norm).astype(np.float32)


def _slerp_unit64(
    a: np.ndarray, b: np.ndarray, t: float, theta: float
) -> np.ndarray:
    if t <= 0.0:
        return a.copy()
    if t >= 1.0:
        return b.copy()
    if theta < 1e-6:
        return normalize_embedding((1.0 - t) * a + t * b).astype(np.float64)
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-6:
        # Gần đối cực: nội suy tuyến tính chuẩn hoá có kiểm soát zero-norm.
        linear = (1.0 - t) * a + t * b
        norm = float(np.linalg.norm(linear))
        if norm <= 1e-12:
            return a.copy()
        return (linear / norm).astype(np.float64)
    w0 = math.sin((1.0 - t) * theta) / sin_theta
    w1 = math.sin(t * theta) / sin_theta
    out = w0 * a + w1 * b
    norm = float(np.linalg.norm(out))
    if not math.isfinite(norm) or norm <= 1e-12:
        return a.copy()
    return (out / norm).astype(np.float64)


def slerp_normalized(embedding_a: Any, embedding_b: Any, t: float) -> np.ndarray:
    """SLERP hai embedding đã/chuẩn bị chuẩn hoá đơn vị, trả vector float32 unit."""
    if not math.isfinite(float(t)):
        raise ValueError(f"t SLERP không hữu hạn: {t!r}")
    frac = float(min(1.0, max(0.0, float(t))))
    a = normalize_embedding(embedding_a).astype(np.float64)
    b = normalize_embedding(embedding_b).astype(np.float64)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    theta = math.acos(dot)
    out = _slerp_unit64(a, b, frac, theta)
    return normalize_embedding(out)


def resolve_view_synthesizer(spec: Any) -> Callable[[np.ndarray, float], Any] | None:
    """Resolve a view-synthesizer spec (or pass a callable through).

    ``None``/``""``/``off``/``none``/``0``/``false`` disable synthesis. The
    built-in LivePortrait 4D aliases ``builtin``, ``liveportrait4d`` and
    ``liveportrait_4d`` (case-insensitive) resolve to
    :func:`synthesize_donor_view_with_liveportrait_4d`. Other strings must use
    ``module:callable``: the resolved callable accepts ``(image_bgr, yaw_deg)``
    and returns an image with the same shape, letting CLI/child processes inject
    a local view synthesizer without coupling to model weights at import time.
    """
    if spec is None:
        return None
    if callable(spec):
        return spec
    text = str(spec).strip()
    lowered = text.lower()
    if not text or lowered in {"off", "none", "0", "false"}:
        return None
    if lowered in {"builtin", "liveportrait4d", "liveportrait_4d"}:
        return synthesize_donor_view_with_liveportrait_4d
    if ":" not in text:
        raise ValueError(
            "view_synthesizer phải có dạng module:callable (hoặc off/none)"
        )
    module_name, attr_path = text.rsplit(":", 1)
    if not module_name.strip() or not attr_path.strip():
        raise ValueError(f"view_synthesizer không hợp lệ: {text!r}")
    import importlib

    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # report a clear configuration error
        raise ValueError(
            f"Không import được module view_synthesizer {module_name!r}: {exc}"
        ) from exc
    target: Any = module
    for part in attr_path.split("."):
        if not hasattr(target, part):
            raise ValueError(
                f"Không tìm thấy thuộc tính {attr_path!r} trong {module_name!r}"
            )
        target = getattr(target, part)
    if not callable(target):
        raise TypeError(f"view_synthesizer {text!r} không callable")
    return target


def interpolate_bank_embeddings(
    embeddings: Any, yaw_keys: Sequence[float], yaw_deg: float
) -> np.ndarray:
    """Nội suy embedding theo yaw: kẹp biên ngoài ``[min_key, max_key]``.

    Trả vector float32 shape ``(D,)`` đơn vị. Tại đúng khoá yaw trả bản sao
    embedding khoá đó (không làm tròn qua SLERP).
    """
    bank = np.asarray(embeddings, dtype=np.float32)
    if bank.ndim != 2 or bank.shape[0] < 1 or bank.shape[1] < 1:
        raise ValueError(f"embeddings phải 2-D [K, D], nhận {bank.shape}")
    keys = np.asarray(yaw_keys, dtype=np.float64).reshape(-1)
    if keys.size != bank.shape[0]:
        raise ValueError(
            f"số yaw_keys ({keys.size}) khác số embedding ({bank.shape[0]})"
        )
    if not np.isfinite(keys).all():
        raise ValueError("yaw_keys chứa giá trị không hữu hạn")
    if keys.size > 1 and np.any(np.diff(keys) <= 0):
        raise ValueError("yaw_keys phải tăng nghiêm ngặt")
    yaw = float(yaw_deg)
    if not math.isfinite(yaw):
        raise ValueError(f"yaw_deg không hữu hạn: {yaw_deg!r}")

    unit = np.stack([normalize_embedding(row) for row in bank], axis=0).astype(
        np.float64
    )
    if keys.size == 1:
        return unit[0].astype(np.float32)
    clamped = min(max(yaw, float(keys[0])), float(keys[-1]))
    nearest = int(np.argmin(np.abs(keys - clamped)))
    if abs(float(keys[nearest]) - clamped) <= 1e-9:
        return unit[nearest].astype(np.float32)
    pos = int(np.searchsorted(keys, clamped, side="right")) - 1
    pos = min(max(pos, 0), keys.size - 2)
    span = float(keys[pos + 1] - keys[pos])
    t = (clamped - float(keys[pos])) / span
    theta = math.acos(float(np.clip(np.dot(unit[pos], unit[pos + 1]), -1.0, 1.0)))
    out = _slerp_unit64(unit[pos], unit[pos + 1], float(t), theta)
    return normalize_embedding(out)


# ---------------------------------------------------------------------------
# Cache đĩa nguyên tử
# ---------------------------------------------------------------------------


def donor_bank_cache_dir() -> Path:
    """Thư mục cache mặc định ``data/cache`` (không commit)."""
    return data_root() / "cache"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_source_key(paths: Sequence[Path]) -> tuple[str, list[str]]:
    """Khoá SHA-256 của tập nguồn + danh sách SHA-256 từng ảnh (đã sắp xếp)."""
    hashes = sorted(_file_sha256(path) for path in paths)
    combined = hashlib.sha256(("donor_bank|" + "|".join(hashes)).encode("ascii"))
    return combined.hexdigest(), hashes


def bank_cache_path(cache_dir: Path, source_key: str) -> Path:
    return Path(cache_dir) / f"donor_bank_{source_key}.npz"


def write_npz_atomic(target: Path, arrays: dict[str, np.ndarray]) -> Path:
    """Ghi ``.npz`` nguyên tử: file tạm cùng thư mục + ``fsync`` + ``os.replace``.

    Lỗi giữa chừng dọn sạch file tạm và giữ nguyên file đích cũ (nếu có).
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Repeating the full hash here can push a valid cache path over MAX_PATH.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=".bank-", suffix=".tmp", delete=False
        ) as handle:
            tmp = Path(handle.name)
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return target


def _bank_arrays(
    embeddings: np.ndarray, yaw_keys: Sequence[float], meta: dict[str, Any]
) -> dict[str, np.ndarray]:
    return {
        "embeddings": np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32)),
        "yaw_keys": np.asarray(list(yaw_keys), dtype=np.float32),
        "meta_json": np.asarray(
            json.dumps(meta, ensure_ascii=False, sort_keys=True), dtype=np.str_
        ),
    }


def _load_bank_cache(
    path: Path,
    *,
    expected_source_key: str,
    expected_embedder_id: str,
    expected_neutralizer_id: str,
    expected_view_synthesizer_id: str,
    expected_yaw_keys: Sequence[float],
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Đọc cache nếu hợp lệ; hỏng/lệch schema/embedder/yaw → ``None`` an toàn."""
    try:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            if not {"embeddings", "yaw_keys", "meta_json"} <= set(data.files):
                return None
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            keys = np.asarray(data["yaw_keys"], dtype=np.float32).reshape(-1)
            raw_meta = data["meta_json"]
            if raw_meta.ndim == 0:
                meta_text = str(raw_meta.item())
            else:
                meta_text = str(raw_meta.reshape(-1)[0])
            meta = json.loads(meta_text)
    except Exception:  # noqa: BLE001 - cache hỏng thì tính lại an toàn
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("schema") != BANK_SCHEMA:
        return None
    if meta.get("embedder_id") != expected_embedder_id:
        return None
    if meta.get("neutralizer_id") != expected_neutralizer_id:
        return None
    # Cache cũ thiếu trường này (None) luôn bị từ chối để tính lại an toàn.
    if meta.get("view_synthesizer_id") != expected_view_synthesizer_id:
        return None
    if meta.get("source_key") != expected_source_key:
        return None
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        return None
    if embeddings.shape[0] != len(expected_yaw_keys) or keys.shape[0] != len(
        expected_yaw_keys
    ):
        return None
    if not np.allclose(
        keys, np.asarray(expected_yaw_keys, dtype=np.float32), atol=1e-4
    ):
        return None
    if not np.isfinite(embeddings).all():
        return None
    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 1e-8):
        return None
    if not np.allclose(norms, 1.0, atol=1e-3):
        return None
    return embeddings, meta


# ---------------------------------------------------------------------------
# Hook trung tính hoá LivePortrait 4D-ONNX (lazy, không import torch)
# ---------------------------------------------------------------------------


def _load_ort_4d_engine() -> Any:
    """Nạp ``ort_4d_engine.py`` trực tiếp (package ``__init__`` cần torch)."""
    cached = sys.modules.get(_ORT_4D_MODULE_NAME)
    if cached is not None:
        return cached
    path = (
        Path(__file__).resolve().parents[1]
        / "forensics"
        / "ml"
        / "liveportrait"
        / "ort_4d_engine.py"
    )
    spec = importlib.util.spec_from_file_location(_ORT_4D_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Không nạp được {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_ORT_4D_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def _load_lp_aux_sessions(directory: Path) -> dict[str, Any]:
    """Publish one complete bundle. A failed load leaves no partial cache."""
    from imageguard.forensics.ml.ort_runtime import create_onnx_session

    global _LP4D_AUX_SESSIONS
    key = (directory.absolute(), os.getenv("IMAGEGUARD_ML_PROVIDER", "").strip().lower())
    with _LP4D_AUX_LOCK:
        cached = _LP4D_AUX_SESSIONS
        if cached is not None and cached[0] == key:
            return cached[1]
        sessions = {name: create_onnx_session(directory / name) for name in _LP4D_AUX_FILES}
        _LP4D_AUX_SESSIONS = key, sessions
        return sessions


def _lp4d_engine_cache_key() -> tuple[str, ...]:
    return tuple(os.getenv(name, "").strip() for name in _LP4D_ENGINE_ENV_KEYS)


def _close_lp4d_engine_quietly(engine: Any) -> None:
    close = getattr(engine, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()


def _lp4d_engine_unavailable_message(engine: Any) -> str:
    reason = str(getattr(engine, "reason", "") or "unavailable")
    detail = str(getattr(engine, "reason_detail", "") or "")
    message = f"LivePortrait 4D engine không khả dụng: {reason}"
    if detail:
        message += f" ({detail})"
    return message


def _get_or_load_default_lp4d_engine() -> Any:
    """Module-owned default engine, keyed by model/provider env; never cache unavailable."""
    global _LP4D_ENGINE_CACHE
    key = _lp4d_engine_cache_key()
    with _LP4D_ENGINE_LOCK:
        cached = _LP4D_ENGINE_CACHE
        if (
            cached is not None
            and cached[0] == key
            and bool(getattr(cached[1], "available", False))
        ):
            return cached[1]
        if cached is not None:
            _LP4D_ENGINE_CACHE = None
            _close_lp4d_engine_quietly(cached[1])
        try:
            module = _load_ort_4d_engine()
            engine = module.LivePortrait4DOnnxEngine()
        except Exception as exc:
            raise RuntimeError(
                f"Không nạp được LivePortrait 4D engine: {type(exc).__name__}: {exc}"
            ) from exc
        if not bool(getattr(engine, "available", False)):
            raise RuntimeError(_lp4d_engine_unavailable_message(engine))
        _LP4D_ENGINE_CACHE = (key, engine)
        return engine


def unload_sessions(keep: set[str] | None = None) -> list[str]:
    """Drop our references only. The injected decoder belongs to its caller."""
    global _LP4D_AUX_SESSIONS, _LP4D_ENGINE_CACHE
    if keep and set(keep).intersection(
        {"liveportrait_4d", "liveportrait_4d_aux", "liveportrait_4d_view"}
    ):
        return []
    released: list[str] = []
    with _LP4D_AUX_LOCK:
        if _LP4D_AUX_SESSIONS is not None:
            _LP4D_AUX_SESSIONS = None
            released.append("liveportrait_4d_aux")
    engine_to_close: Any | None = None
    with _LP4D_ENGINE_LOCK:
        if _LP4D_ENGINE_CACHE is not None:
            engine_to_close = _LP4D_ENGINE_CACHE[1]
            _LP4D_ENGINE_CACHE = None
            released.append("liveportrait_4d_view")
    if engine_to_close is not None:
        _close_lp4d_engine_quietly(engine_to_close)
    return released


def neutralize_donor_with_liveportrait_4d(
    donor_bgr: np.ndarray,
    *,
    engine: Any | None = None,
    mar_thresh: float = DEFAULT_NEUTRAL_MAR_THRESH,
    target_lip_ratio: float = 0.02,
    mouth_only_composite: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Khép môi ảnh nguồn về trung tính bằng LivePortrait 4D-ONNX nếu khả dụng.

    Trả ``(ảnh_đã_xử_lý_hoặc_nguyên_bản, meta)``. Meta luôn có
    ``neutralized`` (bool) và ``reason``; khi thiếu engine/file phụ trợ/weight
    thì **không** đánh dấu đã trung tính hoá. Không bao giờ raise vì thiếu model.
    """
    img = np.asarray(donor_bgr)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"donor_bgr phải ảnh BGR H×W×3, nhận shape {img.shape}")
    if engine is None:
        try:
            engine_local = _load_ort_4d_engine()
            engine = engine_local.LivePortrait4DOnnxEngine()
        except Exception as exc:  # noqa: BLE001 - thiếu ort/model là unavailable
            return img, {
                "neutralized": False,
                "reason": "liveportrait_4d_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "neutralizer": "liveportrait_4d_onnx",
            }
    if not bool(getattr(engine, "available", False)):
        return img, {
            "neutralized": False,
            "reason": "liveportrait_4d_unavailable",
            "detail": str(getattr(engine, "reason_detail", "")),
            "engine_reason": str(getattr(engine, "reason", "unavailable")),
            "neutralizer": "liveportrait_4d_onnx",
        }

    model_path = getattr(engine, "model_path", None)
    if model_path is not None:
        lp_dir = Path(model_path).parent
    else:
        lp_dir = _load_ort_4d_engine().liveportrait_dir()
    missing = [name for name in _LP4D_AUX_FILES if not (lp_dir / name).is_file()]
    if missing:
        return img, {
            "neutralized": False,
            "reason": "liveportrait_4d_aux_missing",
            "missing_files": missing,
            "neutralizer": "liveportrait_4d_onnx",
        }

    try:
        from imageguard.evaluation import expression_sync as es
        from imageguard.evaluation.neural_swap import refine_landmarks_68
        from imageguard.forensics.ml.face_detect import detect_primary_face_details

        det = detect_primary_face_details(img)
        if det is None:
            return img, {
                "neutralized": False,
                "reason": "no_face",
                "neutralizer": "liveportrait_4d_onnx",
            }
        bbox, _conf, raw5 = det
        _r5, pts68_before = refine_landmarks_68(
            img, bbox, np.asarray(raw5, np.float32)
        )
        mar_before = es.compute_mar_68(pts68_before) if pts68_before is not None else None
        if mar_before is not None and mar_before < float(mar_thresh):
            return img, {
                "neutralized": False,
                "reason": "already_closed",
                "donor_mar_before": round(mar_before, 4),
                "donor_mar_after": round(mar_before, 4),
                "neutralizer": "liveportrait_4d_onnx",
            }

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pts5 = np.asarray(raw5, dtype=np.float32)
        aux = _load_lp_aux_sessions(lp_dir)
        lmk_sess = aux["landmark.onnx"]
        mot_sess = aux["motion_extractor.onnx"]
        app_sess = aux["appearance_feature_extractor.onnx"]
        lip_sess = aux["stitching_lip.onnx"]

        crop_224, _, m_c2o_224 = es._lp_crop_image(img_rgb, pts5, 224, 1.5, -0.1)
        out_lmk = es._lp_run(lmk_sess, es._lp_blob(crop_224))[2]
        lmk203 = (
            out_lmk.reshape(-1, 2) * 224.0
        ) @ m_c2o_224[:2, :2].T + m_c2o_224[:2, 2]
        lip_v = float(np.linalg.norm(lmk203[90] - lmk203[102]))
        lip_h = float(np.linalg.norm(lmk203[48] - lmk203[66])) + 1e-6
        c_s_lip = np.array([[lip_v / lip_h]], dtype=np.float32)

        img_crop, _, m_c2o = es._lp_crop_image(img_rgb, lmk203, 512, 2.3, -0.125)
        img_256 = cv2.resize(img_crop, (256, 256), interpolation=cv2.INTER_AREA)
        pitch, yaw, roll, t, exp, scale, kp = es._lp_run(
            mot_sess, es._lp_blob(img_256)
        )
        bs = kp.shape[0]
        p_deg = es._lp_headpose_deg(pitch)[:, None].astype(np.float32)
        y_deg = es._lp_headpose_deg(yaw)[:, None].astype(np.float32)
        r_deg = es._lp_headpose_deg(roll)[:, None].astype(np.float32)
        rot = es._lp_rot_matrix(p_deg, y_deg, r_deg)
        x_s = (kp.reshape(bs, 21, 3) @ rot + exp.reshape(bs, 21, 3)) * scale[..., None]
        x_s[:, :, 0:2] += t[:, None, 0:2]
        x_s = x_s.astype(np.float32)

        f_s = es._lp_run(app_sess, es._lp_blob(img_256))[0].astype(np.float32)
        combined = np.concatenate(
            [c_s_lip, np.array([[float(target_lip_ratio)]], dtype=np.float32)], axis=1
        )
        feat = np.ascontiguousarray(
            np.concatenate(
                [x_s.reshape(bs, -1), combined.reshape(bs, -1)], axis=1
            ),
            dtype=np.float32,
        )
        lip_raw = es._lp_run(lip_sess, feat)[0].astype(np.float32)
        lip_delta = lip_raw[..., : 3 * 21].reshape(bs, 21, 3)
        x_d = (x_s + lip_delta).astype(np.float32)

        gen_rgb_512 = np.clip(
            np.rint(engine.decode(f_s, x_s, x_d)), 0, 255
        ).astype(np.uint8)
        gen_bgr_512 = cv2.cvtColor(gen_rgb_512, cv2.COLOR_RGB2BGR)

        h, w = img.shape[:2]
        warped_full = cv2.warpAffine(
            gen_bgr_512,
            m_c2o[:2, :],
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if mouth_only_composite and pts68_before is not None:
            mask = es._mouth_only_mask_from_pts68((h, w), pts68_before)
        else:
            m512 = np.zeros((512, 512), dtype=np.float32)
            cv2.ellipse(m512, (256, 330), (110, 80), 0.0, 0.0, 360.0, 1.0, -1)
            m512 = cv2.GaussianBlur(m512, (0, 0), 22.0)
            mask = np.clip(
                cv2.warpAffine(
                    m512, m_c2o[:2, :], (w, h), flags=cv2.INTER_LINEAR
                ),
                0.0,
                1.0,
            )
        out = cv2.blendLinear(warped_full, img, mask, 1.0 - mask)
        _r5_a, pts68_after = refine_landmarks_68(out, bbox, np.asarray(raw5, np.float32))
        mar_after = es.compute_mar_68(pts68_after) if pts68_after is not None else None
        return out, {
            "neutralized": True,
            "reason": "liveportrait_4d_lip_retarget",
            "neutralizer": "liveportrait_4d_onnx",
            "donor_mar_before": round(mar_before, 4) if mar_before is not None else None,
            "donor_mar_after": round(mar_after, 4) if mar_after is not None else None,
            "lp_lip_ratio_before": round(float(c_s_lip[0, 0]), 4),
        }
    except Exception as exc:  # noqa: BLE001 - không làm sập luồng vì thiếu model
        return img, {
            "neutralized": False,
            "reason": f"liveportrait_4d_error:{type(exc).__name__}",
            "detail": str(exc),
            "neutralizer": "liveportrait_4d_onnx",
        }


# ---------------------------------------------------------------------------
# Built-in LivePortrait 4D view synthesizer (yaw-driven absolute orientation)
# ---------------------------------------------------------------------------


def synthesize_donor_view_with_liveportrait_4d(
    donor_bgr: np.ndarray,
    yaw_deg: float,
    *,
    engine: Any | None = None,
    sessions: Any | None = None,
    yaw_sign: float = 1.0,
    max_abs_yaw: float = 45.0,
) -> np.ndarray:
    """Synthesize a donor view at absolute ``yaw_deg`` with LivePortrait 4D-ONNX.

    Fails closed: invalid input raises ``ValueError``; unavailable engine,
    missing auxiliary sessions/models or no face raise ``RuntimeError``. It
    never silently returns the original image for a non-zero yaw. ``yaw=0``
    returns a copy without loading any model.
    """
    img = np.asarray(donor_bgr)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"donor_bgr phải ảnh BGR H×W×3, nhận shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"donor_bgr phải uint8, nhận {img.dtype}")
    try:
        yaw = float(yaw_deg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"yaw_deg không hợp lệ: {yaw_deg!r}") from exc
    if not math.isfinite(yaw):
        raise ValueError(f"yaw_deg không hữu hạn: {yaw_deg!r}")
    try:
        limit = float(max_abs_yaw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_abs_yaw không hợp lệ: {max_abs_yaw!r}") from exc
    if not math.isfinite(limit) or limit < 0.0:
        raise ValueError(f"max_abs_yaw không hợp lệ: {max_abs_yaw!r}")
    if abs(yaw) > limit:
        raise ValueError(f"yaw_deg vượt quá giới hạn ±{limit:g}°: {yaw!r}")
    if abs(yaw) < 1e-9:
        return img.copy()
    try:
        sign = float(yaw_sign)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"yaw_sign không hợp lệ: {yaw_sign!r}") from exc
    if not math.isfinite(sign):
        raise ValueError(f"yaw_sign không hữu hạn: {yaw_sign!r}")

    if engine is None:
        engine = _get_or_load_default_lp4d_engine()
    if not bool(getattr(engine, "available", False)):
        raise RuntimeError(_lp4d_engine_unavailable_message(engine))

    if sessions is None:
        model_path = getattr(engine, "model_path", None)
        if model_path is not None:
            lp_dir = Path(model_path).parent
        else:
            try:
                lp_dir = Path(_load_ort_4d_engine().liveportrait_dir())
            except Exception as exc:
                raise RuntimeError(
                    "Không xác định được thư mục LivePortrait 4D: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        missing = [name for name in _LP4D_AUX_FILES if not (lp_dir / name).is_file()]
        if missing:
            raise RuntimeError(
                f"Thiếu file LivePortrait 4D phụ trợ trong {lp_dir}: "
                + ", ".join(missing)
            )
        try:
            sessions = _load_lp_aux_sessions(lp_dir)
        except Exception as exc:
            raise RuntimeError(
                "Không nạp được session LivePortrait 4D phụ trợ: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    try:
        missing_keys = [name for name in _LP4D_VIEW_SESSION_KEYS if name not in sessions]
    except TypeError as exc:
        raise RuntimeError(f"sessions view synthesizer không hợp lệ: {exc}") from exc
    if missing_keys:
        raise RuntimeError(
            "Thiếu session LivePortrait 4D cho view synthesizer: "
            + ", ".join(missing_keys)
        )
    lmk_sess = sessions["landmark.onnx"]
    mot_sess = sessions["motion_extractor.onnx"]
    app_sess = sessions["appearance_feature_extractor.onnx"]

    from imageguard.evaluation import expression_sync as es
    from imageguard.evaluation.neural_swap import refine_landmarks_68
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    det = detect_primary_face_details(img)
    if det is None:
        raise RuntimeError("no_face")
    bbox, _conf, raw5 = det
    pts5 = np.asarray(raw5, dtype=np.float32)
    refine_landmarks_68(img, bbox, pts5)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    crop_224, _, m_c2o_224 = es._lp_crop_image(img_rgb, pts5, 224, 1.5, -0.1)
    out_lmk = es._lp_run(lmk_sess, es._lp_blob(crop_224))[2]
    lmk203 = (
        out_lmk.reshape(-1, 2) * 224.0
    ) @ m_c2o_224[:2, :2].T + m_c2o_224[:2, 2]
    img_crop, _, m_c2o = es._lp_crop_image(img_rgb, lmk203, 512, 2.3, -0.125)
    img_256 = cv2.resize(img_crop, (256, 256), interpolation=cv2.INTER_AREA)

    src_pitch, src_yaw, src_roll, t, exp, scale, kp = es._lp_run(
        mot_sess, es._lp_blob(img_256)
    )
    bs = kp.shape[0]
    kp_flat = kp.reshape(bs, 21, 3)
    exp_flat = exp.reshape(bs, 21, 3)
    p_deg = es._lp_headpose_deg(src_pitch)[:, None].astype(np.float32)
    y_src_deg = es._lp_headpose_deg(src_yaw)[:, None].astype(np.float32)
    r_deg = es._lp_headpose_deg(src_roll)[:, None].astype(np.float32)

    rot_src = es._lp_rot_matrix(p_deg, y_src_deg, r_deg)
    x_s = (kp_flat @ rot_src + exp_flat) * scale[..., None]
    x_s[:, :, 0:2] += t[:, None, 0:2]
    x_s = x_s.astype(np.float32)

    target_yaw = np.full_like(y_src_deg, yaw * sign, dtype=np.float32)
    rot_dst = es._lp_rot_matrix(p_deg, target_yaw, r_deg)
    x_d = (kp_flat @ rot_dst + exp_flat) * scale[..., None]
    x_d[:, :, 0:2] += t[:, None, 0:2]
    x_d = x_d.astype(np.float32)

    f_s = es._lp_run(app_sess, es._lp_blob(img_256))[0].astype(np.float32)
    decoded = np.asarray(engine.decode(f_s, x_s, x_d))
    if decoded.shape != (512, 512, 3):
        raise RuntimeError(
            f"LivePortrait 4D decode trả shape không hợp lệ: {decoded.shape}"
        )
    if not np.isfinite(decoded.astype(np.float64)).all():
        raise RuntimeError("LivePortrait 4D decode trả giá trị không hữu hạn")
    gen_rgb_512 = np.clip(
        np.rint(decoded.astype(np.float32)), 0, 255
    ).astype(np.uint8)
    gen_bgr_512 = cv2.cvtColor(gen_rgb_512, cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]
    warped_full = cv2.warpAffine(
        gen_bgr_512,
        m_c2o[:2, :],
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    mask512 = np.zeros((512, 512), dtype=np.float32)
    cv2.ellipse(mask512, (256, 256), (180, 225), 0.0, 0.0, 360.0, 1.0, -1)
    mask512 = cv2.GaussianBlur(mask512, (0, 0), 28.0)
    mask = np.clip(
        cv2.warpAffine(mask512, m_c2o[:2, :], (w, h), flags=cv2.INTER_LINEAR),
        0.0,
        1.0,
    )
    blended = cv2.blendLinear(warped_full, img, mask, 1.0 - mask)
    return np.ascontiguousarray(
        np.clip(np.rint(np.asarray(blended, dtype=np.float32)), 0, 255).astype(
            np.uint8
        )
    )


synthesize_donor_view_with_liveportrait_4d.cache_id = "builtin:liveportrait4d_view_v1"


# ---------------------------------------------------------------------------
# Embedder mặc định (ArcFace w600k_r50 nếu có sẵn) + embedder tiêm vào
# ---------------------------------------------------------------------------


class _ArcFaceEmbedder:
    """Trích embedding ArcFace 512-D từ ảnh BGR có sẵn face detection + model."""

    cache_id = _ARC_FACE_CACHE_ID

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        from imageguard.evaluation import neural_swap
        from imageguard.forensics.ml.face_detect import detect_primary_face_details

        arc_path = Path(neural_swap.ARCFACE_PATH)
        try:
            present = arc_path.is_file()
            size = arc_path.stat().st_size if present else 0
        except OSError:
            present, size = False, 0
        min_bytes = int(getattr(neural_swap, "ARCFACE_MIN_BYTES", 0))
        if not present or size <= 0:
            raise RuntimeError(
                "ArcFace w600k_r50.onnx không có trong models/ — không thể trích "
                "embedding mặc định; hãy tải model ArcFace hoặc truyền embedder= "
                "cho DonorLatentBank."
            )
        if min_bytes > 0 and size < min_bytes:
            raise RuntimeError(
                f"ArcFace {arc_path.name} quá nhỏ ({size} byte < {min_bytes}) — "
                "nghi file tải lỗi; truyền embedder= hoặc tải lại model."
            )
        det = detect_primary_face_details(image_bgr)
        if det is None:
            raise ValueError("Không phát hiện mặt trên ảnh nguồn để trích embedding.")
        _bbox, _conf, pts = det
        aligned, _mat = neural_swap._align_face(
            image_bgr, np.asarray(pts, dtype=np.float32), neural_swap.ARC_DST, 112
        )
        emb = neural_swap._embedding_from_aligned(aligned).reshape(-1)
        out = normalize_embedding(emb)
        if out.size != EMBEDDING_DIM:
            raise ValueError(
                f"ArcFace trả embedding {out.size}-D, kỳ vọng {EMBEDDING_DIM}-D"
            )
        return out


def _embedder_cache_id(embedder: Any) -> str:
    cid = getattr(embedder, "cache_id", None)
    if isinstance(cid, str) and cid.strip():
        return cid.strip()
    cls = type(embedder)
    mod = getattr(embedder, "__module__", None) or cls.__module__
    qual = getattr(embedder, "__qualname__", None) or cls.__qualname__
    return f"custom:{mod}.{qual}"


def _view_synthesizer_cache_id(synthesizer: Any) -> str:
    """Stable cache identity: ``none``, explicit ``cache_id``, else module.qualname."""
    if synthesizer is None:
        return "none"
    cid = getattr(synthesizer, "cache_id", None)
    if isinstance(cid, str) and cid.strip():
        return cid.strip()
    if callable(synthesizer):
        cls = type(synthesizer)
        mod = getattr(synthesizer, "__module__", None) or cls.__module__
        qual = getattr(synthesizer, "__qualname__", None) or cls.__qualname__
        return f"{mod}.{qual}"
    return f"custom:{type(synthesizer).__module__}.{type(synthesizer).__qualname__}"


# ---------------------------------------------------------------------------
# DonorLatentBank
# ---------------------------------------------------------------------------


def _resolve_sources(sources: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(sources, (str, Path)):
        path = Path(sources)
        if path.is_dir():
            files = sorted(
                (
                    item
                    for item in path.iterdir()
                    if item.is_file() and item.suffix.lower() in _IMAGE_EXTS
                ),
                key=lambda p: p.name.lower(),
            )
            if not files:
                raise ValueError(f"Thư mục nguồn không có ảnh hỗ trợ: {path}")
            return files
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh nguồn: {path}")
        return [path]
    files = []
    for item in sources:
        path = Path(item)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh nguồn: {path}")
        files.append(path)
    if not files:
        raise ValueError("Danh sách ảnh nguồn rỗng")
    return files


class DonorLatentBank:
    """Ngân hàng embedding nguồn theo khoá yaw + cache đĩa + trung tính hoá.

    Tham số:
    - ``sources``: 1 file ảnh, 1 thư mục ảnh, hoặc dãy đường dẫn ảnh cùng người.
    - ``embedder``: callable ``(bgr_uint8) -> vector 512-D``; bỏ trống dùng
      ArcFace ``w600k_r50.onnx`` nếu có sẵn (lỗi rõ nếu thiếu).
    - ``neutralizer``: callable ``(bgr_uint8) -> (bgr_uint8, meta)``; bỏ trống
      dùng :func:`neutralize_donor_with_liveportrait_4d`.
    - ``view_synthesizer``: callable ``(bgr_uint8, yaw_deg) -> bgr_uint8`` or
      spec string (``builtin``/``liveportrait4d``/``liveportrait_4d`` or
      ``module:callable``) to synthesize views per yaw key; missing/off falls
      back to one embedding for every key with ``yaw_views_synthesized=False``.
      Cache identity is stored as ``view_synthesizer_id``.
    - ``engine``: engine LivePortrait 4D dùng cho neutralizer mặc định.
    - ``cache_dir``: mặc định ``data/cache``; file ``donor_bank_<sha256>.npz``.
    """

    def __init__(
        self,
        sources: str | Path | Sequence[str | Path],
        *,
        embedder: Callable[[np.ndarray], np.ndarray] | None = None,
        neutralizer: Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]
        | None = None,
        view_synthesizer: Callable[[np.ndarray, float], Any] | str | None = None,
        engine: Any | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        yaw_keys: Sequence[float] = YAW_KEYS,
        neutral_mar_thresh: float = DEFAULT_NEUTRAL_MAR_THRESH,
    ) -> None:
        resolved_view_synthesizer = resolve_view_synthesizer(view_synthesizer)
        self._sources = _resolve_sources(sources)
        keys = tuple(float(v) for v in yaw_keys)
        if not keys:
            raise ValueError("yaw_keys không được rỗng")
        if not all(math.isfinite(v) for v in keys):
            raise ValueError("yaw_keys chứa giá trị không hữu hạn")
        if any(b <= a for a, b in itertools.pairwise(keys)):
            raise ValueError("yaw_keys phải tăng nghiêm ngặt")
        self._yaw_keys = keys
        self._cache_dir = (
            Path(cache_dir) if cache_dir is not None else donor_bank_cache_dir()
        )
        self._use_cache = bool(use_cache)
        self._embedder_arg = embedder
        self._embedder = embedder
        self._embedder_id = (
            _embedder_cache_id(embedder)
            if embedder is not None
            else _ARC_FACE_CACHE_ID
        )
        self._neutralizer = neutralizer
        self._view_synthesizer = resolved_view_synthesizer
        self._view_synthesizer_id = _view_synthesizer_cache_id(
            resolved_view_synthesizer
        )
        if engine is None and neutralizer is None:
            try:
                engine = _load_ort_4d_engine().LivePortrait4DOnnxEngine()
            except Exception:  # noqa: BLE001 - thiếu ort/model là unavailable
                engine = None
        self._engine = engine
        self._neutral_mar_thresh = float(neutral_mar_thresh)
        self._neutralizer_id = self._compute_neutralizer_id()

        source_key, source_hashes = compute_source_key(self._sources)
        self._source_key = source_key
        self._source_hashes = source_hashes
        cache_path = bank_cache_path(self._cache_dir, source_key)

        self.meta: dict[str, Any] = {}
        if self._use_cache:
            cached = _load_bank_cache(
                cache_path,
                expected_source_key=source_key,
                expected_embedder_id=self._embedder_id,
                expected_neutralizer_id=self._neutralizer_id,
                expected_view_synthesizer_id=self._view_synthesizer_id,
                expected_yaw_keys=self._yaw_keys,
            )
            if cached is not None:
                embeddings, meta = cached
                meta = dict(meta)
                meta["cache_hit"] = True
                meta["cache_file"] = str(cache_path)
                meta["cache_written"] = False
                self._init_runtime(embeddings)
                self.meta = meta
                return

        embeddings, meta = self._build_from_sources()
        meta.update(
            {
                "schema": BANK_SCHEMA,
                "source_key": source_key,
                "source_hashes": source_hashes,
                "source_count": len(self._sources),
                "yaw_keys": list(self._yaw_keys),
                "embedder_id": self._embedder_id,
                "neutralizer_id": self._neutralizer_id,
                "view_synthesizer_id": self._view_synthesizer_id,
                "cache_hit": False,
                "cache_file": str(cache_path),
                "cache_written": False,
            }
        )
        synthesis_incomplete = self._view_synthesizer is not None and not bool(
            meta.get("yaw_views_synthesized", False)
        )
        if synthesis_incomplete:
            # Do not persist degraded single-view fallbacks; retry next run.
            if self._use_cache:
                meta["cache_skip_reason"] = "yaw_synthesis_incomplete"
        elif self._use_cache:
            try:
                write_npz_atomic(
                    cache_path, _bank_arrays(embeddings, self._yaw_keys, meta)
                )
                meta["cache_written"] = True
            except Exception as exc:  # noqa: BLE001 - cache lỗi không chặn vận hành
                meta["cache_error"] = f"{type(exc).__name__}: {exc}"
        self._init_runtime(embeddings)
        self.meta = meta

    # -- build --------------------------------------------------------------
    def _compute_neutralizer_id(self) -> str:
        if self._neutralizer is not None:
            cid = getattr(self._neutralizer, "cache_id", None)
            if isinstance(cid, str) and cid.strip():
                return f"injected:{cid.strip()}"
            cls = type(self._neutralizer)
            mod = getattr(self._neutralizer, "__module__", None) or cls.__module__
            qual = getattr(self._neutralizer, "__qualname__", None) or cls.__qualname__
            return f"injected:{mod}.{qual}"
        engine_ok = bool(getattr(self._engine, "available", False))
        return f"liveportrait_4d_onnx:{'available' if engine_ok else 'unavailable'}"

    def _init_runtime(self, embeddings: np.ndarray) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (len(self._yaw_keys), arr.shape[1]):
            raise ValueError(f"embeddings shape không hợp lệ: {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("embeddings chứa giá trị không hữu hạn")
        unit = np.stack([normalize_embedding(row) for row in arr], axis=0)
        self._embeddings = np.ascontiguousarray(unit, dtype=np.float32)
        self._unit64 = self._embeddings.astype(np.float64)
        self._bracket_theta = [
            math.acos(
                float(
                    np.clip(
                        np.dot(self._unit64[i], self._unit64[i + 1]), -1.0, 1.0
                    )
                )
            )
            for i in range(max(0, len(self._yaw_keys) - 1))
        ]

    def _scrub_meta(self, meta: Any) -> dict[str, Any]:
        if not isinstance(meta, dict):
            return {
                "neutralized": False,
                "neutralization_reason": "invalid_meta",
                "applied": False,
            }
        out = dict(meta)
        neutralized = bool(out.get("neutralized", False))
        reason = (
            out.get("neutralization_reason")
            or out.get("reason")
            or ("applied" if neutralized else "not_applied")
        )
        out["neutralized"] = neutralized
        out["neutralization_reason"] = str(reason)
        out["applied"] = bool(out.get("applied", neutralized))
        return out

    def _apply_neutralizer(self, image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        if self._neutralizer is not None:
            try:
                result = self._neutralizer(image)
            except Exception as exc:  # noqa: BLE001 - fallback an toàn
                return image, {
                    "neutralized": False,
                    "neutralization_reason": f"neutralizer_error:{type(exc).__name__}",
                    "detail": str(exc),
                    "applied": False,
                }
            if not isinstance(result, tuple) or len(result) != 2:
                return image, {
                    "neutralized": False,
                    "neutralization_reason": "invalid_neutralizer_result",
                    "applied": False,
                }
            out_img, meta = result
            if not isinstance(out_img, np.ndarray) or out_img.shape != image.shape:
                return image, {
                    "neutralized": False,
                    "neutralization_reason": "invalid_neutralizer_image",
                    "applied": False,
                }
            if out_img.dtype != np.uint8:
                out_img = np.clip(out_img, 0, 255).astype(np.uint8)
            scrubbed = self._scrub_meta(meta)
            scrubbed.setdefault("neutralizer", "injected")
            return out_img, scrubbed
        out_img, meta = neutralize_donor_with_liveportrait_4d(
            image,
            engine=self._engine,
            mar_thresh=self._neutral_mar_thresh,
        )
        scrubbed = self._scrub_meta(meta)
        scrubbed.setdefault("neutralizer", "liveportrait_4d_onnx")
        return out_img, scrubbed

    def _embed(self, embedder: Callable[[np.ndarray], np.ndarray], image: np.ndarray) -> np.ndarray:
        if embedder is None:
            if self._embedder is None:
                self._embedder = _ArcFaceEmbedder()
            embedder = self._embedder
        emb = normalize_embedding(embedder(image))
        if emb.size != EMBEDDING_DIM:
            raise ValueError(
                f"Embedder trả vector {emb.size}-D, kỳ vọng {EMBEDDING_DIM}-D"
            )
        return emb

    def _synthesize_view(
        self,
        synthesizer: Callable[[np.ndarray, float], Any],
        image: np.ndarray,
        yaw: float,
    ) -> np.ndarray:
        result = synthesizer(image, float(yaw))
        if isinstance(result, tuple):
            if not result:
                raise ValueError("view_synthesizer trả tuple rỗng")
            result = result[0]
        if not isinstance(result, np.ndarray):
            raise TypeError(
                f"view_synthesizer phải trả ndarray, nhận {type(result).__name__}"
            )
        if result.shape != image.shape:
            raise ValueError(
                f"view_synthesizer đổi shape ảnh {image.shape} -> {result.shape}"
            )
        if result.dtype != np.uint8:
            return np.clip(result, 0, 255).astype(np.uint8)
        return result

    def _build_from_sources(self) -> tuple[np.ndarray, dict[str, Any]]:
        embedder = self._embedder_arg
        if embedder is None:
            embedder = _ArcFaceEmbedder()
            self._embedder = embedder

        n_keys = len(self._yaw_keys)
        accum = np.zeros((n_keys, EMBEDDING_DIM), dtype=np.float64)
        neutral_meta_list: list[dict[str, Any]] = []
        synth_failures: list[dict[str, Any]] = []
        synth_used = self._view_synthesizer is not None
        per_image_count = 0

        for path in self._sources:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Không đọc được ảnh nguồn: {path}")
            neutral_img, neutral_meta = self._apply_neutralizer(image)
            neutral_meta = dict(neutral_meta)
            neutral_meta["source"] = path.name
            neutral_meta_list.append(neutral_meta)
            base_emb = self._embed(embedder, neutral_img)
            image_keys = np.empty((n_keys, EMBEDDING_DIM), dtype=np.float32)

            if self._view_synthesizer is None:
                image_keys[:] = base_emb
            else:
                for idx, yaw in enumerate(self._yaw_keys):
                    if abs(yaw) < 1e-9:
                        image_keys[idx] = base_emb
                        continue
                    try:
                        view = self._synthesize_view(
                            self._view_synthesizer, neutral_img, yaw
                        )
                        image_keys[idx] = self._embed(embedder, view)
                    except Exception as exc:  # noqa: BLE001 - fallback theo khoá
                        image_keys[idx] = base_emb
                        synth_failures.append(
                            {
                                "source": path.name,
                                "yaw_deg": yaw,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
            accum += image_keys.astype(np.float64)
            per_image_count += 1

        accum /= max(1, per_image_count)
        embeddings = np.stack(
            [normalize_embedding(accum[i]) for i in range(n_keys)], axis=0
        )

        neutralized_all = bool(neutral_meta_list) and all(
            bool(item.get("neutralized", False)) for item in neutral_meta_list
        )
        reasons = []
        for item in neutral_meta_list:
            reason = str(item.get("neutralization_reason", "unknown"))
            if reason not in reasons:
                reasons.append(reason)
        if synth_used:
            synthesized = len(synth_failures) == 0
            synth_reason = (
                "yaw_view_synthesizer" if synthesized else "yaw_view_synthesis_partial_fallback"
            )
        else:
            synthesized = False
            engine_available = bool(getattr(self._engine, "available", False))
            synth_reason = (
                "view_synthesizer_not_configured"
                if engine_available
                else "liveportrait_4d_unavailable"
            )
        meta = {
            "neutralized": neutralized_all,
            "neutralization_reason": (
                neutral_meta_list[0].get("neutralization_reason", "unknown")
                if len(neutral_meta_list) == 1
                else "; ".join(reasons)
            ),
            "neutralization": neutral_meta_list,
            "neutralized_count": sum(
                1 for item in neutral_meta_list if item.get("neutralized")
            ),
            "normalized": True,
            "embedding_dim": EMBEDDING_DIM,
            "yaw_views_synthesized": synthesized,
            "yaw_synthesis_reason": synth_reason,
            "yaw_synthesis_failures": synth_failures,
            "view_synthesizer_provided": synth_used,
        }
        return embeddings.astype(np.float32), meta

    # -- query --------------------------------------------------------------
    @property
    def yaw_keys(self) -> tuple[float, ...]:
        return self._yaw_keys

    @property
    def embeddings(self) -> np.ndarray:
        """Bản sao ma trận ``[K, 512]`` đã chuẩn hoá đơn vị (float32)."""
        return self._embeddings.copy()

    @property
    def metadata(self) -> dict[str, Any]:
        return copy.deepcopy(self.meta)

    @property
    def source_key(self) -> str:
        return self._source_key

    @property
    def cache_path(self) -> Path:
        return bank_cache_path(self._cache_dir, self._source_key)

    def bracket(self, yaw_deg: float) -> tuple[int, int, float]:
        """Cặp khoá bao quanh ``yaw_deg`` + tỉ lệ ``t`` (đã kẹp biên ngoài)."""
        yaw = float(yaw_deg)
        if not math.isfinite(yaw):
            raise ValueError(f"yaw_deg không hữu hạn: {yaw_deg!r}")
        keys = self._yaw_keys
        if len(keys) == 1:
            return 0, 0, 0.0
        clamped = min(max(yaw, keys[0]), keys[-1])
        nearest = int(np.argmin(np.abs(np.asarray(keys) - clamped)))
        if abs(keys[nearest] - clamped) <= 1e-9:
            if nearest == len(keys) - 1:
                return len(keys) - 2, len(keys) - 1, 1.0
            return nearest, nearest + 1, 0.0
        pos = 0
        for idx in range(len(keys) - 1):
            if keys[idx] <= clamped <= keys[idx + 1]:
                pos = idx
                break
        t = (clamped - keys[pos]) / (keys[pos + 1] - keys[pos])
        return pos, pos + 1, float(t)

    def query(self, yaw_deg: float) -> np.ndarray:
        """Embedding đơn vị theo yaw thời gian thực — shape ``(1, 512)`` float32.

        Kẹp ngoài ``[yaw_min, yaw_max]`` và SLERP giữa hai khoá kề cận; chỉ vài
        phép nhân 512-D trong RAM, không đọc đĩa/không gọi embedder.
        """
        yaw = float(yaw_deg)
        if not math.isfinite(yaw):
            raise ValueError(f"yaw_deg không hữu hạn: {yaw_deg!r}")
        keys = self._yaw_keys
        if len(keys) == 1:
            return self._embeddings[0].reshape(1, -1).copy()
        clamped = min(max(yaw, keys[0]), keys[-1])
        nearest = int(np.argmin(np.abs(np.asarray(keys) - clamped)))
        if abs(keys[nearest] - clamped) <= 1e-9:
            return self._embeddings[nearest].reshape(1, -1).copy()
        pos, nxt, t = self.bracket(clamped)
        vec = _slerp_unit64(
            self._unit64[pos], self._unit64[nxt], t, self._bracket_theta[pos]
        )
        out = normalize_embedding(vec)
        return out.reshape(1, -1)

    def query_vector(self, yaw_deg: float) -> np.ndarray:
        """Như :meth:`query` nhưng trả vector 1-D ``(512,)`` float32."""
        return self.query(yaw_deg).reshape(-1)

    def __len__(self) -> int:
        return len(self._yaw_keys)


__all__ = [
    "BANK_SCHEMA",
    "DEFAULT_NEUTRAL_MAR_THRESH",
    "EMBEDDING_DIM",
    "YAW_KEYS",
    "DonorLatentBank",
    "bank_cache_path",
    "compute_source_key",
    "donor_bank_cache_dir",
    "interpolate_bank_embeddings",
    "neutralize_donor_with_liveportrait_4d",
    "normalize_embedding",
    "resolve_view_synthesizer",
    "slerp_normalized",
    "synthesize_donor_view_with_liveportrait_4d",
    "write_npz_atomic",
]
