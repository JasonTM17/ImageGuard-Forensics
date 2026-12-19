"""Neural face-swap (HyperSwap 256 / InsightFace inswapper_128 + ArcFace w600k).

Pipeline khoa học bám chuẩn kiến trúc FaceFusion + Semantic Face Parsing +
Multi-Band Laplacian Blending (ONNX CPU):
1. ArcFace w600k_r50 (112×112 RGB) trích embedding 512-D của khuôn mặt nguồn.
2. Căn chỉnh 5 điểm mốc YuNet (``arcface_128``):
   - ``hyperswap_1a_256`` (ưu tiên): 256×256 RGB ``[-1, 1]``, L2 embedding.
   - ``inswapper_128`` (fallback): 128×128 RGB ``[0, 1]``, embedding chiếu qua ``emap``,
     hỗ trợ strided sub-pixel boost (``aligned[ty::boost, tx::boost]``).
3. Mặt nạ ngữ nghĩa & che khuất (tùy chọn khi có model):
   - ``bisenet_resnet_34`` (Yu et al., ECCV 2018): phân đoạn 19 lớp khuôn mặt
     (giữ trọn trán/má/cằm/hàm, loại bỏ tóc/tai/cổ/áo/nền).
   - ``xseg_1`` (FaceShifter HEAR-Net / DeepFaceLab): tách chính xác gọng kính,
     tóc mái và vật che khuất khỏi vùng mặt thay thế.
4. Dán ngược affine ``INTER_CUBIC`` + hòa trộn đa băng tần **Laplacian Pyramid**
   4 tầng (Burt & Adelson, ACM TOG 1983) giúp vùng chuyển tiếp ánh sáng/màu
   trơn mịn toàn khuôn mặt không tạo đường cắt hay bệt màu.

Ràng buộc:
- Chạy OFFLINE, CPU qua onnxruntime — không tải lúc runtime.
- Trọng số KHÔNG commit (``models/``); tải 1 lần bằng
  ``scripts/download_neural_swap.py`` với pin SHA-256.
- Licence: nghiên cứu phi thương mại; phục vụ TẠO KỊCH BẢN kiểm chứng trên
  chính người dùng đồng ý — không phục vụ mạo danh.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.core.paths import data_root, model_root
from imageguard.evaluation.face_mesh import FaceDetection
from imageguard.evaluation.face_swap_demo import (
    laplacian_pyramid_blend as _laplacian_pyramid_blend,
)
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
    sha256_file,
)

INSWAPPER_PATH = model_root() / "models" / "inswapper_128.onnx"
INSWAPPER_FUSION_PATH = model_root() / "models" / "inswapper_128_fusion.onnx"
ARCFACE_PATH = model_root() / "models" / "w600k_r50.onnx"
INSWAPPER_SIZE = 554_253_681  # byte — kiểm tra thô, sha pin ở script tải
ARCFACE_MIN_BYTES = 50 * 1024 * 1024  # file thật ~166MB; chặn file rác

GFPGAN_PATH = model_root() / "models" / "gfpgan_1.4.onnx"
GFPGAN_MIN_BYTES = 100 * 1024 * 1024  # file thật ~340MB
HYPER_PATH = model_root() / "models" / "hyperswap_1a_256.onnx"
HYPER_1C_PATH = model_root() / "models" / "hyperswap_1c_256.onnx"
HYPER_MIN_BYTES = 100 * 1024 * 1024
FACEDANCER_PATH = model_root() / "models" / "facedancer_c_hq.onnx"
FACEDANCER_MIN_BYTES = 50 * 1024 * 1024  # file thật ~89.9MB (CC BY-NC-SA 4.0)
FACEDANCER_ARCFACE_PATH = model_root() / "models" / "facedancer_arcface_r50.onnx"
FACEDANCER_ARCFACE_MIN_BYTES = 100 * 1024 * 1024  # file thật ~161.1MB
BISENET_PATH = model_root() / "models" / "bisenet_resnet_34.onnx"
BISENET_MIN_BYTES = 20 * 1024 * 1024  # file thật ~93MB
XSEG_PATH = model_root() / "models" / "xseg_1.onnx"
XSEG_MIN_BYTES = 20 * 1024 * 1024  # file thật ~70MB
FAN68_PATH = model_root() / "models" / "2dfan4.onnx"
FAN68_MIN_BYTES = 30 * 1024 * 1024  # file thật ~97.9MB
EMAP_PATH = model_root() / "models" / "inswapper_128.hash"

# Các lớp khuôn mặt trong BiSeNet CelebAMask-HQ (19 lớp):
# 1=skin, 2=l_brow, 3=r_brow, 4=l_eye, 5=r_eye, 6=eye_g (tròng kính chứa mắt),
# 10=nose, 11=mouth, 12=u_lip, 13=l_lip. Loại: 0=bg, 7=ear_r, 8/9=ears,
# 14=neck, 15=neck_l, 16=cloth, 17=hair, 18=hat.
_BISENET_FACE_CLASSES = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def inswapper_path() -> Path:
    """Ưu tiên bản facefusion (có emap nhúng) nếu đã tải."""
    if (
        INSWAPPER_FUSION_PATH.is_file()
        and INSWAPPER_FUSION_PATH.stat().st_size > 100 * 1024 * 1024
    ):
        return INSWAPPER_FUSION_PATH
    return INSWAPPER_PATH


# ArcFace 5-point template (112×112), thứ tự trái→phải theo trục x ảnh.
ARC_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
# Template 'arcface_128' chuẩn facefusion cho inswapper / hyperswap (normalized ×128).
# Giá trị [4, 1] được sửa từ 0.73734470 -> 0.72034453 (92.2041 / 128.0) khớp
# chuẩn ARC_DST + [8.0, 0.0], giảm sai số tái chiếu và lệch khoé miệng phải.
ARC128_DST = (
    np.array(
        [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ],
        dtype=np.float32,
    )
    * 128.0
)
# Template 'ffhq_512' chuẩn facefusion cho GFPGAN face enhancer.
FFHQ_DST = (
    np.array(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    )
    * 512.0
)
# Cổng căn chỉnh (W1 12/2026): sai số tái chiếu trung bình cho phép của ma trận
# similarity Umeyama trên 5 mốc, tính theo pixel trong không gian template.
ALIGN_MAX_REPROJ_PX = 3.0

_session_lock = threading.Lock()
_swap_session: Any = None
_arc_session: Any = None
_gfp_session: Any = None
_hyper_session_obj: Any = None
_facedancer_session_obj: Any = None
_facedancer_arcface_session_obj: Any = None
_bisenet_session_obj: Any = None
_xseg_session_obj: Any = None
_fan68_session_obj: Any = None
_emap_cache: np.ndarray | None = None


_SESSION_GLOBALS: tuple[tuple[str, str], ...] = (
    ("inswapper", "_swap_session"),
    ("arcface", "_arc_session"),
    ("gfpgan", "_gfp_session"),
    ("hyperswap", "_hyper_session_obj"),
    ("facedancer", "_facedancer_session_obj"),
    ("facedancer_arcface", "_facedancer_arcface_session_obj"),
    ("bisenet", "_bisenet_session_obj"),
    ("xseg", "_xseg_session_obj"),
    ("fan68", "_fan68_session_obj"),
    ("emap", "_emap_cache"),
)


def unload_swap_sessions(keep: set[str] | None = None) -> list[str]:
    """Giải phóng các ONNX session/cache swap toàn cục khỏi VRAM/RAM.

    Nếu truyền ``keep`` (tên khóa như ``{"hyperswap", "arcface", "bisenet"}``),
    các session nằm trong ``keep`` được giữ lại. Trả danh sách tên đã giải phóng.
    """
    keep_set = {str(k) for k in keep} if keep is not None else set()
    released: list[str] = []
    mod_globals = globals()
    with _session_lock:
        for name, var_name in _SESSION_GLOBALS:
            if name in keep_set:
                continue
            if mod_globals.get(var_name) is not None:
                mod_globals[var_name] = None
                released.append(name)
    if released:
        gc.collect()
    return released


def active_session_providers() -> dict[str, list[str]]:
    """Provider thật của các ONNX Runtime session đã khởi tạo.

    Chỉ báo session đã tồn tại; không tạo session mới và không suy ra khả năng
    từ ``get_available_providers()``. Dùng cho chẩn đoán/runtime metadata.
    """
    providers: dict[str, list[str]] = {}
    mod_globals = globals()
    with _session_lock:
        for name, var_name in _SESSION_GLOBALS:
            if name == "emap":
                continue
            session = mod_globals.get(var_name)
            get_providers = getattr(session, "get_providers", None)
            if callable(get_providers):
                try:
                    providers[name] = [str(p) for p in get_providers()]
                except Exception:  # noqa: BLE001 - metadata chẩn đoán không phá pipeline
                    providers[name] = ["unreadable"]
    return providers


def provider_label(providers: object, engine: str) -> str:
    """Nhãn ngắn EP THẬT đang chạy generator (``CUDA``/``TensorRT``/``CPU``/...).

    W6 (12/2026): đo trên webcam thật 18/12/2026 — cùng model HyperSwap-1c,
    CPU gen p50 461–655 ms so với CUDA p50 35–61 ms (≈7×); texture hiển thị cũ
    7 khung (CPU) so với 1–2 khung (CUDA) kéo theo lệch góc nguồn–hiện tại
    p95 ~21° so với ~4° — nguyên nhân gốc của "mặt không khớp khi quay đầu".
    Mode ``auto`` hạ xuống CPU chỉ ghi log warning (xem ``_make_session``) nên
    nhãn này là tín hiệu duy nhất người dùng thấy được app đang chạy EP nào.
    Trả ``""`` khi chưa có dữ liệu (chưa swap lần nào) — không suy diễn.
    """
    if not isinstance(providers, dict):
        return ""
    chain = providers.get(engine) or providers.get("hyperswap") or []
    if not isinstance(chain, (list, tuple)) or not chain:
        return ""
    first = str(chain[0])
    if "Tensorrt" in first:
        return "TensorRT"
    if "CUDA" in first:
        return "CUDA"
    if "CPU" in first:
        return "CPU"
    if "Dml" in first:
        return "DirectML"
    if "CoreML" in first:
        return "CoreML"
    return first


def hyperswap_path() -> Path:
    """Ưu tiên hyperswap_1c_256 (độ nét & danh tính cao hơn 1a — ADR-047) nếu đã tải."""
    if (
        HYPER_1C_PATH.is_file()
        and HYPER_1C_PATH.stat().st_size >= HYPER_MIN_BYTES
    ):
        return HYPER_1C_PATH
    return HYPER_PATH


def hyperswap_available() -> bool:
    p = hyperswap_path()
    return p.is_file() and p.stat().st_size >= HYPER_MIN_BYTES


def facedancer_available() -> bool:
    return (
        FACEDANCER_PATH.is_file()
        and FACEDANCER_PATH.stat().st_size >= FACEDANCER_MIN_BYTES
        and FACEDANCER_ARCFACE_PATH.is_file()
        and FACEDANCER_ARCFACE_PATH.stat().st_size >= FACEDANCER_ARCFACE_MIN_BYTES
    )


def gfpgan_available() -> bool:
    return GFPGAN_PATH.is_file() and GFPGAN_PATH.stat().st_size >= GFPGAN_MIN_BYTES


def bisenet_available() -> bool:
    return BISENET_PATH.is_file() and BISENET_PATH.stat().st_size >= BISENET_MIN_BYTES


def xseg_available() -> bool:
    return XSEG_PATH.is_file() and XSEG_PATH.stat().st_size >= XSEG_MIN_BYTES


def fan68_available() -> bool:
    return FAN68_PATH.is_file() and FAN68_PATH.stat().st_size >= FAN68_MIN_BYTES


def _load_emap() -> np.ndarray | None:
    """Ma trận emap 512×512 của inswapper — initializer cuối trong file ONNX."""
    global _emap_cache
    if _emap_cache is None:
        path = inswapper_path()
        if path.is_file():
            try:
                import onnx
                from onnx import numpy_helper

                model = onnx.load(str(path))
                emap = numpy_helper.to_array(model.graph.initializer[-1])
                emap = np.asarray(emap, dtype=np.float32)
                if emap.shape == (512, 512):
                    _emap_cache = emap
            except Exception:  # noqa: BLE001 - emap optional, fallback L2
                _emap_cache = None
    return _emap_cache


def neural_swap_error(model: str | None = None) -> str | None:
    """None nếu model cần dùng sẵn sàng; chuỗi lý do nếu thiếu/hỏng.

    ``model=None``: chấp nhận hyperswap HOẶC inswapper (auto).
    Liệt kê MỌI thành phần còn thiếu của engine được hỏi (ArcFace luôn cần;
    inswapper cần thêm file onnx + emap) — báo thiếu đầu tiên làm người dùng
    không thấy nốt phần còn thiếu sau khi tải xong file đầu.
    """
    issues: list[str] = []
    if model == "facedancer":
        if not FACEDANCER_ARCFACE_PATH.is_file():
            issues.append("missing facedancer_arcface_r50.onnx")
        elif FACEDANCER_ARCFACE_PATH.stat().st_size < FACEDANCER_ARCFACE_MIN_BYTES:
            issues.append("facedancer_arcface_r50.onnx quá nhỏ (tải/export lỗi?)")
        if not FACEDANCER_PATH.is_file():
            issues.append("missing facedancer_c_hq.onnx")
        elif FACEDANCER_PATH.stat().st_size < FACEDANCER_MIN_BYTES:
            issues.append("facedancer_c_hq.onnx quá nhỏ (tải/export lỗi?)")
        return "; ".join(issues) if issues else None
    if not ARCFACE_PATH.is_file():
        issues.append("missing w600k_r50.onnx")
    elif ARCFACE_PATH.stat().st_size < ARCFACE_MIN_BYTES:
        issues.append("w600k_r50.onnx quá nhỏ (tải lỗi?)")
    if model == "hyperswap":
        if not hyperswap_available():
            issues.append("missing hyperswap_1a_256.onnx")
    elif model == "inswapper":
        path = inswapper_path()
        if not path.is_file():
            issues.append("missing inswapper_128.onnx")
        elif path.stat().st_size < 100 * 1024 * 1024:
            issues.append("inswapper_128.onnx quá nhỏ (tải lỗi?)")
        # inswapper BẮT BUỘC nhận latent qua emap; thiếu emap (thiếu gói onnx)
        # thì `_prepare` lặng lẽ dùng L2 và cho mặt rác (cos_src ≈ 0, đo 04/12
        # trên môi trường GPU). Báo lỗi rõ thay vì chạy ra kết quả sai.
        if _load_emap() is None:
            issues.append("inswapper thiếu emap (cần gói onnx để đọc initializer)")
    else:
        # auto: chấp nhận hyperswap HOẶC inswapper
        if not (hyperswap_available() or inswapper_path().is_file()):
            issues.append("missing hyperswap_1a_256.onnx / inswapper_128.onnx")
    return "; ".join(issues) if issues else None


def _ort_options(provider: str) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if provider in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}:
        # GPU sessions can still create CPU pools for fallback operators. The
        # live detector and compositor need CPU time while the GPU is running.
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


SWAP_PROVIDER_ENV = "IMAGEGUARD_SWAP_PROVIDER"


def tensorrt_runtime_available() -> bool:
    """True chỉ khi TensorRT EP vừa có trong ORT vừa tìm thấy DLL runtime (nvinfer)."""
    import os
    import sys

    try:
        import onnxruntime as ort

        if "TensorrtExecutionProvider" not in ort.get_available_providers():
            return False
    except Exception:  # noqa: BLE001
        return False

    dll_names = (
        ("nvinfer_10.dll", "nvinfer.dll")
        if sys.platform == "win32"
        else ("libnvinfer.so.10", "libnvinfer.so")
    )
    search_dirs: list[Path] = [Path(d) for d in _cuda_dll_dirs()]
    for part in os.environ.get("PATH", "").split(os.pathsep):
        if part:
            search_dirs.append(Path(part))
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for name in dll_names:
            if (folder / name).is_file():
                return True
    return False


def donor_embedding_cache_dir() -> Path:
    """Thư mục cache embedding mặt nguồn trên đĩa để khởi động live nhanh."""
    return data_root() / ".cache" / "donor_embeddings"


def _donor_cache_key(donor_path: Path, model: str) -> str | None:
    import hashlib

    try:
        resolved = donor_path.resolve()
        d_stat = resolved.stat()
        arc_path = FACEDANCER_ARCFACE_PATH if model == "facedancer" else ARCFACE_PATH
        a_stat = arc_path.stat()
    except OSError:
        return None
    parts = [
        "v1",
        str(resolved).lower(),
        str(d_stat.st_mtime_ns),
        str(d_stat.st_size),
        model,
        arc_path.name,
        str(a_stat.st_mtime_ns),
        str(a_stat.st_size),
    ]
    if model == "inswapper":
        ip = inswapper_path()
        try:
            i_stat = ip.stat()
        except OSError:
            return None
        parts.extend((ip.name, str(i_stat.st_mtime_ns), str(i_stat.st_size)))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]


def load_cached_donor_embedding(donor_path: Path, model: str) -> np.ndarray | None:
    """Nạp embedding 512-D của ảnh nguồn đã cache trên đĩa (None nếu chưa có/hỏng)."""
    key = _donor_cache_key(donor_path, model)
    if key is None:
        return None
    path = donor_embedding_cache_dir() / f"{key}.npy"
    if not path.is_file():
        return None
    try:
        arr = np.load(str(path), allow_pickle=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size == 512 and np.isfinite(arr).all():
            return arr.reshape(1, 512)
    except Exception:  # noqa: BLE001 - cache hỏng thì tính lại an toàn
        return None
    return None


def save_cached_donor_embedding(
    donor_path: Path, model: str, embedding: np.ndarray
) -> Path | None:
    """Lưu nguyên tử embedding 512-D của ảnh nguồn ra đĩa để lần mở sau không cần chạy lại ArcFace."""
    key = _donor_cache_key(donor_path, model)
    if key is None:
        return None
    arr = np.asarray(embedding, dtype=np.float32)
    if arr.size != 512 or not np.isfinite(arr).all():
        return None
    cache_dir = donor_embedding_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / f"{key}.npy"
        tmp = cache_dir / f"{key}.{os.getpid()}.tmp"
        with tmp.open("wb") as fh:
            np.save(fh, arr.reshape(1, 512), allow_pickle=False)
        os.replace(tmp, target)
        return target
    except OSError:
        return None


def _cuda_dll_dirs() -> list[str]:
    """Thư mục chứa DLL CUDA/cuDNN/nvrtc đi kèm torch hoặc gói ``nvidia-*`` (nếu có).

    Đo thật 05/12/2026: ORT báo thiếu ``nvrtc64_120_0.dll`` dù file nằm sẵn trong
    ``torch/lib`` — chỉ vì ORT không tìm ở đó. Ngoài ra venv không cài PyTorch
    đặt DLL ở ``site-packages/nvidia/*/bin`` (``cudnn64_9.dll``, ``cublas64_12.dll``,
    ``cudart64_12.dll``…). Thêm các thư mục này vào DLL search path trước khi tạo
    session CUDA giúp cả tiến trình chính lẫn spawn-child khởi tạo GPU ổn định.
    """
    import os
    import sys
    import sysconfig
    from pathlib import Path

    roots = [Path(sysconfig.get_paths()["purelib"]), Path(sys.prefix) / "Lib" / "site-packages"]
    out: list[str] = []
    seen: set[str] = set()

    def _add_dir(cand: Path) -> None:
        if not cand.is_dir():
            return
        key = str(cand).lower()
        if key not in seen:
            seen.add(key)
            out.append(str(cand))

    # W5 (12/2026): cho phép trỏ sẵn thư mục DLL CUDA/cuDNN của một môi trường
    # khác (vd. venv GPU) qua biến môi trường, tránh cài trùng vài GB thư viện.
    extra = os.environ.get("IMAGEGUARD_CUDA_DLL_DIRS", "")
    for part in extra.split(os.pathsep):
        if part:
            _add_dir(Path(part))
    for root in roots:
        _add_dir(root / "torch" / "lib")
        nvidia_root = root / "nvidia"
        if nvidia_root.is_dir():
            for pkg_dir in sorted(nvidia_root.iterdir()):
                if pkg_dir.is_dir():
                    _add_dir(pkg_dir / "bin")
    return out


def _preload_cuda_runtime(ort_mod: Any) -> None:
    import os

    dll_dirs = _cuda_dll_dirs()
    if dll_dirs:
        cur_path = os.environ.get("PATH", "")
        cur_parts = {p.lower() for p in cur_path.split(os.pathsep) if p}
        add_parts = [d for d in dll_dirs if d.lower() not in cur_parts]
        if add_parts:
            os.environ["PATH"] = os.pathsep.join(add_parts) + (
                os.pathsep + cur_path if cur_path else ""
            )
    for d in dll_dirs:
        try:
            os.add_dll_directory(d)
        except (OSError, AttributeError):  # pragma: no cover - nền không Windows
            continue
    try:
        ort_mod.preload_dlls()
    except Exception:
        logging.getLogger(__name__).debug("ort.preload_dlls() skipped", exc_info=True)


def _session_providers() -> list[Any]:
    """Provider cho mọi session ONNX của pipeline swap; mặc định CPU.

    Hỗ trợ:
    - ``cpu`` (mặc định): chạy CPU xác định.
    - ``cuda`` / ``dml`` / ``directml`` / ``tensorrt`` / ``trt`` / ``coreml``:
      chọn tường minh và **fail-closed** nếu EP không có (không tự hạ xuống CPU).
    - ``auto``: ưu tiên CUDA → DirectML → CoreML → CPU.
    """
    import os

    import onnxruntime as ort

    from imageguard.forensics.ml.ort_runtime import tensorrt_cache_dir

    choice = os.environ.get(SWAP_PROVIDER_ENV, "cpu").strip().lower()
    valid = {"cpu", "cuda", "dml", "directml", "tensorrt", "trt", "coreml", "auto"}
    if choice not in valid:
        raise ValueError(
            f"{SWAP_PROVIDER_ENV} phải thuộc {sorted(valid)}, nhận {choice!r}"
        )
    if choice == "cpu":
        return ["CPUExecutionProvider"]

    avail = set(ort.get_available_providers())
    if choice == "auto":
        if "CUDAExecutionProvider" in avail:
            _preload_cuda_runtime(ort)
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        if "CoreMLExecutionProvider" in avail:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    if choice in {"tensorrt", "trt"}:
        if "TensorrtExecutionProvider" not in avail:
            raise RuntimeError(
                "TensorrtExecutionProvider không có trong bản onnxruntime đang cài"
            )
        _preload_cuda_runtime(ort)
        trt_entry = (
            "TensorrtExecutionProvider",
            {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(tensorrt_cache_dir()),
            },
        )
        chain: list[Any] = [trt_entry]
        if "CUDAExecutionProvider" in avail:
            chain.append("CUDAExecutionProvider")
        chain.append("CPUExecutionProvider")
        return chain

    if choice in {"dml", "directml"}:
        if "DmlExecutionProvider" not in avail:
            raise RuntimeError(
                "DmlExecutionProvider (DirectML) không có trong bản onnxruntime đang cài"
            )
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    if choice == "coreml":
        if "CoreMLExecutionProvider" not in avail:
            raise RuntimeError(
                "CoreMLExecutionProvider không có trong bản onnxruntime đang cài"
            )
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    if "CUDAExecutionProvider" not in avail:
        raise RuntimeError(
            "CUDAExecutionProvider không có trong bản onnxruntime đang cài"
        )
    _preload_cuda_runtime(ort)
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _session_provider_entries(providers: list[Any]) -> list[Any]:
    """Gắn tùy chọn cuDNN ``HEURISTIC`` cho CUDA EP khi tạo session ONNX.

    Đo thực tế trên RTX 3060 Laptop (18/12/2026): ``HEURISTIC`` cắt thời gian
    init + khung đầu tiên của HyperSwap-256 từ ~5,0s xuống ~2,7s (tránh exhaustive
    autotune của cuDNN), đồng thời giữ nguyên danh sách chuỗi từ ``_session_providers()``.
    """
    configured: list[Any] = []
    for entry in providers:
        if entry == "CUDAExecutionProvider":
            configured.append(
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
            )
        else:
            configured.append(entry)
    return configured


def _make_session(path: Any) -> Any:
    """Tạo session ONNX và **fail-closed** khi provider yêu cầu rõ không đăng ký được."""
    import os

    import onnxruntime as ort

    from imageguard.forensics.ml.ort_runtime import provider_name

    providers = _session_providers()
    req_name = provider_name(providers[0])
    session = ort.InferenceSession(
        str(path),
        sess_options=_ort_options(req_name),
        providers=_session_provider_entries(providers),
    )
    actual_first = session.get_providers()[0]
    if actual_first != req_name:
        choice = os.environ.get(SWAP_PROVIDER_ENV, "cpu").strip().lower()
        if choice == "auto":
            logging.getLogger(__name__).warning(
                "Requested auto provider %r unavailable at runtime; using %r",
                req_name,
                actual_first,
            )
        else:
            raise RuntimeError(
                f"Provider yêu cầu {req_name!r} không đăng ký được; "
                f"thực tế {session.get_providers()!r} — không tự hạ xuống CPU"
            )
    return session


def _arcface_session() -> Any:
    global _arc_session
    with _session_lock:
        if _arc_session is None:
            _arc_session = _make_session(ARCFACE_PATH)
    return _arc_session


def _inswapper_session() -> Any:
    global _swap_session
    with _session_lock:
        if _swap_session is None:
            _swap_session = _make_session(inswapper_path())
    return _swap_session


def _sessions() -> tuple[Any, Any]:
    return _inswapper_session(), _arcface_session()


def _hyper_session() -> Any:
    global _hyper_session_obj
    with _session_lock:
        if _hyper_session_obj is None:
            _hyper_session_obj = _make_session(hyperswap_path())
    return _hyper_session_obj


def _facedancer_session() -> Any:
    global _facedancer_session_obj
    with _session_lock:
        if _facedancer_session_obj is None:
            _facedancer_session_obj = _make_session(FACEDANCER_PATH)
    return _facedancer_session_obj


def _facedancer_arcface_session() -> Any:
    global _facedancer_arcface_session_obj
    with _session_lock:
        if _facedancer_arcface_session_obj is None:
            _facedancer_arcface_session_obj = _make_session(FACEDANCER_ARCFACE_PATH)
    return _facedancer_arcface_session_obj


def _gfpgan_session() -> Any:
    global _gfp_session
    with _session_lock:
        if _gfp_session is None:
            _gfp_session = _make_session(GFPGAN_PATH)
    return _gfp_session


def _bisenet_session() -> Any:
    global _bisenet_session_obj
    with _session_lock:
        if _bisenet_session_obj is None:
            _bisenet_session_obj = _make_session(BISENET_PATH)
    return _bisenet_session_obj


def predict_bisenet_classes(crop_bgr: np.ndarray) -> np.ndarray:
    """Chạy BiSeNet 19-lớp trên crop BGR và trả về bản đồ nhãn uint8 512×512."""
    sess = _bisenet_session()
    c512 = cv2.resize(crop_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    inp = np.ascontiguousarray(
        ((c512.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(
            2, 0, 1
        )[None]
    )
    in_name = sess.get_inputs()[0].name
    try:
        logits = np.asarray(sess.run(["output"], {in_name: inp})[0])[0]
    except Exception:  # noqa: BLE001 - một số bản export ONNX đặt tên output dạng số
        logits = np.asarray(sess.run(None, {in_name: inp})[0])[0]
    return logits.argmax(axis=0).astype(np.uint8)


def _xseg_session() -> Any:
    global _xseg_session_obj
    with _session_lock:
        if _xseg_session_obj is None:
            _xseg_session_obj = _make_session(XSEG_PATH)
    return _xseg_session_obj


def _fan68_session() -> Any:
    global _fan68_session_obj
    with _session_lock:
        if _fan68_session_obj is None:
            _fan68_session_obj = _make_session(FAN68_PATH)
    return _fan68_session_obj


class OneEuroLandmarkFilter:
    """Bộ lọc thông thấp thích nghi One-Euro cho chuỗi mốc mặt (Casiez et al., CHI)."""

    def __init__(
        self,
        *,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
        fps: float = 24.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.default_dt = 1.0 / max(1.0, float(fps))
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def filter(self, pts: np.ndarray, dt: float | None = None) -> np.ndarray:
        """Lọc nhiễu rung khi đứng yên nhưng bám sát tốc độ quay đầu."""
        cur = np.asarray(pts, dtype=np.float32)
        if not np.isfinite(cur).all():
            return self._x_prev.copy() if self._x_prev is not None else cur
        step = self.default_dt if dt is None or dt <= 0.0 else float(dt)
        if self._x_prev is None or self._x_prev.shape != cur.shape:
            self._x_prev = cur.copy()
            self._dx_prev = np.zeros_like(cur, dtype=np.float32)
            return cur.copy()

        # Bảo vệ nhảy outlier đột ngột: reset nếu lệch > 3.5× khoảng cách hai mắt.
        if cur.shape[0] >= 2:
            eye_dist = max(12.0, float(np.linalg.norm(cur[1] - cur[0])))
            jump = float(np.mean(np.linalg.norm(cur - self._x_prev, axis=1)))
            if jump > 3.5 * eye_dist:
                self._x_prev = cur.copy()
                self._dx_prev = np.zeros_like(cur, dtype=np.float32)
                return cur.copy()

        dx = (cur - self._x_prev) / max(step, 1e-4)
        a_d = self._alpha(self.d_cutoff, step)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, step)
        x_hat = a * cur + (1.0 - a) * self._x_prev
        self._x_prev = x_hat.astype(np.float32)
        self._dx_prev = dx_hat.astype(np.float32)
        return self._x_prev.copy()


def refine_landmarks_68(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    pts5: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Tinh chỉnh 5 mốc mắt/mũi/miệng + 68 điểm viền hàm qua 2DFAN-4 (ICCV 2017)."""
    pts5_arr = np.asarray(pts5, dtype=np.float32).reshape(-1, 2)
    if not fan68_available():
        return pts5_arr, None
    try:
        x, y, w, h = (float(v) for v in bbox)
        if min(w, h) < 16.0:
            return pts5_arr, None
        cx, cy = x + w / 2.0, y + h / 2.0
        scale = 195.0 / max(w, h, 1.0)
        mat = cv2.getRotationMatrix2D((cx, cy), 0.0, scale)
        mat[0, 2] += 128.0 - cx
        mat[1, 2] += 128.0 - cy
        crop = cv2.warpAffine(
            bgr,
            mat,
            (256, 256),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        inp = np.ascontiguousarray(
            (crop[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        )
        sess = _fan68_session()
        in_name = sess.get_inputs()[0].name
        lm = np.asarray(sess.run(None, {in_name: inp})[0])[0]
        if lm.shape[0] < 68 or not np.isfinite(lm[:, :2]).all():
            return pts5_arr, None
        if lm.shape[1] >= 3 and float(np.mean(lm[:, 2])) < 0.45:
            return pts5_arr, None
        pts68_crop = lm[:68, :2].astype(np.float32) * 4.0
        inv = cv2.invertAffineTransform(mat)
        ones = np.ones((68, 1), dtype=np.float32)
        pts68 = (np.hstack([pts68_crop, ones]) @ inv.T).astype(np.float32)
        refined5 = np.vstack(
            [
                pts68[36:42].mean(axis=0),
                pts68[42:48].mean(axis=0),
                pts68[30],
                pts68[48],
                pts68[54],
            ]
        ).astype(np.float32)
        if float(np.mean(np.linalg.norm(refined5 - pts5_arr[:5], axis=1))) > 0.28 * max(
            w, h
        ):
            return pts5_arr, None
        return refined5, pts68
    except Exception:  # noqa: BLE001 - tinh chỉnh 68 điểm là tùy chọn, không làm gãy swap
        return pts5_arr, None


def _landmarks_68_in_crop(crop_bgr: np.ndarray) -> np.ndarray | None:
    """Trích xuất trực tiếp 68 mốc 2DFAN-4 ngay trên khung crop ``size×size``."""
    if not fan68_available():
        return None
    size = int(crop_bgr.shape[0])
    if size < 32 or crop_bgr.shape[1] != size:
        return None
    try:
        c256 = (
            crop_bgr
            if size == 256
            else cv2.resize(crop_bgr, (256, 256), interpolation=cv2.INTER_LINEAR)
        )
        inp = np.ascontiguousarray(
            (c256[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        )
        sess = _fan68_session()
        in_name = sess.get_inputs()[0].name
        lm = np.asarray(sess.run(None, {in_name: inp})[0])[0]
        if lm.shape[0] < 68 or not np.isfinite(lm[:, :2]).all():
            return None
        if lm.shape[1] >= 3 and float(np.mean(lm[:, 2])) < 0.45:
            return None
        return (lm[:68, :2].astype(np.float32) * (float(size) / 64.0)).astype(
            np.float32
        )
    except Exception:  # noqa: BLE001
        return None


@dataclass(frozen=True, slots=True)
class TpsGridConfig:
    """Select the grid calculation once per process, including the model worker."""

    shared_axes: bool = True

    @classmethod
    def from_env(cls) -> TpsGridConfig:
        return cls(shared_axes=os.getenv("IMAGEGUARD_TPS_SHARED_AXES", "1") != "0")


TPS_GRID = TpsGridConfig.from_env()


def _tps_grid_kernel(gx: np.ndarray, gy: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Evaluate the TPS basis in row-major order, sharing distances along each axis."""
    dx2 = np.square(gx[:, None] - points[:, 0])
    dy2 = np.square(gy[:, None] - points[:, 1])
    r2 = (dx2[None, :, :] + dy2[:, None, :]).reshape(-1, len(points))
    # Keep only two full grid-by-anchor buffers. Coincident anchors contribute zero.
    kernel = np.maximum(r2, 1e-10)
    np.log(kernel, out=kernel)
    kernel *= r2
    kernel *= 0.5
    kernel[r2 <= 1e-10] = 0.0
    return kernel


def _tps_crop_offsets(
    shape: tuple[int, int],
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    grid_step: int = 8,
    reg: float = 18.0,
    max_shift_frac: float = 0.055,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a bounded inverse Thin-Plate-Spline displacement on a coarse grid."""
    h, w = shape
    src_arr = np.asarray(src_pts, dtype=np.float32).reshape(-1, 2)
    dst_arr = np.asarray(dst_pts, dtype=np.float32).reshape(-1, 2)
    if src_arr.shape != dst_arr.shape or src_arr.shape[0] < 4:
        return None
    anchors = np.array(
        [
            [0.0, 0.0],
            [w * 0.5, 0.0],
            [w - 1.0, 0.0],
            [w - 1.0, h * 0.5],
            [w - 1.0, h - 1.0],
            [w * 0.5, h - 1.0],
            [0.0, h - 1.0],
            [0.0, h * 0.5],
        ],
        dtype=np.float32,
    )
    p = np.vstack([dst_arr, anchors]).astype(np.float64)
    v = np.vstack([src_arr - dst_arr, np.zeros_like(anchors)]).astype(np.float64)
    n = p.shape[0]
    diff_x = p[:, 0, None] - p[None, :, 0]
    diff_y = p[:, 1, None] - p[None, :, 1]
    r2 = diff_x * diff_x + diff_y * diff_y
    k_mat = np.where(r2 > 1e-10, r2 * np.log(np.maximum(r2, 1e-10)) * 0.5, 0.0)
    k_mat += np.eye(n, dtype=np.float64) * float(reg)
    l_mat = np.zeros((n + 3, n + 3), dtype=np.float64)
    l_mat[:n, :n] = k_mat
    p_aug = np.hstack([np.ones((n, 1), dtype=np.float64), p])
    l_mat[:n, n:] = p_aug
    l_mat[n:, :n] = p_aug.T
    rhs = np.vstack([v, np.zeros((3, 2), dtype=np.float64)])
    try:
        weights = np.linalg.solve(l_mat, rhs)
    except np.linalg.LinAlgError:
        return None
    w_tps, a_aff = weights[:n], weights[n:]

    gy = np.linspace(0.0, h - 1.0, max(2, h // max(2, grid_step) + 1), dtype=np.float64)
    gx = np.linspace(0.0, w - 1.0, max(2, w // max(2, grid_step) + 1), dtype=np.float64)
    if TPS_GRID.shared_axes:
        kq = _tps_grid_kernel(gx, gy, p)
        affine = np.ones((gy.size, gx.size, 3), dtype=np.float64)
        affine[:, :, 1] = gx
        affine[:, :, 2] = gy[:, None]
        disp = kq @ w_tps + affine.reshape(-1, 3) @ a_aff
    else:
        # Dense reference for paired replays with the same solve and clipping.
        xx, yy = np.meshgrid(gx, gy)
        q = np.stack([xx.ravel(), yy.ravel()], axis=1)
        dq_x = q[:, 0, None] - p[None, :, 0]
        dq_y = q[:, 1, None] - p[None, :, 1]
        rq2 = dq_x * dq_x + dq_y * dq_y
        kq = np.where(rq2 > 1e-10, rq2 * np.log(np.maximum(rq2, 1e-10)) * 0.5, 0.0)
        disp = kq @ w_tps + np.hstack([np.ones((q.shape[0], 1), dtype=np.float64), q]) @ a_aff
    max_shift = float(max_shift_frac) * float(max(h, w))
    grid_shape = (gy.size, gx.size)
    dx = np.clip(disp[:, 0].reshape(grid_shape), -max_shift, max_shift).astype(np.float32)
    dy = np.clip(disp[:, 1].reshape(grid_shape), -max_shift, max_shift).astype(np.float32)
    return dx, dy


def _tps_warp_crop(
    img: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    grid_step: int = 8,
    reg: float = 18.0,
) -> np.ndarray:
    """Biến đổi đàn hồi 2D Thin-Plate-Spline (inverse remap dst→src) trên lưới thô."""
    h, w = img.shape[:2]
    offsets = _tps_crop_offsets((h, w), src_pts, dst_pts, grid_step=grid_step, reg=reg)
    if offsets is None:
        return img
    dx, dy = offsets
    dx_full = cv2.resize(dx, (w, h), interpolation=cv2.INTER_CUBIC)
    dy_full = cv2.resize(dy, (w, h), interpolation=cv2.INTER_CUBIC)
    yy_f, xx_f = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(
        img,
        xx_f + dx_full,
        yy_f + dy_full,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _validated_target_stats(target_stats: np.ndarray | None) -> np.ndarray | None:
    """ ``(3, 2)`` [mean, std] mỗi kênh LAB, hoặc None nếu không dùng được.

    Thống kê phải hữu hạn và std không âm; sai shape/NaN thì bỏ qua để caller
    rơi về đường tự tính (không bao giờ làm hỏng bước chuyển màu).
    """
    if target_stats is None:
        return None
    arr = np.asarray(target_stats, dtype=np.float64)
    if arr.shape != (3, 2) or not np.isfinite(arr).all():
        return None
    if float(arr[:, 1].min()) < 0.0:
        return None
    return arr


def _resolve_pure_skin_region(
    target_bgr: np.ndarray,
    pure_skin: np.ndarray | None,
    fallback_mask_u8: np.ndarray,
) -> np.ndarray | None:
    """Xác định mặt nạ bool vùng da thuần cho thống kê & hoà màu LAB."""
    if (
        pure_skin is not None
        and np.asarray(pure_skin).shape[:2] == target_bgr.shape[:2]
        and int(np.count_nonzero(pure_skin)) >= 128
    ):
        return np.asarray(pure_skin, dtype=bool)
    fb = np.asarray(fallback_mask_u8) > 0
    if not np.any(fb):
        return None
    ycc = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2YCrCb)
    skin = (
        (ycc[:, :, 1] >= 126)
        & (ycc[:, :, 1] <= 185)
        & (ycc[:, :, 2] >= 72)
        & (ycc[:, :, 2] <= 135)
    )
    skin_fb = fb & skin
    return skin_fb if int(np.count_nonzero(skin_fb)) >= 128 else fb


def _match_pure_skin_lab(
    face_bgr: np.ndarray,
    target_bgr: np.ndarray,
    pure_skin: np.ndarray | None,
    fallback_mask_u8: np.ndarray,
    alpha: float = 0.72,
    target_stats: np.ndarray | None = None,
    *,
    target_lab: np.ndarray | None = None,
    use_lut: bool = False,
) -> np.ndarray:
    """Chuyển phân bố Lab chỉ tính trên pixel da thuần (loại lông mày/mắt/môi/kính).

    ``target_stats`` (W3-S1, 12/2026): thống kê LAB ``(3, 2)`` của ảnh đích đã
    làm mượt theo thời gian (EMA) — khi truyền vào, bước chuyển màu dùng đúng
    thống kê đó thay vì tính lại từ khung hiện tại, nhờ vậy tông da không nhấp
    nháy giữa các khung. ``None`` (mặc định) giữ hành vi cũ: tự tính trên
    ``region``. ``target_lab`` tuỳ chọn cho phép tái dùng ảnh LAB đích đã tính sẵn.
    """
    region = _resolve_pure_skin_region(target_bgr, pure_skin, fallback_mask_u8)
    if region is None:
        return face_bgr

    ts = _validated_target_stats(target_stats)
    t_lab: np.ndarray | None = None
    if ts is None:
        t_lab = (
            np.asarray(target_lab, dtype=np.float32)
            if target_lab is not None
            else cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        )
    # An 8-bit channel has just 256 possible inputs to the same affine map.
    lookup = use_lut and face_bgr.dtype == np.uint8
    f_lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
    if lookup:
        bins = np.arange(256, dtype=np.float32)[:, None]
        m_lab = np.empty((256, 1, 3), dtype=np.uint8)
    else:
        f_lab = f_lab.astype(np.float32)
        m_lab = f_lab.copy()
    for ch in range(3):
        if ts is not None:
            # W3-S1: dùng thống kê đích đã EMA (ổn định theo thời gian).
            t_mean = float(ts[ch, 0])
            t_std = float(ts[ch, 1]) + 1e-4
        elif lookup:
            assert t_lab is not None
            target_samples = t_lab[:, :, ch][region]
            t_mean = float(target_samples.mean())
            t_std = float(target_samples.std()) + 1e-4
        else:
            assert t_lab is not None
            t_mean = float(t_lab[:, :, ch][region].mean())
            t_std = float(t_lab[:, :, ch][region].std()) + 1e-4
        if lookup:
            samples = f_lab[:, :, ch][region].astype(np.float32)
            f_mean = float(samples.mean())
            f_std = float(samples.std()) + 1e-4
            values = bins
        else:
            values = f_lab[:, :, ch]
            f_mean = float(values[region].mean())
            f_std = float(values[region].std()) + 1e-4
        scale = float(np.clip(t_std / f_std, 0.65, 1.45))
        mapped = np.clip((values - f_mean) * scale + t_mean, 0.0, 255.0)
        m_lab[:, :, ch] = np.rint(mapped) if lookup else mapped
    result = cv2.LUT(f_lab, m_lab) if lookup else np.rint(m_lab).astype(np.uint8)
    matched = cv2.cvtColor(result, cv2.COLOR_LAB2BGR)
    a = float(np.clip(alpha, 0.0, 1.0))
    return cv2.addWeighted(matched, a, face_bgr, 1.0 - a, 0)


def _restore_eyeglass_glare(
    face_bgr: np.ndarray,
    target_bgr: np.ndarray,
    lens_mask: np.ndarray | None,
) -> np.ndarray:
    """Giữ phản chiếu quang học trên tròng kính thật để mắt ghép dưới kính tự nhiên."""
    if lens_mask is None or float(np.max(lens_mask)) <= 0.02:
        return face_bgr
    t_f = target_bgr.astype(np.float32)
    t_blur = cv2.GaussianBlur(t_f, (0, 0), 9.0)
    glare = np.maximum(0.0, t_f - t_blur - 6.0)
    w = np.clip(lens_mask, 0.0, 1.0).astype(np.float32)[:, :, None] * 0.75
    out = np.clip(face_bgr.astype(np.float32) + glare * w, 0.0, 255.0)
    return np.rint(out).astype(np.uint8)


def _transfer_sensor_micrograin(
    blended_bgr: np.ndarray,
    target_bgr: np.ndarray,
    alpha_mask: np.ndarray,
    strength: float = 0.55,
) -> np.ndarray:
    """Chuyển vi hạt nhiễu cảm biến vùng da phẳng từ khung camera thật sang kênh Y."""
    if strength <= 0.0 or not np.any(alpha_mask > 0.02):
        return blended_bgr
    ys, xs = np.where(alpha_mask > 0.02)
    h, w = blended_bgr.shape[:2]
    y0, y1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
    if y1 - y0 < 16 or x1 - x0 < 16:
        return blended_bgr

    t_roi = target_bgr[y0:y1, x0:x1]
    b_roi = blended_bgr[y0:y1, x0:x1]
    t_ycc = cv2.cvtColor(t_roi, cv2.COLOR_BGR2YCrCb)
    b_ycc = cv2.cvtColor(b_roi, cv2.COLOR_BGR2YCrCb)
    t_y = t_ycc[:, :, 0].astype(np.float32)
    t_base = cv2.bilateralFilter(t_y, 5, 14.0, 5.0)
    hf = t_y - t_base
    gx = cv2.Sobel(t_y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(t_y, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    w_flat = np.exp(-((gmag / 20.0) ** 2))
    m_roi = np.clip(alpha_mask[y0:y1, x0:x1], 0.0, 1.0).astype(np.float32)

    b_y = b_ycc[:, :, 0].astype(np.float32)
    b_y = np.clip(b_y + float(strength) * hf * w_flat * m_roi, 0.0, 255.0)
    b_ycc[:, :, 0] = np.rint(b_y).astype(np.uint8)
    out = blended_bgr.copy()
    out[y0:y1, x0:x1] = cv2.cvtColor(b_ycc, cv2.COLOR_YCrCb2BGR)
    return out


def _match_local_shading(
    face_bgr: np.ndarray,
    target_bgr: np.ndarray,
    maskf: np.ndarray,
    strength: float = 0.65,
    *,
    target_lab: np.ndarray | None = None,
) -> np.ndarray:
    """Chuyển trường chiếu sáng tần số thấp (CIELab shading) bên trong mask mặt."""
    if strength <= 0.0:
        return face_bgr
    size = int(face_bgr.shape[0])
    m = np.clip(np.asarray(maskf, dtype=np.float32), 0.0, 1.0)
    if m.ndim == 3:
        m = m[:, :, 0]
    m_bin = (m > 0.15).astype(np.float32)
    if float(m_bin.sum()) < 64.0:
        return face_bgr
    sigma = max(12.0, size * 0.14)
    f_lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    t_lab = (
        np.asarray(target_lab, dtype=np.float32)
        if target_lab is not None
        else cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    )
    # Trường chiếu sáng tần số rất thấp (sigma >= 12..36px): tính GaussianBlur trên
    # lưới thu nhỏ tối đa 64px rồi nội suy tuyến tính — khớp >99.9% và nhanh ~25×.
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
        delta_s = np.empty((sh, sw, 3), dtype=np.float32)
        for ch in range(3):
            f_low = cv2.GaussianBlur(f_s[:, :, ch] * m_s, (0, 0), sigma_s) / den_s
            t_low = cv2.GaussianBlur(t_s[:, :, ch] * m_s, (0, 0), sigma_s) / den_s
            delta_s[:, :, ch] = t_low - f_low
        delta = cv2.resize(delta_s, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        for ch, gain in ((0, strength), (1, 0.55 * strength), (2, 0.55 * strength)):
            f_lab[:, :, ch] = np.clip(
                f_lab[:, :, ch] + gain * delta[:, :, ch] * m,
                0.0,
                255.0,
            )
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
    return cv2.cvtColor(np.rint(f_lab).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _jaw_forehead_mask(size: int, pts68_crop: np.ndarray) -> np.ndarray | None:
    """Tạo mặt nạ giải phẫu khép kín theo 17 điểm viền hàm 2DFAN-4 + vòm trán."""
    pts = np.asarray(pts68_crop, dtype=np.float32)
    if pts.shape[0] < 68 or not np.isfinite(pts).all():
        return None
    jaw = pts[0:17]
    brows = pts[17:27]
    chin_y = float(pts[8, 1])
    brow_y = float(np.min(brows[:, 1]))
    face_h = max(20.0, chin_y - brow_y)
    forehead_l = brows[0] - np.array([0.04 * face_h, 0.24 * face_h], dtype=np.float32)
    forehead_mid_l = brows[2] - np.array([0.0, 0.36 * face_h], dtype=np.float32)
    forehead_mid_r = brows[7] - np.array([0.0, 0.36 * face_h], dtype=np.float32)
    forehead_r = brows[9] + np.array([0.04 * face_h, -0.24 * face_h], dtype=np.float32)
    poly = np.vstack(
        [
            jaw,
            forehead_r[None],
            forehead_mid_r[None],
            forehead_mid_l[None],
            forehead_l[None],
        ]
    )
    hull = np.zeros((size, size), dtype=np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(poly).astype(np.int32)), 255)
    k = max(3, round(size * 0.04)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    hull = cv2.dilate(hull, kernel)
    return cv2.GaussianBlur(
        hull.astype(np.float32) / 255.0, (0, 0), max(1.5, size * 0.015)
    )


def enhance_face(
    frame_bgr: np.ndarray,
    pts: np.ndarray,
    blend: float = 0.65,
    target_ref_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """GFPGAN 1.4 trên vùng mặt 512 RGB (ffhq template) — phục hồi chi tiết da/kính."""
    if not gfpgan_available():
        return frame_bgr, False
    try:
        session = _gfpgan_session()
        aligned, mat = _align_face(frame_bgr, pts, FFHQ_DST, 512)
        if (
            target_ref_bgr is not None
            and target_ref_bgr.shape[:2] == frame_bgr.shape[:2]
        ):
            ref_aligned = cv2.warpAffine(
                target_ref_bgr,
                mat,
                (512, 512),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        else:
            ref_aligned = aligned

        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        luma = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if luma < 35.0 or sharpness < 8.0:
            return frame_bgr, False  # camera tối đen hoặc mất khung: bỏ qua enhancer

        lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        ).apply(lab[..., 0])
        proc_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        inp = ((proc_rgb.astype(np.float32) / 255.0) - 0.5) / 0.5
        chw = np.ascontiguousarray(inp.transpose(2, 0, 1)[None])
        input_name = session.get_inputs()[0].name
        pred = np.asarray(session.run(None, {input_name: chw})[0])
        if pred.ndim == 4:
            pred = pred[0]
        if pred.shape[0] == 3:
            pred = pred.transpose(1, 2, 0)
        face_rgb = (np.clip(pred * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
        face_bgr = face_rgb[:, :, ::-1].copy()

        sem_mask, pure_skin, lens_mask, _rim_mask = _parse_crop_semantics(
            ref_aligned, eye_centers_512=(FFHQ_DST[0], FFHQ_DST[1])
        )
        if sem_mask is not None:
            mask_u8 = (sem_mask > 0.25).astype(np.uint8) * 255
            maskf_crop = sem_mask
        else:
            mask_u8 = np.zeros((512, 512), np.uint8)
            cv2.ellipse(mask_u8, (256, 256), (232, 288), 0, 0, 360, 255, -1)
            maskf_crop = mask_u8.astype(np.float32) / 255.0
        maskf_crop[:2, :] = 0.0
        maskf_crop[-2:, :] = 0.0
        maskf_crop[:, :2] = 0.0
        maskf_crop[:, -2:] = 0.0
        if np.any(mask_u8 > 0):
            face_bgr = _match_pure_skin_lab(
                face_bgr, ref_aligned, pure_skin, mask_u8, alpha=0.80
            )
        face_bgr = _restore_eyeglass_glare(face_bgr, ref_aligned, lens_mask)

        inv = cv2.invertAffineTransform(mat)
        h, w = frame_bgr.shape[:2]
        roi_pad = 32
        bounds = _warp_crop_roi_bounds(512, 512, inv, (h, w), roi_pad)
        if bounds is None:
            return frame_bgr, False
        x0, y0, x1, y1 = bounds
        rw, rh = x1 - x0, y1 - y0
        inv_roi = inv.copy()
        inv_roi[0, 2] -= float(x0)
        inv_roi[1, 2] -= float(y0)
        roi_frame = frame_bgr[y0:y1, x0:x1]
        warped_roi = cv2.warpAffine(
            face_bgr,
            inv_roi,
            (rw, rh),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask_roi = cv2.warpAffine(
            maskf_crop,
            inv_roi,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
        )
        mask_roi = cv2.GaussianBlur(mask_roi, (0, 0), 4.0) * float(
            np.clip(blend, 0.0, 1.0)
        )
        blended_roi = _laplacian_pyramid_blend(roi_frame, warped_roi, mask_roi, levels=4)
        out = frame_bgr.copy()
        out[y0:y1, x0:x1] = blended_roi
        return out, True
    except Exception:  # noqa: BLE001 - enhancer là tùy chọn, không được phá swap
        return frame_bgr, False


def umeyama_similarity(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Similarity 2-D (quay + tỉ lệ đều + tịnh) bình phương tối thiểu qua SVD.

    Umeyama (PAMI 1991): trả ma trận affine ``2x3`` float32 sao cho
    ``dst ≈ (src @ M[:, :2].T) + M[:, 2]``. Thuần numpy, không đụng ảnh.
    Raise ``ValueError`` với đầu vào suy biến (< 2 điểm, không finite, hoặc
    tập điểm nguồn co về một điểm — không định nghĩa được quay/tỉ lệ).
    """
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape or src.shape[0] < 2:
        raise ValueError("umeyama_similarity cần >= 2 cặp điểm cùng kích thước.")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise ValueError("umeyama_similarity: điểm chứa NaN/inf.")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    var_src = float(np.sum(src_c * src_c))
    if var_src <= 1e-12:
        raise ValueError("umeyama_similarity: điểm nguồn suy biến (co về 1 điểm).")
    cov = src_c.T @ dst_c  # 2x2 — cộng dồn outer(src, dst)
    u, sv, vt = np.linalg.svd(cov)
    # Bảo toàn định thức dương: không cho phép phép phản chiếu lọt vào kết quả.
    s_corr = np.eye(2, dtype=np.float64)
    s_corr[1, 1] = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = vt.T @ s_corr @ u.T
    scale = float(np.sum(sv * np.diag(s_corr))) / var_src
    mat = np.zeros((2, 3), dtype=np.float64)
    mat[:, :2] = scale * rot
    mat[:, 2] = mu_d - scale * (rot @ mu_s)
    return mat.astype(np.float32)


def alignment_reprojection_error(
    src_pts: np.ndarray, dst_pts: np.ndarray, matrix: np.ndarray
) -> float:
    """Sai số tái chiếu trung bình (px): ``mean ||A(src) - dst||_2``.

    ``matrix`` là affine ``2x3`` (chấp nhận ``3x3`` — lấy 2 hàng đầu).
    """
    a = np.asarray(matrix, dtype=np.float64).reshape(-1, 3)[:2, :]
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape or src.shape[0] == 0:
        raise ValueError("alignment_reprojection_error: cặp điểm không khớp.")
    proj = src @ a[:, :2].T + a[:, 2]
    return float(np.mean(np.linalg.norm(proj - dst, axis=1)))


def _compute_gated_matrix(
    pts: np.ndarray,
    dst: np.ndarray,
    *,
    max_reproj_px: float = ALIGN_MAX_REPROJ_PX,
    prev_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ước lượng ma trận Umeyama + kiểm tra cổng tái chiếu bất biến theo boost."""
    src = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    dst_arr = np.asarray(dst, dtype=np.float32).reshape(-1, 2)
    best = umeyama_similarity(src, dst_arr)
    err = alignment_reprojection_error(src, dst_arr, best)
    # Cổng phải BẤT BIẾN theo boost: sai số đo trong không gian crop (dst) tỉ lệ
    # thuận với hệ số phóng template, nên quy về không gian template gốc 128
    # (chia cho tỉ lệ khoảng cách hai mắt dst / ARC128_DST). Đo thật 26 ảnh camera
    # (docs/reports/2026-12-05-round3): err crop-256 median 4,00 px (0/26 dưới 3 px)
    # trong khi err quy về 128 median 2,00 px (22/26 dưới 3 px) — cùng một gương
    # mặt, chỉ khác boost. Nếu không quy đổi, cổng 3 px trượt 100% khung thật.
    iod_dst = float(np.linalg.norm(dst_arr[0] - dst_arr[1])) if dst_arr.shape[0] > 1 else 0.0
    iod_ref = float(np.linalg.norm(ARC128_DST[0] - ARC128_DST[1]))
    iod_scale = iod_dst / iod_ref if iod_dst > 0.0 and iod_ref > 0.0 else 1.0
    err_norm = float(err) / iod_scale if iod_scale > 0.0 else float(err)
    meta: dict[str, Any] = {
        "alignment_error_px": round(float(err), 3),
        "alignment_error_norm_px": round(err_norm, 3),
        "alignment_iod_scale": round(float(iod_scale), 4),
    }
    if err_norm <= float(max_reproj_px):
        mat = best
        meta["alignment_fallback"] = False
        meta["alignment_used_prev"] = False
    elif prev_matrix is not None:
        mat = np.asarray(prev_matrix, dtype=np.float32).reshape(2, 3)
        meta["alignment_fallback"] = True
        meta["alignment_used_prev"] = True
    else:
        mat = best
        meta["alignment_fallback"] = True
        meta["alignment_used_prev"] = False
    return mat.astype(np.float32), meta


def align_face_gated(
    bgr: np.ndarray,
    pts: np.ndarray,
    dst: np.ndarray,
    size: int,
    *,
    max_reproj_px: float = ALIGN_MAX_REPROJ_PX,
    prev_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Căn chỉnh mặt Umeyama + cổng sai số tái chiếu (W1 12/2026).

    Luật fallback có kiểm soát:

    - ``err_norm <= max_reproj_px``: dùng ma trận Umeyama tốt nhất,
      ``alignment_fallback=False``.
    - ``err_norm > max_reproj_px`` và có ``prev_matrix``: tái dùng ma trận tốt trước
      đó, ``alignment_fallback=True`` (``alignment_used_prev=True``).
    - ``err_norm > max_reproj_px`` và không có ``prev_matrix``: vẫn đi tiếp với
      phương án tốt nhất (best-fit) và ``alignment_fallback=True``; sai số đo
      được luôn nằm trong meta dưới khoá ``alignment_error_px``.

    Trả ``(aligned, mat, meta)``; ``meta`` gồm ``alignment_error_px`` (đo trong
    không gian crop ``dst``), ``alignment_error_norm_px`` (đã quy về template gốc
    128 — **đây là giá trị dùng để xét cổng**), ``alignment_iod_scale`` (tỉ lệ
    khoảng cách hai mắt dst / ARC128_DST), ``alignment_fallback``,
    ``alignment_used_prev``. ``_align_face`` gốc giữ nguyên cho caller không chọn
    đường này.
    """
    mat, meta = _compute_gated_matrix(
        pts, dst, max_reproj_px=max_reproj_px, prev_matrix=prev_matrix
    )
    # W6 (18/12/2026): INTER_CUBIC giữ chi tiết tần số cao khi warp mắt/miệng
    # về lưới 256 của generator. Đo trên clip 720p: round-trip LINEAR+CUBIC chỉ
    # còn ~0,40-0,55 độ nét so với camera; đổi khâu align sang CUBIC nâng tỉ lệ
    # sau ghép 0,849 -> 0,969 (~1-2 ms/khung) và generator raw +20% Laplacian.
    aligned = cv2.warpAffine(
        bgr,
        mat,
        (int(size), int(size)),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, mat, meta


def _align_face(
    bgr: np.ndarray,
    pts: np.ndarray,
    dst: np.ndarray,
    size: int,
    *,
    matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Affine 5 điểm mốc → ảnh mặt căn chỉnh ``size×size`` + ma trận biến đổi.

    ``matrix`` (từ khoá tuỳ chọn, W1 12/2026): dùng ma trận cho sẵn (ví dụ từ
    ``align_face_gated``) thay vì ước lượng RANSAC — caller cũ không truyền thì
    hành vi giữ nguyên như trước.
    """
    src = np.asarray(pts, dtype=np.float32)
    if matrix is not None:
        mat = np.asarray(matrix, dtype=np.float32).reshape(2, 3)
    else:
        try:
            mat = umeyama_similarity(src, dst)
        except ValueError as exc:
            raise ValueError("Không ước lượng được affine 5 điểm mốc.") from exc
    aligned = cv2.warpAffine(
        bgr,
        mat,
        (size, size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, mat


def _generator_template(model: str, boost: int) -> np.ndarray:
    """Template căn chỉnh 5 mốc theo không gian crop của generator (×boost)."""
    if model == "facedancer":
        return ARC_DST * ((256.0 / 112.0) * float(int(boost)))
    if model == "hyperswap":
        return ARC128_DST * (2.0 * int(boost))
    return ARC128_DST * float(int(boost))


def seam_gradient_score(frame_bgr: np.ndarray, mask: np.ndarray) -> float:
    """Độ gián đoạn gradient tại biên mask (W1 12/2026) — càng thấp càng mượt.

    Đo trên ảnh xám Sobel 3×3: trung bình độ lớn gradient trên **vành biên**
    (giãn nở ellipse 5×5 của vùng mask trừ chính vùng đó) trừ trung bình gradient
    **bên trong** mask. Biên cứng (hard mask) cho bước nhảy gradient lớn → điểm
    cao; biên lông vũ (feather) → điểm thấp. Trả 0.0 khi mask rỗng/toàn ảnh.

    ``mask`` ở dạng [0, 1] (hoặc uint8 0/255), cùng kích thước ``frame_bgr``
    hoặc 2-D; ảnh 3 kênh mask lấy kênh đầu.
    """
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != frame_bgr.shape[:2]:
        raise ValueError("seam_gradient_score: mask phải cùng kích thước ảnh.")
    m = np.clip(m, 0.0, 1.0)
    inside = m > 0.5
    if not np.any(inside) or np.all(inside):
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    ring = (
        cv2.dilate(
            inside.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        > 0
    )
    ring &= ~inside
    if not np.any(ring):
        return 0.0
    return float(np.mean(gmag[ring]) - np.mean(gmag[inside]))


def seam_edge_gradient(
    frame_bgr: np.ndarray, mask: np.ndarray, *, width: int = 1
) -> float:
    """Gradient TẠI đường biên mask (dải contour hẹp), không phải hai dải kề biên.

    Ra đời từ phản biện advisor gpt-6.1-sol (`.tmp_gates/advisor_seam_oracle.md`,
    C2 FALSIFIED): `seam_boundary_jump` (ring − inner_band) cho **jump = 0** với một
    biên cứng dạng stripe 127 mức khi cả hai dải cùng chứa bước nhảy, và thưởng
    điểm âm khi inject texture cách biên 2 px. Trung bình hai dải **triệt tiêu**
    đúng tín hiệu gián đoạn cần đo.

    Hàm này lấy trung bình |Sobel| trên **contour** của vùng mask
    (dilate − erode, bề rộng ``width`` px mỗi phía): bước nhảy cứng tại biên nằm
    chính trong dải này nên không bị triệt tiêu; texture sâu trong mặt hay ngoài
    nền không nằm trong dải nên không lẫn vào.

    Mask rỗng / phủ toàn ảnh → 0.0. Cùng kích thước ảnh bắt buộc.
    """
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != frame_bgr.shape[:2]:
        raise ValueError("seam_edge_gradient: mask phải cùng kích thước ảnh.")
    m = np.clip(m, 0.0, 1.0)
    inside = m > 0.5
    if not np.any(inside) or np.all(inside):
        return 0.0
    k = max(1, int(width))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 2 * k + 1))
    u8 = inside.astype(np.uint8)
    contour = (cv2.dilate(u8, kernel) > 0) & ~(cv2.erode(u8, kernel) > 0)
    if not np.any(contour):
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gmag = np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    return round(float(gmag[contour].mean()), 4)


def _match_boundary_detail(
    swapped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    maskf: np.ndarray,
    strength: float,
    feather_sigma: float,
) -> np.ndarray:
    """Khớp texture ảnh đích CHỈ trong dải chuyển tiếp sát biên mask (phía trong).

    Phiên bản thích nghi năng lượng (ADR-037): đo tỷ lệ năng lượng cao-tần RMS
    giữa ``swapped_bgr`` và ``target_bgr`` trong dải biên. Nếu hai bên đã khớp
    (``0.88 <= ratio <= 1.15``) thì giữ nguyên (0.0 MAE biến dạng); chỉ bù
    high-pass khi mặt ghép mượt hơn nền (``ratio < 0.88``) hoặc giảm nhẹ cao-tần
    dư khi mặt ghép sắc/nhiễu hơn nền (``ratio > 1.15``).
    """
    if strength <= 0.0:
        return swapped_bgr
    m = np.asarray(maskf, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    inside = m > 0.5
    if not np.any(inside) or np.all(inside):
        return swapped_bgr
    k = 2 * math.ceil(max(1.0, float(feather_sigma))) + 1
    k = max(3, k | 1)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    band = inside & ~(cv2.erode(inside.astype(np.uint8), ellipse) > 0)
    if not np.any(band):
        return swapped_bgr
    tgt = target_bgr.astype(np.float32)
    out = swapped_bgr.astype(np.float32)
    sigma = max(1.0, float(feather_sigma))
    hp_tgt = tgt - cv2.GaussianBlur(tgt, (0, 0), sigma)
    hp_swp = out - cv2.GaussianBlur(out, (0, 0), sigma)
    e_tgt = float(np.sqrt(np.mean(hp_tgt[band] ** 2)))
    e_swp = float(np.sqrt(np.mean(hp_swp[band] ** 2)))
    ratio = e_swp / max(e_tgt, 1.0)
    if 0.88 <= ratio <= 1.15:
        return swapped_bgr
    w = float(strength) * m[band][:, None]
    if ratio < 0.88:
        gain = float(np.clip(1.0 - ratio, 0.25, 1.0))
        out[band] = out[band] + hp_tgt[band] * w * gain
    else:
        damp = float(np.clip(1.0 - 1.0 / ratio, 0.2, 0.8))
        out[band] = out[band] - hp_swp[band] * w * damp
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def seam_boundary_jump(
    frame_bgr: np.ndarray, mask: np.ndarray, *, band: int = 5
) -> dict[str, float | None]:
    """Bước nhảy gradient **qua biên mask** — thước đo seam không lẫn texture trong mặt.

    ``seam_gradient_score`` lấy vành biên trừ gradient **toàn bộ bên trong** mask,
    nên thay đổi texture trong mặt (micrograin, blur của generator) làm điểm seam
    đổi chiều dù biên không đổi. Đo thật 05/12/2026 (`.tmp_gates/seam_oracle_probe.log`):
    khung 720p idx0 có ``seam_rel_delta = -1.6028`` nhưng ``jump_delta = +0.891``
    và ``inside_delta = +1.509`` — "cải thiện" đến từ texture trong mặt tăng.

    Hàm này chỉ so hai dải **hẹp kề nhau** ở biên:
      - ``ring``: giãn nở ellipse ``band`` của vùng mask, trừ chính vùng mask.
      - ``inner_band``: vùng mask trừ phần co (erode) ellipse ``band``.
    ``jump = ring - inner_band``; blend liền mạch cho jump gần 0 và bám jump của
    ảnh gốc. Trả thêm ``inside`` (gradient toàn mặt) để chẩn đoán confound.

    Mask rỗng hoặc phủ toàn ảnh → các trường bằng 0.0 (không đo được biên).
    """
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != frame_bgr.shape[:2]:
        raise ValueError("seam_boundary_jump: mask phải cùng kích thước ảnh.")
    m = np.clip(m, 0.0, 1.0)
    inside = m > 0.5
    empty = {"ring": 0.0, "inner_band": 0.0, "jump": 0.0, "inside": 0.0}
    if not np.any(inside) or np.all(inside):
        return empty
    k = max(3, int(band) | 1)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    inside_u8 = inside.astype(np.uint8)
    ring = (cv2.dilate(inside_u8, ellipse) > 0) & ~inside
    inner_band = inside & ~(cv2.erode(inside_u8, ellipse) > 0)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gmag = np.hypot(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    ring_v = float(gmag[ring].mean()) if np.any(ring) else None
    inner_v = float(gmag[inner_band].mean()) if np.any(inner_band) else None
    return {
        "ring": None if ring_v is None else round(ring_v, 4),
        "inner_band": None if inner_v is None else round(inner_v, 4),
        "jump": (
            None
            if ring_v is None or inner_v is None
            else round(ring_v - inner_v, 4)
        ),
        "inside": round(float(gmag[inside].mean()), 4),
    }


def _warp_crop_roi_bounds(
    crop_h: int,
    crop_w: int,
    inv: np.ndarray,
    frame_shape: tuple[int, int],
    pad: int,
) -> tuple[int, int, int, int] | None:
    """Bounding box ``(x0, y0, x1, y1)`` trong ảnh gốc chứa crop sau ``warpAffine(inv)``."""
    h, w = frame_shape
    corners = np.array(
        [
            [0.0, 0.0],
            [float(crop_w - 1), 0.0],
            [float(crop_w - 1), float(crop_h - 1)],
            [0.0, float(crop_h - 1)],
        ],
        dtype=np.float64,
    )
    mapped = corners @ inv[:, :2].T + inv[:, 2]
    x0 = max(0, math.floor(float(mapped[:, 0].min())) - pad)
    y0 = max(0, math.floor(float(mapped[:, 1].min())) - pad)
    x1 = min(w, math.ceil(float(mapped[:, 0].max())) + pad + 1)
    y1 = min(h, math.ceil(float(mapped[:, 1].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _taper_laplacian_below_face(
    target_bgr: np.ndarray, blended_bgr: np.ndarray, maskf: np.ndarray, width: float
) -> np.ndarray:
    """Hoà màu phần spill của Laplacian pyramid từ dưới cằm xuống cổ.

    Port từ nhánh Codex (gpt-6.2-sol, worktree ``fix/swap-gate-quality-gpt``,
    05/12/2026) — Lead giữ nguyên hình dạng smoothstep và kiểm chứng độc lập.
    Pyramid blend loang màu mặt xuống dải ngay dưới biên mask; vùng đó thuộc
    cổ/nền nên phải trả dần về ảnh gốc. ``width`` tính theo pixel.

    - ``width <= 0`` hoặc mask không có hàng nào > 0.5: trả nguyên ``blended_bgr``.
    - Hàng cuối của mask chạm đáy ảnh: không có vùng cổ để taper → giữ nguyên.
    - Phần trên ``start`` giữ nguyên kết quả blend (không đụng mặt).
    """
    if width <= 0.0:
        return blended_bgr
    face_rows = np.flatnonzero(np.any(maskf > 0.5, axis=1))
    if not face_rows.size or face_rows[-1] == maskf.shape[0] - 1:
        return blended_bgr
    start = int(face_rows[-1]) + 1
    stop = min(maskf.shape[0], start + int(np.ceil(width)))
    if stop <= start:
        return blended_bgr
    t = np.minimum(np.arange(1, stop - start + 1, dtype=np.float32) / width, 1.0)
    target_weight = (t * t * (3.0 - 2.0 * t))[:, None, None]
    mixed = (
        blended_bgr[start:stop].astype(np.float32) * (1.0 - target_weight)
        + target_bgr[start:stop].astype(np.float32) * target_weight
    )
    out = blended_bgr.copy()
    out[start:stop] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    return out


def _seamless_mixed_clone(
    target_bgr: np.ndarray, warped_bgr: np.ndarray, maskf: np.ndarray
) -> np.ndarray:
    """``cv2.seamlessClone`` MIXED_CLONE — hoà gradient HAI phía tại đường biên.

    Mix-gradient (Pérez et al., SIGGRAPH 2003, chế độ MIXED_CLONE) giữ chi tiết
    viền của cả nền lẫn mặt ghép thay vì đè cứng — giảm "đường cắt" so với alpha
    cứng. Mask phải không chạm mép ảnh (ràng buộc của OpenCV) nên viền 3px bị
    xóa; mask rỗng/Poisson gãy thì quay về đường Laplacian hiện có.
    """
    h, w = target_bgr.shape[:2]
    m = np.asarray(maskf, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    bin_m = (np.clip(m, 0.0, 1.0) > 0.30).astype(np.uint8) * 255
    bin_m[:3, :] = 0
    bin_m[-3:, :] = 0
    bin_m[:, :3] = 0
    bin_m[:, -3:] = 0
    ys, xs = np.nonzero(bin_m)
    if ys.size < 16 or (
        ys.min() < 3 or xs.min() < 3 or ys.max() >= h - 3 or xs.max() >= w - 3
    ):
        return _laplacian_pyramid_blend(target_bgr, warped_bgr, maskf, levels=4)
    center = (round(float(xs.mean())), round(float(ys.mean())))
    try:
        return cv2.seamlessClone(warped_bgr, target_bgr, bin_m, center, cv2.MIXED_CLONE)
    except cv2.error:
        return _laplacian_pyramid_blend(target_bgr, warped_bgr, maskf, levels=4)


def _eye_exclusion_mask_512(
    cls: np.ndarray,
    crop_size: int,
    pts68_crop: np.ndarray | None = None,
    eye_centers_512: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Mặt nạ bool 512×512 loại trừ hoàn toàn hai mắt/mí mắt khỏi gọng kính.

    BiSeNet CelebAMask-HQ gán toàn bộ vùng kính+mắt vào lớp 6 (``eye_g``) và
    thường trả 0 pixel cho lớp 4/5 (``l_eye``/``r_eye``). Do đó bắt buộc phải
    kết hợp hình học 68 điểm 2DFAN-4 (hoặc tâm mắt căn chỉnh) để không bao giờ
    đè đồng tử/mí mắt của ảnh đích lên mắt người nguồn.
    """
    excl = (
        cv2.dilate(
            ((cls == 4) | (cls == 5)).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
        )
        > 0
    )
    geom = np.zeros((512, 512), dtype=np.uint8)
    scale = 512.0 / max(float(crop_size), 1.0)
    if (
        pts68_crop is not None
        and pts68_crop.shape[0] >= 68
        and np.isfinite(pts68_crop).all()
    ):
        pts512 = pts68_crop.astype(np.float32) * scale
        for sl in (slice(36, 42), slice(42, 48)):
            eye = pts512[sl]
            center = eye.mean(axis=0)
            ew = max(12.0, float(np.linalg.norm(eye[3] - eye[0])))
            eh = max(
                float(np.linalg.norm(eye[1] - eye[5])),
                float(np.linalg.norm(eye[2] - eye[4])),
                0.35 * ew,
            )
            ang = float(
                np.degrees(np.arctan2(eye[3, 1] - eye[0, 1], eye[3, 0] - eye[0, 0]))
            )
            cv2.ellipse(
                geom,
                (round(float(center[0])), round(float(center[1]))),
                (max(14, round(0.78 * ew)), max(11, round(0.95 * eh + 0.16 * ew))),
                ang,
                0,
                360,
                255,
                -1,
            )
    else:
        le, re = (
            eye_centers_512
            if eye_centers_512 is not None
            else (ARC128_DST[0] * 4.0, ARC128_DST[1] * 4.0)
        )
        le_a = np.asarray(le, dtype=np.float32)
        re_a = np.asarray(re, dtype=np.float32)
        ed = max(32.0, float(np.linalg.norm(re_a - le_a)))
        ang = float(np.degrees(np.arctan2(re_a[1] - le_a[1], re_a[0] - le_a[0])))
        for eye_c in (le_a, re_a):
            cv2.ellipse(
                geom,
                (round(float(eye_c[0])), round(float(eye_c[1]))),
                (max(16, round(0.28 * ed)), max(12, round(0.18 * ed))),
                ang,
                0,
                360,
                255,
                -1,
            )
    return excl | (geom > 0)


def _extract_glasses_rim_512(
    cls: np.ndarray,
    crop_bgr: np.ndarray,
    size: int,
    *,
    eye_excl: np.ndarray | None = None,
) -> np.ndarray | None:
    """Tách mặt nạ vành gọng kính (cả gọng tối & gọng sáng/kim loại), trừ hai mắt."""
    glasses_u8 = (cls == 6).astype(np.uint8) * 255
    if int(np.count_nonzero(glasses_u8)) < 400:
        return None
    excl = eye_excl if eye_excl is not None else _eye_exclusion_mask_512(cls, size)
    inner_thin = cv2.erode(
        glasses_u8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
    )
    border_rim = (glasses_u8 > 0) & (inner_thin == 0)
    inner_deep = cv2.erode(
        glasses_u8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)),
    )
    outer_band = (glasses_u8 > 0) & (inner_deep == 0)
    gray512 = cv2.cvtColor(
        cv2.resize(crop_bgr, (512, 512), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2GRAY,
    )
    bh = cv2.morphologyEx(
        gray512,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
    )
    dark_frame = outer_band & ((gray512 < 115) | (bh > 18))
    rim = ((border_rim | dark_frame) & (~excl)).astype(np.uint8) * 255
    rim = cv2.morphologyEx(rim, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    rim = cv2.morphologyEx(rim, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    rim = cv2.dilate(rim, np.ones((3, 3), np.uint8))
    rim[excl] = 0
    frac = float(np.mean(rim > 0))
    if frac < 0.001 or frac > 0.16:
        return None
    rim_f = rim.astype(np.float32) / 255.0
    if size != 512:
        rim_f = cv2.resize(rim_f, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.clip(rim_f, 0.0, 1.0).astype(np.float32)


def _parse_bisenet_layer(
    crop_bgr: np.ndarray,
    size: int,
    *,
    pts68_crop: np.ndarray | None = None,
    eye_centers_512: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None] | None:
    """Chạy BiSeNet 19-lớp trên crop BGR → ``(face_bi, pure_skin, lens, rim)``."""
    try:
        cls = predict_bisenet_classes(crop_bgr)
    except Exception:
        logging.getLogger(__name__).debug("bisenet mask bỏ qua", exc_info=True)
        return None
    face_bi = np.isin(cls, _BISENET_FACE_CLASSES).astype(np.float32)
    skin_bi = (cls == 1).astype(np.float32)
    eye_excl = _eye_exclusion_mask_512(
        cls, size, pts68_crop=pts68_crop, eye_centers_512=eye_centers_512
    )
    lens_bi = ((cls == 6).astype(np.uint8) & (~eye_excl)).astype(np.float32)
    rim_mask = _extract_glasses_rim_512(cls, crop_bgr, size, eye_excl=eye_excl)
    if size != 512:
        face_bi = cv2.resize(face_bi, (size, size), interpolation=cv2.INTER_LINEAR)
        skin_bi = cv2.resize(skin_bi, (size, size), interpolation=cv2.INTER_NEAREST)
        lens_bi = cv2.resize(lens_bi, (size, size), interpolation=cv2.INTER_LINEAR)
    skin_ero = (
        cv2.erode(
            (skin_bi > 0.5).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        > 0
    )
    pure_skin = skin_ero if int(np.count_nonzero(skin_ero)) >= 128 else None
    lens_mask = (
        np.clip(lens_bi, 0.0, 1.0).astype(np.float32)
        if float(np.max(lens_bi)) > 0.02
        else None
    )
    return np.clip(face_bi, 0.0, 1.0), pure_skin, lens_mask, rim_mask


def _parse_xseg_layer(crop_bgr: np.ndarray, size: int) -> np.ndarray | None:
    """Chạy XSeg tách che khuất gọng kính/tóc mái → ``x_sharp`` [0, 1] hoặc ``None``."""
    try:
        sess = _xseg_session()
        c256 = cv2.resize(crop_bgr, (256, 256), interpolation=cv2.INTER_LINEAR)[
            :, :, ::-1
        ]
        inp_x = np.ascontiguousarray((c256.astype(np.float32) / 255.0)[None])
        inp_name = sess.get_inputs()[0].name
        x_out = np.asarray(sess.run(None, {inp_name: inp_x})[0])[0, :, :, 0]
        x_mask = np.clip(x_out, 0.0, 1.0).astype(np.float32)
        if size != 256:
            x_mask = cv2.resize(x_mask, (size, size), interpolation=cv2.INTER_LINEAR)
        return np.clip((x_mask - 0.32) / 0.48, 0.0, 1.0).astype(np.float32)
    except Exception:
        logging.getLogger(__name__).debug("xseg mask bỏ qua", exc_info=True)
        return None


def _clear_glasses_region_mask(
    crop_bgr: np.ndarray,
    lens_mask: np.ndarray | None,
    rim_mask: np.ndarray | None,
) -> np.ndarray | None:
    """Trả mask vùng kính + mắt [0, 1] nếu là kính trong (không phải kính râm tối).

    XSeg coi cả tròng kính trong suốt lẫn mắt sau kính là vật che khuất (=0),
    làm mất đổi mắt và tạo halo quanh gọng khi blend Laplacian. Với kính trong
    (luma vùng tròng >= 45), ta phục hồi vùng tròng + mắt vào mặt nạ ghép và
    nhường việc giữ gọng kính sắc nét cho ``rim_mask`` sau khi blend.
    """
    if lens_mask is None or rim_mask is None:
        return None
    lens_sel = (lens_mask > 0.15) & (rim_mask <= 0.15)
    if not np.any(lens_sel):
        return None
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray[lens_sel].mean()) < 45.0:
        return None
    size = int(crop_bgr.shape[0])
    seed = ((lens_mask > 0.05) | (rim_mask > 0.05)).astype(np.uint8) * 255
    k = max(5, (size // 20) | 1)
    closed = cv2.morphologyEx(
        seed,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    # Bao lồi từng cụm (mỗi bên mắt kính) để lấp kín hoàn toàn tròng + mắt
    # ngay cả khi viền trên của gọng mảnh bị hở vài pixel.
    num_labels, labels = cv2.connectedComponents(closed)
    filled = np.zeros((size, size), dtype=np.uint8)
    for lbl in range(1, num_labels):
        ys, xs = np.where(labels == lbl)
        if ys.size < 16:
            continue
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.fillConvexPoly(filled, cv2.convexHull(pts), 255)
    if not np.any(filled):
        return None
    filled = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return (filled.astype(np.float32) / 255.0).clip(0.0, 1.0)


def _parse_crop_semantics(
    crop_bgr: np.ndarray,
    pts68_crop: np.ndarray | None = None,
    *,
    eye_centers_512: tuple[np.ndarray, np.ndarray] | None = None,
    use_xseg: bool = True,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Phân đoạn BiSeNet 19-lớp + XSeg + viền hàm → (sem, pure_skin, lens, rim)."""
    has_bi = bisenet_available()
    has_xs = bool(use_xseg) and xseg_available()
    if not has_bi and not has_xs and pts68_crop is None:
        return None, None, None, None
    size = int(crop_bgr.shape[0])
    mask = np.ones((size, size), dtype=np.float32)
    pure_skin: np.ndarray | None = None
    lens_mask: np.ndarray | None = None
    rim_mask: np.ndarray | None = None

    if has_bi:
        bi_out = _parse_bisenet_layer(
            crop_bgr,
            size,
            pts68_crop=pts68_crop,
            eye_centers_512=eye_centers_512,
        )
        if bi_out is not None:
            face_bi, pure_skin, lens_mask, rim_mask = bi_out
            mask *= face_bi

    if has_xs:
        x_sharp = _parse_xseg_layer(crop_bgr, size)
        if x_sharp is not None:
            clear_glasses = _clear_glasses_region_mask(crop_bgr, lens_mask, rim_mask)
            if clear_glasses is not None:
                x_sharp = np.maximum(x_sharp, clear_glasses)
            mask *= x_sharp
            if pure_skin is not None:
                ps_clean = pure_skin & (x_sharp > 0.6)
                pure_skin = ps_clean if int(np.count_nonzero(ps_clean)) >= 128 else None

    if pts68_crop is not None:
        jaw_mask = _jaw_forehead_mask(size, pts68_crop)
        if jaw_mask is not None:
            mask *= jaw_mask

    mask = cv2.GaussianBlur(mask, (0, 0), max(1.5, size * 0.015))
    mask[:2, :] = 0.0
    mask[-2:, :] = 0.0
    mask[:, :2] = 0.0
    mask[:, -2:] = 0.0
    return np.clip(mask, 0.0, 1.0).astype(np.float32), pure_skin, lens_mask, rim_mask


def _semantic_occlusion_mask(
    crop_bgr: np.ndarray,
    pts68_crop: np.ndarray | None = None,
) -> np.ndarray | None:
    """Tạo mask ngữ nghĩa từ BiSeNet 19-lớp, XSeg occlusion và viền hàm 68 điểm."""
    return _parse_crop_semantics(crop_bgr, pts68_crop=pts68_crop)[0]


def _run_inswapper(
    swap_session: Any, embedding: np.ndarray, tile_bgr: np.ndarray
) -> np.ndarray:
    """Chạy inswapper trên MỘT tile 128×128 (BGR → RGB → BGR)."""
    rgb = tile_bgr[:, :, ::-1].astype(np.float32) / 255.0
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    input_names = {i.name for i in swap_session.get_inputs()}
    feed = {"target": chw}
    if "source" in input_names:
        feed["source"] = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    face = np.asarray(swap_session.run(None, feed)[0])
    if face.ndim == 4:
        face = face[0]
    if face.shape[0] == 3:
        face = face.transpose(1, 2, 0)
    face_rgb = (np.clip(face, 0.0, 1.0) * 255.0).astype(np.uint8)
    return face_rgb[:, :, ::-1].copy()


def _embedding_from_aligned(aligned_112: np.ndarray) -> np.ndarray:
    arc = _arcface_session()
    blob = cv2.dnn.blobFromImage(
        aligned_112,
        1.0 / 127.5,
        (112, 112),
        (127.5, 127.5),
        swapRB=True,
        crop=False,
    )
    input_name = arc.get_inputs()[0].name
    emb = arc.run(None, {input_name: blob})[0]
    return np.asarray(emb, dtype=np.float32).reshape(1, -1)


def _run_hyperswap(
    session: Any, embedding: np.ndarray, crop_bgr: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """Chạy hyperswap_1a_256 trên crop 256×256 RGB → (BGR uint8 thô, mask model).

    Trả về ảnh mặt ghép CHƯA composite lên nền để bước paste-back áp mask một
    lần duy nhất (tránh lỗi bình phương mask làm co vùng má/trán/cằm).
    """
    crop_rgb = crop_bgr[:, :, ::-1].astype(np.float32)
    inp = (crop_rgb / 255.0 - 0.5) / 0.5
    chw = np.ascontiguousarray(inp.transpose(2, 0, 1)[None])
    input_names = {i.name for i in session.get_inputs()}
    feed = {"target": chw}
    if "source" in input_names:
        feed["source"] = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    outputs = session.run(None, feed)
    out = np.asarray(outputs[0])
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] == 3:
        out = out.transpose(1, 2, 0)
    face_rgb = (np.clip(out * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    face_bgr = face_rgb[:, :, ::-1].copy()
    mask = None
    if len(outputs) > 1:
        mask_arr = np.asarray(outputs[1])
        if mask_arr.ndim == 4:
            mask_arr = mask_arr[0]
        if mask_arr.shape[0] == 1:
            mask_arr = mask_arr[0]
        mask = np.clip(mask_arr, 0.0, 1.0).astype(np.float32)
    return face_bgr, mask


def _embedding_from_aligned_facedancer(aligned_112_bgr: np.ndarray) -> np.ndarray:
    """Trích embedding 512-D cho FaceDancer bằng ArcFace-Res50 (NHWC RGB [0, 1])."""
    sess = _facedancer_arcface_session()
    rgb = aligned_112_bgr[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.ascontiguousarray(rgb[None])
    in_name = sess.get_inputs()[0].name
    emb = np.asarray(sess.run(None, {in_name: blob})[0], dtype=np.float32)
    return emb.reshape(1, -1)


def _run_facedancer(
    sess: Any, embedding: np.ndarray, aligned_256_bgr: np.ndarray
) -> np.ndarray:
    """Suy luận FaceDancer_config_c_HQ (NHWC RGB [-1, 1] → BGR uint8 256×256)."""
    rgb = (aligned_256_bgr[:, :, ::-1].astype(np.float32) - 127.5) / 127.5
    blob = np.ascontiguousarray(rgb[None])
    emb = np.ascontiguousarray(embedding.astype(np.float32).reshape(1, -1))
    inputs = sess.get_inputs()
    out = np.asarray(
        sess.run(None, {inputs[0].name: blob, inputs[1].name: emb})[0],
        dtype=np.float32,
    )
    if out.ndim == 4:
        out = out[0]
    face_rgb = (np.clip((out + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    return face_rgb[:, :, ::-1].copy()


@dataclass(frozen=True)
class VideoColorConfig:
    """Opt in only on the sequential video engine, never on live previews."""

    hyperswap_2x_lut: bool = False

    def use_lut(self, model: str, boost: int) -> bool:
        return self.hyperswap_2x_lut and model == "hyperswap" and boost == 2


class NeuralFaceSwapper:
    """Bọc session ONNX: chuẩn bị embedding nguồn MỘT lần, swap từng khung.

    ``model='auto'``: ưu tiên **hyperswap_1a_256** (256px) nếu đã tải, nếu
    không dùng inswapper_128. ``model='inswapper'`` ép dùng bản 128 cũ.
    """

    video_color = VideoColorConfig()

    def __init__(self, model: str = "auto", *, load_arcface: bool = True) -> None:
        if model == "auto":
            model = "hyperswap" if hyperswap_available() else "inswapper"
        if model not in {"inswapper", "hyperswap", "facedancer"}:
            raise ValueError(f"model không hỗ trợ: {model!r}")
        issue = neural_swap_error(model)
        if issue is not None:
            raise ValueError(
                f"model neural swap chưa sẵn sàng ({issue}) — chạy "
                "scripts/download_neural_swap.py"
            )
        self.model = model
        if model == "facedancer":
            if load_arcface:
                _facedancer_arcface_session()
            _facedancer_session()
        else:
            if load_arcface:
                _arcface_session()
            if model == "hyperswap":
                _hyper_session()
            else:
                _inswapper_session()

    def source_identity(self, source_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the generator embedding and alignment points without parsing accessories."""
        det = detect_primary_face_details(source_bgr)
        if det is None:
            raise ValueError("Không phát hiện được mặt trên ảnh nguồn.")
        _bbox, _conf, pts = det
        aligned, _mat = _align_face(source_bgr, pts, ARC_DST, 112)
        if self.model == "facedancer":
            embedding = _embedding_from_aligned_facedancer(aligned)
        else:
            embedding = _embedding_from_aligned(aligned)
            if self.model == "hyperswap":
                embedding = embedding / (np.linalg.norm(embedding) + 1e-9)
            else:
                emap = _load_emap()
                if emap is not None:
                    # Reference InsightFace inswapper.py: latent = normed_embedding;
                    # latent = latent @ emap; latent /= ||latent||. Bước normalize
                    # SAU emap là bắt buộc — thiếu nó latent có norm ≠ 1, lệch
                    # phân phối huấn luyện của generator và làm giảm danh tính
                    # theo cách phụ thuộc donor (plan 261210, phase 2).
                    latent = embedding.reshape(1, -1).astype(np.float32)
                    latent = latent / (np.linalg.norm(latent) + 1e-9)
                    latent = latent @ emap
                    embedding = latent / (np.linalg.norm(latent) + 1e-9)
                else:
                    # Fail-closed: inswapper với raw L2 embedding cho mặt rác
                    # (cos_src ≈ 0, đo 04/12) — không bao giờ fallback im lặng.
                    raise ValueError(
                        "inswapper thiếu emap — không dùng raw L2 embedding "
                        "(neural_swap_error lẽ ra phải chặn từ constructor)"
                    )
        return embedding, pts

    def prepare_source(
        self, source_bgr: np.ndarray, *, neutralize_donor: bool = False
    ) -> dict[str, Any]:
        neutral_meta: dict[str, Any] = {"neutralized": False}
        if neutralize_donor:
            from imageguard.evaluation.expression_sync import (
                neutralize_donor_mouth_liveportrait,
            )

            source_bgr, neutral_meta = neutralize_donor_mouth_liveportrait(source_bgr)
        embedding, pts = self.source_identity(source_bgr)
        src_crop, _ = _align_face(source_bgr, pts, ARC128_DST * 2.0, 256)
        source_wears_glasses = False
        if bisenet_available():
            try:
                src_cls = predict_bisenet_classes(src_crop)
                source_wears_glasses = float(np.mean(src_cls == 6)) >= 0.015
            except Exception:  # noqa: BLE001 - kiểm tra kính nguồn là tùy chọn
                source_wears_glasses = False
        return {
            "embedding": embedding,
            "source_wears_glasses": source_wears_glasses,
            "source_crop_256": src_crop,
            "donor_neutralization": neutral_meta,
        }

    @staticmethod
    def _prepare_landmarks(
        target_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        raw5: np.ndarray,
        prev_landmarks: np.ndarray | None,
        landmark_filter: OneEuroLandmarkFilter | None,
    ) -> tuple[np.ndarray, np.ndarray | None, bool]:
        pts_arr, pts68 = refine_landmarks_68(target_bgr, bbox, raw5)
        if landmark_filter is not None:
            return landmark_filter.filter(pts_arr), pts68, False
        if prev_landmarks is not None:
            prev = np.asarray(prev_landmarks, dtype=np.float32)
            if prev.shape == pts_arr.shape:
                jump = float(np.mean(np.linalg.norm(pts_arr - prev, axis=1)))
                if jump > 0.30 * max(bbox[2], bbox[3]):
                    return prev, pts68, True
                return 0.65 * pts_arr + 0.35 * prev, pts68, False
        return pts_arr, pts68, False

    def _run_generator(
        self,
        target_bgr: np.ndarray,
        pts_arr: np.ndarray,
        embedding: np.ndarray,
        boost: int,
        *,
        align_matrix: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
        is_hyper = self.model == "hyperswap"
        is_fd = self.model == "facedancer"
        size = (256 if (is_hyper or is_fd) else 128) * boost
        dst_tpl = _generator_template(self.model, boost)
        aligned, mat = _align_face(
            target_bgr, pts_arr, dst_tpl, size, matrix=align_matrix
        )

        if is_hyper:
            sess = _hyper_session()

            def _infer(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
                return _run_hyperswap(sess, embedding, tile)

        elif is_fd:
            sess = _facedancer_session()

            def _infer(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
                return _run_facedancer(sess, embedding, tile), None

        else:
            sess = _inswapper_session()

            def _infer(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
                return _run_inswapper(sess, embedding, tile), None

        if boost == 1:
            face_bgr, model_mask = _infer(aligned)
            return face_bgr, aligned, mat, model_mask, size

        # Strided sub-pixel tiling theo chuẩn FaceFusion pixel-boost.
        face_bgr = np.zeros((size, size, 3), np.uint8)
        mask_buf = np.zeros((size, size), np.float32) if is_hyper else None
        saw_mask = False
        for ty in range(boost):
            for tx in range(boost):
                sub = aligned[ty::boost, tx::boost]
                sub_bgr, sub_mask = _infer(sub)
                face_bgr[ty::boost, tx::boost] = sub_bgr
                if mask_buf is not None and sub_mask is not None:
                    mask_buf[ty::boost, tx::boost] = sub_mask
                    saw_mask = True
        return face_bgr, aligned, mat, (mask_buf if saw_mask else None), size

    @staticmethod
    def _apply_tps_alignment(
        face_bgr: np.ndarray,
        model_mask: np.ndarray | None,
        pts68: np.ndarray | None,
        mat: np.ndarray,
        size: int,
        nonrigid_align: bool,
        jaw_alpha: float = 0.92,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
        if pts68 is None:
            return face_bgr, model_mask, None, False
        ones = np.ones((pts68.shape[0], 1), dtype=np.float32)
        pts68_crop = (np.hstack([pts68, ones]) @ mat.T).astype(np.float32)
        if not nonrigid_align:
            return face_bgr, model_mask, pts68_crop, False

        pts68_gen = _landmarks_68_in_crop(face_bgr)
        if pts68_gen is None:
            return face_bgr, model_mask, pts68_crop, False
        drift = float(np.mean(np.linalg.norm(pts68_crop - pts68_gen, axis=1)))
        if drift > 0.14 * float(size):
            return face_bgr, model_mask, pts68_crop, False

        alpha_pts = np.full((68, 1), 0.85, dtype=np.float32)
        # jaw_alpha điều khiển mức kéo jaw landmark về phía target. Đo thật 12/2026:
        # 0.92 làm GIẢM cos_src 0.042-0.113 so với không kéo; xem docs/research và ADR.
        alpha_pts[0:17] = float(jaw_alpha)
        alpha_pts[17:27] = 0.88
        alpha_pts[27:36] = 0.55
        dst68 = pts68_gen + alpha_pts * (pts68_crop - pts68_gen)
        warped_face = _tps_warp_crop(face_bgr, pts68_gen, dst68, grid_step=8, reg=18.0)
        warped_mask = (
            _tps_warp_crop(model_mask, pts68_gen, dst68, grid_step=8, reg=18.0)
            if model_mask is not None
            else None
        )
        return warped_face, warped_mask, pts68_crop, True

    @staticmethod
    def _build_crop_blend_mask(
        aligned: np.ndarray,
        pts68_crop: np.ndarray | None,
        model_mask: np.ndarray | None,
        size: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        bool,
    ]:
        sem_mask, pure_skin, lens_mask, rim_mask = _parse_crop_semantics(
            aligned, pts68_crop=pts68_crop
        )
        if sem_mask is not None:
            maskf = sem_mask
        elif model_mask is not None:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            dilated = cv2.dilate(model_mask, kernel)
            maskf = np.maximum(model_mask, dilated * 0.85)
        else:
            mask_u8 = np.zeros((size, size), np.uint8)
            cv2.ellipse(
                mask_u8,
                (size // 2, round(size * 0.51)),
                (round(size * 0.47), round(size * 0.55)),
                0,
                0,
                360,
                255,
                -1,
            )
            maskf = mask_u8.astype(np.float32) / 255.0

        maskf[:2, :] = 0.0
        maskf[-2:, :] = 0.0
        maskf[:, :2] = 0.0
        maskf[:, -2:] = 0.0
        return maskf, pure_skin, lens_mask, rim_mask, sem_mask is not None

    def _finish_swap_composite(
        self,
        target_bgr: np.ndarray,
        aligned: np.ndarray,
        face_bgr: np.ndarray,
        mat: np.ndarray,
        bbox: tuple[int, int, int, int],
        pts_arr: np.ndarray,
        maskf_crop: np.ndarray,
        pure_skin: np.ndarray | None,
        lens_mask: np.ndarray | None,
        rim_mask: np.ndarray | None,
        boost: int,
        *,
        local_shading: bool,
        detail_transfer: float,
        enhance: bool,
        micrograin: bool,
        preserve_glasses: bool,
        enhance_blend: float = 0.45,
        blend_mode: str = "laplacian",
        source_crop: np.ndarray | None = None,
        face_detail: float = 0.0,
        feather_scale: float = 0.02,
        color_alpha_override: float | None = None,
        target_lab_stats: np.ndarray | None = None,
        neck_taper: float = 0.0,
        boundary_detail: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        mask_u8 = (maskf_crop > 0.25).astype(np.uint8) * 255
        has_mask = bool(np.any(mask_u8 > 0))
        need_target_lab = bool(local_shading) or (
            has_mask and _validated_target_stats(target_lab_stats) is None
        )
        aligned_lab = (
            cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
            if need_target_lab
            else None
        )
        if has_mask:
            color_alpha = 0.72 if self.model == "hyperswap" else 0.78
            if color_alpha_override is not None:
                color_alpha = float(color_alpha_override)
            face_bgr = _match_pure_skin_lab(
                face_bgr,
                aligned,
                pure_skin,
                mask_u8,
                alpha=color_alpha,
                target_stats=target_lab_stats,
                target_lab=aligned_lab,
                use_lut=self.video_color.use_lut(self.model, boost),
            )

        if self.model != "hyperswap" and detail_transfer > 0.0:
            blur = cv2.GaussianBlur(aligned, (0, 0), 2.0 * boost)
            detail = aligned.astype(np.float32) - blur.astype(np.float32)
            face_bgr = np.clip(
                face_bgr.astype(np.float32) + detail * detail_transfer,
                0,
                255,
            ).astype(np.uint8)

        # Kiến trúc 12/2026: transfer kết cấu TẦN SỐ CAO của DONOR (râu, tóc mai,
        # nốt da) vào vùng mặt ghép, nhân theo mask để không tràn ra biên.
        # inswapper chỉ chuyển đặc trưng trong mặt nên donor râu rậm bị mất ->
        # cos_src thấp ở donor đó; bù high-pass donor khôi phục nhận dạng bề mặt.
        if face_detail > 0.0 and source_crop is not None:
            src = cv2.resize(
                source_crop, (face_bgr.shape[1], face_bgr.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            sblur = cv2.GaussianBlur(src, (0, 0), 2.0 * boost)
            sdetail = src.astype(np.float32) - sblur.astype(np.float32)
            w = maskf_crop[:, :, None] if maskf_crop.ndim == 2 else maskf_crop
            face_bgr = np.clip(
                face_bgr.astype(np.float32) + sdetail * face_detail * w,
                0,
                255,
            ).astype(np.uint8)

        if local_shading:
            face_bgr = _match_local_shading(
                face_bgr, aligned, maskf_crop, strength=0.82, target_lab=aligned_lab
            )
        face_bgr = _restore_eyeglass_glare(face_bgr, aligned, lens_mask)

        inv = cv2.invertAffineTransform(mat)
        h, w = target_bgr.shape[:2]
        feather_sigma = max(2.5, feather_scale * float(min(bbox[2], bbox[3])))
        roi_pad = max(
            32,
            math.ceil(4.5 * feather_sigma + max(0.0, float(neck_taper)) * feather_sigma) + 8,
        )
        crop_h, crop_w = maskf_crop.shape[:2]
        bounds = _warp_crop_roi_bounds(crop_h, crop_w, inv, (h, w), roi_pad)
        if bounds is None:
            return target_bgr.copy(), np.zeros((h, w), dtype=np.float32), False, False
        x0, y0, x1, y1 = bounds

        rw, rh = x1 - x0, y1 - y0
        inv_roi = inv.copy()
        inv_roi[0, 2] -= float(x0)
        inv_roi[1, 2] -= float(y0)
        roi_target = target_bgr[y0:y1, x0:x1]
        warped_roi = cv2.warpAffine(
            face_bgr,
            inv_roi,
            (rw, rh),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask_roi = cv2.warpAffine(maskf_crop, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR)
        mask_roi = cv2.GaussianBlur(mask_roi, (0, 0), feather_sigma)
        if blend_mode == "seamless":
            blended_roi = _seamless_mixed_clone(roi_target, warped_roi, mask_roi)
        elif blend_mode == "laplacian":
            blended_roi = _laplacian_pyramid_blend(roi_target, warped_roi, mask_roi, levels=4)
            if neck_taper > 0.0:
                # Lead port (Codex 05/12): dập spill màu xuống cổ, opt-in.
                blended_roi = _taper_laplacian_below_face(
                    roi_target, blended_roi, mask_roi, width=neck_taper * feather_sigma
                )
        else:
            raise ValueError(f"blend_mode không hỗ trợ: {blend_mode!r}")

        if boundary_detail > 0.0:
            # ADR-033: khớp texture ảnh đích CHỈ ở dải feather sát biên (phía trong),
            # không đụng lõi mặt (identity) và không đụng nền ngoài mask.
            blended_roi = _match_boundary_detail(
                blended_roi, roi_target, mask_roi, boundary_detail, feather_sigma
            )

        swapped = target_bgr.copy()
        swapped[y0:y1, x0:x1] = blended_roi
        enhanced = False
        if enhance:
            swapped, enhanced = enhance_face(
                swapped,
                pts_arr,
                blend=float(enhance_blend),
                target_ref_bgr=target_bgr,
            )

        # Khôi phục vi nhiễu cảm biến & gọng kính SAU GFPGAN để bộ làm nét không
        # xóa hạt cảm biến của webcam và không làm nhòe gọng kính gốc.
        roi_final = swapped[y0:y1, x0:x1]
        if micrograin:
            roi_final = _transfer_sensor_micrograin(
                roi_final, roi_target, mask_roi, strength=0.55
            )
        glasses_preserved = False
        if preserve_glasses and rim_mask is not None:
            warped_rim = cv2.warpAffine(rim_mask, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR)
            soft_rim = np.clip(cv2.GaussianBlur(warped_rim, (0, 0), 0.9), 0.0, 1.0)[
                :, :, None
            ]
            if float(np.max(soft_rim)) > 0.05:
                roi_final = np.clip(
                    np.rint(
                        roi_final.astype(np.float32) * (1.0 - soft_rim)
                        + roi_target.astype(np.float32) * soft_rim
                    ),
                    0,
                    255,
                ).astype(np.uint8)
                glasses_preserved = True
        swapped[y0:y1, x0:x1] = roi_final
        maskf = np.zeros((h, w), dtype=np.float32)
        maskf[y0:y1, x0:x1] = mask_roi
        return swapped, maskf, enhanced, glasses_preserved

    def swap(
        self,
        target_bgr: np.ndarray,
        source: dict[str, Any],
        *,
        boost: int = 1,
        prev_landmarks: np.ndarray | None = None,
        landmark_filter: OneEuroLandmarkFilter | None = None,
        local_shading: bool = True,
        detail_transfer: float = 0.0,
        face_detail: float = 0.0,
        feather_scale: float = 0.02,
        color_alpha_override: float | None = None,
        target_lab_stats: np.ndarray | None = None,
        enhance: bool = False,
        enhance_blend: float = 0.45,
        nonrigid_align: bool = True,
        tps_jaw_alpha: float = 0.92,
        micrograin: bool = True,
        preserve_glasses: bool = True,
        alignment_gate: bool = False,
        prev_matrix: np.ndarray | None = None,
        blend_mode: str = "laplacian",
        neck_taper: float = 0.0,
        boundary_detail: float = 0.0,
        sync_expression: bool = False,
        mar_gate: float = 0.08,
        face_detection: FaceDetection | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Swap toàn bộ khuôn mặt vào khung đích với 68-pt TPS & đa băng tần.

        Từ khoá mới (W1 12/2026) — mặc định tắt, caller cũ không đổi hành vi:

        - ``alignment_gate``: đo sai số tái chiếu Umeyama trên template
          ``ARC128_DST``; vượt ``ALIGN_MAX_REPROJ_PX`` (3 px) thì fallback có
          kiểm soát — tái dùng ``prev_matrix`` nếu được cung cấp, ngược lại vẫn
          đi với best-fit; meta thêm ``alignment_error_px`` / ``alignment_fallback``.
        - ``blend_mode``: ``"laplacian"`` (mặc định, giữ đường hiện có) hoặc
          ``"seamless"`` (``cv2.seamlessClone`` MIXED_CLONE).
        """
        if blend_mode not in {"laplacian", "seamless"}:
            raise ValueError(f"blend_mode không hỗ trợ: {blend_mode!r}")
        det = face_detection if face_detection is not None else detect_primary_face_details(target_bgr)
        if det is None:
            raise ValueError("Không phát hiện được mặt trên ảnh đích.")
        bbox, _conf, pts = det
        raw5 = np.asarray(pts, dtype=np.float32)
        pts_arr, pts68, held = self._prepare_landmarks(
            target_bgr, bbox, raw5, prev_landmarks, landmark_filter
        )
        boost = max(1, min(int(boost), 4))
        dst_tpl = _generator_template(self.model, boost)
        align_meta: dict[str, Any] = {}
        align_matrix: np.ndarray | None = None
        if alignment_gate:
            align_matrix, align_meta = _compute_gated_matrix(
                pts_arr,
                dst_tpl,
                max_reproj_px=ALIGN_MAX_REPROJ_PX,
                prev_matrix=prev_matrix,
            )
            align_meta["alignment_matrix"] = align_matrix.tolist()
        face_bgr, aligned, mat, model_mask, size = self._run_generator(
            target_bgr, pts_arr, source["embedding"], boost, align_matrix=align_matrix
        )
        face_bgr, model_mask, pts68_crop, nonrigid_used = self._apply_tps_alignment(
            face_bgr, model_mask, pts68, mat, size, nonrigid_align, jaw_alpha=tps_jaw_alpha
        )
        expr_sync_meta: dict[str, Any] = {"applied": False}
        if sync_expression and pts68_crop is not None:
            from imageguard.evaluation.expression_sync import (
                sync_mouth_expression_gated,
            )

            face_bgr, expr_sync_meta = sync_mouth_expression_gated(
                face_bgr, aligned, pts68_crop, mar_thresh=float(mar_gate)
            )
        maskf_crop, pure_skin, lens_mask, rim_mask, sem_used = (
            self._build_crop_blend_mask(aligned, pts68_crop, model_mask, size)
        )
        apply_rim = bool(preserve_glasses) and not bool(
            source.get("source_wears_glasses")
        )
        swapped, maskf, enhanced, glasses_preserved = self._finish_swap_composite(
            target_bgr,
            aligned,
            face_bgr,
            mat,
            bbox,
            pts_arr,
            maskf_crop,
            pure_skin,
            lens_mask,
            rim_mask,
            boost,
            local_shading=local_shading,
            detail_transfer=detail_transfer,
            enhance=enhance,
            enhance_blend=enhance_blend,
            micrograin=micrograin,
            preserve_glasses=apply_rim,
            blend_mode=blend_mode,
            source_crop=source.get("source_crop_256"),
            face_detail=face_detail,
            feather_scale=feather_scale,
            color_alpha_override=color_alpha_override,
            target_lab_stats=target_lab_stats,
            neck_taper=neck_taper,
            boundary_detail=boundary_detail,
        )
        meta = {
            "engine": (
                f"{self.model}_256+arcface_w600k"
                if self.model == "hyperswap"
                else "inswapper_128+arcface_w600k"
            ),
            "boost": boost,
            "target_bbox": [int(v) for v in bbox],
            "mask_area_frac": round(float(np.mean(maskf > 0.02)), 6),
            "semantic_mask": sem_used,
            "landmarks_68_used": pts68 is not None,
            "nonrigid_tps_used": nonrigid_used,
            "micrograin": bool(micrograin),
            "local_shading": local_shading,
            "glasses_rim_preserved": glasses_preserved,
            "landmarks": pts_arr.tolist(),
            "landmark_held": held,
            "enhanced": enhanced,
            "blend_mode": blend_mode,
            "expression_sync": expr_sync_meta,
            **align_meta,
        }
        return swapped, meta

    def swap_realtime(
        self,
        target_bgr: np.ndarray,
        source: dict[str, Any],
        *,
        boost: int = 1,
        landmark_filter: OneEuroLandmarkFilter | None = None,
        quality: str = "balanced",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Chế độ REALTIME: mặt gắn theo camera mượt, chấp nhận giảm bước chậm.

        Đo profile 03/12 (720p, CPU): một lần ``swap`` đầy đủ ~1,5 s, trong đó
        ~630 ms đi vào BiSeNet + XSeg + 2DFAN-4 (phân vùng thay đổi rất chậm
        giữa các frame) và TPS. Chế độ này tắt/cACHED các bước đó:

        - ``fast``: bỏ 2DFAN/TPS/XSeg/BiSeNet, chỉ YuNet + generator + shading.
        - ``balanced`` (mặc định): giữ BiSeNet (mask ngữ nghĩa) nhưng bỏ TPS,
          2DFAN lặp và micrograin.

        Kết quả mặt vẫn bám đúng vị trí (cùng generator, cùng shading) nhưng
        nhịp cập nhật nhanh hơn nhiều — xem ``verify_realtime_speed.py``.
        """
        if quality not in {"fast", "balanced"}:
            raise ValueError(f"quality realtime không hỗ trợ: {quality!r}")
        use_sem = quality == "balanced"
        det = detect_primary_face_details(target_bgr)
        if det is None:
            raise ValueError("Không phát hiện được mặt trên ảnh đích.")
        bbox, _conf, pts = det
        raw5 = np.asarray(pts, dtype=np.float32)
        if landmark_filter is not None:
            pts_arr = landmark_filter.filter(raw5)
        else:
            pts_arr = raw5
        boost = max(1, min(int(boost), 2))
        face_bgr, aligned, mat, model_mask, size = self._run_generator(
            target_bgr, pts_arr, source["embedding"], boost
        )
        if use_sem:
            maskf_crop, pure_skin, lens_mask, rim_mask, sem_used = (
                self._build_crop_blend_mask(aligned, None, model_mask, size)
            )
        else:
            maskf_crop = model_mask
            pure_skin = lens_mask = rim_mask = None
            sem_used = False
            if maskf_crop is None:
                mask_u8 = np.zeros((size, size), np.uint8)
                cv2.ellipse(
                    mask_u8,
                    (size // 2, round(size * 0.51)),
                    (round(size * 0.47), round(size * 0.55)),
                    0,
                    0,
                    360,
                    255,
                    -1,
                )
                maskf_crop = mask_u8.astype(np.float32) / 255.0
        swapped, maskf, _enh, _gl = self._finish_swap_composite(
            target_bgr,
            aligned,
            face_bgr,
            mat,
            bbox,
            pts_arr,
            maskf_crop,
            pure_skin,
            lens_mask,
            rim_mask,
            boost,
            local_shading=True,
            detail_transfer=0.0,
            enhance=False,
            micrograin=False,
            preserve_glasses=False,
        )
        return swapped, {
            "engine": self.model,
            "realtime_quality": quality,
            "boost": boost,
            "target_bbox": [int(v) for v in bbox],
            "mask_area_frac": round(float(np.mean(maskf > 0.02)), 6),
            "semantic_mask": sem_used,
            "landmarks": pts_arr.tolist(),
            "landmark_held": False,
            "enhanced": False,
        }


def sha256_of(path: Path) -> str:
    """Helper cho script tải (delegate sang face_detect để một nguồn sự thật)."""
    return sha256_file(path)
