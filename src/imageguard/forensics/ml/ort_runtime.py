"""Tiện ích khởi tạo ONNX Runtime dùng chung cho các detector ML và pipeline GPU.

Hỗ trợ đa Execution Provider theo thứ tự ưu tiên phần cứng:
- ``auto`` (mặc định): ``CUDAExecutionProvider`` → ``DmlExecutionProvider``
  (DirectML cho GPU AMD/Intel/NVIDIA trên Windows không cài CUDA) →
  ``CoreMLExecutionProvider`` (macOS Apple Silicon) → ``CPUExecutionProvider``.
- Chọn tường minh qua biến môi trường ``IMAGEGUARD_ML_PROVIDER`` (hoặc biến
  riêng từng detector): ``cpu``, ``cuda``, ``dml`` / ``directml``,
  ``tensorrt`` / ``trt`` (bật FP16 + bộ nhớ đệm engine trên đĩa), ``coreml``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from imageguard.core.paths import model_root

_LOGGER = logging.getLogger(__name__)
_CUDA_DLLS_PRELOADED = False

VALID_PROVIDERS = frozenset(
    {"auto", "cpu", "cuda", "dml", "directml", "tensorrt", "trt", "coreml"}
)


def intra_op_threads() -> int:
    """Số luồng intra-op cân bằng trên CPU (tránh quá tải khi chạy nền UI)."""
    override = os.environ.get("IMAGEGUARD_ORT_INTRA_THREADS", "").strip()
    if override:
        try:
            value = int(override)
        except ValueError:
            value = 0
        if value > 0:
            return max(1, min(32, value))
    return max(1, min(8, (os.cpu_count() or 1) // 2))


def tensorrt_cache_dir() -> Path:
    """Thư mục cache engine TensorRT cục bộ (không commit)."""
    cache_dir = model_root() / ".cache" / "trt_engines"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _tensorrt_provider_entry() -> tuple[str, dict[str, Any]]:
    return (
        "TensorrtExecutionProvider",
        {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(tensorrt_cache_dir()),
        },
    )


def provider_name(entry: str | tuple[str, dict[str, Any]]) -> str:
    """Lấy tên Execution Provider chuẩn từ entry dạng ``str`` hoặc ``(name, opts)``."""
    return entry[0] if isinstance(entry, tuple) else entry


def _ensure_cuda_dlls_preloaded(ort_mod: Any) -> None:
    global _CUDA_DLLS_PRELOADED
    if _CUDA_DLLS_PRELOADED:
        return
    try:
        from imageguard.evaluation.neural_swap import _cuda_dll_dirs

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
                except (OSError, AttributeError):
                    continue
        if hasattr(ort_mod, "preload_dlls"):
            ort_mod.preload_dlls()
        _CUDA_DLLS_PRELOADED = True
    except Exception:
        _LOGGER.debug("ORT CUDA DLL preload skipped; falling back safely", exc_info=True)


def _cuda_provider_entry() -> tuple[str, dict[str, Any]]:
    # HEURISTIC tránh cuDNN exhaustive autotune gây khựng 20-60s khi gặp kích thước ảnh mới.
    return ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})


def preferred_ort_providers(
    *,
    env_var: str = "IMAGEGUARD_ML_PROVIDER",
    strict: bool = False,
) -> list[Any]:
    """Danh sách provider ưu tiên hỗ trợ TensorRT FP16 / CUDA / DirectML / CoreML / CPU."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    forced = (
        os.environ.get(env_var, "").strip().lower()
        or os.environ.get("IMAGEGUARD_ML_PROVIDER", "").strip().lower()
        or "auto"
    )
    if forced not in VALID_PROVIDERS:
        if strict:
            raise ValueError(
                f"{env_var} phải thuộc {sorted(VALID_PROVIDERS)}, nhận {forced!r}"
            )
        forced = "auto"

    if forced == "cpu":
        return ["CPUExecutionProvider"]

    if forced in {"tensorrt", "trt"}:
        if "TensorrtExecutionProvider" in avail:
            _ensure_cuda_dlls_preloaded(ort)
            chain: list[Any] = [_tensorrt_provider_entry()]
            if "CUDAExecutionProvider" in avail:
                chain.append("CUDAExecutionProvider")
            chain.append("CPUExecutionProvider")
            return chain
        if strict:
            raise RuntimeError(
                "TensorrtExecutionProvider không có trong bản onnxruntime đang cài"
            )

    if forced == "cuda":
        if "CUDAExecutionProvider" in avail:
            _ensure_cuda_dlls_preloaded(ort)
            return [_cuda_provider_entry(), "CPUExecutionProvider"]
        if strict:
            raise RuntimeError(
                "CUDAExecutionProvider không có trong bản onnxruntime đang cài"
            )

    if forced in {"dml", "directml"}:
        if "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        if strict:
            raise RuntimeError(
                "DmlExecutionProvider (DirectML) không có trong bản onnxruntime đang cài"
            )

    if forced == "coreml":
        if "CoreMLExecutionProvider" in avail:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        if strict:
            raise RuntimeError(
                "CoreMLExecutionProvider không có trong bản onnxruntime đang cài"
            )

    # Chế độ auto (hoặc non-strict fallback): CUDA → DirectML → CoreML → CPU
    if "CUDAExecutionProvider" in avail:
        _ensure_cuda_dlls_preloaded(ort)
        return [_cuda_provider_entry(), "CPUExecutionProvider"]
    if "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    if "CoreMLExecutionProvider" in avail:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_onnx_session(
    model_path: str | Path,
    *,
    env_var: str = "IMAGEGUARD_ML_PROVIDER",
    strict: bool = False,
) -> Any:
    """Tạo ``onnxruntime.InferenceSession`` thống nhất với tối ưu graph và đa EP."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = intra_op_threads()
    options.inter_op_num_threads = 1
    if os.environ.get("IMAGEGUARD_ORT_COMPACT", "").strip().lower() in {"1", "on", "true", "yes"}:
        # Worker kiểm tra ngắn hạn: tắt arena/mem-pattern để giảm đỉnh RSS.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    providers = preferred_ort_providers(env_var=env_var, strict=strict)
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers,
    )
    if strict:
        expected = provider_name(providers[0])
        if session.get_providers()[0] != expected:
            raise RuntimeError(
                f"Provider yêu cầu {expected!r} không đăng ký được; "
                f"thực tế {session.get_providers()!r}"
            )
    return session
