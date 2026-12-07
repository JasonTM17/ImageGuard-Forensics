"""Tiện ích khởi tạo ONNX Runtime dùng chung cho các detector deepfake ML.

Tự động ưu tiên ``CUDAExecutionProvider`` khi môi trường có ``onnxruntime-gpu``
+ thư viện CUDA/cuDNN 12/9 (nạp DLL an toàn trước khi tạo session), và luôn
thoái lui sạch sang ``CPUExecutionProvider`` đơn luồng/đa luồng xác định trên
môi trường CPU-only (``.venv`` mặc định). Có thể ép chạy CPU bằng biến môi
trường ``IMAGEGUARD_ML_PROVIDER=cpu`` (hoặc biến riêng từng detector).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)
_CUDA_DLLS_PRELOADED = False


def intra_op_threads() -> int:
    """Số luồng intra-op cân bằng trên CPU (tránh quá tải khi chạy nền UI)."""
    return max(1, min(8, (os.cpu_count() or 1) // 2))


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


def preferred_ort_providers(*, env_var: str = "IMAGEGUARD_ML_PROVIDER") -> list[str]:
    """Danh sách provider ưu tiên (CUDA → CPU nếu khả dụng và không bị ép CPU)."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    forced = (
        os.environ.get(env_var, "").strip().lower()
        or os.environ.get("IMAGEGUARD_ML_PROVIDER", "").strip().lower()
    )
    if forced != "cpu" and "CUDAExecutionProvider" in avail:
        _ensure_cuda_dlls_preloaded(ort)
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_onnx_session(
    model_path: str | Path,
    *,
    env_var: str = "IMAGEGUARD_ML_PROVIDER",
) -> Any:
    """Tạo ``onnxruntime.InferenceSession`` thống nhất, tự động tăng tốc CUDA nếu có."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = intra_op_threads()
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=preferred_ort_providers(env_var=env_var),
    )
