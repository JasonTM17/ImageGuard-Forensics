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

import contextlib
import ctypes
import logging
import os
import re
import sys
import sysconfig
import threading
from pathlib import Path
from typing import Any

import numpy as np

from imageguard.core.paths import model_root

_LOGGER = logging.getLogger(__name__)
_CUDA_DLLS_PRELOADED = False
_DLL_DIR_HANDLES: list[Any] = []
_GPU_IO_PROVIDERS = frozenset({"CUDAExecutionProvider", "TensorrtExecutionProvider"})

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


def _cuda_sm() -> int | None:
    """Compute capability of CUDA ordinal zero, the swap session's device."""
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
        return None
    if driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device):
        return None
    return 10 * major.value + minor.value if major.value > 0 else None


def _trt_runtime_identity() -> tuple[int, str, int] | None:
    """Read the native inference library version, not the Python wrapper's version."""
    import onnxruntime as ort

    try:
        sm = _cuda_sm()
        version = ort.__version__
        if not sm or not re.fullmatch(r"[a-zA-Z0-9.+_-]{1,48}", version):
            return None
        library = ctypes.CDLL("nvinfer_10.dll" if sys.platform == "win32" else "libnvinfer.so.10")
        trt = library.getInferLibVersion()
        return (sm, version, trt) if trt > 0 else None
    except (OSError, AttributeError):
        return None


def tensorrt_model_cache_dir(model: Path) -> Path | None:
    from imageguard.forensics.ml.face_detect import cached_sha256_file

    identity = _trt_runtime_identity()
    if identity is None:
        return None
    sm, ort, trt = identity
    try:
        digest = cached_sha256_file(model)[:16]
        path = tensorrt_cache_dir() / f"{digest}_sm{sm}_ort{ort}_trt{trt}"
        if path.is_symlink() or path.is_junction():
            return None
        path.mkdir(exist_ok=True)
        return path
    except OSError:
        return None


def _tensorrt_provider_entry(model: Path | None = None) -> tuple[str, dict[str, Any]]:
    # Keep the previous generic provider contract for non-swap callers.
    cache_dir = tensorrt_cache_dir() if model is None else tensorrt_model_cache_dir(model)
    opts: dict[str, Any] = {
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": cache_dir is not None,
        "trt_timing_cache_enable": cache_dir is not None,
        "trt_builder_optimization_level": 3,
    }
    if cache_dir is not None:
        opts["trt_engine_cache_path"] = str(cache_dir)
        opts["trt_timing_cache_path"] = str(cache_dir)
    return "TensorrtExecutionProvider", opts


def provider_name(entry: str | tuple[str, dict[str, Any]]) -> str:
    """Lấy tên Execution Provider chuẩn từ entry dạng ``str`` hoặc ``(name, opts)``."""
    return entry[0] if isinstance(entry, tuple) else entry


def _site_package_roots() -> list[Path]:
    roots: list[Path] = []
    with contextlib.suppress(Exception):
        roots.append(Path(sysconfig.get_paths()["purelib"]))
    with contextlib.suppress(Exception):
        roots.append(Path(sys.prefix) / "Lib" / "site-packages")
    return roots


def ort_dll_search_dirs() -> list[str]:
    """Thư mục DLL CUDA/cuDNN/TensorRT: env, neural_swap, ``nvidia/*/bin``, ``tensorrt_libs``.

    Chỉ dò filesystem (không ``import tensorrt``), nên môi trường chưa cài
    TensorRT vẫn chạy bình thường và trả về các thư mục hiện có.
    """
    out: list[str] = []
    seen: set[str] = set()

    def _add(cand: Any) -> None:
        try:
            path = Path(cand)
        except TypeError:
            return
        try:
            if not path.is_dir():
                return
            resolved = str(path)
        except OSError:
            return
        key = os.path.normcase(resolved)
        if key not in seen:
            seen.add(key)
            out.append(resolved)

    for part in os.environ.get("IMAGEGUARD_CUDA_DLL_DIRS", "").split(os.pathsep):
        if part:
            _add(part)
    with contextlib.suppress(Exception):
        from imageguard.evaluation.neural_swap import _cuda_dll_dirs

        for d in _cuda_dll_dirs():
            _add(d)
    for root in _site_package_roots():
        _add(root / "tensorrt_libs")
        _add(root / "tensorrt_libs" / "bin")
        _add(root / "torch" / "lib")
        nvidia_root = root / "nvidia"
        with contextlib.suppress(OSError):
            if nvidia_root.is_dir():
                for pkg_dir in sorted(nvidia_root.iterdir()):
                    if pkg_dir.is_dir():
                        _add(pkg_dir / "bin")
    return out


def _ensure_cuda_dlls_preloaded(ort_mod: Any) -> None:
    global _CUDA_DLLS_PRELOADED
    if _CUDA_DLLS_PRELOADED:
        return
    try:
        dll_dirs = ort_dll_search_dirs()
        if dll_dirs:
            cur_path = os.environ.get("PATH", "")
            cur_parts = {p.lower() for p in cur_path.split(os.pathsep) if p}
            add_parts = [d for d in dll_dirs if d.lower() not in cur_parts]
            if add_parts:
                os.environ["PATH"] = os.pathsep.join(add_parts) + (
                    os.pathsep + cur_path if cur_path else ""
                )
            add_dll = getattr(os, "add_dll_directory", None)
            if callable(add_dll):
                for d in dll_dirs:
                    try:
                        handle = add_dll(d)
                    except (OSError, AttributeError):
                        continue
                    if handle is not None:
                        _DLL_DIR_HANDLES.append(handle)
        preload = getattr(ort_mod, "preload_dlls", None)
        if callable(preload):
            try:
                preload()
            except Exception:
                _LOGGER.debug("ort.preload_dlls() skipped; continuing safely", exc_info=True)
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


class OrtGpuIoRunner:
    """Reusable ``IOBinding`` runner cho session CUDA/TensorRT, fallback ``session.run``.

    - Tái sử dụng một ``IOBinding``, host input buffers, và output binding để
      tránh cấp phát/bind lại mỗi khung.
    - Tự tắt IOBinding và chạy ``session.run`` khi provider không phải
      CUDA/TensorRT, khi API ``io_binding`` không có, hoặc khi bất kỳ lời gọi
      IOBinding nào raise. Không bao giờ làm caller phải bọc try/except.
    - Không import ``tensorrt``; thuần ONNX Runtime Python API.
    """

    def __init__(self, session: Any, *, device_id: int = 0, fixed_graph: bool = False) -> None:
        self._session = session
        self._device_id = int(device_id)
        # A captured CUDA graph retains the addresses used on its first run.
        # Only the owner can recover by replacing the entire session.
        self._fixed_graph = fixed_graph
        self._binding: Any = None
        # One binding owns mutable device buffers. A second invocation must
        # not overwrite them before the first frame finishes downloading.
        self._io_lock = threading.Lock()
        self._device_inputs: dict[str, Any] = {}
        self._device_outputs: dict[str, Any] = {}
        self._device_signature: tuple[Any, ...] | None = None
        self._disabled = not self._session_supports_iobinding(session)
        self._output_names: list[str] | None = None
        self._input_buffers: dict[str, np.ndarray] = {}
        self._last_used_iobinding = False
        self._last_error = ""
        self._fallback_count = 0

    @staticmethod
    def _session_supports_iobinding(session: Any) -> bool:
        try:
            get_providers = getattr(session, "get_providers", None)
            if not callable(get_providers):
                return False
            providers = list(get_providers())
            if not providers or str(providers[0]) not in _GPU_IO_PROVIDERS:
                return False
            if not callable(getattr(session, "io_binding", None)):
                return False
            return callable(getattr(session, "run_with_iobinding", None))
        except Exception:  # noqa: BLE001 - bad session metadata means fallback
            return False

    @property
    def iobinding_enabled(self) -> bool:
        """False khi đã chuyển hẳn sang ``session.run``."""
        return not self._disabled

    @property
    def last_used_iobinding(self) -> bool:
        """Lần chạy gần nhất có thực sự dùng IOBinding hay không."""
        return self._last_used_iobinding

    @property
    def last_error(self) -> str:
        """Lỗi IOBinding đầu tiên khiến runner fallback (rỗng nếu chưa lỗi)."""
        return self._last_error

    @property
    def fallback_count(self) -> int:
        return self._fallback_count

    def _default_output_names(self) -> list[str]:
        if self._output_names is None:
            outputs = list(self._session.get_outputs())
            names: list[str] = []
            for item in outputs:
                name = getattr(item, "name", None)
                if not isinstance(name, str) or not name:
                    raise RuntimeError("ONNX session output thiếu tên")
                names.append(name)
            if not names:
                raise RuntimeError("ONNX session không có output")
            self._output_names = names
        return list(self._output_names)

    def _input_buffer(self, name: str, value: Any) -> np.ndarray:
        arr = np.asarray(value)
        if arr.dtype == object:
            raise TypeError(f"Input {name!r} có dtype object không hỗ trợ IOBinding")
        buf = self._input_buffers.get(name)
        if buf is not None and buf.shape == arr.shape and buf.dtype == arr.dtype:
            np.copyto(buf, arr, casting="unsafe")
            return buf
        owned = np.array(arr, copy=True, order="C")
        self._input_buffers[name] = owned
        return owned

    def _ensure_binding(self) -> Any:
        if self._binding is None:
            binding = self._session.io_binding()
            if binding is None:
                raise RuntimeError("session.io_binding() trả về None")
            self._binding = binding
        return self._binding

    def _bind_fixed_tensors(
        self, binding: Any, feed: dict[str, np.ndarray], names: list[str],
    ) -> bool:
        """Keep device addresses for a single static graph signature."""
        if not (
            callable(getattr(binding, "bind_ortvalue_input", None))
            and callable(getattr(binding, "bind_ortvalue_output", None))
            and callable(getattr(binding, "copy_outputs_to_cpu", None))
        ):
            return False
        inputs = {name: np.asarray(val) for name, val in feed.items()}
        if not inputs or any(a.dtype.kind not in "fiu" or not a.size for a in inputs.values()):
            return False
        signature = (tuple((k, a.shape, a.dtype) for k, a in inputs.items()), tuple(names))
        if signature != self._device_signature:
            if self._fixed_graph and self._device_signature is not None:
                raise RuntimeError("CUDA graph input or output signature changed")
            specs = {out.name: out for out in self._session.get_outputs()}
            types = {
                "tensor(float)": np.float32,
                "tensor(float16)": np.float16,
                "tensor(uint8)": np.uint8,
            }
            for name in names:
                spec = specs.get(name)
                shape = getattr(spec, "shape", None)
                if (
                    not shape or getattr(spec, "type", None) not in types
                    or not all(isinstance(d, int) and d > 0 for d in shape)
                ):
                    # Dynamic output sizes (e.g. detector proposals) belong
                    # to ORT. Never reuse a size inferred from a prior frame.
                    return False
            from onnxruntime import OrtValue

            binding.clear_binding_inputs()
            binding.clear_binding_outputs()
            self._device_inputs.clear()
            self._device_outputs.clear()
            for name, arr in inputs.items():
                value = OrtValue.ortvalue_from_shape_and_type(arr.shape, arr.dtype.type, "cuda", self._device_id)
                binding.bind_ortvalue_input(name, value)
                self._device_inputs[name] = value
            for name in names:
                spec = specs[name]
                value = OrtValue.ortvalue_from_shape_and_type(
                    spec.shape, types[spec.type], "cuda", self._device_id,
                )
                binding.bind_ortvalue_output(name, value)
                self._device_outputs[name] = value
            self._device_signature = signature
        for name, arr in inputs.items():
            self._device_inputs[name].update_inplace(
                arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
            )
        return True

    def _run_with_iobinding(
        self, feed: dict[str, np.ndarray], output_names: list[str] | None,
    ) -> list[Any]:
        binding = self._ensure_binding()
        names = list(output_names) if output_names is not None else self._default_output_names()
        if self._bind_fixed_tensors(binding, feed, names):
            self._session.run_with_iobinding(binding)
            return list(binding.copy_outputs_to_cpu())
        if self._fixed_graph:
            raise RuntimeError("CUDA graph requires fixed device buffers")
        self._device_signature = None
        self._device_inputs.clear()
        self._device_outputs.clear()
        for method_name in ("clear_binding_inputs", "clear_binding_outputs"):
            method = getattr(binding, method_name, None)
            if callable(method):
                method()
        for name, value in feed.items():
            buf = self._input_buffer(str(name), value)
            binding.bind_cpu_input(str(name), buf)
        for out_name in names:
            try:
                binding.bind_output(str(out_name), device_type="cuda", device_id=self._device_id)
            except TypeError:
                binding.bind_output(str(out_name))
        self._session.run_with_iobinding(binding)
        copy_outputs = getattr(binding, "copy_outputs_to_cpu", None)
        if callable(copy_outputs):
            # A real ORT binding returns the owned NumPy results here.
            # Calling get_outputs().numpy() too downloads the frame twice.
            copied = copy_outputs()
            if copied is not None:
                return list(copied)
        else:
            synchronize = getattr(binding, "synchronize_outputs", None)
            if callable(synchronize):
                synchronize()
        raw_outputs = binding.get_outputs()
        results: list[Any] = []
        for item in raw_outputs:
            if hasattr(item, "numpy"):
                value = item.numpy()
                if isinstance(value, np.ndarray):
                    results.append(np.array(value, copy=True))
                else:
                    results.append(value)
            else:
                results.append(item)
        return results

    def _reset_binding(self) -> None:
        self._binding = None
        self._device_signature = None
        self._device_inputs.clear()
        self._device_outputs.clear()
        self._input_buffers.clear()

    def run(
        self,
        feed: dict[str, np.ndarray],
        output_names: list[str] | None = None,
    ) -> list[Any]:
        """Use ordinary run only for sessions without captured device addresses."""
        with self._io_lock:
            if self._fixed_graph and self._disabled:
                raise RuntimeError("Fixed CUDA graph binding unavailable")
            if not self._disabled:
                try:
                    results = self._run_with_iobinding(feed, output_names)
                except Exception as exc:
                    self._disabled = True
                    self._last_used_iobinding = False
                    if self._fixed_graph:
                        raise
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._fallback_count += 1
                    self._reset_binding()
                else:
                    self._last_used_iobinding = True
                    return results
            self._last_used_iobinding = False
        return list(self._session.run(output_names, feed))

    def close(self) -> None:
        with self._io_lock:
            self._reset_binding()
            self._disabled = True
            self._last_used_iobinding = False
