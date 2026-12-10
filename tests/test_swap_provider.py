"""Kiểm thử đường provider swap (ADR-032) — bắt lỗi thiếu import ở nhánh CUDA.

Regression cho NameError `sys` trong `_cuda_dll_dirs` (bench_cuda.log 21:04):
nhánh cuda phải gọi được `_cuda_dll_dirs()` không lỗi, và fail-closed khi
CUDA EP không có, không tự hạ xuống CPU.
"""

from __future__ import annotations

import pytest

from imageguard.evaluation import neural_swap as ns


def test_cuda_dll_dirs_callable_without_nameerror() -> None:
    dirs = ns._cuda_dll_dirs()
    assert isinstance(dirs, list)
    assert all(isinstance(d, str) for d in dirs)


def test_default_provider_is_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ns.SWAP_PROVIDER_ENV, raising=False)
    assert ns._session_providers() == ["CPUExecutionProvider"]


@pytest.mark.parametrize("provider", ["CUDAExecutionProvider", "TensorrtExecutionProvider"])
def test_gpu_swap_session_limits_cpu_contention(provider: str) -> None:
    options = ns._ort_options(provider)
    assert options.intra_op_num_threads == 2
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert ns._ort_options("CPUExecutionProvider").intra_op_num_threads == 0


def test_invalid_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "invalid_ep")
    with pytest.raises(ValueError):
        ns._session_providers()


def test_directml_and_tensorrt_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    from imageguard.forensics.ml.ort_runtime import (
        preferred_ort_providers,
        provider_name,
    )

    # Fail-closed khi thiếu DirectML
    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "dml")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError):
        ns._session_providers()

    # Chọn DirectML khi sẵn có (Windows AMD/Intel GPU)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert ns._session_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setenv("IMAGEGUARD_ML_PROVIDER", "auto")
    assert preferred_ort_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]

    # TensorRT FP16 với engine cache
    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "tensorrt")
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )
    monkeypatch.setattr(ort, "preload_dlls", lambda: None, raising=False)
    trt_providers = ns._session_providers()
    assert provider_name(trt_providers[0]) == "TensorrtExecutionProvider"
    assert trt_providers[0][1]["trt_fp16_enable"] is True
    assert trt_providers[0][1]["trt_engine_cache_enable"] is True

    # Auto mode chọn CUDA trước DirectML/CPU
    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "auto")
    assert ns._session_providers()[0] == "CUDAExecutionProvider"


def test_cuda_unavailable_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "cuda")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError):
        ns._session_providers()


def test_cuda_available_requests_cuda_first(monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "cuda")
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    monkeypatch.setattr(ort, "preload_dlls", lambda: None, raising=False)
    providers = ns._session_providers()
    assert providers[0] == "CUDAExecutionProvider"
