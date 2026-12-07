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


def test_invalid_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "tensorrt")
    with pytest.raises(ValueError):
        ns._session_providers()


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