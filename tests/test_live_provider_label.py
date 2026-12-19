"""W6 (12/2026): provider_label — nhãn EP thật cho HUD live + cảnh báo CPU.

Đo webcam 18/12/2026 (data/live_benchmark/pose-gate-camera-test): cùng
HyperSwap-1c, CPU gen p50 461–655 ms vs CUDA p50 35–61 ms; texture cũ 7 khung
vs 1–2 khung; pose delta p95 ~21° vs ~4°. Mode "auto" fallback CPU chỉ ghi log
nên nhãn HUD là tín hiệu duy nhất người dùng thấy.
"""

from __future__ import annotations

from imageguard.evaluation.neural_swap import provider_label


def test_provider_label_cuda() -> None:
    providers = {
        "arcface": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "hyperswap": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    }
    assert provider_label(providers, "hyperswap") == "CUDA"


def test_provider_label_cpu_is_loud_signal() -> None:
    providers = {
        "arcface": ["CPUExecutionProvider"],
        "hyperswap": ["CPUExecutionProvider"],
    }
    assert provider_label(providers, "hyperswap") == "CPU"


def test_provider_label_tensorrt_and_dml() -> None:
    assert provider_label({"hyperswap": ["TensorrtExecutionProvider", "CPUExecutionProvider"]}, "hyperswap") == "TensorRT"
    assert provider_label({"inswapper": ["DmlExecutionProvider"]}, "inswapper") == "DirectML"
    assert provider_label({"facedancer": ["CoreMLExecutionProvider"]}, "facedancer") == "CoreML"


def test_provider_label_engine_key_fallback() -> None:
    # Engine inswapper nhưng dict chỉ có key hyperswap → fallback key.
    providers = {"hyperswap": ["CUDAExecutionProvider"]}
    assert provider_label(providers, "inswapper") == "CUDA"


def test_provider_label_no_data_no_guess() -> None:
    assert provider_label(None, "hyperswap") == ""
    assert provider_label({}, "hyperswap") == ""
    assert provider_label({"hyperswap": []}, "hyperswap") == ""
    assert provider_label("khong-phai-dict", "hyperswap") == ""
    assert provider_label({"hyperswap": "chuoi-khong-phai-list"}, "hyperswap") == ""


def test_provider_label_unknown_passthrough() -> None:
    assert provider_label({"hyperswap": ["SomeFutureEP"]}, "hyperswap") == "SomeFutureEP"
