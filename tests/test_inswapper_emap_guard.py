"""Guard emap cho inswapper (04/12) — chặn lỗi im lặng cho mặt rác.

Trên môi trường GPU thiếu gói ``onnx``, ``_load_emap`` trả ``None`` và
``prepare_source`` lặng lẽ dùng L2-normalize thay cho latent ``emb @ emap``.
inswapper BẮT BUỘC nhận latent qua emap, nên kết quả là mặt không giống nguồn
(đo: cos_src 0,003 và −0,005). ``neural_swap_error("inswapper")`` giờ phải báo
lý do thay vì trả ``None``.
"""

from __future__ import annotations

import numpy as np

from imageguard.evaluation import neural_swap as ns
from imageguard.evaluation.neural_swap import NeuralFaceSwapper


def _mock_arcface(monkeypatch, tmp_path) -> None:
    arc = tmp_path / "w600k_r50.onnx"
    arc.write_bytes(b"a" * 64)
    monkeypatch.setattr(ns, "ARCFACE_PATH", arc)
    monkeypatch.setattr(ns, "ARCFACE_MIN_BYTES", 1)


def test_inswapper_unavailable_without_emap(monkeypatch, tmp_path) -> None:
    """Thiếu emap → neural_swap_error('inswapper') phải trả lý do, không phải None."""
    _mock_arcface(monkeypatch, tmp_path)
    fake = tmp_path / "inswapper_128.onnx"
    fake.write_bytes(b"x" * (101 * 1024 * 1024))  # vượt sàn 100 MB
    monkeypatch.setattr(ns, "INSWAPPER_PATH", fake)
    monkeypatch.setattr(ns, "INSWAPPER_FUSION_PATH", tmp_path / "nope.onnx")
    monkeypatch.setattr(ns, "_load_emap", lambda: None)
    issue = ns.neural_swap_error("inswapper")
    assert issue is not None
    assert "emap" in issue


def test_inswapper_ok_with_emap(monkeypatch, tmp_path) -> None:
    _mock_arcface(monkeypatch, tmp_path)
    fake = tmp_path / "inswapper_128.onnx"
    fake.write_bytes(b"x" * (101 * 1024 * 1024))
    monkeypatch.setattr(ns, "INSWAPPER_PATH", fake)
    monkeypatch.setattr(ns, "INSWAPPER_FUSION_PATH", tmp_path / "nope.onnx")
    monkeypatch.setattr(ns, "_load_emap", lambda: np.eye(512, dtype=np.float32))
    assert ns.neural_swap_error("inswapper") is None


def test_hyperswap_does_not_need_emap(monkeypatch, tmp_path) -> None:
    """HyperSwap nhận embedding L2 — không phụ thuộc emap, không bị guard chặn."""
    _mock_arcface(monkeypatch, tmp_path)
    monkeypatch.setattr(ns, "_load_emap", lambda: None)
    monkeypatch.setattr(ns, "hyperswap_available", lambda: True)
    assert ns.neural_swap_error("hyperswap") is None


def test_prepare_source_uses_emap_when_present(monkeypatch) -> None:
    """Có emap: latent = normalize(normalize(emb) @ emap) theo reference InsightFace.

    Reference ``inswapper.py``: ``latent = normed_embedding @ emap`` rồi
    ``latent /= ||latent||`` — latent cuối có norm ≈ 1. Bản cũ thiếu bước
    normalize sau emap (latent norm ≠ 1, lệch phân phối huấn luyện — plan 261210).
    """
    emb = np.zeros((1, 512), np.float32)
    emb[0, :3] = [3.0, 4.0, 0.0]  # norm 5
    monkeypatch.setattr(
        ns,
        "detect_primary_face_details",
        lambda *_a, **_k: ((0, 0, 64, 64), 0.9, np.zeros((5, 2))),
    )
    monkeypatch.setattr(
        ns,
        "_align_face",
        lambda *_a, **_k: (np.zeros((112, 112, 3), np.uint8), np.eye(2, 3)),
    )
    monkeypatch.setattr(ns, "_embedding_from_aligned", lambda _a: emb.copy())
    emap = np.zeros((512, 512), np.float32)
    emap[:, 0] = 1.0  # ánh xạ mọi thứ thành thành phần 0
    monkeypatch.setattr(ns, "_load_emap", lambda: emap)
    sw = NeuralFaceSwapper.__new__(NeuralFaceSwapper)
    sw.model = "inswapper"
    out = sw.prepare_source(np.zeros((64, 64, 3), np.uint8))["embedding"].reshape(-1)
    # normalize(emb) = (0,6; 0,8; 0) → @emap: thành phần 0 = 1,4, còn lại 0
    # → normalize sau emap: (1,0; 0; …) — latent cuối CÓ norm = 1.
    assert abs(float(out[0]) - 1.0) < 1e-5
    assert abs(float(out[1])) < 1e-6  # các thành phần khác = 0
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-5


def test_prepare_source_inswapper_fail_closed_without_emap(monkeypatch) -> None:
    """Thiếu emap phải raise — không bao giờ lặng lẽ dùng raw L2 (mặt rác 04/12)."""
    monkeypatch.setattr(
        ns,
        "detect_primary_face_details",
        lambda *_a, **_k: ((0, 0, 64, 64), 0.9, np.zeros((5, 2))),
    )
    monkeypatch.setattr(
        ns,
        "_align_face",
        lambda *_a, **_k: (np.zeros((112, 112, 3), np.uint8), np.eye(2, 3)),
    )
    monkeypatch.setattr(ns, "_embedding_from_aligned", lambda _a: np.ones((1, 512), np.float32))
    monkeypatch.setattr(ns, "_load_emap", lambda: None)
    sw = NeuralFaceSwapper.__new__(NeuralFaceSwapper)
    sw.model = "inswapper"
    import pytest

    with pytest.raises(ValueError, match="emap"):
        sw.prepare_source(np.zeros((64, 64, 3), np.uint8))
