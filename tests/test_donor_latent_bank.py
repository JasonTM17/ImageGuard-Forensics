"""Tests for DonorLatentBank: SLERP, cache atomicity, neutralization hooks.

All tests are offline: synthetic images + deterministic fake embedders; no
ArcFace/LivePortrait weights, no network.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from imageguard.evaluation import donor_bank
from imageguard.evaluation.donor_bank import (
    EMBEDDING_DIM,
    YAW_KEYS,
    DonorLatentBank,
    donor_bank_cache_dir,
    interpolate_bank_embeddings,
    neutralize_donor_with_liveportrait_4d,
    normalize_embedding,
    slerp_normalized,
    write_npz_atomic,
)


class FakeEmbedder:
    """Embedder giả tất định theo nội dung ảnh; đếm số lần gọi."""

    cache_id = "fake_embedder_v1"

    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        self.calls.append(np.asarray(image_bgr).copy())
        digest = hashlib.sha256(np.ascontiguousarray(image_bgr).tobytes()).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        return rng.normal(size=EMBEDDING_DIM).astype(np.float32)


class FakeEmbedderV2(FakeEmbedder):
    cache_id = "fake_embedder_v2"


class UnavailableEngine:
    available = False
    reason = "missing_liveportrait_4d_onnx"
    reason_detail = "test: weights absent"
    model_path = None


class AuxMissingEngine:
    available = True
    reason = "ok"
    reason_detail = ""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path


def _make_image(path: Path, seed: int, shape: tuple[int, int] = (24, 24)) -> Path:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (*shape, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), img)
    return path


def _expected_base(embedder: FakeEmbedder, image: np.ndarray) -> np.ndarray:
    return normalize_embedding(embedder(image))


# ---------------------------------------------------------------------------
# SLERP / normalization math
# ---------------------------------------------------------------------------


def test_normalize_embedding_and_errors() -> None:
    vec = normalize_embedding([3.0, 4.0, 0.0, 0.0])
    assert vec.dtype == np.float32
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(vec, [0.6, 0.8, 0.0, 0.0], atol=1e-6)
    with pytest.raises(ValueError):
        normalize_embedding([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        normalize_embedding([1.0, float("nan")])
    with pytest.raises(ValueError):
        normalize_embedding([])


def test_slerp_endpoints_midpoint_and_geodesic_speed() -> None:
    dim = 64
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(dim, dtype=np.float32)
    e1[1] = 1.0
    out0 = slerp_normalized(e0, e1, 0.0)
    out1 = slerp_normalized(e0, e1, 1.0)
    np.testing.assert_allclose(out0, e0, atol=1e-6)
    np.testing.assert_allclose(out1, e1, atol=1e-6)
    mid = slerp_normalized(e0, e1, 0.5)
    assert float(np.linalg.norm(mid)) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(mid[:2], [2**-0.5, 2**-0.5], atol=1e-6)
    for t in (0.25, 0.5, 0.75):
        vec = slerp_normalized(e0, e1, t)
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-6)
        angle = float(np.arccos(np.clip(np.dot(vec, e0), -1.0, 1.0)))
        assert angle == pytest.approx((np.pi / 2.0) * t, abs=1e-5)
    # t ngoài [0,1] được kẹp biên, không ngoại suy
    np.testing.assert_allclose(slerp_normalized(e0, e1, -1.0), e0, atol=1e-6)
    np.testing.assert_allclose(slerp_normalized(e0, e1, 2.0), e1, atol=1e-6)
    same = slerp_normalized(e0, e0, 0.5)
    np.testing.assert_allclose(same, e0, atol=1e-6)
    with pytest.raises(ValueError):
        slerp_normalized(e0, e1, float("nan"))
    # Gần đối cực vẫn hữu hạn, chuẩn đơn vị (fallback tuyến tính có kiểm soát)
    anti = slerp_normalized(e0, -e0, 0.5)
    assert np.isfinite(anti).all()
    assert float(np.linalg.norm(anti)) == pytest.approx(1.0, abs=1e-5)


def test_interpolate_bank_embeddings_keys_brackets_and_clamping() -> None:
    rng = np.random.default_rng(5)
    emb = rng.normal(size=(5, EMBEDDING_DIM)).astype(np.float32)
    keys = np.asarray(YAW_KEYS, dtype=np.float64)
    for idx, key in enumerate(keys):
        got = interpolate_bank_embeddings(emb, keys, float(key))
        np.testing.assert_allclose(got, normalize_embedding(emb[idx]), atol=1e-6)
    # Kẹp ngoài
    np.testing.assert_allclose(
        interpolate_bank_embeddings(emb, keys, -90.0),
        normalize_embedding(emb[0]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        interpolate_bank_embeddings(emb, keys, 90.0),
        normalize_embedding(emb[4]),
        atol=1e-6,
    )
    # Bracket -22.5 giữa -30 và -15, t=0.5
    got = interpolate_bank_embeddings(emb, keys, -22.5)
    expected = slerp_normalized(emb[0], emb[1], 0.5)
    np.testing.assert_allclose(got, expected, atol=1e-6)
    # Nội suy nằm trên mặt cầu đơn vị
    for yaw in (-25.0, -5.0, 7.5, 20.0):
        vec = interpolate_bank_embeddings(emb, keys, yaw)
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-6)
        x = vec.astype(np.float64)
        assert np.isfinite(x).all()

    with pytest.raises(ValueError):
        interpolate_bank_embeddings(emb, keys, float("nan"))
    with pytest.raises(ValueError):
        interpolate_bank_embeddings(emb, keys[:4], 0.0)
    with pytest.raises(ValueError):
        interpolate_bank_embeddings(emb, keys[::-1], 0.0)
    one_key = interpolate_bank_embeddings(emb[:1], [-30.0], 45.0)
    np.testing.assert_allclose(one_key, normalize_embedding(emb[0]), atol=1e-6)


# ---------------------------------------------------------------------------
# Bank build: fallback metadata, fake embedder, neutralization hooks
# ---------------------------------------------------------------------------


def test_single_image_fallback_metadata_not_claiming_neutralized(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 1)
    cache_dir = tmp_path / "cache"
    embedder = FakeEmbedder()
    bank = DonorLatentBank(
        image_path,
        embedder=embedder,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert len(embedder.calls) == 1
    meta = bank.metadata
    assert meta["schema"] == donor_bank.BANK_SCHEMA
    assert meta["source_count"] == 1
    assert meta["embedder_id"] == "fake_embedder_v1"
    assert meta["neutralizer_id"] == "liveportrait_4d_onnx:unavailable"
    assert meta["neutralized"] is False
    assert meta["neutralized_count"] == 0
    assert meta["neutralization_reason"] == "liveportrait_4d_unavailable"
    assert meta["neutralization"][0]["neutralized"] is False
    assert meta["neutralization"][0]["neutralizer"] == "liveportrait_4d_onnx"
    assert meta["yaw_views_synthesized"] is False
    assert meta["yaw_synthesis_reason"] == "liveportrait_4d_unavailable"
    assert meta["normalized"] is True
    assert meta["embedding_dim"] == EMBEDDING_DIM
    assert meta["cache_hit"] is False
    assert meta["cache_written"] is True

    assert bank.yaw_keys == YAW_KEYS
    embs = bank.embeddings
    assert embs.shape == (5, EMBEDDING_DIM)
    assert embs.dtype == np.float32
    expected = _expected_base(embedder, embedder.calls[0])
    for row in embs:
        assert float(np.linalg.norm(row)) == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(row, expected, atol=1e-6)

    cache_file = bank.cache_path
    assert cache_file == cache_dir / f"donor_bank_{bank.source_key}.npz"
    assert cache_file.is_file()
    assert len(bank.source_key) == 64
    with np.load(cache_file, allow_pickle=False) as data:
        assert set(data.files) >= {"embeddings", "yaw_keys", "meta_json"}
        np.testing.assert_allclose(data["embeddings"], embs, atol=1e-6)
        assert json.loads(str(data["meta_json"].item()))["schema"] == donor_bank.BANK_SCHEMA

    # Query đúng khoá + kẹp ngoài + không gọi lại embedder
    calls_before = len(embedder.calls)
    for idx, yaw in enumerate(YAW_KEYS):
        got = bank.query(float(yaw))
        assert got.shape == (1, EMBEDDING_DIM)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got[0], embs[idx], atol=1e-6)
    np.testing.assert_allclose(bank.query(-90.0)[0], embs[0], atol=1e-6)
    np.testing.assert_allclose(bank.query(90.0)[0], embs[4], atol=1e-6)
    for _ in range(50):
        bank.query(12.5)
    assert len(embedder.calls) == calls_before
    assert bank.query_vector(0.0).shape == (EMBEDDING_DIM,)
    with pytest.raises(ValueError):
        bank.query(float("nan"))


def test_injected_neutralizer_metadata_and_failures(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 2)
    cache_dir = tmp_path / "cache_neq"
    orig_img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert orig_img is not None

    # 1) Hook báo neutralized=True → bank ghi nhận đúng + embed ảnh đã sửa
    seen_inputs: list[np.ndarray] = []

    def ok_neutralizer(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        seen_inputs.append(img.copy())
        return img // 2, {"neutralized": True, "reason": "fake_lip_retarget"}

    embedder_ok = FakeEmbedder()
    bank_ok = DonorLatentBank(
        image_path,
        embedder=embedder_ok,
        neutralizer=ok_neutralizer,
        engine=UnavailableEngine(),
        cache_dir=cache_dir / "ok",
    )
    meta_ok = bank_ok.metadata
    assert meta_ok["neutralized"] is True
    assert meta_ok["neutralized_count"] == 1
    assert meta_ok["neutralization_reason"] == "fake_lip_retarget"
    assert meta_ok["neutralization"][0]["neutralizer"] == "injected"
    np.testing.assert_array_equal(seen_inputs[0], orig_img)
    np.testing.assert_array_equal(embedder_ok.calls[0], orig_img // 2)
    assert not np.array_equal(embedder_ok.calls[0], orig_img)

    # 2) Hook báo neutralized=False + lý do → không được tự nhận đã trung tính
    def unavailable_hook(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        return img, {"neutralized": False, "reason": "model_missing"}

    bank_no = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        neutralizer=unavailable_hook,
        engine=UnavailableEngine(),
        cache_dir=cache_dir / "no",
    )
    assert bank_no.metadata["neutralized"] is False
    assert bank_no.metadata["neutralization_reason"] == "model_missing"

    # 3) Hook trả meta thiếu khoá neutralized → mặc định False, lý do not_applied
    bank_empty_meta = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        neutralizer=lambda img: (img, {}),
        engine=UnavailableEngine(),
        cache_dir=cache_dir / "empty_meta",
    )
    assert bank_empty_meta.metadata["neutralized"] is False
    assert bank_empty_meta.metadata["neutralization_reason"] == "not_applied"

    # 4) Hook raise → fallback an toàn ảnh gốc, ghi lý do lỗi
    embedder_err = FakeEmbedder()

    def raising(_img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        raise RuntimeError("boom")

    bank_err = DonorLatentBank(
        image_path,
        embedder=embedder_err,
        neutralizer=raising,
        engine=UnavailableEngine(),
        cache_dir=cache_dir / "err",
    )
    assert bank_err.metadata["neutralized"] is False
    assert "neutralizer_error:RuntimeError" in bank_err.metadata["neutralization_reason"]
    np.testing.assert_array_equal(embedder_err.calls[0], orig_img)

    # 5) Hook trả kết quả sai định dạng/shape → fallback ảnh gốc
    bank_bad = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        neutralizer=lambda img: img,  # type: ignore[return-value]
        engine=UnavailableEngine(),
        cache_dir=cache_dir / "bad",
    )
    assert bank_bad.metadata["neutralization_reason"] == "invalid_neutralizer_result"
    bank_shape = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        neutralizer=lambda img: (img[:5], {"neutralized": True}),
        engine=UnavailableEngine(),
        cache_dir=cache_dir / "shape",
    )
    assert bank_shape.metadata["neutralization_reason"] == "invalid_neutralizer_image"
    assert bank_shape.metadata["neutralized"] is False


# ---------------------------------------------------------------------------
# Folder / multi-source + cache hit & key invalidation
# ---------------------------------------------------------------------------


def test_folder_multi_image_average_and_cache_hit(tmp_path: Path) -> None:
    folder = tmp_path / "donors"
    paths = [_make_image(folder / f"p{i}.png", 10 + i) for i in range(3)]
    (folder / "notes.txt").write_text("ignore me", encoding="utf-8")
    cache_dir = tmp_path / "cache"

    embedder1 = FakeEmbedder()
    bank1 = DonorLatentBank(
        folder,
        embedder=embedder1,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert len(embedder1.calls) == 3
    meta1 = bank1.metadata
    assert meta1["source_count"] == 3
    assert meta1["cache_hit"] is False
    assert meta1["cache_written"] is True

    base_rows = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert img is not None
        base_rows.append(normalize_embedding(embedder1(img)).astype(np.float64))
    expected = normalize_embedding(np.mean(np.stack(base_rows), axis=0))
    for row in bank1.embeddings:
        np.testing.assert_allclose(row, expected, atol=1e-6)

    # Nguồn thứ hai cùng nội dung nhưng tên khác → cùng source key / cache hit
    embedder2 = FakeEmbedder()
    bank2 = DonorLatentBank(
        folder,
        embedder=embedder2,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert len(embedder2.calls) == 0
    assert bank2.metadata["cache_hit"] is True
    assert bank2.metadata["cache_written"] is False
    assert bank2.metadata["neutralized"] is False
    assert bank2.metadata["neutralization_reason"] == "liveportrait_4d_unavailable"
    np.testing.assert_allclose(bank2.embeddings, bank1.embeddings, atol=1e-7)

    # Embedder khác cache_id → coi cache cũ không hợp lệ, tính lại
    embedder3 = FakeEmbedderV2()
    bank3 = DonorLatentBank(
        folder,
        embedder=embedder3,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert len(embedder3.calls) == 3
    assert bank3.metadata["cache_hit"] is False
    assert bank3.metadata["cache_written"] is True
    assert bank3.metadata["embedder_id"] == "fake_embedder_v2"


def test_cache_key_changes_when_source_content_changes(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 21)
    cache_dir = tmp_path / "cache"
    embedder1 = FakeEmbedder()
    bank1 = DonorLatentBank(
        image_path,
        embedder=embedder1,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    old_key = bank1.source_key
    old_cache = bank1.cache_path
    assert old_cache.is_file()

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert img is not None
    changed = img.copy()
    changed[0, 0] = (changed[0, 0].astype(np.int16) + 7) % 255
    assert cv2.imwrite(str(image_path), changed)

    embedder2 = FakeEmbedder()
    bank2 = DonorLatentBank(
        image_path,
        embedder=embedder2,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank2.source_key != old_key
    assert bank2.cache_path != old_cache
    assert bank2.metadata["cache_hit"] is False
    assert len(embedder2.calls) == 1
    assert bank2.cache_path.is_file()
    assert old_cache.is_file()


def test_source_errors_and_default_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FileNotFoundError):
        DonorLatentBank(tmp_path / "missing.png", embedder=FakeEmbedder())
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        DonorLatentBank(empty_dir, embedder=FakeEmbedder())
    image_path = _make_image(tmp_path / "a.png", 1)
    with pytest.raises(ValueError):
        DonorLatentBank(
            image_path, embedder=FakeEmbedder(), yaw_keys=(0.0, 0.0, 15.0)
        )
    with pytest.raises(ValueError):
        DonorLatentBank(image_path, embedder=FakeEmbedder(), yaw_keys=())
    with pytest.raises(ValueError):
        DonorLatentBank(
            image_path,
            embedder=lambda _img: np.ones(256, dtype=np.float32),
            engine=UnavailableEngine(),
            cache_dir=tmp_path / "c",
        )
    with pytest.raises(ValueError):
        DonorLatentBank(
            image_path,
            embedder=lambda _img: np.zeros(EMBEDDING_DIM, dtype=np.float32),
            engine=UnavailableEngine(),
            cache_dir=tmp_path / "c",
        )

    monkeypatch.setattr(donor_bank, "data_root", lambda: tmp_path)
    assert donor_bank_cache_dir() == tmp_path / "cache"


# ---------------------------------------------------------------------------
# Atomic cache writes + corrupt cache recovery
# ---------------------------------------------------------------------------


def test_write_npz_atomic_does_not_extend_hashed_cache_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = donor_bank.bank_cache_path(tmp_path, "a" * 64)
    replace = donor_bank.os.replace
    observed = []

    def record(src: Path, dst: Path) -> None:
        observed.append(Path(src))
        replace(src, dst)

    monkeypatch.setattr(donor_bank.os, "replace", record)
    write_npz_atomic(target, {"a": np.arange(4)})
    (temporary,) = observed
    assert temporary.parent == target.parent
    assert len(temporary.name) <= len(target.name)
    assert target.is_file() and not temporary.exists()


def test_write_npz_atomic_success_and_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "sub" / "bank.npz"
    write_npz_atomic(target, {"a": np.arange(4, dtype=np.int32)})
    assert target.is_file()
    with np.load(target, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["a"], np.arange(4))
        assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]

    # Ghi lỗi giữa chừng: file đích cũ phải nguyên vẹn, file tạm bị dọn
    def failing_savez(handle: Any, **_arrays: Any) -> None:
        handle.write(b"PK-partial-garbage")
        raise RuntimeError("disk full")

    with monkeypatch.context() as ctx:
        ctx.setattr(donor_bank.np, "savez", failing_savez)
        with pytest.raises(RuntimeError, match="disk full"):
            write_npz_atomic(target, {"a": np.arange(9, dtype=np.int32)})
    with np.load(target, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["a"], np.arange(4))
    assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]

    # os.replace lỗi: cũng không được hỏng file đích / sót temp
    def failing_replace(_src: Any, _dst: Any) -> None:
        raise OSError("replace denied")

    with monkeypatch.context() as ctx:
        ctx.setattr(donor_bank.os, "replace", failing_replace)
        with pytest.raises(OSError, match="replace denied"):
            write_npz_atomic(target, {"a": np.arange(7, dtype=np.int32)})
    with np.load(target, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["a"], np.arange(4))
    assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]

    # Ghi đè hợp lệ thay nội dung
    write_npz_atomic(target, {"a": np.arange(9, dtype=np.int32)})
    with np.load(target, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["a"], np.arange(9))


def test_corrupt_or_invalid_cache_is_rebuilt_safely(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 31)
    cache_dir = tmp_path / "cache"
    embedder1 = FakeEmbedder()
    bank1 = DonorLatentBank(
        image_path,
        embedder=embedder1,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    cache_file = bank1.cache_path
    assert cache_file.is_file()

    # Cache hỏng bytes
    cache_file.write_bytes(b"not a zip archive")
    embedder2 = FakeEmbedder()
    bank2 = DonorLatentBank(
        image_path,
        embedder=embedder2,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank2.metadata["cache_hit"] is False
    assert len(embedder2.calls) == 1
    assert bank2.metadata["cache_written"] is True
    np.testing.assert_allclose(bank2.embeddings, bank1.embeddings, atol=1e-6)

    # Cache hợp lệ về zip nhưng embedding không phải đơn vị → bị từ chối
    meta = bank1.metadata
    meta["source_key"] = bank1.source_key
    meta["embedder_id"] = "fake_embedder_v1"
    meta["schema"] = donor_bank.BANK_SCHEMA
    write_npz_atomic(
        cache_file,
        {
            "embeddings": np.full((len(YAW_KEYS), EMBEDDING_DIM), 2.0, dtype=np.float32),
            "yaw_keys": np.asarray(YAW_KEYS, dtype=np.float32),
            "meta_json": np.asarray(json.dumps(meta), dtype=np.str_),
        },
    )
    embedder3 = FakeEmbedder()
    bank3 = DonorLatentBank(
        image_path,
        embedder=embedder3,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank3.metadata["cache_hit"] is False
    assert len(embedder3.calls) == 1

    # Cache ghi lỗi không làm chặn khởi tạo bank
    cache_dir_fail = tmp_path / "cache_fail"
    real_write = donor_bank.write_npz_atomic

    def failing_write(*_args: Any, **_kwargs: Any) -> Path:
        raise OSError("read-only cache")

    donor_bank.write_npz_atomic = failing_write
    try:
        bank_fail = DonorLatentBank(
            image_path,
            embedder=FakeEmbedder(),
            engine=UnavailableEngine(),
            cache_dir=cache_dir_fail,
        )
    finally:
        donor_bank.write_npz_atomic = real_write
    assert bank_fail.metadata["cache_written"] is False
    assert "OSError" in bank_fail.metadata["cache_error"]
    assert bank_fail.embeddings.shape == (5, EMBEDDING_DIM)


# ---------------------------------------------------------------------------
# Default ArcFace embedder availability behaviour (no network)
# ---------------------------------------------------------------------------


def test_default_embedder_missing_or_tiny_arcface_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imageguard.evaluation.neural_swap as ns

    image_path = _make_image(tmp_path / "donor.png", 41)
    missing = tmp_path / "w600k_r50.onnx"
    monkeypatch.setattr(ns, "ARCFACE_PATH", missing)
    with pytest.raises(RuntimeError, match="ArcFace"):
        DonorLatentBank(
            image_path,
            engine=UnavailableEngine(),
            cache_dir=tmp_path / "cache_missing",
        )

    tiny = tmp_path / "tiny_arcface.onnx"
    tiny.write_bytes(b"garbage")
    monkeypatch.setattr(ns, "ARCFACE_PATH", tiny)
    monkeypatch.setattr(ns, "ARCFACE_MIN_BYTES", 1024)
    with pytest.raises(RuntimeError, match="quá nhỏ"):
        DonorLatentBank(
            image_path,
            engine=UnavailableEngine(),
            cache_dir=tmp_path / "cache_tiny",
        )


# ---------------------------------------------------------------------------
# Neutralization default hook direct behaviour (unavailable / aux missing)
# ---------------------------------------------------------------------------


def test_default_neutralizer_hook_reports_unavailable_honestly(tmp_path: Path) -> None:
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    out, meta = neutralize_donor_with_liveportrait_4d(img, engine=UnavailableEngine())
    assert out is img
    assert meta["neutralized"] is False
    assert meta["reason"] == "liveportrait_4d_unavailable"
    assert meta["neutralizer"] == "liveportrait_4d_onnx"
    assert meta["engine_reason"] == "missing_liveportrait_4d_onnx"

    aux_engine = AuxMissingEngine(tmp_path / "lp" / "warping_spade_4d_fp16.onnx")
    out2, meta2 = neutralize_donor_with_liveportrait_4d(img, engine=aux_engine)
    assert out2 is img
    assert meta2["neutralized"] is False
    assert meta2["reason"] == "liveportrait_4d_aux_missing"
    assert meta2["missing_files"] == [
        "appearance_feature_extractor.onnx",
        "motion_extractor.onnx",
        "landmark.onnx",
        "stitching_lip.onnx",
    ]
    with pytest.raises(ValueError):
        neutralize_donor_with_liveportrait_4d(
            np.zeros((4, 4), dtype=np.uint8), engine=UnavailableEngine()
        )


# ---------------------------------------------------------------------------
# View synthesizer hook: distinct yaw keys + exact SLERP query + partial fallback
# ---------------------------------------------------------------------------


def _fake_view_synth(img: np.ndarray, yaw: float) -> np.ndarray:
    out = img.copy()
    out[0, 0, :] = np.array([int(yaw) + 60, 10, 20], dtype=np.uint8)
    out[0, 1, 0] = np.uint8(abs(int(yaw)))
    return out


def test_resolve_view_synthesizer_spec_and_errors(monkeypatch) -> None:
    import sys
    import types

    def synth(image, yaw):
        return image

    module = types.SimpleNamespace(synth=synth, nested=types.SimpleNamespace(fn=synth))
    monkeypatch.setitem(sys.modules, "synthetic_view_plugin", module)
    from imageguard.evaluation import donor_bank as db

    assert db.resolve_view_synthesizer(None) is None
    assert db.resolve_view_synthesizer("off") is None
    assert db.resolve_view_synthesizer("none") is None
    assert db.resolve_view_synthesizer(synth) is synth
    assert db.resolve_view_synthesizer("synthetic_view_plugin:synth") is synth
    assert db.resolve_view_synthesizer("synthetic_view_plugin:nested.fn") is synth
    with pytest.raises(ValueError):
        db.resolve_view_synthesizer("missing_colon")
    with pytest.raises(ValueError):
        db.resolve_view_synthesizer("synthetic_view_plugin:missing")
    with pytest.raises(ValueError):
        db.resolve_view_synthesizer("not_a_real_module_xyz:fn")
    with pytest.raises(TypeError):
        db.resolve_view_synthesizer("synthetic_view_plugin:nested")


def test_view_synthesizer_keys_and_query_slerp(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 51)
    embedder = FakeEmbedder()
    bank = DonorLatentBank(
        image_path,
        embedder=embedder,
        view_synthesizer=_fake_view_synth,
        engine=UnavailableEngine(),
        cache_dir=tmp_path / "cache",
    )
    # 1 embedding ảnh gốc (yaw 0) + 4 embedding view cho -30,-15,15,30
    assert len(embedder.calls) == 5
    meta = bank.metadata
    assert meta["yaw_views_synthesized"] is True
    assert meta["yaw_synthesis_reason"] == "yaw_view_synthesizer"
    assert meta["yaw_synthesis_failures"] == []
    assert meta["view_synthesizer_provided"] is True
    embs = bank.embeddings
    assert embs.shape == (5, EMBEDDING_DIM)
    for row in embs:
        assert float(np.linalg.norm(row)) == pytest.approx(1.0, abs=1e-5)
    keys = [tuple(np.round(row[:4], 5)) for row in embs]
    assert len(set(keys)) == 5

    # Query giữa khoảng -30/-15 phải khớp SLERP t=0.5 của 2 embedding khoá
    got = bank.query(-22.5)
    expected = slerp_normalized(embs[0], embs[1], 0.5)
    np.testing.assert_allclose(got[0], expected, atol=1e-5)
    np.testing.assert_allclose(
        got[0],
        interpolate_bank_embeddings(embs, bank.yaw_keys, -22.5),
        atol=1e-6,
    )
    assert bank.bracket(-22.5) == pytest.approx((0.0, 1.0, 0.5))
    assert bank.bracket(-30.0) == (0, 1, 0.0)
    assert bank.bracket(30.0) == (3, 4, 1.0)
    assert bank.bracket(-100.0) == (0, 1, 0.0)
    assert bank.bracket(100.0) == (3, 4, 1.0)
    assert bank.bracket(7.5) == (2, 3, 0.5)
    with pytest.raises(ValueError):
        bank.bracket(float("nan"))
    # Query nhiều khung không gọi embedder
    calls_before = len(embedder.calls)
    for yaw in (-45.0, -20.0, -7.5, 0.0, 3.0, 22.5, 60.0):
        vec = bank.query(yaw)
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)
    assert len(embedder.calls) == calls_before


def test_view_synthesizer_partial_failure_falls_back_and_records(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 52)
    base_embedder = FakeEmbedder()
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert img is not None
    base_unit = _expected_base(base_embedder, img)

    def flaky_view(view_img: np.ndarray, yaw: float) -> np.ndarray:
        if abs(yaw - 15.0) < 1e-6:
            raise RuntimeError("view failed")
        return _fake_view_synth(view_img, yaw)

    embedder = FakeEmbedder()
    bank = DonorLatentBank(
        image_path,
        embedder=embedder,
        view_synthesizer=flaky_view,
        engine=UnavailableEngine(),
        cache_dir=tmp_path / "cache",
    )
    meta = bank.metadata
    assert meta["yaw_views_synthesized"] is False
    assert meta["yaw_synthesis_reason"] == "yaw_view_synthesis_partial_fallback"
    assert len(meta["yaw_synthesis_failures"]) == 1
    assert meta["yaw_synthesis_failures"][0]["yaw_deg"] == 15.0
    assert meta["cache_written"] is False
    assert "cache_error" not in meta
    assert not bank.cache_path.exists()
    assert len(embedder.calls) == 4  # base + 3 view thành công
    # Khoá yaw=+15 rơi về embedding ảnh gốc (chưa tổng hợp được)
    np.testing.assert_allclose(bank.embeddings[3], base_unit, atol=1e-6)
    # Các khoá thành công vẫn khác embedding gốc
    assert not np.allclose(bank.embeddings[0], base_unit, atol=1e-4)


# ---------------------------------------------------------------------------
# Built-in LivePortrait 4D view synthesizer + cache identity / retry semantics
# ---------------------------------------------------------------------------


class _FakeViewSynthV2:
    cache_id = "fake_view_synth_v2"

    def __call__(self, image: np.ndarray, yaw: float) -> np.ndarray:
        return _fake_view_synth(image, yaw)


class FakeDecodeEngine:
    """Engine giả: decode tất định 512x512x3 RGB và ghi lại (f_s, x_s, x_d)."""

    available = True
    reason = "ok"
    reason_detail = ""
    model_path = None

    def __init__(self) -> None:
        self.decoded: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.close_calls = 0

    def decode(self, f_s: np.ndarray, x_s: np.ndarray, x_d: np.ndarray) -> np.ndarray:
        self.decoded.append(
            (
                np.array(f_s, dtype=np.float32),
                np.array(x_s, dtype=np.float32),
                np.array(x_d, dtype=np.float32),
            )
        )
        digest = hashlib.sha256(
            np.ascontiguousarray(x_d, dtype=np.float32).tobytes()
        ).digest()
        yy, xx = np.mgrid[0:512, 0:512]
        out = np.empty((512, 512, 3), dtype=np.float32)
        out[..., 0] = (xx + digest[0]) % 256
        out[..., 1] = (yy + digest[1]) % 256
        out[..., 2] = digest[2] ^ ((xx + yy) % 256)
        return out

    def close(self) -> None:
        self.close_calls += 1


class _FakeLpSession:
    def __init__(self, outputs_fn: Any) -> None:
        self._outputs_fn = outputs_fn
        self.calls = 0

    def get_inputs(self) -> list[Any]:
        import types

        return [types.SimpleNamespace(name="input")]

    def run(self, output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        del output_names
        self.calls += 1
        arr = next(iter(feed.values()))
        return self._outputs_fn(arr, self.calls)


def _motion_parts() -> tuple[np.ndarray, ...]:
    pitch = np.array([2.0], dtype=np.float32)
    yaw = np.array([5.0], dtype=np.float32)
    roll = np.array([-3.0], dtype=np.float32)
    t = np.array([[0.03, -0.02, 0.01]], dtype=np.float32)
    exp = np.linspace(-0.04, 0.05, 63, dtype=np.float32).reshape(1, 63)
    scale = np.array([1.07], dtype=np.float32)
    kp = np.zeros((1, 21, 3), dtype=np.float32)
    kp[0, :, 0] = np.linspace(-0.4, 0.4, 21)
    kp[0, :, 1] = np.sin(np.linspace(0.0, np.pi, 21))
    kp[0, :, 2] = np.linspace(-0.2, 0.2, 21)
    return pitch, yaw, roll, t, exp, scale, kp


def _landmark_outputs(_arr: np.ndarray, _n: int) -> list[np.ndarray]:
    t = np.linspace(0.25, 0.75, 203, dtype=np.float32)
    lmk = np.stack([t, t[::-1]], axis=1).reshape(1, -1)
    return [
        np.zeros((1, 1), dtype=np.float32),
        np.zeros((1, 1), dtype=np.float32),
        lmk,
    ]


def _motion_outputs(_arr: np.ndarray, _n: int) -> list[np.ndarray]:
    return list(_motion_parts())


def _appearance_outputs(_arr: np.ndarray, _n: int) -> list[np.ndarray]:
    return [np.arange(48, dtype=np.float32).reshape(1, 2, 2, 2, 6) / 48.0]


def _fake_lp_sessions() -> dict[str, _FakeLpSession]:
    return {
        "landmark.onnx": _FakeLpSession(_landmark_outputs),
        "motion_extractor.onnx": _FakeLpSession(_motion_outputs),
        "appearance_feature_extractor.onnx": _FakeLpSession(_appearance_outputs),
    }


def _gradient_image(height: int = 128, width: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[..., 0] = (xx * 3 + 17) % 256
    img[..., 1] = (yy * 5 + 31) % 256
    img[..., 2] = ((xx + yy) * 2 + 53) % 256
    return np.ascontiguousarray(img)


def _patch_fake_face(
    monkeypatch: pytest.MonkeyPatch, *, detected: bool = True, size: int = 128
) -> None:
    import imageguard.evaluation.neural_swap as ns
    import imageguard.forensics.ml.face_detect as fd

    bbox = np.array([15, 15, size - 15, size - 15], dtype=np.float32)
    pts5 = np.array(
        [
            [size * 0.32, size * 0.36],
            [size * 0.68, size * 0.36],
            [size * 0.50, size * 0.55],
            [size * 0.36, size * 0.76],
            [size * 0.64, size * 0.76],
        ],
        dtype=np.float32,
    )

    def fake_detect(_img: np.ndarray) -> Any:
        if not detected:
            return None
        return bbox, 0.99, pts5

    def fake_refine(
        _img: np.ndarray, _bbox: Any, pts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(pts, dtype=np.float32), np.zeros((68, 2), dtype=np.float32)

    monkeypatch.setattr(fd, "detect_primary_face_details", fake_detect)
    monkeypatch.setattr(ns, "refine_landmarks_68", fake_refine)


def _expected_view_matrices(target_yaw: float) -> tuple[np.ndarray, np.ndarray]:
    from imageguard.evaluation import expression_sync as es

    pitch, yaw, roll, t, exp, scale, kp = _motion_parts()
    bs = 1
    p_deg = es._lp_headpose_deg(pitch)[:, None].astype(np.float32)
    y_src_deg = es._lp_headpose_deg(yaw)[:, None].astype(np.float32)
    r_deg = es._lp_headpose_deg(roll)[:, None].astype(np.float32)

    def build(rot: np.ndarray) -> np.ndarray:
        x = (kp.reshape(bs, 21, 3) @ rot + exp.reshape(bs, 21, 3)) * scale[..., None]
        x[:, :, 0:2] += t[:, None, 0:2]
        return x.astype(np.float32)

    x_s = build(es._lp_rot_matrix(p_deg, y_src_deg, r_deg))
    y_target = np.full_like(y_src_deg, target_yaw, dtype=np.float32)
    x_d = build(es._lp_rot_matrix(p_deg, y_target, r_deg))
    return x_s, x_d


@pytest.fixture(autouse=True)
def _reset_donor_bank_lp4d_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(donor_bank, "_LP4D_ENGINE_CACHE", None)
    monkeypatch.setattr(donor_bank, "_LP4D_AUX_SESSIONS", None)


def test_resolve_view_synthesizer_builtin_aliases() -> None:
    synth = donor_bank.synthesize_donor_view_with_liveportrait_4d
    assert getattr(synth, "cache_id", None) == "builtin:liveportrait4d_view_v1"
    for spec in (
        "builtin",
        "BUILTIN",
        "  builtin  ",
        "liveportrait4d",
        "LivePortrait4D",
        " liveportrait_4d ",
        "LivePortrait_4D",
    ):
        assert donor_bank.resolve_view_synthesizer(spec) is synth


def test_view_synthesizer_cache_identity_rebuild_and_reuse(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 62)
    cache_dir = tmp_path / "cache"

    # 1) Không synthesizer → cache id "none", ghi cache.
    embedder_none = FakeEmbedder()
    bank_none = DonorLatentBank(
        image_path,
        embedder=embedder_none,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank_none.metadata["cache_hit"] is False
    assert bank_none.metadata["cache_written"] is True
    assert bank_none.metadata["view_synthesizer_id"] == "none"
    assert len(embedder_none.calls) == 1

    # 2) Cùng cấu hình → cache hit.
    embedder_none_hit = FakeEmbedder()
    bank_none_hit = DonorLatentBank(
        image_path,
        embedder=embedder_none_hit,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank_none_hit.metadata["cache_hit"] is True
    assert bank_none_hit.metadata["view_synthesizer_id"] == "none"
    assert len(embedder_none_hit.calls) == 0

    # 3) Thêm synthesizer → KHÔNG được dùng lại cache "none".
    embedder_s1 = FakeEmbedder()
    bank_s1 = DonorLatentBank(
        image_path,
        embedder=embedder_s1,
        view_synthesizer=_fake_view_synth,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank_s1.metadata["cache_hit"] is False
    assert bank_s1.metadata["yaw_views_synthesized"] is True
    assert bank_s1.metadata["cache_written"] is True
    assert len(embedder_s1.calls) == 5
    synth_id_1 = bank_s1.metadata["view_synthesizer_id"]
    assert synth_id_1 == f"{_fake_view_synth.__module__}.{_fake_view_synth.__qualname__}"
    assert synth_id_1 != "none"

    # 4) Cùng synthesizer → cache hit, không gọi embedder/synthesizer.
    embedder_s1_hit = FakeEmbedder()
    bank_s1_hit = DonorLatentBank(
        image_path,
        embedder=embedder_s1_hit,
        view_synthesizer=_fake_view_synth,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank_s1_hit.metadata["cache_hit"] is True
    assert bank_s1_hit.metadata["cache_written"] is False
    assert bank_s1_hit.metadata["view_synthesizer_id"] == synth_id_1
    assert bank_s1_hit.metadata["yaw_views_synthesized"] is True
    assert len(embedder_s1_hit.calls) == 0

    # 5) Synthesizer khác cache_id → rebuild.
    embedder_s2 = FakeEmbedder()
    bank_s2 = DonorLatentBank(
        image_path,
        embedder=embedder_s2,
        view_synthesizer=_FakeViewSynthV2(),
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank_s2.metadata["cache_hit"] is False
    assert bank_s2.metadata["cache_written"] is True
    assert bank_s2.metadata["view_synthesizer_id"] == "fake_view_synth_v2"
    assert len(embedder_s2.calls) == 5

    # 6) Bỏ synthesizer → không được dùng cache của synthesizer.
    embedder_none2 = FakeEmbedder()
    bank_none2 = DonorLatentBank(
        image_path,
        embedder=embedder_none2,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank_none2.metadata["cache_hit"] is False
    assert bank_none2.metadata["cache_written"] is True
    assert bank_none2.metadata["view_synthesizer_id"] == "none"
    assert len(embedder_none2.calls) == 1


def test_old_cache_without_view_synthesizer_id_is_rejected(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 63)
    cache_dir = tmp_path / "cache"
    bank1 = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    meta = dict(bank1.metadata)
    meta.pop("view_synthesizer_id", None)
    assert "view_synthesizer_id" not in meta
    write_npz_atomic(
        bank1.cache_path,
        {
            "embeddings": bank1.embeddings,
            "yaw_keys": np.asarray(YAW_KEYS, dtype=np.float32),
            "meta_json": np.asarray(json.dumps(meta), dtype=np.str_),
        },
    )
    embedder2 = FakeEmbedder()
    bank2 = DonorLatentBank(
        image_path,
        embedder=embedder2,
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank2.metadata["cache_hit"] is False
    assert bank2.metadata["cache_written"] is True
    assert bank2.metadata["view_synthesizer_id"] == "none"
    assert len(embedder2.calls) == 1


def test_partial_synthesis_does_not_write_cache_then_retries(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 64)
    cache_dir = tmp_path / "cache"
    state = {"fail": True}

    class _ToggleSynth:
        cache_id = "toggle_view_synth_v1"

        def __call__(self, img: np.ndarray, yaw: float) -> np.ndarray:
            if state["fail"] and abs(yaw - 15.0) < 1e-6:
                raise RuntimeError("synthetic view failure")
            return _fake_view_synth(img, yaw)

    embedder_fail = FakeEmbedder()
    bank_fail = DonorLatentBank(
        image_path,
        embedder=embedder_fail,
        view_synthesizer=_ToggleSynth(),
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    meta_fail = bank_fail.metadata
    assert meta_fail["yaw_views_synthesized"] is False
    assert meta_fail["yaw_synthesis_reason"] == "yaw_view_synthesis_partial_fallback"
    assert len(meta_fail["yaw_synthesis_failures"]) == 1
    assert len(embedder_fail.calls) == 4
    assert meta_fail["cache_hit"] is False
    assert meta_fail["cache_written"] is False
    assert "cache_error" not in meta_fail
    assert not bank_fail.cache_path.exists()

    # Lần sau synthesizer thành công → build lại và ghi cache.
    state["fail"] = False
    embedder_ok = FakeEmbedder()
    bank_ok = DonorLatentBank(
        image_path,
        embedder=embedder_ok,
        view_synthesizer=_ToggleSynth(),
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    meta_ok = bank_ok.metadata
    assert meta_ok["cache_hit"] is False
    assert meta_ok["yaw_views_synthesized"] is True
    assert meta_ok["cache_written"] is True
    assert len(embedder_ok.calls) == 5

    embedder_hit = FakeEmbedder()
    bank_hit = DonorLatentBank(
        image_path,
        embedder=embedder_hit,
        view_synthesizer=_ToggleSynth(),
        engine=UnavailableEngine(),
        cache_dir=cache_dir,
    )
    assert bank_hit.metadata["cache_hit"] is True
    assert bank_hit.metadata["cache_written"] is False
    assert bank_hit.metadata["yaw_views_synthesized"] is True
    assert len(embedder_hit.calls) == 0


def test_bank_string_view_synthesizer_spec_validation(tmp_path: Path) -> None:
    image_path = _make_image(tmp_path / "donor.png", 60)
    with pytest.raises(ValueError):
        DonorLatentBank(
            image_path,
            embedder=FakeEmbedder(),
            view_synthesizer="missing_colon",
            engine=UnavailableEngine(),
            cache_dir=tmp_path / "bad1",
        )
    with pytest.raises(ValueError):
        DonorLatentBank(
            image_path,
            embedder=FakeEmbedder(),
            view_synthesizer="definitely_missing_module_xyz:fn",
            engine=UnavailableEngine(),
            cache_dir=tmp_path / "bad2",
        )
    bank_off = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        view_synthesizer="off",
        engine=UnavailableEngine(),
        cache_dir=tmp_path / "off",
    )
    assert bank_off.metadata["view_synthesizer_provided"] is False
    assert bank_off.metadata["view_synthesizer_id"] == "none"


def test_bank_builtin_string_spec_unavailable_engine_no_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = _make_image(tmp_path / "donor.png", 61)
    created = {"n": 0}

    class _UnavailableModule:
        def LivePortrait4DOnnxEngine(self) -> Any:
            created["n"] += 1
            return UnavailableEngine()

    monkeypatch.setattr(donor_bank, "_load_ort_4d_engine", lambda: _UnavailableModule())

    def skip_neutralizer(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        return img, {"neutralized": False, "reason": "skip"}

    bank = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        neutralizer=skip_neutralizer,
        view_synthesizer="builtin",
        engine=UnavailableEngine(),
        cache_dir=tmp_path / "cache",
    )
    meta = bank.metadata
    assert meta["view_synthesizer_provided"] is True
    assert meta["view_synthesizer_id"] == "builtin:liveportrait4d_view_v1"
    assert meta["yaw_views_synthesized"] is False
    assert meta["yaw_synthesis_reason"] == "yaw_view_synthesis_partial_fallback"
    assert len(meta["yaw_synthesis_failures"]) == 4
    assert all("LivePortrait 4D engine" in f["error"] for f in meta["yaw_synthesis_failures"])
    assert meta["cache_written"] is False
    assert "cache_error" not in meta
    assert not bank.cache_path.exists()
    assert donor_bank._LP4D_ENGINE_CACHE is None
    assert created["n"] == 4

    # Retry lần sau vẫn gọi lại engine (không cache engine unavailable / không cache kết quả lỗi).
    bank2 = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        neutralizer=skip_neutralizer,
        view_synthesizer="builtin",
        engine=UnavailableEngine(),
        cache_dir=tmp_path / "cache",
    )
    assert bank2.metadata["cache_hit"] is False
    assert bank2.metadata["cache_written"] is False
    assert created["n"] == 8


def test_builtin_synthesizer_rotates_yaw_and_preserves_source_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fake_face(monkeypatch)
    synth = donor_bank.resolve_view_synthesizer("builtin")
    img = _gradient_image()
    engine = FakeDecodeEngine()
    sessions = _fake_lp_sessions()

    out = synth(img, 20.0, engine=engine, sessions=sessions)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, img)
    assert len(engine.decoded) == 1
    f_s, x_s, x_d = engine.decoded[0]
    assert f_s.dtype == np.float32 and np.isfinite(f_s).all()
    assert x_s.shape == (1, 21, 3)
    assert x_d.shape == (1, 21, 3)

    x_s_expected, x_d_expected = _expected_view_matrices(20.0)
    np.testing.assert_allclose(x_s, x_s_expected, atol=1e-4)
    np.testing.assert_allclose(x_d, x_d_expected, atol=1e-4)
    assert not np.allclose(x_s, x_d, atol=1e-4)
    assert sessions["landmark.onnx"].calls == 1
    assert sessions["motion_extractor.onnx"].calls == 1
    assert sessions["appearance_feature_extractor.onnx"].calls == 1

    # yaw=0 trả bản sao, không cần engine và không gọi session.
    calls_before = [s.calls for s in sessions.values()]
    decoded_before = len(engine.decoded)
    out0 = synth(img, 0.0, engine=UnavailableEngine(), sessions=sessions)
    np.testing.assert_array_equal(out0, img)
    assert out0 is not img
    assert [s.calls for s in sessions.values()] == calls_before
    assert len(engine.decoded) == decoded_before

    # yaw_sign=-1 đổi hướng tuyệt đối của target yaw.
    engine_neg = FakeDecodeEngine()
    synth(
        img,
        20.0,
        engine=engine_neg,
        sessions=_fake_lp_sessions(),
        yaw_sign=-1.0,
    )
    assert len(engine_neg.decoded) == 1
    _f_s_neg, x_s_neg, x_d_neg = engine_neg.decoded[0]
    np.testing.assert_allclose(x_s_neg, x_s_expected, atol=1e-4)
    _x_s_neg_expected, x_d_neg_expected = _expected_view_matrices(-20.0)
    np.testing.assert_allclose(x_d_neg, x_d_neg_expected, atol=1e-4)

    # Biên đúng max_abs_yaw vẫn hợp lệ.
    engine_max = FakeDecodeEngine()
    out_max = synth(img, 45.0, engine=engine_max, sessions=_fake_lp_sessions())
    assert out_max.shape == img.shape
    assert out_max.dtype == np.uint8


def test_builtin_synthesizer_fail_closed_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = donor_bank.resolve_view_synthesizer("builtin")
    img = _gradient_image()
    sessions = _fake_lp_sessions()

    with pytest.raises(RuntimeError, match="missing_liveportrait_4d_onnx"):
        synth(img, 10.0, engine=UnavailableEngine(), sessions=sessions)

    missing_engine = AuxMissingEngine(tmp_path / "lp" / "warping_spade_4d_fp16.onnx")
    with pytest.raises(RuntimeError) as exc_missing:
        synth(img, 10.0, engine=missing_engine)
    for name in donor_bank._LP4D_AUX_FILES:
        assert name in str(exc_missing.value)

    _patch_fake_face(monkeypatch, detected=False)
    with pytest.raises(RuntimeError, match="no_face"):
        synth(img, 10.0, engine=FakeDecodeEngine(), sessions=_fake_lp_sessions())

    _patch_fake_face(monkeypatch, detected=True)
    bad_sessions = _fake_lp_sessions()
    del bad_sessions["motion_extractor.onnx"]
    with pytest.raises(RuntimeError, match="motion_extractor.onnx"):
        synth(img, 10.0, engine=FakeDecodeEngine(), sessions=bad_sessions)

    for bad_yaw in (45.0001, -46.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            synth(
                img,
                bad_yaw,
                engine=FakeDecodeEngine(),
                sessions=_fake_lp_sessions(),
            )
    with pytest.raises(ValueError):
        synth(
            np.zeros((8, 8), dtype=np.uint8),
            10.0,
            engine=FakeDecodeEngine(),
            sessions=_fake_lp_sessions(),
        )
    with pytest.raises(ValueError):
        synth(
            np.zeros((8, 8, 4), dtype=np.uint8),
            10.0,
            engine=FakeDecodeEngine(),
            sessions=_fake_lp_sessions(),
        )
    with pytest.raises(ValueError):
        synth(
            np.zeros((8, 8, 3), dtype=np.float32),
            10.0,
            engine=FakeDecodeEngine(),
            sessions=_fake_lp_sessions(),
        )


def test_builtin_synthesizer_aux_dir_derivation_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = donor_bank.resolve_view_synthesizer("builtin")
    _patch_fake_face(monkeypatch)
    img = _gradient_image()
    lp_dir = tmp_path / "lp"
    lp_dir.mkdir()
    for name in donor_bank._LP4D_AUX_FILES:
        (lp_dir / name).write_bytes(b"fake")

    captured: dict[str, Path] = {}
    fake_sessions = _fake_lp_sessions()

    def fake_loader(directory: Path) -> dict[str, _FakeLpSession]:
        captured["dir"] = Path(directory)
        return fake_sessions

    monkeypatch.setattr(donor_bank, "_load_lp_aux_sessions", fake_loader)
    engine = FakeDecodeEngine()
    engine.model_path = lp_dir / "warping_spade_4d_fp16.onnx"
    out = synth(img, 12.0, engine=engine)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert captured["dir"] == lp_dir

    # model_path None → dùng _load_ort_4d_engine().liveportrait_dir().
    empty_dir = tmp_path / "lp_empty"
    empty_dir.mkdir()

    class _Module:
        def liveportrait_dir(self) -> Path:
            return empty_dir

    monkeypatch.setattr(donor_bank, "_load_ort_4d_engine", lambda: _Module())
    engine_no_path = FakeDecodeEngine()
    assert engine_no_path.model_path is None
    with pytest.raises(RuntimeError) as exc_info:
        synth(img, 12.0, engine=engine_no_path)
    for name in donor_bank._LP4D_AUX_FILES:
        assert name in str(exc_info.value)


def test_builtin_default_engine_cache_env_key_and_unload_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_face(monkeypatch)
    for key in donor_bank._LP4D_ENGINE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    lp_dir = tmp_path / "lp"
    lp_dir.mkdir()
    for name in donor_bank._LP4D_AUX_FILES:
        (lp_dir / name).write_bytes(b"fake")
    monkeypatch.setenv("IMAGEGUARD_LIVEPORTRAIT_DIR", str(lp_dir))
    sessions = _fake_lp_sessions()
    monkeypatch.setattr(donor_bank, "_load_lp_aux_sessions", lambda d: sessions)

    class _EngineModule:
        def __init__(self) -> None:
            self.created = 0
            self.instances: list[FakeDecodeEngine] = []

        def LivePortrait4DOnnxEngine(self) -> FakeDecodeEngine:
            self.created += 1
            eng = FakeDecodeEngine()
            eng.model_path = None
            self.instances.append(eng)
            return eng

        def liveportrait_dir(self) -> Path:
            return lp_dir

    module = _EngineModule()
    monkeypatch.setattr(donor_bank, "_load_ort_4d_engine", lambda: module)
    synth = donor_bank.resolve_view_synthesizer("builtin")
    img = _gradient_image()

    synth(img, 10.0)
    synth(img, 12.0)
    assert module.created == 1
    assert donor_bank._LP4D_ENGINE_CACHE is not None

    monkeypatch.setenv("IMAGEGUARD_LP4D_PROVIDER", "cpu")
    synth(img, 10.0)
    assert module.created == 2
    assert module.instances[0].close_calls == 1
    assert module.instances[1].close_calls == 0

    assert donor_bank.unload_sessions(keep={"liveportrait_4d_view"}) == []
    assert donor_bank.unload_sessions(keep={"liveportrait_4d"}) == []
    assert donor_bank._LP4D_ENGINE_CACHE is not None
    assert module.instances[1].close_calls == 0

    released = donor_bank.unload_sessions()
    assert released == ["liveportrait_4d_view"]
    assert module.instances[1].close_calls == 1
    assert donor_bank._LP4D_ENGINE_CACHE is None
    assert donor_bank.unload_sessions() == []

    # Engine tiêm vào không bao giờ bị cache hay close bởi unload_sessions.
    injected = FakeDecodeEngine()
    synth(img, 10.0, engine=injected, sessions=sessions)
    assert donor_bank._LP4D_ENGINE_CACHE is None
    assert donor_bank.unload_sessions() == []
    assert injected.close_calls == 0


def test_unload_sessions_keep_matrix_and_aux_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Eng:
        def __init__(self) -> None:
            self.closed = 0

        def close(self) -> None:
            self.closed += 1

    def seed() -> tuple[_Eng, dict[str, Any]]:
        eng = _Eng()
        monkeypatch.setattr(donor_bank, "_LP4D_ENGINE_CACHE", (("k",), eng))
        monkeypatch.setattr(
            donor_bank,
            "_LP4D_AUX_SESSIONS",
            ((Path("."), "x"), {"dummy": object()}),
        )
        return eng, donor_bank._LP4D_AUX_SESSIONS[1]

    eng, aux = seed()
    assert donor_bank.unload_sessions(keep={"liveportrait_4d_aux"}) == []
    assert eng.closed == 0
    assert donor_bank._LP4D_AUX_SESSIONS[1] is aux
    assert donor_bank._LP4D_ENGINE_CACHE[1] is eng

    eng2, aux2 = seed()
    assert donor_bank.unload_sessions(keep={"liveportrait_4d_view"}) == []
    assert eng2.closed == 0
    assert donor_bank._LP4D_AUX_SESSIONS[1] is aux2
    assert donor_bank._LP4D_ENGINE_CACHE[1] is eng2

    eng3, _aux3 = seed()
    released = donor_bank.unload_sessions()
    assert set(released) == {"liveportrait_4d_view", "liveportrait_4d_aux"}
    assert eng3.closed == 1
    assert donor_bank._LP4D_ENGINE_CACHE is None
    assert donor_bank._LP4D_AUX_SESSIONS is None


def test_builtin_default_engine_unavailable_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    class _UnavailableModule:
        def LivePortrait4DOnnxEngine(self) -> Any:
            calls["n"] += 1
            return UnavailableEngine()

    monkeypatch.setattr(donor_bank, "_load_ort_4d_engine", lambda: _UnavailableModule())
    synth = donor_bank.resolve_view_synthesizer("builtin")
    img = _gradient_image()
    sessions = _fake_lp_sessions()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="missing_liveportrait_4d_onnx"):
            synth(img, 10.0, sessions=sessions)
    assert calls["n"] == 2
    assert donor_bank._LP4D_ENGINE_CACHE is None

    def raising_loader() -> Any:
        raise ImportError("no ort")

    monkeypatch.setattr(donor_bank, "_load_ort_4d_engine", raising_loader)
    with pytest.raises(RuntimeError, match="ImportError"):
        synth(img, 10.0, sessions=sessions)


def test_bank_with_builtin_synthesizer_success_writes_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fake_face(monkeypatch)
    lp_dir = tmp_path / "lp"
    lp_dir.mkdir()
    for name in donor_bank._LP4D_AUX_FILES:
        (lp_dir / name).write_bytes(b"fake")
    sessions = _fake_lp_sessions()
    monkeypatch.setattr(donor_bank, "_load_lp_aux_sessions", lambda d: sessions)

    class _Module:
        def LivePortrait4DOnnxEngine(self) -> FakeDecodeEngine:
            eng = FakeDecodeEngine()
            eng.model_path = lp_dir / "warping_spade_4d_fp16.onnx"
            return eng

        def liveportrait_dir(self) -> Path:
            return lp_dir

    monkeypatch.setattr(donor_bank, "_load_ort_4d_engine", lambda: _Module())
    image_path = tmp_path / "donor.png"
    assert cv2.imwrite(str(image_path), _gradient_image())

    def skip_neutralizer(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        return img, {"neutralized": False, "reason": "skip"}

    embedder = FakeEmbedder()
    bank = DonorLatentBank(
        image_path,
        embedder=embedder,
        neutralizer=skip_neutralizer,
        view_synthesizer="builtin",
        engine=UnavailableEngine(),
        cache_dir=tmp_path / "cache",
    )
    meta = bank.metadata
    assert meta["view_synthesizer_provided"] is True
    assert meta["view_synthesizer_id"] == "builtin:liveportrait4d_view_v1"
    assert meta["yaw_views_synthesized"] is True
    assert meta["yaw_synthesis_reason"] == "yaw_view_synthesizer"
    assert meta["yaw_synthesis_failures"] == []
    assert meta["cache_written"] is True
    assert len(embedder.calls) == 5
    unique_rows = {tuple(np.round(row[:4], 5)) for row in bank.embeddings}
    assert len(unique_rows) >= 2

    bank_hit = DonorLatentBank(
        image_path,
        embedder=FakeEmbedder(),
        neutralizer=skip_neutralizer,
        view_synthesizer="builtin",
        engine=UnavailableEngine(),
        cache_dir=tmp_path / "cache",
    )
    assert bank_hit.metadata["cache_hit"] is True
    assert bank_hit.metadata["cache_written"] is False
    assert bank_hit.metadata["view_synthesizer_id"] == "builtin:liveportrait4d_view_v1"
    np.testing.assert_allclose(bank_hit.embeddings, bank.embeddings, atol=1e-7)
