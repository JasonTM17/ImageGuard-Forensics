"""Tests for LivePortrait 4D-ONNX runtime, 5D→4D grid-sample factoring and scripts.

No torch and no model weights are required: all numerical checks run on
synthetic tensors and, when available, a tiny ONNX opset-17 reference graph on
CPU. Package ``__init__.py`` of ``liveportrait`` imports torch modules, so the
torch-free engine module is loaded directly from its file path.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
ENGINE_PATH = REPO / "src" / "imageguard" / "forensics" / "ml" / "liveportrait" / "ort_4d_engine.py"
EXPORT_SCRIPT = REPO / "scripts" / "export_liveportrait_4d_onnx.py"
FINETUNE_SCRIPT = REPO / "scripts" / "finetune_3d_aware_swapper.py"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def eng() -> Any:
    return _load_module(ENGINE_PATH, "_test_liveportrait_ort_4d_engine")


@pytest.fixture(scope="module")
def export_mod() -> Any:
    return _load_module(EXPORT_SCRIPT, "_test_export_liveportrait_4d_onnx")


def _run_script(script: Path, *args: str) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO),
        capture_output=True,
        timeout=120,
        check=False,
    )
    out = proc.stdout.decode("utf-8", errors="replace")
    err = proc.stderr.decode("utf-8", errors="replace")
    return proc.returncode, out + err


def _random_case(seed: int = 20261220) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    feature = rng.normal(size=(2, 3, 4, 5, 6)).astype(np.float32)
    grid = (rng.random((2, 5, 4, 5, 3), dtype=np.float32) * 2.8 - 1.4).astype(
        np.float32
    )
    return feature, grid


# ---------------------------------------------------------------------------
# Pure NumPy math: 5D trilinear vs 4D factorized + micro-tiling
# ---------------------------------------------------------------------------


def test_factorized_matches_5d_trilinear_fp32(eng: Any) -> None:
    feature, grid = _random_case()
    reference = eng.grid_sample_5d_trilinear_np(feature, grid)
    assert reference.shape == (2, 3, 5, 4, 5)
    assert reference.dtype == np.float32
    for chunk_d in (1, 2, 3, 4, 5, 16):
        got = eng.grid_sample_5d_factorized_np(feature, grid, chunk_d=chunk_d)
        assert got.shape == reference.shape
        assert got.dtype == np.float32
        diff = float(np.max(np.abs(got - reference)))
        assert diff < 1e-5, f"chunk_d={chunk_d} diff={diff}"
    report = eng.verify_5d_4d_factorization(feature, grid, chunk_d=4)
    assert report["passed"] is True
    assert report["max_abs_diff"] < 1e-4
    assert report["chunk_d"] == 4


def test_default_chunk_d_is_4(eng: Any) -> None:
    feature, grid = _random_case(7)
    ref = eng.grid_sample_5d_trilinear_np(feature, grid)
    default_out = eng.grid_sample_5d_factorized_np(feature, grid)
    explicit = eng.grid_sample_5d_factorized_np(feature, grid, chunk_d=4)
    np.testing.assert_array_equal(default_out, explicit)
    assert float(np.max(np.abs(default_out - ref))) < 1e-5


def test_micro_tiling_equivalence_and_validation(eng: Any) -> None:
    feature, grid = _random_case(99)
    full = eng.grid_sample_5d_factorized_np(feature, grid, chunk_d=5)
    for chunk_d in (1, 2, 4):
        tiled = eng.grid_sample_5d_factorized_np(feature, grid, chunk_d=chunk_d)
        np.testing.assert_allclose(tiled, full, atol=1e-6, rtol=0.0)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            eng.grid_sample_5d_factorized_np(feature, grid, chunk_d=bad)
    for bad in (1.5, True, "4"):
        with pytest.raises(TypeError):
            eng.grid_sample_5d_factorized_np(feature, grid, chunk_d=bad)
    with pytest.raises(ValueError):
        eng.grid_sample_5d_factorized_np(feature[:, :, :, :, 0], grid)
    with pytest.raises(ValueError):
        eng.grid_sample_5d_factorized_np(feature, grid[:1])


def test_depth_boundary_masks_and_partial_samples(eng: Any) -> None:
    # D=4, H=W=1 → toạ độ (x=0, y=0) rơi đúng tâm pixel duy nhất theo x/y.
    feature = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32).reshape(
        1, 1, 4, 1, 1
    )
    zs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    grid = np.zeros((1, len(zs), 1, 1, 3), dtype=np.float32)
    grid[0, :, 0, 0, 2] = zs
    info = eng.decompose_depth_grid(grid, 4)
    # z=-1 → z_idx=-0.5 → z0=-1 (ngoài), z1=0 (trong), wz=0.5
    assert info["z0"][0, 1, 0, 0] == -1
    assert not info["m0"][0, 1, 0, 0]
    assert info["m1"][0, 1, 0, 0]
    assert info["wz"][0, 1, 0, 0] == pytest.approx(0.5, abs=1e-6)
    # z=1 → z_idx=3.5 → z0=3 (trong), z1=4 (ngoài), wz=0.5
    assert info["z0"][0, 3, 0, 0] == 3
    assert info["m0"][0, 3, 0, 0]
    assert not info["m1"][0, 3, 0, 0]
    # z=-2 (z_idx=-2.5) và z=2 (z_idx=5.5) ngoài hoàn toàn
    assert not info["m0"][0, 0, 0, 0] and not info["m1"][0, 0, 0, 0]
    assert not info["m0"][0, 4, 0, 0] and not info["m1"][0, 4, 0, 0]

    ref = eng.grid_sample_5d_trilinear_np(feature, grid)
    fac = eng.grid_sample_5d_factorized_np(feature, grid, chunk_d=2)
    np.testing.assert_allclose(ref, fac, atol=1e-6)
    got = ref[0, 0, :, 0, 0]
    np.testing.assert_allclose(got, [0.0, 5.0, 25.0, 20.0, 0.0], atol=1e-5)
    assert float(np.max(np.abs(ref - fac))) < 1e-5


def test_bilinear_xy_boundary_zero_padding(eng: Any) -> None:
    # H=1, W=3: giá trị [10, 20, 30]; y=0 → iy=0; kiểm tra biên x.
    feature_4d = np.array([10.0, 20.0, 30.0], dtype=np.float32).reshape(1, 1, 1, 3)
    xs = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    grid_xy = np.zeros((1, 1, len(xs), 2), dtype=np.float32)
    grid_xy[0, 0, :, 0] = xs
    out = eng.grid_sample_4d_bilinear_np(feature_4d, grid_xy)[0, 0, 0]
    # x=-1 → ix=-0.5 → 0.5*v0; x=0 → ix=1.0 → v1; x=1 → ix=2.5 → 0.5*v2
    np.testing.assert_allclose(
        out, [0.0, 0.0, 5.0, 20.0, 15.0, 0.0, 0.0], atol=1e-5
    )
    # Cùng lưới qua phân rã 5D (D=1, z=0)
    feature_5d = feature_4d.reshape(1, 1, 1, 1, 3)
    grid_5d = np.zeros((1, 1, 1, len(xs), 3), dtype=np.float32)
    grid_5d[0, 0, 0, :, 0] = xs
    via_5d = eng.grid_sample_5d_factorized_np(feature_5d, grid_5d, chunk_d=1)
    np.testing.assert_allclose(via_5d[0, 0, 0, 0, :], out, atol=1e-5)


def test_grid_sample_synthetic_identity_translation_and_edge(eng: Any) -> None:
    rng = np.random.default_rng(20261221)
    feature = rng.normal(size=(1, 1, 3, 4, 5)).astype(np.float32)
    d, h, w = feature.shape[2:]
    zs = (2.0 * np.arange(d, dtype=np.float32) + 1.0) / d - 1.0
    ys = (2.0 * np.arange(h, dtype=np.float32) + 1.0) / h - 1.0
    xs = (2.0 * np.arange(w, dtype=np.float32) + 1.0) / w - 1.0
    identity = np.empty((1, d, h, w, 3), np.float32)
    identity[0, :, :, :, 0] = xs[None, None, :]
    identity[0, :, :, :, 1] = ys[None, :, None]
    identity[0, :, :, :, 2] = zs[:, None, None]
    ref = eng.grid_sample_5d_trilinear_np(feature, identity)
    fac = eng.grid_sample_5d_factorized_np(feature, identity, chunk_d=2)
    np.testing.assert_allclose(ref, feature, atol=1e-5)
    np.testing.assert_allclose(fac, feature, atol=1e-5)

    # Dịch +1 pixel theo trục x (4-D) và +1 lát theo trục z (5-D), biên = 0.
    feat_4d = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)
    h4, w4 = feat_4d.shape[2:]
    xs4 = (2.0 * np.arange(w4, dtype=np.float32) + 1.0) / w4 - 1.0
    ys4 = (2.0 * np.arange(h4, dtype=np.float32) + 1.0) / h4 - 1.0
    gx4 = np.empty((1, h4, w4, 2), np.float32)
    gx4[..., 0] = xs4[None, :] + 2.0 / w4
    gx4[..., 1] = ys4[:, None]
    shifted_4d = eng.grid_sample_4d_bilinear_np(feat_4d, gx4)
    expected_4d = feat_4d.copy()
    expected_4d[:, :, :, :-1] = feat_4d[:, :, :, 1:]
    expected_4d[:, :, :, -1] = 0.0
    np.testing.assert_allclose(shifted_4d, expected_4d, atol=1e-5)
    gx_mid = np.array([[[[-0.5, 0.0]]]], dtype=np.float32)
    mid_val = eng.grid_sample_4d_bilinear_np(feat_4d, gx_mid)
    assert mid_val.shape == (1, 1, 1, 1)
    expected_mid = 0.5 * (feat_4d[0, 0, 1, 0] + feat_4d[0, 0, 1, 1])
    assert float(mid_val[0, 0, 0, 0]) == pytest.approx(float(expected_mid), abs=1e-5)

    # Dịch +1 lát theo trục z (5-D): mọi lát output lấy feature z=1; ngoài biên = 0.
    z_translated = identity.copy()
    z_translated[..., 2] = 0.0
    shifted_ref = eng.grid_sample_5d_trilinear_np(feature, z_translated)
    shifted_fac = eng.grid_sample_5d_factorized_np(feature, z_translated, chunk_d=2)
    np.testing.assert_allclose(shifted_fac, shifted_ref, atol=1e-5)
    expected_5d = np.broadcast_to(feature[:, :, 1:2], feature.shape)
    np.testing.assert_allclose(shifted_ref, expected_5d, atol=1e-5)

    z_edge = identity.copy()
    z_edge[..., 2] = 4.0 / float(d)  # iz = 3.0 ngoài D=3 → mọi góc đều ngoài
    edge_ref = eng.grid_sample_5d_trilinear_np(feature, z_edge)
    edge_fac = eng.grid_sample_5d_factorized_np(feature, z_edge, chunk_d=2)
    np.testing.assert_allclose(edge_ref, 0.0, atol=1e-6)
    np.testing.assert_allclose(edge_fac, 0.0, atol=1e-6)


def test_estimate_factorization_tile_memory(eng: Any) -> None:
    fp16 = eng.estimate_factorization_tile()
    assert fp16["chunk_d"] == 4
    assert fp16["sampled_tile_bytes"] == 16_777_216
    assert fp16["sampled_tile_mib"] == 16.0
    assert fp16["full_sampled_mib"] == 64.0
    fp32 = eng.estimate_factorization_tile(itemsize=4)
    assert fp32["sampled_tile_mib"] == 32.0
    assert fp32["full_sampled_mib"] == 128.0


# ---------------------------------------------------------------------------
# ONNX opset 17 factor graph (real GridSample 4D + GatherElements in ORT)
# ---------------------------------------------------------------------------


def test_onnx_opset17_factor_graph_matches_numpy(eng: Any, export_mod: Any, tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    feature, grid = _random_case(4242)
    reference = eng.grid_sample_5d_trilinear_np(feature, grid)
    model = export_mod.build_factorized_grid_sample_model(
        tuple(feature.shape), tuple(grid.shape), chunk_d=4, opset=17
    )
    model_path = tmp_path / "factor_test.onnx"
    onnx.save(model, str(model_path))
    info = export_mod.inspect_onnx_model(model_path)
    opset17 = info["opset"].get("", info["opset"].get("ai.onnx"))
    assert opset17 == 17
    # D_out=5, chunk_d=4 → 2 node GridSample 4-D, 0 node 5-D
    assert info["grid_sample_nodes"] == 2
    assert info["five_d_grid_sample_nodes"] == 0
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    got = session.run(None, {"feature": feature, "grid": grid})[0]
    assert got.shape == reference.shape
    diff = float(np.max(np.abs(got - reference)))
    assert diff < 1e-4, f"ONNX factor graph diff={diff}"


# ---------------------------------------------------------------------------
# Torch-free guarantee
# ---------------------------------------------------------------------------


def test_engine_source_has_no_torch_import(eng: Any) -> None:
    source = ENGINE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert "numpy" in imported


def test_engine_imports_without_torch(eng: Any) -> None:
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('_t', r'{ENGINE_PATH}')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'torch' not in sys.modules\n"
        "assert hasattr(mod, 'grid_sample_5d_factorized_np')\n"
        "print('OK')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert b"OK" in proc.stdout


# ---------------------------------------------------------------------------
# LatencyMeter
# ---------------------------------------------------------------------------


def test_latency_meter_stats_and_validation(eng: Any) -> None:
    meter = eng.LatencyMeter(window=3)
    empty = meter.stats()
    assert empty["count"] == 0 and empty["median_ms"] == 0.0
    for value in (1.0, 2.0, 3.0, 10.0):
        meter.record(value)
    stats = meter.stats()
    assert stats["count"] == 3  # cửa sổ trượt giữ 2,3,10
    assert stats["total_count"] == 4
    assert stats["mean_ms"] == pytest.approx(5.0)
    assert stats["median_ms"] == pytest.approx(3.0)
    assert stats["min_ms"] == pytest.approx(2.0)
    assert stats["max_ms"] == pytest.approx(10.0)
    assert stats["last_ms"] == pytest.approx(10.0)
    assert stats["p95_ms"] >= stats["median_ms"]
    with pytest.raises(ValueError):
        meter.record(-1.0)
    with pytest.raises(ValueError):
        meter.record(float("nan"))
    with pytest.raises(ValueError):
        eng.LatencyMeter(window=0)
    with pytest.raises(TypeError):
        eng.LatencyMeter(window=True)
    meter.reset()
    assert meter.stats()["count"] == 0 and meter.total_count == 0


# ---------------------------------------------------------------------------
# Engine graceful unavailable / fallback / env path lookup / fake session
# ---------------------------------------------------------------------------


class _FakeInput:
    def __init__(self, name: str, type_: str = "tensor(float)") -> None:
        self.name = name
        self.type = type_


class _FakeSession:
    def __init__(
        self,
        names: tuple[str, ...] = ("f_s", "kp_source", "kp_driving"),
        type_: str = "tensor(float)",
        output: np.ndarray | None = None,
    ) -> None:
        self._inputs = [_FakeInput(n, type_) for n in names]
        self._output = output
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[_FakeInput]:
        return list(self._inputs)

    def get_outputs(self) -> list[_FakeInput]:
        return [_FakeInput("image")]

    def get_providers(self) -> list[str]:
        return ["InjectedExecutionProvider"]

    def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append({k: np.asarray(v).copy() for k, v in feed.items()})
        if self._output is not None:
            return [self._output]
        spatial = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(1, 1, 8, 8)
        return [np.repeat(spatial, 3, axis=1)]


def test_missing_model_is_graceful_and_fallback_works(eng: Any, tmp_path: Path) -> None:
    missing = tmp_path / "missing_4d.onnx"
    engine = eng.LivePortrait4DOnnxEngine(missing)
    assert engine.available is False
    assert engine.reason == "missing_liveportrait_4d_onnx"
    assert engine.injected_session is False
    assert "missing_4d.onnx" in engine.reason_detail
    with pytest.raises(eng.LivePortrait4DUnavailableError):
        engine.decode(
            np.zeros(eng.FEATURE_SHAPE, np.float32),
            np.zeros(eng.KEYPOINT_SHAPE, np.float32),
            np.zeros(eng.KEYPOINT_SHAPE, np.float32),
        )
    with pytest.raises(eng.LivePortrait4DUnavailableError):
        eng.LivePortrait4DOnnxEngine(missing, allow_missing=False)

    kp = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    f_s = np.zeros(eng.FEATURE_SHAPE, np.float32)
    img, meta = engine.decode_with_meta(f_s, kp, kp)
    assert img is None
    assert meta["available"] is False
    assert meta["reason"] == "missing_liveportrait_4d_onnx"
    assert meta["used_fallback"] is False

    called: list[tuple[Any, ...]] = []

    def fallback(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        called.append((a.shape, b.shape, c.shape))
        return np.full((4, 4, 3), 7.0, dtype=np.float32)

    fb_img, fb_meta = engine.decode_with_meta(f_s, kp, kp, fallback=fallback)
    assert fb_img is not None and fb_img.shape == (4, 4, 3)
    assert len(called) == 1
    assert fb_meta["used_fallback"] is True
    assert fb_meta["fallback_ok"] is True
    assert fb_meta["fallback_reason"] == "missing_liveportrait_4d_onnx"
    assert fb_meta["available"] is False

    def broken(_a: np.ndarray, _b: np.ndarray, _c: np.ndarray) -> np.ndarray:
        raise RuntimeError("fallback failed")

    bad_img, bad_meta = engine.decode_with_meta(f_s, kp, kp, fallback=broken)
    assert bad_img is None
    assert bad_meta["fallback_ok"] is False
    assert "RuntimeError" in bad_meta["fallback_error"]

    status = eng.liveportrait_4d_status(missing)
    assert status["available"] is False
    assert status["sha256"] is None
    assert status["size_bytes"] == 0
    assert eng.liveportrait_4d_available(missing) is False
    assert engine.warmup() is None
    assert engine.latency_stats()["count"] == 0


def test_model_path_env_override_and_status_sha_not_fabricated(
    eng: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(eng.LIVEPORTRAIT_ONNX_ENV, raising=False)
    monkeypatch.delenv(eng.LIVEPORTRAIT_DIR_ENV, raising=False)
    default_path = eng.resolve_liveportrait_4d_onnx_path()
    assert default_path.parent == eng.liveportrait_dir()
    assert default_path.name == eng.DEFAULT_ONNX_NAME
    assert eng.liveportrait_dir().as_posix().endswith("models/liveportrait")

    fake_dir = tmp_path / "lp_custom"
    fake_dir.mkdir()
    monkeypatch.setenv(eng.LIVEPORTRAIT_DIR_ENV, str(fake_dir))
    assert eng.liveportrait_dir() == fake_dir
    assert eng.resolve_liveportrait_4d_onnx_path() == fake_dir / eng.DEFAULT_ONNX_NAME

    fake_onnx = tmp_path / "custom.onnx"
    payload = b"abc-not-a-real-model"
    fake_onnx.write_bytes(payload)
    monkeypatch.setenv(eng.LIVEPORTRAIT_ONNX_ENV, str(fake_onnx))
    assert eng.resolve_liveportrait_4d_onnx_path() == fake_onnx
    assert eng.liveportrait_4d_available() is True
    status = eng.liveportrait_4d_status(include_sha256=True)
    assert status["available"] is True
    assert status["size_bytes"] == len(payload)
    assert status["sha256"] == hashlib.sha256(payload).hexdigest()
    assert status["sha256"] != "0" * 64

    # File rác không phải ONNX: constructor fallback an toàn, không raise.
    broken = eng.LivePortrait4DOnnxEngine(fake_onnx)
    assert broken.available is False
    assert broken.reason.startswith("session_init_failed:")


def test_engine_fake_session_decode_and_input_alias_mapping(eng: Any) -> None:
    fake = _FakeSession(names=("x_d", "feature_3d", "x_s"))
    engine = eng.LivePortrait4DOnnxEngine(session=fake, chunk_d=4)
    assert engine.available is True
    assert engine.reason == "ok"
    assert engine.injected_session is True
    assert engine.providers == ["InjectedExecutionProvider"]

    f_s = np.zeros(eng.FEATURE_SHAPE, np.float32)
    f_s[0, 0, 0, 0, 0] = 1.5
    kp_s = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    kp_s[0, 0, 0] = 2.0
    kp_d = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    kp_d[0, 0, 0] = 3.0

    rgb = engine.decode(f_s, kp_s, kp_d)
    assert rgb.shape == (8, 8, 3)
    assert rgb.dtype == np.float32
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 255.0
    assert rgb[0, 0].tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-4)
    assert rgb[-1, -1].tolist() == pytest.approx([255.0, 255.0, 255.0], abs=1e-3)

    assert len(fake.calls) == 1
    feed = fake.calls[0]
    assert set(feed) == {"feature_3d", "x_s", "x_d"}
    assert feed["feature_3d"].shape == eng.FEATURE_SHAPE
    assert feed["feature_3d"][0, 0, 0, 0, 0] == pytest.approx(1.5)
    assert feed["x_s"][0, 0, 0] == pytest.approx(2.0)
    assert feed["x_d"][0, 0, 0] == pytest.approx(3.0)
    assert feed["feature_3d"].dtype == np.float32

    img, meta = engine.decode_with_meta(f_s, kp_s, kp_d)
    assert img is not None
    assert meta["available"] is True
    assert meta["used_fallback"] is False
    assert meta["reason"] == "ok"
    assert meta["provider"] == "InjectedExecutionProvider"
    assert meta["inference_ms"] >= 0.0
    assert meta["chunk_d"] == 4
    stats = engine.latency_stats()
    assert stats["count"] == 2
    assert stats["median_ms"] >= 0.0
    engine.reset_latency()
    assert engine.latency_stats()["count"] == 0

    with pytest.raises(ValueError):
        engine.decode(f_s[:, :, :, :, :1], kp_s, kp_d)
    with pytest.raises(ValueError):
        engine.decode(f_s, kp_s[:0], kp_d)
    bad_f = f_s.copy()
    bad_f[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        engine.decode(bad_f, kp_s, kp_d)
    with pytest.raises(ValueError):
        engine.decode(f_s, kp_s, kp_d, chunk_d=0)
    with pytest.raises(TypeError):
        engine.decode(f_s, kp_s, kp_d, chunk_d=True)
    with pytest.raises(ValueError):
        engine.decode_with_meta(None, kp_s, kp_d)
    assert engine.warmup(1) is not None


def test_engine_casts_to_float16_session_inputs(eng: Any) -> None:
    fake = _FakeSession(type_="tensor(float16)")
    engine = eng.LivePortrait4DOnnxEngine(session=fake)
    kp = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    f_s = np.zeros(eng.FEATURE_SHAPE, np.float32)
    engine.decode(f_s, kp, kp)
    feed = fake.calls[0]
    assert all(v.dtype == np.float16 for v in feed.values())


def test_engine_source_feature_cache(eng: Any) -> None:
    fake = _FakeSession()
    engine = eng.LivePortrait4DOnnxEngine(session=fake)
    f_s = np.zeros(eng.FEATURE_SHAPE, np.float32)
    f_s[0, 0, 0, 0, 0] = 4.0
    kp_s = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    kp_s[0, 1, 0] = 5.0
    kp_d = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    kp_d[0, 2, 0] = 6.0

    assert engine.set_source_cache(f_s, kp_s, key="donor_a") == "donor_a"
    f_s[...] = 99.0  # mutate sau khi cache — bản cache phải giữ giá trị gốc
    kp_s[...] = 99.0
    cached_f, cached_kp = engine.get_source_cache("donor_a")
    assert cached_f[0, 0, 0, 0, 0] == pytest.approx(4.0)
    assert cached_kp[0, 1, 0] == pytest.approx(5.0)
    cached_f[...] = -1.0  # mutate bản copy không ảnh hưởng cache
    assert engine.get_source_cache("donor_a")[0][0, 0, 0, 0, 0] == pytest.approx(4.0)

    img, meta = engine.decode_from_cache(kp_d)
    assert img is not None and meta["available"] is True
    feed = fake.calls[-1]
    assert feed["f_s"][0, 0, 0, 0, 0] == pytest.approx(4.0)
    assert feed["kp_source"][0, 1, 0] == pytest.approx(5.0)
    assert feed["kp_driving"][0, 2, 0] == pytest.approx(6.0)

    # Không có cache key yêu cầu → meta None lỗi rõ, không raise
    img2, meta2 = engine.decode_from_cache(kp_d, source_key="nope")
    assert img2 is None and meta2["reason"] == "source_cache_miss"
    engine.clear_source_cache()
    with pytest.raises(KeyError):
        engine.get_source_cache()
    with pytest.raises(ValueError):
        engine.set_source_cache(f_s, kp_s, key="")


def test_engine_source_cache_isolation_and_clear_active_fails_closed(eng: Any) -> None:
    fake = _FakeSession()
    engine = eng.LivePortrait4DOnnxEngine(session=fake)
    kp_d = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    kp_d[0, 2, 0] = 6.0
    f_a = np.zeros(eng.FEATURE_SHAPE, np.float32)
    f_a[0, 0, 0, 0, 0] = 1.5
    f_b = np.zeros(eng.FEATURE_SHAPE, np.float32)
    f_b[0, 0, 0, 0, 0] = 2.5
    kp_a = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    kp_a[0, 1, 0] = 3.0
    kp_b = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    kp_b[0, 1, 0] = 4.0

    engine.set_source_cache(f_a, kp_a, key="a")
    engine.set_source_cache(f_b, kp_b, key="b")

    img_a, meta_a = engine.decode_from_cache(kp_d, source_key="a")
    assert img_a is not None and meta_a["reason"] == "ok"
    assert fake.calls[-1]["f_s"][0, 0, 0, 0, 0] == pytest.approx(1.5)
    assert fake.calls[-1]["kp_source"][0, 1, 0] == pytest.approx(3.0)

    img_b, meta_b = engine.decode_from_cache(kp_d, source_key="b")
    assert img_b is not None and meta_b["reason"] == "ok"
    assert fake.calls[-1]["f_s"][0, 0, 0, 0, 0] == pytest.approx(2.5)
    assert fake.calls[-1]["kp_source"][0, 1, 0] == pytest.approx(4.0)

    # source_key=None dùng nguồn active gần nhất ("b")
    engine.decode_from_cache(kp_d)
    assert fake.calls[-1]["f_s"][0, 0, 0, 0, 0] == pytest.approx(2.5)

    # Xoá active "b" KHÔNG được âm thầm promote "a" — phải fail-closed cache miss.
    engine.clear_source_cache("b")
    miss_img, miss_meta = engine.decode_from_cache(kp_d)
    assert miss_img is None and miss_meta["reason"] == "source_cache_miss"
    assert len(fake.calls) == 3
    img_a2, _ = engine.decode_from_cache(kp_d, source_key="a")
    assert img_a2 is not None
    assert fake.calls[-1]["f_s"][0, 0, 0, 0, 0] == pytest.approx(1.5)

    engine.clear_source_cache("a")
    with pytest.raises(KeyError):
        engine.get_source_cache()


def test_engine_selects_image_output_and_handles_channel_layouts(eng: Any) -> None:
    class MultiOutputSession(_FakeSession):
        def __init__(self, outputs: list[tuple[str, np.ndarray]]) -> None:
            super().__init__()
            self._named = outputs

        def get_outputs(self) -> list[_FakeInput]:
            return [_FakeInput(name) for name, _ in self._named]

        def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.calls.append({k: np.asarray(v).copy() for k, v in feed.items()})
            return [arr.copy() for _, arr in self._named]

    kp = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    f_s = np.zeros(eng.FEATURE_SHAPE, np.float32)
    image = np.linspace(0.0, 1.0, 3 * 4 * 5, dtype=np.float32).reshape(1, 3, 4, 5)
    expected = np.transpose(image[0], (1, 2, 0)) * 255.0

    # Output ảnh đứng sau "aux": phải chọn đúng output tên "image".
    multi = MultiOutputSession(
        [("aux", np.full((1, 2, 2, 3), 0.1, np.float32)), ("image", image)]
    )
    engine_multi = eng.LivePortrait4DOnnxEngine(session=multi)
    rgb = engine_multi.decode(f_s, kp, kp)
    assert rgb.shape == (4, 5, 3)
    np.testing.assert_allclose(rgb, expected, atol=1e-4)

    # Channel-first và channel-last cho cùng ảnh RGB; H=3 channel-last không bị nhầm.
    ch_last = np.transpose(image, (0, 2, 3, 1))
    engine_last = eng.LivePortrait4DOnnxEngine(
        session=MultiOutputSession([("image", ch_last)])
    )
    np.testing.assert_allclose(engine_last.decode(f_s, kp, kp), expected, atol=1e-4)

    short_h = np.linspace(0.0, 1.0, 3 * 5 * 3, dtype=np.float32).reshape(1, 3, 5, 3)
    engine_short = eng.LivePortrait4DOnnxEngine(
        session=MultiOutputSession([("image", short_h)])
    )
    rgb_short = engine_short.decode(f_s, kp, kp)
    assert rgb_short.shape == (3, 5, 3)
    np.testing.assert_allclose(
        rgb_short, short_h[0].astype(np.float32) * 255.0, atol=1e-4
    )

    bad = MultiOutputSession([("image", np.zeros((1, 4, 5), np.float32))])
    with pytest.raises(ValueError, match="3 kênh"):
        eng.LivePortrait4DOnnxEngine(session=bad).decode(f_s, kp, kp)


def test_engine_close_is_idempotent_and_fails_closed_after_close(eng: Any) -> None:
    class CloseableSession(_FakeSession):
        def __init__(self) -> None:
            super().__init__()
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    fake = CloseableSession()
    engine = eng.LivePortrait4DOnnxEngine(session=fake)
    kp = np.zeros(eng.KEYPOINT_SHAPE, np.float32)
    f_s = np.zeros(eng.FEATURE_SHAPE, np.float32)
    engine.set_source_cache(f_s, kp, key="donor")
    assert engine.decode(f_s, kp, kp) is not None
    assert engine.latency_stats()["count"] == 1

    engine.close()
    assert fake.close_calls == 1
    assert engine.available is False and engine.reason == "closed"
    assert engine._session is None and engine._source_cache == {}
    engine.close()
    assert fake.close_calls == 1

    with pytest.raises(eng.LivePortrait4DUnavailableError, match="closed"):
        engine.decode(f_s, kp, kp)
    img, meta = engine.decode_with_meta(f_s, kp, kp)
    assert img is None and meta["available"] is False and meta["reason"] == "closed"
    img_c, meta_c = engine.decode_from_cache(kp)
    assert img_c is None and meta_c["reason"] == "closed"
    assert engine.warmup(1) is None
    assert len(fake.calls) == 1


def test_engine_invalid_injected_session_graceful(eng: Any) -> None:
    class _Bad:
        def get_inputs(self) -> list[Any]:
            return [_FakeInput("only_one")]

        def run(self, *_a: Any, **_k: Any) -> list[np.ndarray]:
            return []

    engine = eng.LivePortrait4DOnnxEngine(session=_Bad())
    assert engine.available is False
    assert engine.reason.startswith("invalid_session:")
    with pytest.raises(eng.LivePortrait4DUnavailableError):
        eng.LivePortrait4DOnnxEngine(session=_Bad(), allow_missing=False)


# ---------------------------------------------------------------------------
# Paste alignment / feather / RGB-BGR + swapper lifecycle
# ---------------------------------------------------------------------------


def _synthetic_detection(
    *,
    frame_shape: tuple[int, int] = (360, 480),
    offset: tuple[float, float] = (200.0, 100.0),
    scale: float = 0.5,
) -> tuple[tuple[tuple[int, int, int, int], float, np.ndarray], np.ndarray]:
    from imageguard.evaluation.neural_swap import ARC128_DST

    dst = (ARC128_DST.astype(np.float32) * 2.0)
    pts = (dst * np.float32(scale) + np.float32(offset)).astype(np.float32)
    h, w = frame_shape
    bbox = (int(offset[0] - 10), int(offset[1] - 10), int(w * 0.3), int(h * 0.4))
    return (bbox, 0.99, pts), dst


def test_paste_liveportrait_crop_lands_landmarks_inside_roi_and_feathers(
    eng: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv2 = pytest.importorskip("cv2")
    detection, dst = _synthetic_detection()
    pts = detection[2]
    frame = np.empty((360, 480, 3), np.uint8)
    frame[:, :] = (20, 30, 40)

    crop = np.zeros((256, 256, 3), np.float32)
    for x, y in dst:
        cv2.circle(
            crop, (round(float(x)), round(float(y))), 5,
            (255.0, 255.0, 255.0), -1,
        )
    out = eng._paste_liveportrait_crop(frame, crop, detection)
    assert out.shape == frame.shape and out.dtype == np.uint8
    for x, y in pts:
        xi, yi = round(float(x)), round(float(y))
        patch = out[yi - 2 : yi + 3, xi - 2 : xi + 3]
        assert int(patch.max()) >= 240, f"landmark dot lệch tại {(xi, yi)}"

    # Mask feather phải nằm trong ROI crop đã biến đổi (x 200..328, y 100..228)
    # và bằng 0 đúng tại biên crop — không còn seam cứng ở biên trên/dưới.
    changed = np.any(out != frame, axis=2)
    ys, xs = np.where(changed)
    assert xs.min() >= 200 and xs.max() <= 328
    assert ys.min() >= 100 and ys.max() <= 228
    assert np.array_equal(out[0, 0], frame[0, 0])
    for row, col in ((164, 200), (100, 264), (164, 328), (228, 264)):
        assert np.array_equal(out[row, col], frame[row, col]), (row, col)

    # Channel-first (3,H,W) và batch (1,3,H,W) cho cùng kết quả channel-last.
    out_chw = eng._paste_liveportrait_crop(frame, crop.transpose(2, 0, 1), detection)
    out_nchw = eng._paste_liveportrait_crop(frame, crop.transpose(2, 0, 1)[None], detection)
    assert np.array_equal(out, out_chw)
    assert np.array_equal(out, out_nchw)

    # Crop khác kích thước được resize về 256 và vẫn ghép đúng.
    small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    out_small = eng._paste_liveportrait_crop(frame, small, detection)
    assert out_small.shape == frame.shape and np.any(out_small != frame)

    # Validation shape/rỗng và fail-closed khi không có mặt.
    with pytest.raises(ValueError, match="target_bgr"):
        eng._paste_liveportrait_crop(np.zeros((10, 10), np.uint8), crop, detection)
    with pytest.raises(ValueError, match="target_bgr"):
        eng._paste_liveportrait_crop(np.zeros((10, 10, 4), np.uint8), crop, detection)
    with pytest.raises(ValueError, match="target_bgr"):
        eng._paste_liveportrait_crop(np.zeros((0, 10, 3), np.uint8), crop, detection)
    with pytest.raises(ValueError, match="3-4 chiều"):
        eng._paste_liveportrait_crop(frame, np.zeros((256, 256), np.float32), detection)
    with pytest.raises(ValueError, match="3 kênh"):
        eng._paste_liveportrait_crop(frame, np.zeros((256, 256, 4), np.float32), detection)
    with pytest.raises(ValueError, match="rỗng"):
        eng._paste_liveportrait_crop(frame, np.zeros((0, 256, 3), np.float32), detection)
    def _no_face(_img: Any) -> None:
        return None

    monkeypatch.setattr(
        "imageguard.forensics.ml.face_detect.detect_primary_face_details",
        _no_face,
    )
    with pytest.raises(ValueError, match="Không phát hiện"):
        eng._paste_liveportrait_crop(frame, crop, None)


def test_paste_liveportrait_crop_rgb_to_bgr_channel_order(eng: Any) -> None:
    detection, _dst = _synthetic_detection()
    frame = np.empty((360, 480, 3), np.uint8)
    frame[:, :] = (20, 30, 40)
    center_row, center_col = 164, 264
    nose_x, nose_y = [round(float(v)) for v in detection[2][2]]
    for rgb, expected_bgr in (
        ((255.0, 0.0, 0.0), (0, 0, 255)),
        ((0.0, 255.0, 0.0), (0, 255, 0)),
        ((0.0, 0.0, 255.0), (255, 0, 0)),
    ):
        crop = np.zeros((256, 256, 3), np.float32)
        crop[:, :] = rgb
        out = eng._paste_liveportrait_crop(frame, crop, detection)
        assert out[center_row, center_col].tolist() == list(expected_bgr)
        assert out[nose_y, nose_x].tolist() == list(expected_bgr)


def test_liveportrait4d_swapper_cache_isolation_repeat_stability_and_close(eng: Any) -> None:
    class FakeEngine:
        def __init__(self) -> None:
            self.available = True
            self.reason = "ok"
            self.reason_detail = "injected_session"
            self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            self.active: str | None = None
            self.closed = 0

        def set_source_cache(self, f_s, kp_source, *, key="default"):
            self.cache[key] = (f_s.copy(), kp_source.copy())
            self.active = key
            return key

        def decode_from_cache(self, kp_driving, *, source_key=None, fallback=None):
            key = self.active if source_key is None else source_key
            if key not in self.cache:
                return None, {
                    "available": True,
                    "reason": "source_cache_miss",
                    "detail": "missing cached donor",
                }
            feat, _kp = self.cache[key]
            value = float(feat[0, 0, 0, 0, 0])
            return np.full((8, 8, 3), value, np.float32), {
                "available": True,
                "reason": "ok",
                "inference_ms": 1.0,
                "source_key": key,
            }

        def close(self) -> None:
            self.closed += 1
            self.available = False
            self.reason = "closed"
            self.reason_detail = "engine closed"

    class FakeAdapter:
        def __init__(self) -> None:
            self.source_calls = 0
            self.driving_calls = 0

        def extract_source(self, bgr):
            self.source_calls += 1
            marker = float(bgr[0, 0, 0])
            return {
                "f_s": np.full(eng.FEATURE_SHAPE, marker, np.float32),
                "kp_source": np.full(eng.KEYPOINT_SHAPE, marker, np.float32),
                "meta": {"marker": marker},
            }

        def extract_driving(self, bgr, detection=None):
            self.driving_calls += 1
            return {"kp_driving": np.full(eng.KEYPOINT_SHAPE, 5.0, np.float32)}

    detection, _dst = _synthetic_detection()
    # Target frame 360x480 dùng detection tổng hợp; background 90.
    target = np.empty((360, 480, 3), np.uint8)
    target[:, :] = 90
    source_a = np.full((360, 480, 3), 10, np.uint8)
    source_b = np.full((360, 480, 3), 200, np.uint8)

    engine = FakeEngine()
    adapter = FakeAdapter()
    swapper = eng.LivePortrait4DSwapper(engine=engine, feature_adapter=adapter)
    assert swapper.available is True
    assert swapper.unavailable_reason == "injected_session"

    prepared_a = swapper.prepare_source(source_a)
    prepared_b = swapper.prepare_source(source_b, key="b")
    assert prepared_a["key"] == "default" and prepared_b["key"] == "b"
    assert engine.cache["default"][0][0, 0, 0, 0, 0] == pytest.approx(10.0)
    assert engine.cache["b"][0][0, 0, 0, 0, 0] == pytest.approx(200.0)

    # Mutate returned dict không được đụng cache engine.
    prepared_a["f_s"][...] = -1.0
    out_a, meta_a = swapper.swap(target, prepared_a, face_detection=detection)
    assert meta_a["engine"] == "liveportrait4d" and meta_a["swapped"] is True
    assert meta_a["liveportrait"]["source_key"] == "default"
    assert out_a.shape == target.shape and out_a.dtype == np.uint8
    assert engine.cache["default"][0][0, 0, 0, 0, 0] == pytest.approx(10.0)

    out_b, meta_b = swapper.swap(target, prepared_b, face_detection=detection)
    assert meta_b["liveportrait"]["source_key"] == "b"
    assert float(out_a.mean()) < float(out_b.mean())

    # Lặp lại cùng đầu vào phải ổn định từng pixel.
    out_a2, meta_a2 = swapper.swap(target, prepared_a, face_detection=detection)
    assert np.array_equal(out_a, out_a2)
    assert meta_a2["liveportrait"]["source_key"] == "default"

    with pytest.raises(eng.LivePortrait4DUnavailableError, match="source_cache_miss"):
        swapper.swap(target, {"key": "missing"}, face_detection=detection)
    drv_before = adapter.driving_calls

    swapper.close()
    assert engine.closed == 1
    assert swapper.available is False
    assert "closed" in swapper.unavailable_reason
    swapper.close()
    assert engine.closed == 1
    with pytest.raises(eng.LivePortrait4DUnavailableError, match="closed"):
        swapper.prepare_source(source_a)
    with pytest.raises(eng.LivePortrait4DUnavailableError, match="closed"):
        swapper.swap(target, prepared_a, face_detection=detection)
    assert adapter.source_calls == 2
    assert adapter.driving_calls == drv_before

    # Engine unavailable: fail-closed rõ ràng, không gọi adapter.
    down_engine = FakeEngine()
    down_engine.available = False
    down_engine.reason = "missing_liveportrait_4d_onnx"
    down_engine.reason_detail = "Thiếu warping_spade_4d_fp16.onnx"
    down_adapter = FakeAdapter()
    down = eng.LivePortrait4DSwapper(engine=down_engine, feature_adapter=down_adapter)
    assert down.available is False
    assert "Thiếu" in down.unavailable_reason
    with pytest.raises(eng.LivePortrait4DUnavailableError, match="Thiếu"):
        down.prepare_source(source_a)
    with pytest.raises(eng.LivePortrait4DUnavailableError, match="Thiếu"):
        down.swap(target, {"key": "default"}, face_detection=detection)
    assert down_adapter.source_calls == 0 and down_adapter.driving_calls == 0


# ---------------------------------------------------------------------------
# Scripts: export self-test / blocked without torch; finetune check
# ---------------------------------------------------------------------------


def test_export_script_self_test_without_torch() -> None:
    rc, out = _run_script(EXPORT_SCRIPT, "--self-test")
    assert rc == 0, out
    assert "[PASS] numpy 5D->4D chunk_d=4" in out
    assert "16.0 MiB" in out
    if "onnxruntime" in sys.modules or importlib.util.find_spec("onnxruntime"):
        assert "[PASS] onnx opset17 factor graph" in out
    if importlib.util.find_spec("torch") is None:
        assert "[NOT_RUN] torch" in out


def test_export_script_blocks_without_torch() -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch present in this interpreter — blocked path not applicable")
    rc, out = _run_script(EXPORT_SCRIPT)
    assert rc == 2
    assert "[BLOCKED]" in out
    assert "torch" in out
    assert "warping_spade" not in out  # không tuyên bố đã xuất model


def test_finetune_script_check_dry_run_and_blocked() -> None:
    rc, out = _run_script(FINETUNE_SCRIPT, "--check")
    assert rc == 0, out
    for symbol in ("L_id", "L_3dmm", "L_blink", "L_gaze", "L_lip", "L_temporal"):
        assert symbol in out
    assert "[LOSS 6/6]" in out
    assert "Total loss:" in out
    if importlib.util.find_spec("torch") is None:
        assert "BLOCKED" in out
        assert "NOT_RUN" in out
        rc2, out2 = _run_script(FINETUNE_SCRIPT, "--dry-run")
        assert rc2 == 0, out2
        assert "[DRY-RUN]" in out2 and "KHÔNG chạy huấn luyện" in out2
        rc3, out3 = _run_script(FINETUNE_SCRIPT)
        assert rc3 == 2
        assert "[BLOCKED]" in out3 and "[NOT_RUN]" in out3
    else:
        assert "NOT_RUN" in out or "BLOCKED" in out
