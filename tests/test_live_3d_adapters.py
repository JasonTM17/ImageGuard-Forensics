"""Tests for Phase 4 3D-aware generator adapters, GPEN enhancer and lifecycle."""

from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.evaluation import neural_swap as ns
from imageguard.evaluation import swap_goals as sg


@pytest.mark.parametrize("dtype,kind", [(np.float32, "tensor(float)"), (np.float16, "tensor(float16)")])
def test_bisenet18_rgb_normalization_and_compact_labels(monkeypatch, dtype, kind):
    crop = np.random.default_rng(2).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    expected = cv2.resize(crop, (512, 512))[:, :, ::-1].astype(np.float32) / 255
    expected = ((expected - ns._IMAGENET_MEAN) / ns._IMAGENET_STD).transpose(2, 0, 1)
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input", type=kind)])
    monkeypatch.setattr(ns, "_bisenet18_session", lambda: session)

    def run(actual, feed, output_names=None):
        assert actual is session and output_names == ["labels"]
        tensor = feed["input"]
        assert tensor.flags.c_contiguous and tensor.dtype == dtype
        assert tensor.shape == (1, 3, 512, 512)
        np.testing.assert_array_equal(tensor[0], expected.astype(dtype))
        return [np.full((1, 512, 512), 6, np.uint8)]

    monkeypatch.setattr(ns, "_session_run", run)
    labels = ns.predict_bisenet18_classes(crop)
    assert labels.shape == (512, 512) and labels.dtype == np.uint8 and np.all(labels == 6)


def test_bisenet18_rejects_corrupt_weights_before_session(monkeypatch, tmp_path):
    from imageguard.evaluation import live_face_parser as parser

    filename = tmp_path / "fake.onnx"
    with filename.open("xb") as stream:
        stream.write(b"fake")
    monkeypatch.setattr(parser, "R18_SIZE", 4)
    monkeypatch.setattr(ns, "BISENET18_PATH", filename)
    monkeypatch.setattr(ns, "_bisenet18_session_obj", None)
    monkeypatch.setattr(ns, "_make_session", lambda *a, **kw: pytest.fail("unverified model"))
    with pytest.raises(ValueError, match="SHA-256"):
        ns._bisenet18_session()
    assert ns._bisenet18_session_obj is None


def test_bisenet18_compact_graph_keeps_main_output_and_first_tie(monkeypatch, tmp_path):
    import onnx
    from onnx import TensorProto, helper
    from onnx.reference import ReferenceEvaluator

    from imageguard.evaluation import live_face_parser as parser

    def info(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 3, 512, 512])

    graph = helper.make_graph(
        [helper.make_node("Neg", ["input"], ["aux"]), helper.make_node("Identity", ["input"], ["output"])],
        "test",
        [info("input")],
        [info("aux"), info("output")],
    )
    data = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)]).SerializeToString()
    path = tmp_path / "tiny.onnx"
    with path.open("xb") as stream:
        stream.write(data)
    monkeypatch.setattr(parser, "R18_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(parser, "R18_SIZE", len(data))
    compact = onnx.load_model_from_string(parser.compact_r18_model(path, half=False))
    onnx.checker.check_model(compact)
    assert [x.name for x in compact.graph.output] == ["labels"]
    assert not any(n.op_type == "Neg" for n in compact.graph.node)
    x = np.random.default_rng(24).integers(-1, 2, (1, 3, 512, 512)).astype(np.float32)
    labels, = ReferenceEvaluator(compact).run(None, {"input": x})
    assert labels.dtype == np.uint8
    np.testing.assert_array_equal(labels, x.argmax(axis=1))
    assert path.read_bytes() == data


@pytest.mark.parametrize("luma,transparent", [(44, False), (45, True), (140, True)])
def test_bisenet18_clear_lens_excludes_eyelids_from_rim(monkeypatch, luma, transparent):
    classes = np.ones((512, 512), np.uint8)
    centers = (np.array([170, 210]), np.array([342, 210]))
    for x, y in centers:
        cv2.ellipse(classes, (int(x), int(y)), (74, 54), 0, 0, 360, 6, -1)

    def predict(crop, *, require_cuda):
        assert require_cuda
        return classes

    def xseg(crop, size, *, live_cuda):
        assert live_cuda
        mask = np.ones((size, size), np.float32)
        mask[82:128, :] = 0
        mask[145:200, 110:150] = 0
        return mask

    monkeypatch.setattr(ns, "predict_bisenet18_classes", predict)
    monkeypatch.setattr(ns, "_parse_xseg_layer", xseg)
    monkeypatch.setattr(ns, "predict_bisenet_classes", lambda *_: pytest.fail("unexpected R34"))
    sem, _, lens, rim = ns._parse_crop_semantics(
        np.full((256, 256, 3), luma, np.uint8), eye_centers_512=centers, live_r18=True,
    )
    assert rim is not None and rim.max() == 1 and lens is not None
    for eye in (85, 171):
        assert rim[105, eye] == 0
        assert (sem[105, eye] > 0.99) if transparent else (sem[105, eye] < 0.01)
    assert sem[170, 130] < 0.01  # unrelated occluder stays in front


def test_bisenet18_preserves_narrow_moving_occluder_until_display_feather(monkeypatch):
    from imageguard.evaluation.tracker_compositor import _feather_mask

    crop = np.zeros((256, 256, 3), np.uint8)
    labels = np.ones((512, 512), np.uint8)
    monkeypatch.setattr(ns, "predict_bisenet18_classes", lambda *a, **kw: labels)
    occlusion = np.ones((256, 256), np.float32)
    monkeypatch.setattr(ns, "_parse_xseg_layer", lambda *a, **kw: occlusion.copy())
    for x in (86, 145):
        occlusion.fill(1)
        occlusion[55:168, x - 5:x + 6] = 0
        sem, *_ = ns._parse_crop_semantics(crop, live_r18=True)
        assert sem[82, x] == 0 and sem[82, 231 - x] == 1
        alpha = _feather_mask(sem, sigma=2.1, large_mesh_crop=True)
        assert alpha[82, x] < 0.02 and alpha[82, x + 11] > 0.98
        assert 0.1 < alpha[82, x + 5] < 0.5


def test_live_xseg_padding_preserves_corners_and_orientation(monkeypatch, tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    from imageguard.evaluation import live_face_parser as parser

    # Six asymmetric stride-two stages like the pinned model, with small
    # non-symmetric kernels so an off-by-one or mirrored crop is visible.
    nodes, weights = [], []
    for i in range(6):
        kernel = (np.arange(36, dtype=np.float32).reshape(2, 2, 3, 3) % 7 - 3) / 8
        weights.append(numpy_helper.from_array(kernel, f"w{i}"))
        nodes.append(helper.make_node(
            "ConvTranspose", [f"x{i}", f"w{i}"], [f"x{i + 1}"], name=f"up{i}",
            pads=[0, 0, 1, 1], strides=[2, 2], kernel_shape=[3, 3], dilations=[1, 1], auto_pad="NOTSET",
        ))
    graph = helper.make_graph(
        nodes, "xseg-test",
        [helper.make_tensor_value_info("x0", TensorProto.FLOAT, [1, 2, 2, 3])],
        [helper.make_tensor_value_info("x6", TensorProto.FLOAT, [1, 2, 128, 192])],
        initializer=weights,
    )
    original = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    data = original.SerializeToString()
    path = tmp_path / "tiny-xseg.onnx"
    with path.open("xb") as stream:
        stream.write(data)
    monkeypatch.setattr(parser, "XSEG_SIZE", len(data))
    with pytest.raises(ValueError, match="SHA-256"):
        parser.live_xseg_model(path)
    monkeypatch.setattr(parser, "XSEG_SHA256", hashlib.sha256(data).hexdigest())
    adapted = onnx.load_model_from_string(parser.live_xseg_model(path))
    onnx.checker.check_model(adapted)
    assert [n.op_type for n in adapted.graph.node] == ["Conv", "DepthToSpace"] * 6
    # Different channel patterns expose incorrect DCR/CRD ordering.
    feed = {"x0": np.array([[[[1, 0, 2], [3, 0, 4]], [[0, 3, 0], [2, 1, 0]]]], np.float32)}
    ref, = ReferenceEvaluator(original).run(None, feed)
    actual, = ReferenceEvaluator(adapted).run(None, feed)
    np.testing.assert_array_equal(ref, actual)
    assert actual.shape == (1, 2, 128, 192) and path.read_bytes() == data

    # A different stride or shared weight must not silently change the
    # origin or mutate another operation if the pinned export is upgraded.
    for field in ("strides", "shared", "group"):
        bad = onnx.load_model_from_string(data)
        if field == "shared":
            bad.graph.node[3].input[1] = "w0"
        elif field == "group":
            bad.graph.node[-1].attribute.append(helper.make_attribute("group", 2))
        else:
            attr = next(a for a in bad.graph.node[0].attribute if a.name == "strides")
            attr.ints[:] = [1, 2]
        payload = bad.SerializeToString()
        invalid = tmp_path / f"{field}.onnx"
        with invalid.open("xb") as stream:
            stream.write(payload)
        monkeypatch.setattr(parser, "XSEG_SIZE", len(payload))
        monkeypatch.setattr(parser, "XSEG_SHA256", hashlib.sha256(payload).hexdigest())
        with pytest.raises(ValueError, match="XSeg"):
            parser.live_xseg_model(invalid)


@pytest.mark.parametrize("capture", [True, False])
def test_live_xseg_isolated_from_legacy_even_after_graph_failure(monkeypatch, capture):
    from imageguard.forensics.ml import ort_runtime

    sentinel = object()
    monkeypatch.setattr(ns, "_xseg_session_obj", sentinel)
    monkeypatch.setattr(ns, "_live_xseg_session_obj", None)
    monkeypatch.setattr(ns.live_face_parser, "live_xseg_model", lambda path: b"adapted")
    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1" if capture else "0")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    calls = []

    def make(path, *, model_bytes, cuda_graph=False):
        assert path == ns.XSEG_PATH and model_bytes == b"adapted"
        calls.append(cuda_graph)
        return SimpleNamespace(
            graph=cuda_graph,
            get_providers=lambda: ["CUDAExecutionProvider"],
            get_provider_options=lambda: {"CUDAExecutionProvider": {"enable_cuda_graph": "1"}},
        )

    class Runner:
        def __init__(self, session, *, fixed_graph=False):
            self.graph = session.graph
            assert self.graph == fixed_graph

        def run(self, feed, outputs):
            if self.graph:
                raise RuntimeError("simulated capture failure")
            return [feed["input"]]

    monkeypatch.setattr(ns, "_make_session", make)
    monkeypatch.setattr(ort_runtime, "OrtGpuIoRunner", Runner)
    monkeypatch.setattr(ns, "_IO_RUNNERS_FALLBACK", {})
    with ns.live_model_worker():
        session = ns._live_xseg_session()
        for value in (1, 2):
            assert ns._session_run(session, {"input": np.array([value])})[0].item() == value
        assert session is ns._live_xseg_session()
    assert calls == ([True, False] if capture else [False])
    assert ns._xseg_session() is sentinel
    assert ("live_xseg", "_live_xseg_session_obj") in ns._SESSION_GLOBALS


@pytest.mark.parametrize("choice,worker,expected", [
    ("cuda", True, True), ("cuda", False, False), ("cpu", True, False),
])
def test_r18_graph_only_in_cuda_worker(monkeypatch, choice, worker, expected):
    from contextlib import nullcontext

    calls = []

    def graph_data(path, *, half):
        assert half == (choice == "cuda") and path == ns.BISENET18_PATH
        return b"class labels"

    def create(path, *, model_bytes, cuda_graph=False):
        assert path == ns.BISENET18_PATH and model_bytes == b"class labels"
        calls.append(cuda_graph)
        if cuda_graph:
            raise RuntimeError("capture unavailable")
        return object()

    monkeypatch.setattr(ns.live_face_parser, "compact_r18_model", graph_data)
    monkeypatch.setattr(ns, "_make_session", create)
    monkeypatch.setattr(ns, "_bisenet18_session_obj", None)
    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, choice)
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    with ns.live_model_worker() if worker else nullcontext():
        assert ns._bisenet18_session() is ns._bisenet18_session()
    assert calls == ([True, False] if expected else [False])


@pytest.mark.parametrize("size", [256, 512])
@pytest.mark.parametrize("kind", ["none", "tiny", "both", "edge"])
def test_r18_maps_retain_lens_rim_skin_and_eyes(monkeypatch, size, kind):
    rng = np.random.default_rng(812)
    crop = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    labels = np.ones((512, 512), np.uint8)
    labels[:50] = 17
    centers = (np.array([182, 198]), np.array([329, 226]))
    if kind == "both":
        for pt in centers:
            cv2.ellipse(labels, tuple(pt.tolist()), (71, 52), 10, 0, 360, 6, -1)
    elif kind == "edge":
        labels[408:, :137] = 6
    elif kind == "tiny":
        labels[4:14, 16:40] = 6
    labels[172:188, 157:174] = 4
    labels[201:211, 317:333] = 5
    monkeypatch.setattr(ns, "predict_bisenet_classes", lambda _: labels)
    monkeypatch.setattr(ns, "predict_bisenet18_classes", lambda *a, **k: labels)
    ref = ns._parse_bisenet_layer(crop, size, eye_centers_512=centers)
    if kind == "none":
        monkeypatch.setattr(ns, "_eye_exclusion_mask_512", lambda *a, **k: pytest.fail("no glasses"))
    got = ns._parse_bisenet_layer(crop, size, eye_centers_512=centers, live_r18=True)
    for actual, expected in zip(got, ref, strict=True):
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("size", [255, 256, 512])
def test_r18_binary_coverage_at_half_size_and_other_resolutions(size):
    # All 16 possible patterns of a 2x2 footprint, including half-covered edges.
    blocks = ((np.arange(16)[:, None] >> np.arange(4)) & 1).reshape(4, 4, 2, 2)
    block = blocks.transpose(0, 2, 1, 3).reshape(8, 8)
    binary = np.tile(block, (64, 64)).astype(np.uint8)
    expected = cv2.resize(binary.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    actual = ns._resize_binary_512(binary * 255, size)
    np.testing.assert_array_equal(actual, expected, strict=True)
    if size == 256:
        np.testing.assert_array_equal(np.unique(actual), [0, 0.25, 0.5, 0.75, 1])


def test_r18_rim_resize_reuses_the_parser_image(monkeypatch):
    crop = np.random.default_rng(270).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    expected = cv2.resize(crop, (512, 512))
    labels = np.ones((512, 512), np.uint8)
    labels[130:260, 70:360] = 6
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input", type="tensor(float16)")],
        get_providers=lambda: ["CUDAExecutionProvider"],
    )
    calls = []
    resize = cv2.resize

    def traced(img, size, *args, **kwargs):
        out = resize(img, size, *args, **kwargs)
        if img.ndim == 3 and size == (512, 512):
            calls.append(out)
        return out

    monkeypatch.setattr(ns, "_bisenet18_session", lambda: session)
    monkeypatch.setattr(ns, "_session_run", lambda *args: [labels[None]])
    monkeypatch.setattr(ns.cv2, "resize", traced)
    _, _, lens, rim = ns._parse_bisenet_layer(crop, 256, live_r18=True)
    assert lens is not None and rim is not None
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], expected)


def test_clear_lens_hull_uses_outer_points_and_keeps_separate_components(monkeypatch):
    crop = np.full((256, 256, 3), 45, np.uint8)
    lens = np.zeros((256, 256), np.float32)
    lens[:60, :96] = 1
    lens[12:47, 15:74] = 0
    lens[104:108, 179:183] = 1
    lens[175:178, 178:183] = 1
    lens[232:, 208:] = 1
    rim = np.zeros_like(lens)
    expected = np.zeros_like(lens)
    expected[:60, :96] = expected[104:108, 179:183] = expected[232:, 208:] = 1
    expected = cv2.dilate(expected, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    sizes = []
    hull = cv2.convexHull

    def traced(points):
        sizes.append(len(points))
        return hull(points)

    monkeypatch.setattr(ns.cv2, "convexHull", traced)
    actual = ns._clear_glasses_region_mask(crop, lens, rim)
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert len(sizes) == 3 and max(sizes) < 600
    crop[5, 6] = 44
    assert ns._clear_glasses_region_mask(crop, lens, rim) is None


def test_bisenet18_strict_sessions_never_return_partial_masks(monkeypatch):
    crop = np.zeros((256, 256, 3), np.uint8)
    cpu = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(type="tensor(float)", name="input")],
        get_providers=lambda: ["CPUExecutionProvider"],
    )
    monkeypatch.setattr(ns, "_bisenet18_session", lambda: cpu)
    with pytest.raises(RuntimeError, match="CUDA"):
        ns._parse_crop_semantics(crop, live_r18=True)
    monkeypatch.setattr(ns, "predict_bisenet18_classes", lambda *a, **kw: np.ones((512, 512), np.uint8))
    monkeypatch.setattr(ns, "_live_xseg_session", lambda: cpu)
    with pytest.raises(RuntimeError, match="CUDA"):
        ns._parse_crop_semantics(crop, live_r18=True)
    cpu.get_providers = lambda: ["CUDAExecutionProvider"]
    monkeypatch.setattr(ns, "_session_run", lambda *a: [np.full((1, 256, 256, 1), np.nan, np.float32)])
    with pytest.raises(ValueError, match="XSeg"):
        ns._parse_crop_semantics(crop, live_r18=True)


class _Inp:
    def __init__(self, name: str, shape: list[object]) -> None:
        self.name = name
        self.shape = shape


class _GenericSession:
    def __init__(self, *, layout: str = "nchw", norm_scale: float = 1.0) -> None:
        self.layout = layout
        self.norm_scale = norm_scale
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[_Inp]:
        if self.layout == "nchw":
            shape = [1, 3, 256, 256]
        else:
            shape = [1, 256, 256, 3]
        return [_Inp("target", shape), _Inp("source", [1, 512])]

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(feed)
        image = feed["target"]
        assert feed["source"].shape == (1, 512)
        return [image * self.norm_scale]


def test_decode_generator_output_layout_and_ranges() -> None:
    nchw01 = np.full((1, 3, 8, 8), 0.5, np.float32)
    out = ns._decode_generator_output(nchw01, (8, 8))
    assert out.shape == (8, 8, 3) and out.dtype == np.uint8
    assert int(out.mean()) == 128

    nhwc_minus1 = np.linspace(-1.0, 1.0, 4 * 4 * 3, dtype=np.float32).reshape(1, 4, 4, 3)
    out2 = ns._decode_generator_output(nhwc_minus1, (4, 4))
    assert int(out2.min()) <= 2 and int(out2.max()) >= 253

    rgb255 = np.full((1, 3, 4, 4), 255.0, np.float32)
    out3 = ns._decode_generator_output(rgb255, (4, 4))
    assert np.all(out3 == 255)


def test_generic_generator_nchw_nhwc_and_mask() -> None:
    crop = np.random.default_rng(3).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    emb = np.linspace(0, 1, 512, dtype=np.float32).reshape(1, 512)
    sess = _GenericSession(layout="nchw")
    face, mask = ns._run_hififace(sess, emb, crop)
    assert face.shape == crop.shape and mask is None
    assert sess.calls and sess.calls[0]["target"].shape == (1, 3, 256, 256)
    assert float(sess.calls[0]["target"].min()) >= -1.01

    sess2 = _GenericSession(layout="nhwc")
    face2, _ = ns._run_ghost(sess2, emb, crop)
    assert face2.shape == crop.shape
    assert sess2.calls[0]["target"].shape == (1, 256, 256, 3)

    class _MaskedSession(_GenericSession):
        def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            out = super().run(_outputs, feed)
            return [out[0], np.full((1, 1, 256, 256), 0.5, np.float32)]

    face3, mask3 = ns._run_reswapper(_MaskedSession(), emb, crop)
    assert face3.shape == crop.shape
    assert mask3 is not None and mask3.shape == crop.shape[:2]
    assert float(mask3.mean()) == pytest.approx(0.5)


def test_generic_generator_rejects_wrong_embedding_size() -> None:
    crop = np.zeros((256, 256, 3), np.uint8)

    class _Strict(_GenericSession):
        def get_inputs(self) -> list[_Inp]:
            return [_Inp("target", [1, 3, 256, 256]), _Inp("source", [1, 512])]

        def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [feed["target"]]

    with pytest.raises(ValueError):
        ns._run_hififace(_Strict(), np.ones((1, 128), np.float32), crop)


def test_gpen_256_resizes_and_decodes() -> None:
    crop = np.full((200, 180, 3), 90, np.uint8)

    class _Gpen:
        def get_inputs(self) -> list[_Inp]:
            return [_Inp("input", [1, 3, 256, 256])]

        def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert feed["input"].shape == (1, 3, 256, 256)
            return [feed["input"] * 0.5 + 0.5]

    out = ns._run_gpen_256(_Gpen(), crop)
    assert out.shape == crop.shape and out.dtype == np.uint8


def test_alias_normalization_and_new_model_error_messages(monkeypatch, tmp_path) -> None:
    assert ns.normalize_swap_model("hififace_256") == "hififace"
    assert ns.normalize_swap_model("ghost_3") == "ghost3"
    assert ns.normalize_swap_model("reswapper_256") == "reswapper"
    assert ns.normalize_swap_model("gpen_bfr_256") == "gpen"

    monkeypatch.setattr(ns, "ARCFACE_PATH", tmp_path / "arc.onnx")
    monkeypatch.setattr(ns, "ARCFACE_MIN_BYTES", 1)
    (tmp_path / "arc.onnx").write_bytes(b"x")
    monkeypatch.setattr(ns, "HIFI_PATH", tmp_path / "missing_hifi.onnx")
    monkeypatch.setattr(ns, "NEW_GEN_MIN_BYTES", 1)
    assert "hififace_unofficial_256.onnx" in (ns.neural_swap_error("hififace") or "")
    monkeypatch.setattr(ns, "GHOST3_PATH", tmp_path / "missing_ghost3.onnx")
    assert "ghost_3_256.onnx" in (ns.neural_swap_error("ghost3") or "")
    monkeypatch.setattr(ns, "RESWAPPER_PATH", tmp_path / "missing_reswapper.onnx")
    monkeypatch.setattr(ns, "_load_emap", lambda: np.zeros((512, 512), np.float32))
    assert "reswapper_256.onnx" in (ns.neural_swap_error("reswapper") or "")

    # Availability flips when a usable local file exists.
    monkeypatch.setattr(ns, "HIFI_PATH", tmp_path / "hifi.onnx")
    (tmp_path / "hifi.onnx").write_bytes(b"x" * 16)
    assert ns.hififace_available() is True
    assert ns.neural_swap_error("hififace") is None


def test_swap_goals_exposes_3d_presets_and_fail_closed_fallback(monkeypatch) -> None:
    assert sg.SWAP_PRESETS["identity"] == ("inswapper", 2)
    assert sg.SWAP_PRESETS["reconstruction"] == ("hyperswap", 2)
    assert sg.SWAP_PRESETS["3d_shape"] == ("hififace", 1)
    assert sg.SWAP_PRESETS["live_expression"][0] == "ghost"
    assert sg.SWAP_PRESETS["max_identity"] == ("reswapper", 1)
    assert sg.SWAP_PRESETS["full_3d_avatar"] == ("liveportrait4d", 1)

    def fake_error(model: str | None = None) -> str | None:
        if model == "hififace":
            return "missing hififace_unofficial_256.onnx"
        return None if model in {"hyperswap", "inswapper"} else "missing"

    class FakeSwapper:
        def __init__(self, model: str) -> None:
            self.model = model
            self.fallback_info = None

    monkeypatch.setattr(ns, "neural_swap_error", fake_error)
    monkeypatch.setattr(ns, "NeuralFaceSwapper", FakeSwapper)
    with pytest.raises(ValueError, match="không fallback im lặng"):
        sg.build_swapper("3d_shape")
    swapper, boost = sg.build_swapper("3d_shape", allow_fallback=True)
    assert isinstance(swapper, FakeSwapper)
    assert swapper.model == "hyperswap" and boost == 2
    assert swapper.fallback_info["requested"] == "hififace"


def test_unload_swap_sessions_covers_new_globals_and_lazy_modules(monkeypatch) -> None:
    names = {name for name, _attr in ns._SESSION_GLOBALS}
    assert {"hififace", "ghost3", "ghost2", "reswapper", "gpen", "bisenet18"} <= names
    monkeypatch.setattr(ns, "_hifi_session_obj", object())
    monkeypatch.setattr(ns, "_gpen_session_obj", object())
    fake_mod = type(sys)("imageguard.evaluation.face_3dmm")
    released_calls: list[set[str]] = []

    def unload_3d_sessions(keep=None):
        released_calls.append(set(keep or ()))
        return ["scrfd"]

    fake_mod.unload_3d_sessions = unload_3d_sessions  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "imageguard.evaluation.face_3dmm", fake_mod)
    released = ns.unload_swap_sessions(keep={"hififace"})
    assert "hififace" not in released
    assert "gpen" in released
    assert "scrfd" in released
    assert released_calls == [{"hififace"}]
    assert ns._hifi_session_obj is not None  # kept
    assert ns._gpen_session_obj is None


def test_liveportrait_package_is_lazy_importable_without_torch() -> None:
    from imageguard.forensics.ml.liveportrait import ort_4d_engine

    assert callable(getattr(ort_4d_engine, "grid_sample_5d_factorized_np", None))
    assert "torch" not in sys.modules


def test_face_3dmm_registry_unload_releases_only_unkept_sessions(tmp_path, monkeypatch) -> None:
    from imageguard.evaluation import face_3dmm as f3

    monkeypatch.setattr(f3, "_ACTIVE_3D_SESSIONS", {})
    for spec in f3.MODEL_3D_SPECS:
        (tmp_path / spec.filename).write_bytes(b"x")

    class Session:
        pass

    model = f3.Onnx3DModels.discover(
        tmp_path, session_factory=lambda key, _path: Session()
    )
    assert set(model.sessions) == {spec.key for spec in f3.MODEL_3D_SPECS}
    assert f3.unload_3d_sessions(keep={"scrfd"}) == [
        "3ddfa_v2", "1k3d68", "2d106det"
    ]
    assert set(model.sessions) == {"scrfd"}
    assert f3.unload_3d_sessions() == ["scrfd"]
    assert model.sessions == {}
    assert f3.unload_3d_sessions() == []


def test_ort_4d_engine_rejects_chunk_d_mismatch_and_close_releases_session() -> None:
    from imageguard.forensics.ml.liveportrait import ort_4d_engine as engine_mod

    class Input:
        def __init__(self, name: str) -> None:
            self.name = name
            self.type = "tensor(float)"

    class FakeSession:
        def get_inputs(self) -> list[Input]:
            return [Input("f_s"), Input("kp_source"), Input("kp_driving")]

        def get_outputs(self) -> list[Input]:
            return [Input("out")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, _names, _feed):
            return [np.zeros((1, 3, 8, 8), np.float32)]

    engine = engine_mod.LivePortrait4DOnnxEngine(session=FakeSession(), chunk_d=4)
    kp = np.zeros(engine_mod.KEYPOINT_SHAPE, np.float32)
    assert engine.decode(np.zeros(engine_mod.FEATURE_SHAPE, np.float32), kp, kp) is not None
    with pytest.raises(ValueError, match="khác cấu hình export"):
        engine.decode(
            np.zeros(engine_mod.FEATURE_SHAPE, np.float32), kp, kp, chunk_d=2
        )
    engine.close()
    assert engine.available is False and engine.reason == "closed"
    assert engine._session is None and engine._source_cache == {}
    assert engine_mod.unload_sessions() == []


def test_full_3d_avatar_preset_fails_clearly_unless_adapter_exists(monkeypatch) -> None:
    from imageguard.forensics.ml.liveportrait import ort_4d_engine

    monkeypatch.setattr(ort_4d_engine, "liveportrait_4d_available", lambda: True)
    monkeypatch.setattr(
        ns,
        "neural_swap_error",
        lambda model=None: None if model in {"hififace", "hyperswap", "inswapper"} else "missing",
    )

    class FakeSwapper:
        def __init__(self, model: str) -> None:
            self.model = model
            self.fallback_info = None

    monkeypatch.setattr(ns, "NeuralFaceSwapper", FakeSwapper)
    with pytest.raises(ValueError, match="feature_adapter"):
        sg.build_swapper("full_3d_avatar")
    swapper, boost = sg.build_swapper("full_3d_avatar", allow_fallback=True)
    assert isinstance(swapper, FakeSwapper)
    assert swapper.model == "hififace" and boost == 1
    assert swapper.fallback_info["requested"] == "liveportrait4d"
    assert "feature_adapter" in swapper.fallback_info["reason"]


def test_liveportrait4d_swapper_contract_with_injected_adapter_and_engine() -> None:
    from imageguard.forensics.ml.liveportrait import ort_4d_engine as eng

    class FakeEngine:
        available = True

        def __init__(self) -> None:
            self.cached = None
            self.closed = False

        def set_source_cache(self, f_s, kp_source, *, key="default"):
            self.cached = (f_s.copy(), kp_source.copy(), key)
            return key

        def decode_from_cache(self, kp_driving, *, source_key=None, fallback=None):
            assert source_key == "default" and self.cached is not None
            assert fallback is None
            value = float(kp_driving[0, 0, 0])
            return np.full((8, 8, 3), value, np.float32), {
                "available": True, "reason": "ok", "inference_ms": 1.0,
            }

        def close(self) -> None:
            self.closed = True

    class FakeAdapter:
        def extract_source(self, bgr):
            assert bgr.shape == (240, 320, 3)
            return {
                "f_s": np.ones(eng.FEATURE_SHAPE, np.float32),
                "kp_source": np.full(eng.KEYPOINT_SHAPE, 2.0, np.float32),
            }

        def extract_driving(self, bgr, detection=None):
            return {"kp_driving": np.full(eng.KEYPOINT_SHAPE, 50.0, np.float32)}

    engine = FakeEngine()
    swapper = eng.LivePortrait4DSwapper(engine=engine, feature_adapter=FakeAdapter())
    assert swapper.available and swapper.model == "liveportrait4d"
    source = np.full((240, 320, 3), 80, np.uint8)
    prepared = swapper.prepare_source(source)
    assert prepared["key"] == "default"
    assert engine.cached is not None and engine.cached[2] == "default"
    detection = (
        (100, 60, 120, 130), 0.95,
        np.float32([[140, 110], [180, 110], [160, 140], [145, 170], [175, 170]]),
    )
    out, meta = swapper.swap(
        source, prepared, face_detection=detection, yaw_deg=25.0
    )
    assert out.shape == source.shape and out.dtype == np.uint8
    assert meta["engine"] == "liveportrait4d" and meta["swapped"] is True
    assert meta["yaw_deg"] == 25.0
    assert meta["liveportrait"]["reason"] == "ok"
    assert not np.array_equal(out, source)
    swapper.close()
    assert engine.closed is True

    missing = eng.LivePortrait4DSwapper(engine=FakeEngine())
    assert missing.available is False
    with pytest.raises(eng.LivePortrait4DUnavailableError, match="feature_adapter"):
        missing.prepare_source(source)


def test_build_swapper_full_3d_avatar_accepts_injected_adapter() -> None:
    from imageguard.forensics.ml.liveportrait import ort_4d_engine as eng

    class FakeEngine:
        available = True

        def set_source_cache(self, *_a, **_k):
            return "default"

        def close(self) -> None:
            pass

    class FakeAdapter:
        def extract_source(self, _bgr):
            return np.ones(eng.FEATURE_SHAPE, np.float32), np.zeros(eng.KEYPOINT_SHAPE, np.float32)

        def extract_driving(self, _bgr, detection=None):
            return np.zeros(eng.KEYPOINT_SHAPE, np.float32)

    swapper, boost = sg.build_swapper(
        "full_3d_avatar",
        swapper_options={"engine": FakeEngine(), "feature_adapter": FakeAdapter()},
    )
    assert isinstance(swapper, eng.LivePortrait4DSwapper)
    assert swapper.available is True and boost == 1


def test_neural_swap_error_reports_gpen_liveportrait_and_unknown(
    monkeypatch, tmp_path
) -> None:
    from imageguard.forensics.ml.liveportrait import ort_4d_engine

    monkeypatch.setattr(ns, "GPEN_PATH", tmp_path / "missing_gpen.onnx")
    monkeypatch.setattr(ns, "GPEN_MIN_BYTES", 1)
    assert "gpen_bfr_256.onnx" in (ns.neural_swap_error("gpen") or "")
    gpen = tmp_path / "gpen_bfr_256.onnx"
    gpen.write_bytes(b"x" * 16)
    monkeypatch.setattr(ns, "GPEN_PATH", gpen)
    assert ns.neural_swap_error("gpen") is None

    monkeypatch.setattr(ort_4d_engine, "liveportrait_4d_available", lambda: False)
    assert "warping_spade_4d_fp16.onnx" in (ns.neural_swap_error("liveportrait4d") or "")
    monkeypatch.setattr(ort_4d_engine, "liveportrait_4d_available", lambda: True)
    assert ns.neural_swap_error("liveportrait4d") is None
    assert "không hỗ trợ" in (ns.neural_swap_error("bogus_model") or "")


def test_reswapper_emap_prefers_reswapper_file_then_inswapper(monkeypatch) -> None:
    seen: list[object] = []
    own = np.eye(512, dtype=np.float32)
    monkeypatch.setattr(ns, "_read_emap_from", lambda path: seen.append(path) or own)
    monkeypatch.setattr(ns, "_load_emap", lambda: pytest.fail("must not fall back"))
    assert ns._load_reswapper_emap() is own
    assert seen == [ns.RESWAPPER_PATH]

    fallback = np.full((512, 512), 0.5, np.float32)
    monkeypatch.setattr(ns, "_read_emap_from", lambda _path: None)
    monkeypatch.setattr(ns, "_load_emap", lambda: fallback)
    assert ns._load_reswapper_emap() is fallback
