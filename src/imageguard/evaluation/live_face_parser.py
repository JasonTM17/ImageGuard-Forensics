"""Pinned BiSeNet R18 v2 and XSeg for the experimental live mask path.

Keep this module cheap to import from the standalone downloader. No model
loading, conversions or accelerator imports until a session is requested.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

R18_FILENAME = "bisenet_resnet_18.onnx"
R18_SIZE = 53_374_205
R18_SHA256 = "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16"
R18_SIDE = 512
XSEG_SIZE = 70_324_286
XSEG_SHA256 = "c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3"


def _verified_bytes(path: Path, size: int, digest: str) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read(size + 1)
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{path.name} sai kích thước hoặc SHA-256")
    return payload


def compact_r18_model(path: Path, *, half: bool) -> bytes:
    """Verify the exact bytes parsed, drop auxiliary heads, return one label map."""
    payload = _verified_bytes(path, R18_SIZE, R18_SHA256)

    import onnx
    from onnx import TensorProto, helper

    model = onnx.load_model_from_string(payload)
    del payload
    graph = onnx.utils.Extractor(model).extract_model(["input"], ["output"])
    for info in (*graph.graph.input, *graph.graph.output):
        info.type.tensor_type.shape.dim[0].dim_value = 1
    if half:
        from onnxruntime.transformers.float16 import convert_float_to_float16

        graph = convert_float_to_float16(graph, keep_io_types=False)

    # Compare logits on the accelerator, including at tie pixels (first index).
    # Only 256 KiB per frame cross back to the CPU instead of 19 float planes.
    del graph.graph.output[:]
    graph.graph.node.extend([
        helper.make_node("ArgMax", ["output"], ["best"], axis=1, keepdims=0),
        helper.make_node("Cast", ["best"], ["labels"], to=TensorProto.UINT8),
    ])
    graph.graph.output.append(
        helper.make_tensor_value_info("labels", TensorProto.UINT8, [1, R18_SIDE, R18_SIDE])
    )
    return graph.SerializeToString()


def live_xseg_model(path: Path) -> bytes:
    """Keep the six stride-two upsampling stages on CUDA in the live process.

    The pinned export crops only the bottom and right of each ConvTranspose.
    ORT assigns that variant to CPU. The uncropped CUDA ConvTranspose can
    vary between identical frames. Compute four subpixels with a forward
    convolution and interleave them without overlapping output writes.
    """
    from collections import Counter

    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = onnx.load_model_from_string(_verified_bytes(path, XSEG_SIZE, XSEG_SHA256))
    for info in (*graph.graph.input, *graph.graph.output):
        info.type.tensor_type.shape.dim[0].dim_value = 1
    weights = {w.name: w for w in graph.graph.initializer}
    uses = Counter(key for node in graph.graph.node for key in node.input)
    nodes = []
    stages = 0
    for node in graph.graph.node:
        if node.op_type != "ConvTranspose":
            nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if (
            attrs.get("pads") != [0, 0, 1, 1] or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
            or attrs.get("strides") != [2, 2] or attrs.get("kernel_shape") != [3, 3]
            or attrs.get("dilations", [1, 1]) != [1, 1] or "output_shape" in attrs
            or attrs.get("output_padding", [0, 0]) != [0, 0] or len(node.input) != 2
            or attrs.get("group", 1) != 1 or node.domain or len(node.output) != 1
        ):
            raise ValueError("Cấu hình đệm XSeg không tương thích")
        key = node.input[1]
        weight = weights.get(key)
        if (
            weight is None or uses[key] != 1 or weight.data_type != TensorProto.FLOAT
            or len(weight.dims) != 4 or list(weight.dims[-2:]) != [3, 3]
        ):
            raise ValueError("Nhân phóng ảnh XSeg không tương thích")

        # Output 2*i + parity reads input i - tap//2. Pad only the top
        # and left so the four DCR groups cover exactly 2H x 2W.
        src = numpy_helper.to_array(weight)
        channels_in, channels_out = src.shape[:2]
        kernel = np.zeros((4, channels_out, channels_in, 2, 2), dtype=np.float32)
        for y in range(3):
            for x in range(3):
                parity = 2 * (y % 2) + x % 2
                kernel[parity, :, :, 1 - y // 2, 1 - x // 2] = src[:, :, y, x].T
        weight.CopyFrom(numpy_helper.from_array(kernel.reshape(-1, channels_in, 2, 2), key))
        subpixels = f"live_subpixels_{stages}"
        nodes.extend([
            helper.make_node("Conv", node.input, [subpixels], name=node.name, pads=[1, 1, 0, 0], kernel_shape=[2, 2]),
            helper.make_node("DepthToSpace", [subpixels], node.output, blocksize=2, mode="DCR"),
        ])
        stages += 1
    if stages != 6:
        raise ValueError("Số tầng XSeg không tương thích")
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    return graph.SerializeToString()
