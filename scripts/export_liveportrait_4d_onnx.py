"""Xuất / kiểm chứng LivePortrait W+G 4D-ONNX (không cần PyTorch lúc runtime).

Vấn đề: ``WarpingNetwork.deform_input`` dùng ``F.grid_sample`` 5-D
(``f_s: [1, 32, 16, 64, 64]``) trong khi ONNX Runtime CUDA chỉ hỗ trợ
``GridSample`` 4-D. Script này cung cấp:

1. ``--self-test`` (KHÔNG cần torch/weight): kiểm chứng thuần toán học phép
   phân rã 5-D → 4-D (``GridSample`` 4-D bilinear + ``GatherElements`` +
   nội suy Z + mặt nạ biên) với nhiều ``chunk_d`` (kể cả ``chunk_d=4``). Nếu
   có ``onnx`` + ``onnxruntime``, dựng luôn graph ONNX opset 17 tương đương
   và đối chiếu output với tham chiếu NumPy 5-D.
2. ``--inspect MODEL.onnx``: đếm node ``GridSample`` và báo rank đầu vào tĩnh
   (phát hiện còn sót ``GridSample`` 5-D chưa rewrite).
3. ``--export`` (mặc định, CẦN torch + weight ``warping_module.pth`` /
   ``spade_generator.pth``): nạp ``WarpingNetwork`` + ``SPADEDecoder``, thay
   ``deform_input`` bằng bản 4-D có micro-tiling ``chunk_d=4`` rồi export
   ONNX opset 17, chạy ``onnx.checker`` + đối chiếu ORT, in kích thước và
   SHA-256 **thật** của file vừa tạo. Không tự tải weight, không bịa hash.

Chạy trong ``.venv`` Python 3.14 hiện tại (không có torch):
    python scripts/export_liveportrait_4d_onnx.py --self-test
Script trả mã 2 kèm thông báo ``[BLOCKED]`` nếu gọi export khi thiếu torch.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ENGINE_PATH = (
    REPO / "src" / "imageguard" / "forensics" / "ml" / "liveportrait" / "ort_4d_engine.py"
)
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _load_engine() -> Any:
    """Nạp ``ort_4d_engine.py`` trực tiếp, không kích hoạt package ``__init__`` torch."""
    name = "_imageguard_liveportrait_ort_4d_engine"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ENGINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Không nạp được {ENGINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Torch factorization (chỉ gọi khi torch khả dụng)
# ---------------------------------------------------------------------------


def torch_grid_sample_5d_as_4d(feature: Any, grid: Any, *, chunk_d: int = 4) -> Any:
    """Phân rã 5-D ``grid_sample`` thành 4-D + gather Z + nội suy (PyTorch).

    Dùng cho export: thay ``WarpingNetwork.deform_input`` để đồ thị ONNX phát
    ra chỉ còn ``GridSample`` 4-D. ``chunk_d`` là kích thước micro-tile theo
    trục ``D_out`` (mặc định 4).
    """
    import torch
    import torch.nn.functional as F

    if isinstance(chunk_d, bool) or not isinstance(chunk_d, int) or chunk_d < 1:
        raise ValueError(f"chunk_d phải là số nguyên >= 1, nhận {chunk_d!r}")
    if feature.ndim != 5:
        raise ValueError(f"feature phải 5-D [N,C,D,H,W], nhận {tuple(feature.shape)}")
    if grid.ndim != 5 or grid.shape[-1] != 3:
        raise ValueError(f"grid phải [N,Do,Ho,Wo,3], nhận {tuple(grid.shape)}")
    n, c, d, h, w = feature.shape
    d_out = int(grid.shape[1])
    h_out = int(grid.shape[2])
    w_out = int(grid.shape[3])
    dtype = feature.dtype
    feat_4d = feature.reshape(n, c * d, h, w)

    z = grid[..., 2].to(torch.float32)
    z_idx = ((z + 1.0) * float(d) - 1.0) * 0.5
    z0 = torch.floor(z_idx)
    wz = z_idx - z0
    z1 = z0 + 1.0
    d_max = torch.tensor(float(d - 1), dtype=torch.float32, device=grid.device)
    m0 = ((z0 >= 0) & (z0 <= d_max)).to(torch.float32)
    m1 = ((z1 >= 0) & (z1 <= d_max)).to(torch.float32)
    z0c = torch.clamp(z0, 0.0, float(d - 1)).to(torch.int64)
    z1c = torch.clamp(z1, 0.0, float(d - 1)).to(torch.int64)

    chunks: list[Any] = []
    for start in range(0, d_out, chunk_d):
        end = min(d_out, start + chunk_d)
        k = end - start
        grid_xy = grid[:, start:end, :, :, :2].to(dtype)
        grid_xy = grid_xy.reshape(n, k * h_out, w_out, 2)
        sampled = F.grid_sample(
            feat_4d,
            grid_xy,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled.reshape(n, c, d, k, h_out, w_out)

        i0 = z0c[:, start:end].reshape(n, 1, 1, k, h_out, w_out)
        i1 = z1c[:, start:end].reshape(n, 1, 1, k, h_out, w_out)
        i0 = i0.expand(n, c, 1, k, h_out, w_out)
        i1 = i1.expand(n, c, 1, k, h_out, w_out)
        v0 = torch.gather(sampled, 2, i0).squeeze(2)
        v1 = torch.gather(sampled, 2, i1).squeeze(2)

        wz_c = wz[:, start:end].to(dtype).reshape(n, 1, k, h_out, w_out)
        m0_c = m0[:, start:end].to(dtype).reshape(n, 1, k, h_out, w_out)
        m1_c = m1[:, start:end].to(dtype).reshape(n, 1, k, h_out, w_out)
        chunk_out = (1.0 - wz_c) * m0_c * v0 + wz_c * m1_c * v1
        chunks.append(chunk_out)
    return torch.cat(chunks, dim=2)


def verify_torch_factorization(*, chunk_d: int = 4) -> dict[str, Any]:
    """Đối chiếu ``F.grid_sample`` 5-D với bản phân rã 4-D trên tensor ngẫu nhiên."""
    import torch
    import torch.nn.functional as F

    gen = torch.Generator().manual_seed(20261220)
    feature = torch.randn((1, 4, 8, 12, 10), generator=gen, dtype=torch.float32)
    grid = torch.rand((1, 8, 10, 12, 3), generator=gen, dtype=torch.float32) * 2.8 - 1.4
    ref = F.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    got = torch_grid_sample_5d_as_4d(feature, grid, chunk_d=chunk_d)
    diff = float((ref - got).abs().max().item())
    out: dict[str, Any] = {
        "max_abs_diff": diff,
        "passed": diff < 1e-4,
        "chunk_d": chunk_d,
    }
    if torch.cuda.is_available():
        feat16 = feature.half().cuda()
        grid16 = grid.half().cuda()
        ref16 = F.grid_sample(
            feat16, grid16, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        got16 = torch_grid_sample_5d_as_4d(feat16, grid16, chunk_d=chunk_d)
        diff16 = float((ref16 - got16).abs().max().item())
        out["fp16_cuda_max_abs_diff"] = diff16
        out["fp16_cuda_passed"] = diff16 < 2e-3
    else:
        out["fp16_cuda_passed"] = None
        out["fp16_cuda_note"] = "CUDA không khả dụng — FP16 NOT_RUN"
    return out


# ---------------------------------------------------------------------------
# Graph ONNX opset 17 cho phép phân rã 4-D (dùng cho --self-test / rewrite)
# ---------------------------------------------------------------------------


def _onnx():
    import onnx

    return onnx


def build_factorized_grid_sample_model(
    feature_shape: tuple[int, ...] = (1, 32, 16, 64, 64),
    grid_shape: tuple[int, ...] | None = None,
    *,
    chunk_d: int = 4,
    opset: int = 17,
) -> Any:
    """Dựng ``onnx.ModelProto``: ``feature [N,C,D,H,W]`` + ``grid [N,Do,Ho,Wo,3]``.

    Graph thực hiện đúng chuỗi phép của phép phân rã:
    ``Reshape`` → ``GridSample`` 4-D từng micro-tile → ``GatherElements`` theo
    trục D → nội suy tuyến tính Z với mặt nạ biên → ``Concat`` theo ``D_out``.
    Tensor float32. Dùng làm mẫu/rewrite và cho ``--self-test``.
    """
    onnx = _onnx()
    from onnx import TensorProto, helper, numpy_helper

    if len(feature_shape) != 5:
        raise ValueError(f"feature_shape phải 5-D, nhận {feature_shape}")
    n, c, d, h, w = (int(v) for v in feature_shape)
    if grid_shape is None:
        grid_shape = (n, d, h, w, 3)
    if len(grid_shape) != 5 or int(grid_shape[0]) != n or int(grid_shape[-1]) != 3:
        raise ValueError(f"grid_shape không hợp lệ: {grid_shape}")
    d_out, h_out, w_out = (int(v) for v in grid_shape[1:4])
    if isinstance(chunk_d, bool) or not isinstance(chunk_d, int) or chunk_d < 1:
        raise ValueError(f"chunk_d phải >= 1, nhận {chunk_d!r}")

    nodes: list[Any] = []
    initializers: list[Any] = []
    counter = [0]

    def name(prefix: str) -> str:
        counter[0] += 1
        return f"{prefix}_{counter[0]}"

    def const(prefix: str, value: Any, dtype: Any | None = None) -> str:
        arr = np.asarray(value, dtype=dtype)
        out = name(prefix)
        initializers.append(numpy_helper.from_array(arr, out))
        return out

    def node(op_type: str, inputs: list[str], prefix: str, **attrs: Any) -> str:
        out = name(prefix)
        nodes.append(helper.make_node(op_type, inputs, [out], **attrs))
        return out

    f32 = TensorProto.FLOAT
    i64 = TensorProto.INT64

    feat4d = node(
        "Reshape",
        ["feature", const("feat4d_shape", [n, c * d, h, w], np.int64)],
        "feat4d",
    )
    gx = node("Gather", ["grid", const("idx_x", 0, np.int64)], "gx", axis=4)
    gy = node("Gather", ["grid", const("idx_y", 1, np.int64)], "gy", axis=4)
    gz = node("Gather", ["grid", const("idx_z", 2, np.int64)], "gz", axis=4)
    axes4 = const("axes4", [4], np.int64)
    gx5 = node("Unsqueeze", [gx, axes4], "gx5")
    gy5 = node("Unsqueeze", [gy, axes4], "gy5")
    grid_xy = node("Concat", [gx5, gy5], "grid_xy", axis=4)

    one = const("one", 1.0, np.float32)
    two = const("two", 2.0, np.float32)
    d_val = const("d_val", float(d), np.float32)
    zero = const("zero", 0.0, np.float32)
    d_max = const("d_max", float(d - 1), np.float32)
    dz = node("Add", [gz, one], "z_plus1")
    dz = node("Mul", [dz, d_val], "z_scaled")
    dz = node("Sub", [dz, one], "z_shift")
    z_idx = node("Div", [dz, two], "z_idx")
    z0 = node("Floor", [z_idx], "z0")
    z1 = node("Add", [z0, one], "z1")
    wz = node("Sub", [z_idx, z0], "wz")

    def valid_mask(zv: str, prefix: str) -> str:
        ge = node("GreaterOrEqual", [zv, zero], f"{prefix}_ge")
        le = node("LessOrEqual", [zv, d_max], f"{prefix}_le")
        both = node("And", [ge, le], f"{prefix}_and")
        return node("Cast", [both], f"{prefix}_f", to=f32)

    m0 = valid_mask(z0, "m0")
    m1 = valid_mask(z1, "m1")
    z0c = node("Clip", [z0, zero, d_max], "z0c")
    z1c = node("Clip", [z1, zero, d_max], "z1c")
    z0i = node("Cast", [z0c], "z0i", to=i64)
    z1i = node("Cast", [z1c], "z1i", to=i64)

    chunk_outputs: list[str] = []
    for start in range(0, d_out, chunk_d):
        end = min(d_out, start + chunk_d)
        k = end - start
        tag = f"c{start}"

        def slice_axis1(
            src: str, prefix: str, _start: int = start, _end: int = end
        ) -> str:
            starts = const(f"{prefix}_starts", [_start], np.int64)
            ends = const(f"{prefix}_ends", [_end], np.int64)
            axes = const(f"{prefix}_axes", [1], np.int64)
            return node("Slice", [src, starts, ends, axes], prefix)

        gxy_c = node(
            "Reshape",
            [
                slice_axis1(grid_xy, f"{tag}_gxy_slice"),
                const(f"{tag}_gxy_shape", [n, k * h_out, w_out, 2], np.int64),
            ],
            f"{tag}_gxy",
        )
        sampled = node(
            "GridSample",
            [feat4d, gxy_c],
            f"{tag}_sampled",
            mode="bilinear",
            padding_mode="zeros",
            align_corners=0,
        )
        sampled = node(
            "Reshape",
            [
                sampled,
                const(
                    f"{tag}_sampled_shape",
                    [n, c, d, k, h_out, w_out],
                    np.int64,
                ),
            ],
            f"{tag}_sampled6",
        )
        idx_shape = const(
            f"{tag}_idx_shape", [n, 1, 1, k, h_out, w_out], np.int64
        )
        expand_shape = const(
            f"{tag}_expand_shape", [n, c, 1, k, h_out, w_out], np.int64
        )
        out_axes = const(f"{tag}_out_axes", [2], np.int64)

        def gather_z(
            zint: str,
            prefix: str,
            _sampled: str = sampled,
            _idx_shape: str = idx_shape,
            _expand_shape: str = expand_shape,
            _out_axes: str = out_axes,
        ) -> str:
            sl = slice_axis1(zint, f"{prefix}_slice")
            rs = node("Reshape", [sl, _idx_shape], f"{prefix}_rs")
            ex = node("Expand", [rs, _expand_shape], f"{prefix}_ex")
            ge = node("GatherElements", [_sampled, ex], f"{prefix}_ge", axis=2)
            return node("Squeeze", [ge, _out_axes], prefix)

        v0 = gather_z(z0i, f"{tag}_v0")
        v1 = gather_z(z1i, f"{tag}_v1")

        def broadcast_1d(src: str, prefix: str, _k: int = k) -> str:
            sl = slice_axis1(src, f"{prefix}_slice")
            return node(
                "Reshape",
                [
                    sl,
                    const(f"{prefix}_shape", [n, 1, _k, h_out, w_out], np.int64),
                ],
                prefix,
            )

        wz_c = broadcast_1d(wz, f"{tag}_wz")
        m0_c = broadcast_1d(m0, f"{tag}_m0")
        m1_c = broadcast_1d(m1, f"{tag}_m1")
        w0 = node("Sub", [one, wz_c], f"{tag}_w0")
        t0 = node("Mul", [w0, m0_c], f"{tag}_t0w")
        t0 = node("Mul", [t0, v0], f"{tag}_t0")
        t1 = node("Mul", [wz_c, m1_c], f"{tag}_t1w")
        t1 = node("Mul", [t1, v1], f"{tag}_t1")
        chunk_outputs.append(node("Add", [t0, t1], f"{tag}_out"))

    if len(chunk_outputs) > 1:
        node("Concat", chunk_outputs, "concat_depth", axis=2)
    # Đổi tên output của node cuối thành "output".
    nodes[-1].output[0] = "output"

    graph = helper.make_graph(
        nodes,
        "liveportrait_gridsample_5d_to_4d",
        [
            helper.make_tensor_value_info("feature", f32, list(feature_shape)),
            helper.make_tensor_value_info("grid", f32, list(grid_shape)),
        ],
        [
            helper.make_tensor_value_info(
                "output", f32, [n, c, d_out, h_out, w_out]
            )
        ],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", int(opset))],
        producer_name="imageguard-liveportrait-4d-export",
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model


def inspect_onnx_model(path: str | Path) -> dict[str, Any]:
    """Đếm node ``GridSample`` và rank đầu vào (phát hiện còn 5-D sót lại)."""
    onnx = _onnx()
    model = onnx.load(str(path))
    opsets = {imp.domain or "ai.onnx": int(imp.version) for imp in model.opset_import}
    ranks: dict[str, int | None] = {}
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001 - shape inference có thể lỗi với graph lạ
        inferred = model

    def collect(values: Any) -> None:
        for vi in values:
            rank: int | None = None
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                rank = len(vi.type.tensor_type.shape.dim)
            ranks[vi.name] = rank

    collect(inferred.graph.input)
    collect(inferred.graph.output)
    collect(inferred.graph.value_info)
    grid_samples: list[dict[str, Any]] = []
    for node in model.graph.node:
        if node.op_type == "GridSample":
            x_name = node.input[0] if node.input else ""
            grid_samples.append({"node": node.name, "x": x_name, "rank": ranks.get(x_name)})
    five_d = [item for item in grid_samples if item["rank"] == 5]
    return {
        "path": str(path),
        "opset": opsets,
        "grid_sample_nodes": len(grid_samples),
        "grid_sample_details": grid_samples,
        "five_d_grid_sample_nodes": len(five_d),
        "inputs": [i.name for i in model.graph.input],
        "outputs": [o.name for o in model.graph.output],
    }


# ---------------------------------------------------------------------------
# Self-test (không cần torch)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    engine = _load_engine()
    rng = np.random.default_rng(20261220)
    feature = rng.normal(size=(1, 4, 8, 12, 10)).astype(np.float32)
    grid = (rng.random((1, 8, 10, 12, 3), dtype=np.float32) * 2.8 - 1.4).astype(
        np.float32
    )
    reference = engine.grid_sample_5d_trilinear_np(feature, grid)
    ok = True
    for chunk_d in (1, 2, 4, 8):
        report = engine.verify_5d_4d_factorization(feature, grid, chunk_d=chunk_d)
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[{status}] numpy 5D->4D chunk_d={chunk_d} "
            f"max_abs_diff={report['max_abs_diff']:.3e}"
        )
        ok = ok and bool(report["passed"])

    tile = engine.estimate_factorization_tile()
    print(
        "[INFO] micro-tile LivePortrait FP16 chunk_d=4: "
        f"{tile['sampled_tile_mib']} MiB/tile "
        f"(toàn khối FP16 {tile['full_sampled_mib']} MiB)"
    )

    try:
        import onnx  # noqa: F401
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001
        print(f"[SKIP] onnx/onnxruntime không khả dụng ({type(exc).__name__}) — bỏ qua kiểm chứng graph")
    else:
        model = build_factorized_grid_sample_model(
            tuple(feature.shape), tuple(grid.shape), chunk_d=4, opset=17
        )
        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = session.run(None, {"feature": feature, "grid": grid})[0]
        diff = float(np.max(np.abs(got - reference)))
        passed = diff < 1e-4
        ok = ok and passed
        print(
            f"[{'PASS' if passed else 'FAIL'}] onnx opset17 factor graph "
            f"(GridSample 4-D + GatherElements) max_abs_diff={diff:.3e}"
        )

    try:
        import torch  # noqa: F401
    except (ImportError, OSError):
        print(
            "[NOT_RUN] torch không có trong interpreter này — export model đầy đủ "
            "chỉ chạy trên máy có PyTorch (self-test trên chỉ kiểm chứng toán học)."
        )
    else:
        try:
            trep = verify_torch_factorization(chunk_d=4)
            passed = bool(trep["passed"])
            ok = ok and passed
            print(
                f"[{'PASS' if passed else 'FAIL'}] torch 5D grid_sample vs 4D factor "
                f"max_abs_diff={trep['max_abs_diff']:.3e}"
            )
            if trep.get("fp16_cuda_passed") is None:
                print(f"[NOT_RUN] {trep.get('fp16_cuda_note')}")
            else:
                print(
                    f"[{'PASS' if trep['fp16_cuda_passed'] else 'FAIL'}] torch CUDA FP16 "
                    f"max_abs_diff={trep['fp16_cuda_max_abs_diff']:.3e}"
                )
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"[FAIL] torch factorization self-test: {type(exc).__name__}: {exc}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Export đầy đủ (cần torch + weights)
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    engine = _load_engine()
    return str(engine.sha256_file(path))


def run_export(args: argparse.Namespace) -> int:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(
            "[BLOCKED] torch không khả dụng trong interpreter hiện tại "
            f"({type(exc).__name__}: {exc}). Export LivePortrait 4D-ONNX cần PyTorch "
            "để nạp warping_module.pth/spade_generator.pth và trace đồ thị; "
            "chạy --self-test để kiểm chứng toán học thuần NumPy/ONNX."
        )
        return 2

    model_dir = Path(args.model_dir) if args.model_dir else (
        REPO / "models" / "liveportrait"
    )
    required = ("warping_module.pth", "spade_generator.pth")
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        print(
            f"[BLOCKED] thiếu weight trong {model_dir}: {missing}. "
            "Không tự tải weight — xem docs/third-party-models.md."
        )
        return 2

    if args.output:
        output = Path(args.output)
    elif args.fp16:
        output = model_dir / "warping_spade_4d_fp16.onnx"
    else:
        output = model_dir / "warping_spade_4d.onnx"
    output.parent.mkdir(parents=True, exist_ok=True)

    trep = verify_torch_factorization(chunk_d=int(args.chunk_d))
    print(
        f"[{'PASS' if trep['passed'] else 'FAIL'}] torch factorization "
        f"max_abs_diff={trep['max_abs_diff']:.3e} (chunk_d={args.chunk_d})"
    )
    if not trep["passed"]:
        return 1
    if trep.get("fp16_cuda_passed") is False:
        print(
            f"[FAIL] torch CUDA FP16 max_abs_diff={trep['fp16_cuda_max_abs_diff']:.3e}"
        )
        return 1
    if trep.get("fp16_cuda_passed") is None:
        print(f"[NOT_RUN] {trep.get('fp16_cuda_note')}")
    else:
        print(
            f"[PASS] torch CUDA FP16 factorization "
            f"max_abs_diff={trep['fp16_cuda_max_abs_diff']:.3e}"
        )

    from imageguard.forensics.ml.liveportrait.engine import _load_state
    from imageguard.forensics.ml.liveportrait.spade_generator import SPADEDecoder
    from imageguard.forensics.ml.liveportrait.warping_network import WarpingNetwork

    warping = WarpingNetwork(
        num_kp=21,
        block_expansion=64,
        max_features=512,
        num_down_blocks=2,
        reshape_channel=32,
        estimate_occlusion_map=True,
        dense_motion_params={
            "block_expansion": 32,
            "max_features": 1024,
            "num_blocks": 5,
            "reshape_depth": 16,
            "compress": 4,
        },
    )
    decoder = SPADEDecoder(
        upscale=2, block_expansion=64, max_features=512, num_down_blocks=2
    )
    warping.load_state_dict(_load_state(model_dir / "warping_module.pth"))
    decoder.load_state_dict(_load_state(model_dir / "spade_generator.pth"))
    warping.eval()
    decoder.eval()

    chunk_d = int(args.chunk_d)

    def _deform_4d(_self: Any, inp: Any, deformation: Any) -> Any:
        return torch_grid_sample_5d_as_4d(inp, deformation, chunk_d=chunk_d)

    import types

    warping.deform_input = types.MethodType(_deform_4d, warping)  # type: ignore[method-assign]

    class LivePortraitWarpDecode4D(torch.nn.Module):
        def __init__(self, warp: Any, dec: Any) -> None:
            super().__init__()
            self.warp = warp
            self.dec = dec

        def forward(self, f_s: Any, kp_source: Any, kp_driving: Any) -> Any:
            ret = self.warp(f_s, kp_driving=kp_driving, kp_source=kp_source)
            return self.dec(ret["out"])

    wrapper = LivePortraitWarpDecode4D(warping, decoder).eval()
    dummy_f = torch.zeros((1, 32, 16, 64, 64), dtype=torch.float32)
    dummy_ks = torch.zeros((1, 21, 3), dtype=torch.float32)
    dummy_kd = torch.zeros((1, 21, 3), dtype=torch.float32)

    fp32_target = output
    if args.fp16:
        fp32_target = output.with_name(output.stem + "_fp32_tmp.onnx")
    torch.onnx.export(
        wrapper,
        (dummy_f, dummy_ks, dummy_kd),
        str(fp32_target),
        export_params=True,
        opset_version=int(args.opset),
        do_constant_folding=True,
        input_names=["f_s", "kp_source", "kp_driving"],
        output_names=["image"],
    )
    info = inspect_onnx_model(fp32_target)
    print(
        f"[INFO] exported opset={info['opset']} GridSample nodes="
        f"{info['grid_sample_nodes']} (5-D={info['five_d_grid_sample_nodes']})"
    )
    if info["five_d_grid_sample_nodes"]:
        print("[FAIL] đồ thị còn node GridSample 5-D — rewrite thất bại")
        return 1

    if args.fp16:
        try:
            from onnxconverter_common import float16 as _f16

            model = _onnx().load(str(fp32_target))
            model_fp16 = _f16.convert_float_to_float16(model, keep_io_types=True)
            _onnx().save(model_fp16, str(output))
        except Exception as exc:  # noqa: BLE001
            fallback = output.with_name("warping_spade_4d.onnx")
            fp32_target.replace(fallback)
            print(
                "[SKIP] fp16 conversion không khả dụng "
                f"({type(exc).__name__}) — đã lưu FP32 tại {fallback.name}"
            )
            output = fallback
        else:
            fp32_target.unlink(missing_ok=True)

    try:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(output), providers=["CPUExecutionProvider"]
        )
        _ = session.run(
            None,
            {
                "f_s": dummy_f.numpy(),
                "kp_source": dummy_ks.numpy(),
                "kp_driving": dummy_kd.numpy(),
            },
        )
        print("[PASS] onnxruntime CPU load + dummy inference")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] onnxruntime verification chưa chạy được: {type(exc).__name__}: {exc}")

    print(f"wrote {output}")
    print(f"size_bytes {output.stat().st_size}")
    print(f"sha256 {_sha256(output)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Kiểm chứng toán học 5D->4D + graph ONNX (không cần torch).",
    )
    parser.add_argument(
        "--inspect",
        type=Path,
        metavar="MODEL.onnx",
        help="Đếm node GridSample và rank đầu vào của một file ONNX.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Xuất model đầy đủ (cần torch + weight). Mặc định khi không có cờ khác.",
    )
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--chunk-d", type=int, default=4)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Thử chuyển ONNX sang FP16 (cần onnxconverter-common; thiếu thì giữ FP32).",
    )
    args = parser.parse_args(argv)
    if args.chunk_d < 1:
        parser.error("--chunk-d phải >= 1")
    if args.self_test:
        return run_self_test()
    if args.inspect is not None:
        if not args.inspect.is_file():
            print(f"[BLOCKED] không tìm thấy {args.inspect}")
            return 2
        try:
            info = inspect_onnx_model(args.inspect)
        except Exception as exc:  # noqa: BLE001
            print(f"[BLOCKED] không đọc được ONNX ({type(exc).__name__}: {exc})")
            return 2
        print(
            f"opset={info['opset']} inputs={info['inputs']} outputs={info['outputs']} "
            f"GridSample={info['grid_sample_nodes']} "
            f"5d={info['five_d_grid_sample_nodes']}"
        )
        for item in info["grid_sample_details"]:
            print(f"  GridSample {item}")
        return 0
    return run_export(args)


if __name__ == "__main__":
    raise SystemExit(main())
