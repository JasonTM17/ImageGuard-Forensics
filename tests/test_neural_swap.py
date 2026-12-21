"""Tests neural face-swap (inswapper_128 + arcface) — model thật, skip nếu thiếu."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation import neural_swap
from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    neural_swap_error,
)


def _assets() -> tuple[np.ndarray, np.ndarray]:
    if neural_swap_error() is not None:
        pytest.skip("model neural swap chưa tải (scripts/download_neural_swap.py)")
    captures = sorted(Path("data/captures").glob("camera_burst_dev0_f0*.png"))
    source = Path("data/deepfake-coc-pilot/case-03.png")
    if not captures or not source.is_file():
        pytest.skip("thiếu ảnh mẫu camera/case-03")
    target = cv2.imread(str(captures[0]))
    donor = cv2.imread(str(source))
    assert target is not None and donor is not None
    return target, donor


def test_neural_swap_covers_face_and_changes_pixels() -> None:
    target, donor = _assets()
    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    assert prepared["embedding"].shape == (1, 512)

    swapped, meta = swapper.swap(target, prepared)
    assert swapped.shape == target.shape
    assert swapped.dtype == np.uint8
    assert not np.array_equal(swapped, target)
    # auto ưu tiên hyperswap nếu đã tải, fallback inswapper
    assert meta["engine"].startswith(("inswapper_128", "hyperswap_256"))
    # mask phủ trọn vùng mặt: >5% khung (ellipse 128 bán trục 58×72)
    assert meta["mask_area_frac"] > 0.05


def test_neural_swap_identity_and_pose_transfer() -> None:
    """Regression 'sát khuôn mặt': mặt ghép phải MANG danh tính nguồn,
    giữ đúng vị trí/pose mặt đích và không phá vỡ nền khung hình.

    - cos_src (ArcFace swapped↔donor) > 0.30 — identity chuyển giao thật,
      không phải "gắn như không gắn" (đo cross-swap 2026-12-02: 0.62).
    - landmark drift sau swap < 15% đường chéo bbox — mặt bám đúng chỗ.
    - SSIM khung (ngoài vùng ghép) > 0.90 — nền không bị xới.
    """
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        _align_face,
        _embedding_from_aligned,
    )
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    target, donor = _assets()
    det_t = detect_primary_face_details(target)
    assert det_t is not None, "ảnh mẫu phải có mặt"
    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    swapped, meta = swapper.swap(target, prepared)

    det_s = detect_primary_face_details(swapped)
    assert det_s is not None, "swap xong vẫn phải thấy mặt đúng vị trí"

    def _emb(img: np.ndarray) -> np.ndarray:
        det = detect_primary_face_details(img)
        aligned, _ = _align_face(img, det[2], ARC_DST, 112)
        e = _embedding_from_aligned(aligned).reshape(-1)
        return e / np.linalg.norm(e)

    cos_src = float(_emb(swapped) @ _emb(donor))
    cos_tgt = float(_emb(swapped) @ _emb(target))
    assert cos_src > 0.30, f"identity nguồn không chuyển giao (cos_src={cos_src:.3f})"
    assert cos_src > cos_tgt + 0.10, (
        f"mặt ghép vẫn là mặt đích (cos_src={cos_src:.3f} cos_tgt={cos_tgt:.3f})"
    )

    drift = float(
        np.mean(
            np.linalg.norm(np.asarray(meta["landmarks"]) - np.asarray(det_t[2]), axis=1)
        )
    )
    face_diag = float(np.hypot(det_t[0][2], det_t[0][3]))
    assert drift < 0.15 * face_diag, f"mặt trôi khỏi vị trí đích ({drift:.1f}px)"

    gray_a = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray_b = cv2.cvtColor(swapped, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(gray_a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gray_b, (11, 11), 1.5)
    sa = cv2.GaussianBlur(gray_a * gray_a, (11, 11), 1.5) - mu_a * mu_a
    sb = cv2.GaussianBlur(gray_b * gray_b, (11, 11), 1.5) - mu_b * mu_b
    sab = cv2.GaussianBlur(gray_a * gray_b, (11, 11), 1.5) - mu_a * mu_b
    ssim = float(
        (
            ((2 * mu_a * mu_b + c1) * (2 * sab + c2))
            / ((mu_a**2 + mu_b**2 + c1) * (sa + sb + c2))
        ).mean()
    )
    assert ssim > 0.90, f"nền khung bị phá (ssim={ssim:.3f})"


def test_neural_swap_requires_models(monkeypatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"
    monkeypatch.setattr(neural_swap, "INSWAPPER_PATH", missing)
    monkeypatch.setattr(neural_swap, "INSWAPPER_FUSION_PATH", missing)
    issue = neural_swap_error("inswapper")
    assert issue is not None and "inswapper" in issue
    with pytest.raises(ValueError, match="download_neural_swap"):
        NeuralFaceSwapper(model="inswapper")


def test_invalid_engine_rejected_in_video_control(tmp_path: Path) -> None:
    from imageguard.evaluation.video_deepfake_demo import (
        run_video_deepfake_control,
    )

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="engine"):
        run_video_deepfake_control(
            tmp_path / "nope.mp4",
            tmp_path / "out",
            source_bgr=blank,
            engine="bogus",
        )


def test_one_euro_filter_and_local_shading() -> None:
    from imageguard.evaluation.neural_swap import (
        OneEuroLandmarkFilter,
        _match_local_shading,
    )

    filt = OneEuroLandmarkFilter(fps=24.0)
    base = np.array(
        [
            [100.0, 100.0],
            [160.0, 100.0],
            [130.0, 130.0],
            [110.0, 160.0],
            [150.0, 160.0],
        ],
        np.float32,
    )
    rng = np.random.default_rng(11)
    outputs = [
        filt.filter(base + rng.normal(0.0, 2.0, size=base.shape).astype(np.float32))
        for _ in range(12)
    ]
    raw_var = float(np.var([rng.normal(0.0, 2.0, size=base.shape) for _ in range(12)]))
    filt_var = float(np.var(np.stack(outputs) - base))
    assert filt_var < raw_var

    # Local shading shifts illumination toward target crop inside mask
    face = np.full((64, 64, 3), 180, dtype=np.uint8)
    target = np.full((64, 64, 3), 90, dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.float32)
    shaded = _match_local_shading(face, target, mask, strength=0.8)
    assert shaded.dtype == np.uint8
    assert float(shaded.mean()) < float(face.mean()) - 25.0


def test_68pt_refinement_and_boost2_and_enhance() -> None:
    target, donor = _assets()
    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    swapped, meta = swapper.swap(
        target, prepared, boost=2 if swapper.model == "hyperswap" else 1, enhance=True
    )
    assert swapped.shape == target.shape
    assert meta["local_shading"] is True
    assert "landmarks_68_used" in meta
    if neural_swap.fan68_available():
        assert meta["landmarks_68_used"] is True
        assert meta["nonrigid_tps_used"] is True
    assert meta["micrograin"] is True
    if neural_swap.gfpgan_available():
        assert meta["enhanced"] is True


@pytest.mark.parametrize(("nx", "ny"), [(33, 33), (43, 43), (11, 7)])
def test_tps_grid_kernel_matches_dense_coordinates(nx: int, ny: int) -> None:
    # Keep the order and the zero-radius convention of the dense TPS grid.
    gx = np.linspace(0, 255, nx)
    gy = np.linspace(0, 127, ny)
    points = np.random.default_rng(31415).uniform(-4, 260, (47, 2))
    points[:4] = [[0, 0], [255, 127], [1e-6, 0], [gx[2], gy[4]]]
    xx, yy = np.meshgrid(gx, gy)
    dx = xx.ravel()[:, None] - points[:, 0]
    dy = yy.ravel()[:, None] - points[:, 1]
    r2 = dx * dx + dy * dy
    expected = np.where(r2 > 1e-10, r2 * np.log(np.maximum(r2, 1e-10)) * 0.5, 0.0)

    actual = neural_swap._tps_grid_kernel(gx, gy, points)
    np.testing.assert_array_equal(actual, expected)


def test_tps_grid_bounds_scratch_and_keeps_last_partial_row_block(monkeypatch):
    # Include anchors at coincident and nearly coincident points across blocks.
    grid = np.linspace(0, 255, 43)
    points = np.random.default_rng(92).uniform(-2, 257, (68, 2))
    points[:3] = [[0, 0], [255, 255], [grid[2], grid[-1] - 1e-6]]
    xx, yy = np.meshgrid(grid, grid)
    r2 = (xx.ravel()[:, None] - points[:, 0]) ** 2 + (yy.ravel()[:, None] - points[:, 1]) ** 2
    expected = np.where(r2 > 1e-10, r2 * np.log(np.maximum(r2, 1e-10)) * 0.5, 0.0)
    sizes = []
    log = np.log

    def measured_log(values, **kwargs):
        sizes.append(values.size)
        return log(values, **kwargs)

    monkeypatch.setattr(neural_swap.np, "log", measured_log)
    actual = neural_swap._tps_grid_kernel(grid, grid, points)
    assert sum(sizes) == r2.size
    assert max(sizes) <= 32_768
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("shape", "step"), [((128, 128), 4), ((256, 256), 6), ((91, 137), 7)])
def test_tps_grid_switch_preserves_offsets(monkeypatch, shape, step) -> None:
    rng = np.random.default_rng(31)
    src = rng.uniform(0, shape[::-1], (40, 2)).astype(np.float32)
    dst = src + rng.normal(size=src.shape).astype(np.float32)
    calls = []
    kernel = neural_swap._tps_grid_kernel

    def record(gx, gy, points):
        calls.append((len(gx), len(gy)))
        return kernel(gx, gy, points)

    monkeypatch.setattr(neural_swap, "_tps_grid_kernel", record)
    outputs = []
    for value in ("0", "1"):
        monkeypatch.setenv("IMAGEGUARD_TPS_SHARED_AXES", value)
        monkeypatch.setattr(neural_swap, "TPS_GRID", neural_swap.TpsGridConfig.from_env())
        offsets = neural_swap._tps_crop_offsets(shape, src, dst, grid_step=step)
        assert offsets is not None
        assert len(calls) == int(value)
        outputs.append(tuple(x.tobytes() for x in offsets))
    assert outputs[0] == outputs[1]
    monkeypatch.delenv("IMAGEGUARD_TPS_SHARED_AXES")
    assert neural_swap.TpsGridConfig.from_env().shared_axes


def test_tps_warp_crop_identity_and_translation() -> None:
    from imageguard.evaluation.neural_swap import _tps_warp_crop

    img = np.zeros((96, 96, 3), dtype=np.uint8)
    cv2.circle(img, (48, 48), 10, (255, 255, 255), -1)
    pts = np.array(
        [[30.0, 30.0], [66.0, 30.0], [48.0, 48.0], [34.0, 66.0], [62.0, 66.0]],
        dtype=np.float32,
    )
    same = _tps_warp_crop(img, pts, pts, grid_step=8, reg=12.0)
    assert same.shape == img.shape
    assert (
        float(np.mean(np.abs(same.astype(np.float32) - img.astype(np.float32)))) < 1.0
    )

    dst = pts.copy()
    dst[:, 0] += 3.0
    warped = _tps_warp_crop(img, pts, dst, grid_step=8, reg=12.0)
    ys, xs = np.where(warped[:, :, 0] > 180)
    assert ys.size > 50 and float(np.mean(xs)) > 49.5


# ---------------------------------------------------------------------------
# W1 (12/2026) — additive: blend mode seamless (MIXED_CLONE) cho đường swap
# đơn ảnh, chạy synthetic qua ``_finish_swap_composite`` (không cần model).
# ---------------------------------------------------------------------------


def _composite_fixtures():
    """(swapper, target, aligned, face, mat, maskf) — kích thước khớp nhau."""
    from imageguard.evaluation.neural_swap import NeuralFaceSwapper as _Sw

    sw = _Sw.__new__(_Sw)
    sw.model = "hyperswap"
    target = np.zeros((256, 256, 3), np.uint8)
    cv2.circle(target, (128, 128), 60, (120, 130, 140), -1)
    aligned = cv2.resize(target, (128, 128))
    face = np.full((128, 128, 3), 200, np.uint8)
    # mat: crop(x, y) = target(x + 64, y + 64) — đúng chiều như _align_face
    # (ma trận ánh xạ toạ độ ảnh → toạ độ crop), mặt dán về tâm khung.
    mat = np.array([[1.0, 0.0, -64.0], [0.0, 1.0, -64.0]], np.float32)
    maskf = np.zeros((128, 128), np.float32)
    cv2.circle(maskf, (64, 64), 40, 1.0, -1)
    return sw, target, aligned, face, mat, maskf


def test_finish_swap_composite_blend_modes() -> None:
    """seamless (MIXED_CLONE) phải chạy và CHO KẾT QUẢ KHÁC đường laplacian."""
    sw, target, aligned, face, mat, maskf = _composite_fixtures()
    common = {
        "local_shading": False,
        "detail_transfer": 0.0,
        "enhance": False,
        "micrograin": False,
        "preserve_glasses": False,
    }
    args = (
        target,
        aligned,
        face,
        mat,
        (68, 68, 120, 120),
        np.zeros((5, 2), np.float32),
        maskf,
        None,
        None,
        None,
        1,
    )
    out_lap = sw._finish_swap_composite(*args, blend_mode="laplacian", **common)[0]
    out_mix = sw._finish_swap_composite(*args, blend_mode="seamless", **common)[0]
    assert out_lap.shape == target.shape and out_lap.dtype == np.uint8
    assert out_mix.shape == target.shape and out_mix.dtype == np.uint8
    assert not np.array_equal(out_lap, out_mix)
    # mask trong vùng blend thực sự được thay đổi so với khung gốc
    ys, xs = np.nonzero(maskf > 0.5)
    cx = int(xs.mean()) + 64
    cy = int(ys.mean()) + 64
    changed_lap = float(
        np.abs(
            out_lap[cy - 5 : cy + 5, cx - 5 : cx + 5].astype(int)
            - target[cy - 5 : cy + 5, cx - 5 : cx + 5].astype(int)
        ).mean()
    )
    assert changed_lap > 4.0


def test_finish_swap_composite_rejects_invalid_blend_mode() -> None:
    sw, target, aligned, face, mat, maskf = _composite_fixtures()
    common = {
        "local_shading": False,
        "detail_transfer": 0.0,
        "enhance": False,
        "micrograin": False,
        "preserve_glasses": False,
    }
    args = (
        target,
        aligned,
        face,
        mat,
        (68, 68, 120, 120),
        np.zeros((5, 2), np.float32),
        maskf,
        None,
        None,
        None,
        1,
    )
    with pytest.raises(ValueError, match="blend_mode"):
        sw._finish_swap_composite(*args, blend_mode="bogus", **common)


def test_swap_blend_mode_validated_before_any_work() -> None:
    """swap(blend_mode=...) sai tên phải raise ngay, không chờ model/detect."""
    from imageguard.evaluation.neural_swap import NeuralFaceSwapper as _Sw

    sw = _Sw.__new__(_Sw)
    sw.model = "hyperswap"
    with pytest.raises(ValueError, match="blend_mode"):
        sw.swap(
            np.zeros((64, 64, 3), np.uint8),
            {"embedding": np.zeros((1, 512), np.float32)},
            blend_mode="bogus",
        )


def test_finish_swap_composite_preserves_outside_roi_bit_identical() -> None:
    """ROI compositing không làm đổi bất kỳ pixel nào ngoài vùng mặt + lề."""
    sw, _target, aligned, face, _mat, maskf = _composite_fixtures()
    rng = np.random.default_rng(77)
    big_target = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    # Dịch mặt vào tâm (256, 256) của khung 512×512.
    big_mat = np.array([[1.0, 0.0, -192.0], [0.0, 1.0, -192.0]], np.float32)
    out, out_mask, _enh, _gl = sw._finish_swap_composite(
        big_target,
        aligned,
        face,
        big_mat,
        (196, 196, 120, 120),
        np.zeros((5, 2), np.float32),
        maskf,
        None,
        None,
        None,
        1,
        local_shading=False,
        detail_transfer=0.0,
        enhance=False,
        micrograin=False,
        preserve_glasses=False,
    )
    assert float(out_mask[:80].max()) == 0.0
    assert np.array_equal(out[:80], big_target[:80])
    assert np.array_equal(out[-80:], big_target[-80:])
    assert np.array_equal(out[:, :80], big_target[:, :80])
    assert np.array_equal(out[:, -80:], big_target[:, -80:])


def test_parse_crop_semantics_restores_clear_glasses_eyes_and_keeps_dark_sunglasses_occluded(
    monkeypatch,
) -> None:
    """Kính trong không bị XSeg khoét mất mắt; kính râm tối vẫn bị loại trừ."""
    monkeypatch.setattr(neural_swap, "bisenet_available", lambda: True)
    monkeypatch.setattr(neural_swap, "xseg_available", lambda: True)
    cls = np.ones((512, 512), dtype=np.uint8)
    le = neural_swap.ARC128_DST[0] * 4.0
    re = neural_swap.ARC128_DST[1] * 4.0
    for c in (le, re):
        cv2.rectangle(
            cls,
            (int(c[0] - 58), int(c[1] - 42)),
            (int(c[0] + 58), int(c[1] + 42)),
            6,
            -1,
        )
    monkeypatch.setattr(neural_swap, "predict_bisenet_classes", lambda _crop: cls)
    # Giả lập XSeg tô đen vùng hai mắt/kính.
    x_fake = np.ones((256, 256), dtype=np.float32)
    x_fake[60:150, 40:216] = 0.0
    monkeypatch.setattr(neural_swap, "_parse_xseg_layer", lambda _c, _s: x_fake.copy())

    # Trường hợp 1: kính trong (tròng sáng, gọng tối) -> vùng mắt được phục hồi (>0.7).
    clear_crop = np.full((256, 256, 3), 180, dtype=np.uint8)
    for c in (le / 2.0, re / 2.0):
        cv2.rectangle(
            clear_crop,
            (int(c[0] - 28), int(c[1] - 20)),
            (int(c[0] + 28), int(c[1] + 20)),
            (20, 20, 20),
            3,
        )
    sem_clear, _ps, _lens, rim_clear = neural_swap._parse_crop_semantics(clear_crop)
    assert sem_clear is not None and rim_clear is not None
    assert float(sem_clear[int(le[1] / 2.0), int(le[0] / 2.0)]) > 0.7

    # Trường hợp 2: kính râm tối (tròng đen <45) -> XSeg vẫn che mắt.
    dark_crop = np.full((256, 256, 3), 180, dtype=np.uint8)
    for c in (le / 2.0, re / 2.0):
        cv2.rectangle(
            dark_crop,
            (int(c[0] - 28), int(c[1] - 20)),
            (int(c[0] + 28), int(c[1] + 20)),
            (15, 15, 15),
            -1,
        )
    sem_dark, *_ = neural_swap._parse_crop_semantics(dark_crop)
    assert sem_dark is not None
    assert float(sem_dark[int(le[1] / 2.0), int(le[0] / 2.0)]) < 0.25


def test_facedancer_template_and_roundtrip_preprocessing() -> None:
    """FaceDancer dùng template ARC_DST*(256/112) và I/O NHWC RGB [-1, 1]."""
    tpl = neural_swap._generator_template("facedancer", 1)
    assert np.allclose(tpl, neural_swap.ARC_DST * (256.0 / 112.0), atol=1e-5)

    class _DummyIn:
        def __init__(self, name: str) -> None:
            self.name = name

    class _IdentitySession:
        def get_inputs(self) -> list[_DummyIn]:
            return [_DummyIn("input_0"), _DummyIn("input_1")]

        def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert feed["input_0"].shape == (1, 256, 256, 3)
            assert feed["input_1"].shape == (1, 512)
            assert float(feed["input_0"].min()) >= -1.01
            assert float(feed["input_0"].max()) <= 1.01
            return [feed["input_0"]]

    rng = np.random.default_rng(123)
    crop = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    emb = np.ones((1, 512), dtype=np.float32)
    out = neural_swap._run_facedancer(_IdentitySession(), emb, crop)
    assert out.shape == crop.shape and out.dtype == np.uint8
    assert int(np.max(np.abs(out.astype(np.int16) - crop.astype(np.int16)))) <= 1


def test_neural_swap_error_reports_missing_facedancer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(neural_swap, "FACEDANCER_PATH", tmp_path / "missing_fd.onnx")
    monkeypatch.setattr(
        neural_swap, "FACEDANCER_ARCFACE_PATH", tmp_path / "missing_arc.onnx"
    )
    err = neural_swap.neural_swap_error("facedancer")
    assert err is not None
    assert "facedancer_c_hq.onnx" in err
    assert "facedancer_arcface_r50.onnx" in err


def test_preserve_glasses_runs_after_enhance_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gọng kính gốc phải được khôi phục SAU enhance_face để GFPGAN không làm nhòe."""
    sw, target, aligned, face, mat, maskf = _composite_fixtures()
    rim = np.zeros_like(maskf, dtype=np.float32)
    rim[56:72, 48:80] = 1.0

    def _fake_enhance(
        frame: np.ndarray,
        _pts: np.ndarray,
        *,
        blend: float = 0.65,
        target_ref_bgr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        assert blend == pytest.approx(0.45)
        assert target_ref_bgr is not None
        # Giả lập GFPGAN tô trắng toàn khung; nếu preserve_glasses chạy sau thì vùng rim vẫn giữ target.
        return np.full_like(frame, 250), True

    monkeypatch.setattr(neural_swap, "enhance_face", _fake_enhance)
    out, _m, enhanced, gl = sw._finish_swap_composite(
        target,
        aligned,
        face,
        mat,
        (24, 24, 80, 80),
        np.zeros((5, 2), np.float32),
        maskf,
        None,
        None,
        rim,
        1,
        local_shading=False,
        detail_transfer=0.0,
        enhance=True,
        enhance_blend=0.45,
        micrograin=False,
        preserve_glasses=True,
    )
    assert enhanced is True and gl is True
    # Crop (64, 64) ánh xạ tới (128, 128) trên target (mat dịch -64): phải khớp target thay vì bị GFPGAN tô 250.
    assert int(np.max(np.abs(out[128, 128].astype(int) - target[128, 128].astype(int)))) <= 2


def test_enhance_face_preserves_outside_roi_bit_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """enhance_face dùng ROI compositing: pixel ngoài vùng mặt giữ bit-identical."""
    rng = np.random.default_rng(2026)
    frame = rng.integers(50, 220, (720, 1280, 3), dtype=np.uint8)
    pts = np.array(
        [
            [600.0, 320.0],
            [680.0, 320.0],
            [640.0, 360.0],
            [610.0, 400.0],
            [670.0, 400.0],
        ],
        dtype=np.float32,
    )

    class _DummyIn:
        name = "input"

    class _DummyGFPGAN:
        def get_inputs(self) -> list[_DummyIn]:
            return [_DummyIn()]

        def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            # Trả về ảnh hơi sáng hơn trong miền [-1, 1].
            return [np.clip(feed["input"] + 0.15, -1.0, 1.0)]

    monkeypatch.setattr(neural_swap, "gfpgan_available", lambda: True)
    monkeypatch.setattr(neural_swap, "_gfpgan_session", lambda: _DummyGFPGAN())
    monkeypatch.setattr(
        neural_swap, "_parse_crop_semantics", lambda *_a, **_kw: (None, None, None, None)
    )

    out, ok = neural_swap.enhance_face(frame, pts, blend=0.45, target_ref_bgr=frame)
    assert ok is True
    assert out.shape == frame.shape
    # Các góc ngoài ROI mặt phải giữ nguyên bit-identical.
    assert np.array_equal(out[:80, :200], frame[:80, :200])
    assert np.array_equal(out[-80:, -200:], frame[-80:, -200:])
    assert not np.array_equal(out[260:460, 540:740], frame[260:460, 540:740])


def test_hyperswap_path_prefers_1c_over_1a(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p1a = tmp_path / "hyperswap_1a_256.onnx"
    p1c = tmp_path / "hyperswap_1c_256.onnx"
    p1a.write_bytes(b"a" * 32)
    monkeypatch.setattr(neural_swap, "HYPER_MIN_BYTES", 16)
    monkeypatch.setattr(neural_swap, "HYPER_PATH", p1a)
    monkeypatch.setattr(neural_swap, "HYPER_1C_PATH", p1c)
    assert neural_swap.hyperswap_path() == p1a
    p1c.write_bytes(b"c" * 32)
    assert neural_swap.hyperswap_path() == p1c


def test_live_tone_shading_matches_separate_lab_filters():
    rng = np.random.default_rng(75)
    face, camera = rng.integers(24, 220, (2, 256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), np.float32)
    cv2.circle(mask, (121, 122), 92, 1, -1)
    mask = cv2.GaussianBlur(mask, (15, 15), 3)
    target = cv2.cvtColor(camera, cv2.COLOR_BGR2LAB).astype(np.float32)
    reference = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)

    def small(plane):
        return cv2.resize(plane, (64, 64), interpolation=cv2.INTER_AREA)

    def low(plane):
        return cv2.GaussianBlur(plane, (0, 0), 64 * 0.14)

    visible = small((mask > 0.15).astype(np.float32))
    den = low(visible) + 1e-4
    for ch, scale in enumerate((0.6, 0.33, 0.33)):
        before = low(small(reference[:, :, ch]) * visible) / den
        after = low(small(target[:, :, ch]) * visible) / den
        reference[:, :, ch] += cv2.resize(after - before, (256, 256)) * mask * scale
    actual = neural_swap._local_shading_lab(face, camera, mask, 0.6, target_lab=target)
    np.testing.assert_allclose(actual, reference.clip(0, 255), atol=0.001, rtol=0)


def test_lab_color_helpers_avoid_redundant_target_bgr2lab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_match_pure_skin_lab`` bỏ qua BGR→LAB khi có ``target_stats`` và tái dùng ``target_lab``."""
    rng = np.random.default_rng(19)
    face = rng.integers(30, 220, (64, 64, 3), dtype=np.uint8)
    target = rng.integers(30, 220, (64, 64, 3), dtype=np.uint8)
    mask_u8 = np.full((64, 64), 255, dtype=np.uint8)
    pure_skin = np.ones((64, 64), dtype=bool)
    maskf = np.ones((64, 64), dtype=np.float32)

    orig_cvt = cv2.cvtColor
    target_lab = orig_cvt(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    base_match = neural_swap._match_pure_skin_lab(
        face, target, pure_skin, mask_u8, alpha=0.8
    )
    with_tlab = neural_swap._match_pure_skin_lab(
        face, target, pure_skin, mask_u8, alpha=0.8, target_lab=target_lab
    )
    np.testing.assert_array_equal(base_match, with_tlab)

    base_shade = neural_swap._match_local_shading(face, target, maskf, strength=0.6)
    shade_tlab = neural_swap._match_local_shading(
        face, target, maskf, strength=0.6, target_lab=target_lab
    )
    np.testing.assert_array_equal(base_shade, shade_tlab)

    # Khi có target_stats, không chuyển target_bgr sang LAB nữa.
    target_lab_calls = 0

    def _spy_cvt(src, code, *args, **kwargs):
        nonlocal target_lab_calls
        if code == cv2.COLOR_BGR2LAB and src is target:
            target_lab_calls += 1
        return orig_cvt(src, code, *args, **kwargs)

    monkeypatch.setattr(neural_swap.cv2, "cvtColor", _spy_cvt)
    stats = np.array([[130.0, 12.0], [132.0, 4.0], [134.0, 4.0]], dtype=np.float32)
    out_stats = neural_swap._match_pure_skin_lab(
        face, target, pure_skin, mask_u8, alpha=0.8, target_stats=stats
    )
    assert out_stats.shape == face.shape
    assert target_lab_calls == 0

    # Trong _finish_swap_composite với local_shading=True & target_lab_stats=None,
    # aligned chỉ chuyển BGR2LAB đúng 1 lần cho cả _match_pure_skin_lab và _match_local_shading.
    sw, big_target, aligned, gen_face, mat, maskf_128 = _composite_fixtures()
    aligned_lab_calls = 0

    def _spy_aligned_cvt(src, code, *args, **kwargs):
        nonlocal aligned_lab_calls
        if code == cv2.COLOR_BGR2LAB and src is aligned:
            aligned_lab_calls += 1
        return orig_cvt(src, code, *args, **kwargs)

    monkeypatch.setattr(neural_swap.cv2, "cvtColor", _spy_aligned_cvt)
    sw._finish_swap_composite(
        big_target,
        aligned,
        gen_face,
        mat,
        (68, 68, 120, 120),
        np.zeros((5, 2), np.float32),
        maskf_128,
        None,
        None,
        None,
        1,
        local_shading=True,
        detail_transfer=0.0,
        enhance=False,
        micrograin=False,
        preserve_glasses=False,
    )
    assert aligned_lab_calls == 1


@pytest.mark.parametrize("fallback", [False, True])
def test_skin_lut_matches_float_mapping(monkeypatch, fallback: bool) -> None:
    rng = np.random.default_rng(552)
    face = rng.integers(0, 256, size=(61, 146, 3), dtype=np.uint8)[:, ::2]
    target = rng.integers(0, 256, size=face.shape, dtype=np.uint8)
    if fallback:
        face[:] = (120, 95, 71)
    mask = np.full(face.shape[:2], 255, dtype=np.uint8)
    skin = None if fallback else target[:, :, 0] < 128
    lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    calls = []
    lookup = cv2.LUT

    def spy(image, table):
        calls.append(table.shape)
        return lookup(image, table)

    monkeypatch.setattr(cv2, "LUT", spy)
    args = (face, target, skin, mask)
    expected = neural_swap._match_pure_skin_lab(*args, target_lab=lab)
    assert not calls
    actual = neural_swap._match_pure_skin_lab(*args, target_lab=lab, use_lut=True)
    assert calls == [(256, 1, 3)]
    np.testing.assert_array_equal(actual, expected)

    stats = np.array([[145, 24], [134, 18], [127, 16]], dtype=np.float32)
    ema = neural_swap._match_pure_skin_lab(*args, target_stats=stats)
    guarded = neural_swap._match_pure_skin_lab(*args, target_stats=stats, use_lut=True)
    # EMA target_stats cũng dùng LUT 8-bit tương đương (tiết kiệm float32 toàn crop).
    assert calls == [(256, 1, 3), (256, 1, 3)]
    np.testing.assert_array_equal(guarded, ema)


def test_skin_lut_only_for_hyperswap_video_2x() -> None:
    assert not NeuralFaceSwapper.video_color.use_lut("hyperswap", 2)
    config = neural_swap.VideoColorConfig(hyperswap_2x_lut=True)
    assert config.use_lut("hyperswap", 2)
    assert not config.use_lut("inswapper", 2)
    assert not config.use_lut("hyperswap", 1)
    assert not config.use_lut("hyperswap", 4)


def _set_live_provider_env(monkeypatch: pytest.MonkeyPatch, choice: str) -> None:
    monkeypatch.setenv(neural_swap.SWAP_PROVIDER_ENV, choice)
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    monkeypatch.setattr(neural_swap, "_preload_cuda_runtime", lambda *_: None)


def test_live_graph_auto_enables_when_provider_resolves_cuda(monkeypatch) -> None:
    import onnxruntime as ort

    _set_live_provider_env(monkeypatch, "auto")
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert not neural_swap._live_graph_enabled()
    with neural_swap.live_model_worker():
        assert neural_swap._live_graph_enabled()
        assert neural_swap._use_hyper_graph(neural_swap.HYPER_1C_PATH)
        assert not neural_swap._use_hyper_graph(neural_swap.HYPER_PATH)
        monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "0")
        assert not neural_swap._live_graph_enabled()
        monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
        monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "off")
        assert not neural_swap._live_graph_enabled()


@pytest.mark.parametrize(
    "available",
    [
        ["CPUExecutionProvider"],
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    ],
)
def test_live_graph_auto_disabled_without_cuda_provider(
    monkeypatch, available: list[str]
) -> None:
    import onnxruntime as ort

    _set_live_provider_env(monkeypatch, "auto")
    monkeypatch.setattr(ort, "get_available_providers", lambda: list(available))
    with neural_swap.live_model_worker():
        assert not neural_swap._live_graph_enabled()
        assert not neural_swap._use_hyper_graph(neural_swap.HYPER_1C_PATH)


def test_live_graph_auto_fails_safe_on_provider_resolution_error(monkeypatch) -> None:
    import onnxruntime as ort

    _set_live_provider_env(monkeypatch, "auto")

    def _unavailable() -> list[str]:
        raise RuntimeError("onnxruntime unavailable")

    monkeypatch.setattr(ort, "get_available_providers", _unavailable)
    with neural_swap.live_model_worker():
        assert not neural_swap._live_graph_enabled()
        assert not neural_swap._use_hyper_graph(neural_swap.HYPER_1C_PATH)


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("cuda", True),
        ("cpu", False),
        ("tensorrt", False),
        ("trt", False),
        ("dml", False),
        ("coreml", False),
    ],
)
def test_live_graph_explicit_provider_policy_unchanged(
    monkeypatch, choice: str, expected: bool
) -> None:
    import onnxruntime as ort

    _set_live_provider_env(monkeypatch, choice)
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ],
    )
    with neural_swap.live_model_worker():
        assert neural_swap._live_graph_enabled() is expected
        assert neural_swap._use_hyper_graph(neural_swap.HYPER_1C_PATH) is expected


def test_live_graph_default_provider_stays_disabled(monkeypatch) -> None:
    monkeypatch.delenv(neural_swap.SWAP_PROVIDER_ENV, raising=False)
    monkeypatch.delenv("IMAGEGUARD_LIVE_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("IMAGEGUARD_ORT_IO_BINDING", raising=False)
    with neural_swap.live_model_worker():
        assert not neural_swap._live_graph_enabled()
        assert not neural_swap._use_hyper_graph(neural_swap.HYPER_1C_PATH)


@pytest.mark.parametrize(
    ("available", "expect_graph"),
    [
        (["CUDAExecutionProvider", "CPUExecutionProvider"], True),
        (["CPUExecutionProvider"], False),
    ],
)
def test_auto_provider_hyper_session_graph_matches_resolved_provider(
    monkeypatch, available: list[str], expect_graph: bool
) -> None:
    import types

    import onnxruntime as ort

    from imageguard.forensics.ml import ort_runtime

    _set_live_provider_env(monkeypatch, "auto")
    monkeypatch.setattr(ort, "get_available_providers", lambda: list(available))
    monkeypatch.setattr(neural_swap, "_hyper_session_obj", None)
    monkeypatch.setattr(
        neural_swap, "hyperswap_path", lambda: neural_swap.HYPER_1C_PATH
    )
    has_cuda = "CUDAExecutionProvider" in available
    calls = []

    def make(path, *, cuda_graph=False, model_bytes=None):
        calls.append(cuda_graph)
        return types.SimpleNamespace(
            graph=cuda_graph,
            get_providers=lambda: (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if has_cuda
                else ["CPUExecutionProvider"]
            ),
            get_provider_options=lambda: (
                {"CUDAExecutionProvider": {"enable_cuda_graph": "1"}}
                if has_cuda
                else {}
            ),
        )

    class _Runner:
        def __init__(self, session, *, fixed_graph=False):
            assert getattr(session, "graph", False) == fixed_graph

        def run(self, feed, outputs):
            return []

    monkeypatch.setattr(neural_swap, "_make_session", make)
    monkeypatch.setattr(ort_runtime, "OrtGpuIoRunner", _Runner)
    with neural_swap.live_model_worker():
        session = neural_swap._hyper_session()
    assert calls == ([True] if expect_graph else [False])
    assert isinstance(session, neural_swap._LiveHyperGraph) is expect_graph
    assert neural_swap.live_graph_active() is expect_graph


def test_swap_realtime_returns_clean_crop_and_sharpens(monkeypatch) -> None:
    import types

    import cv2

    frame = np.full((240, 320, 3), 90, np.uint8)
    pts = np.array(
        [[130.0, 100.0], [190.0, 100.0], [160.0, 130.0], [138.0, 165.0], [182.0, 165.0]],
        dtype=np.float32,
    )
    soft_crop = np.full((128, 128, 3), 120, np.uint8)
    cv2.line(soft_crop, (30, 50), (98, 50), (60, 60, 60), 2)
    soft_crop = cv2.GaussianBlur(soft_crop, (5, 5), 1.3)
    mask_crop = np.ones((128, 128), np.float32)
    mat = np.float32([[1.0, 0.0, -96.0], [0.0, 1.0, -66.0]])

    swapper = NeuralFaceSwapper.__new__(NeuralFaceSwapper)
    swapper.model = "inswapper"
    swapper.video_color = types.SimpleNamespace(use_lut=lambda _m, _b: True)
    monkeypatch.setattr(
        neural_swap, "detect_primary_face_details",
        lambda _img: ((100, 60, 120, 130), 0.99, pts),
    )
    monkeypatch.setattr(
        swapper, "_run_generator",
        lambda _t, _p, _e, _b: (soft_crop.copy(), soft_crop.copy(), mat.copy(), mask_crop.copy(), 128),
    )
    monkeypatch.setattr(neural_swap, "_match_pure_skin_lab", lambda face, *_a, **_k: face)
    monkeypatch.setattr(neural_swap, "_match_local_shading", lambda face, *_a, **_k: face)

    monkeypatch.setenv("IMAGEGUARD_LIVE_SHARPEN", "0")
    _, meta_off = swapper.swap_realtime(frame, {"embedding": np.zeros((1, 512), np.float32)}, quality="fast")
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHARPEN", "1")
    _, meta_on = swapper.swap_realtime(frame, {"embedding": np.zeros((1, 512), np.float32)}, quality="fast")

    for meta in (meta_off, meta_on):
        assert meta["face_crop"] is not None and meta["face_crop"].shape == (128, 128, 3)
        assert meta["crop_mat"].shape == (2, 3)
        assert meta["crop_mask"].shape == (128, 128)
    lap_off = float(cv2.Laplacian(cv2.cvtColor(meta_off["face_crop"], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lap_on = float(cv2.Laplacian(cv2.cvtColor(meta_on["face_crop"], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert lap_on > lap_off * 1.25
