"""Deterministic parity tests for the realtime live postprocess path.

The live child spends most of its non-generator time in pure-skin Lab matching
and the combined local-shading + sharpen pass.  These tests pin the optimized
in-place implementations in ``realtime_swap`` to the original reference math
(``neural_swap._local_shading_lab`` plus the verbatim sharpen formula) so
thresholds, colour semantics, no-op branches and swap decisions cannot drift.
"""

from __future__ import annotations

import os
import threading

import cv2
import numpy as np
import pytest

from imageguard.evaluation import neural_swap as ns
from imageguard.evaluation import realtime_swap as mod
from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper, RealtimeStats

# ---------------------------------------------------------------------------
# Reference implementations (pre-optimization math, kept verbatim as oracle)
# ---------------------------------------------------------------------------


def _reference_sharpen_live_lab(
    lab_f: np.ndarray, target_lab: np.ndarray, maskf: np.ndarray
) -> bool:
    l_f, a_f, b_f = cv2.split(lab_f)
    l_t = cv2.extractChannel(target_lab, 0)
    blur_fine = cv2.GaussianBlur(l_f, (0, 0), 0.68)
    blur_f = cv2.GaussianBlur(l_f, (0, 0), 1.15)
    detail_f = np.clip(l_f - blur_f, -24.0, 24.0)
    speckle_f = l_f - blur_fine
    coherent_mid = np.clip(blur_fine - blur_f, -18.0, 18.0)
    blur_t = cv2.GaussianBlur(l_t, (0, 0), 0.82)
    hf_t = np.clip(l_t - blur_t, -7.0, 7.0)
    m = np.clip(maskf, 0.0, 1.0)
    span = cv2.morphologyEx(blur_f, cv2.MORPH_GRADIENT, None)
    edge = np.clip((span - 1.5) / 5.5, 0.0, 1.0)
    speckle_energy = cv2.blur(np.abs(speckle_f), (5, 5))
    flat = np.clip((6.5 - span) * 0.25, 0.0, 1.0)
    flat *= np.clip((speckle_energy - 0.55) * 0.85, 0.0, 1.0)
    gain_edge = 1.10 * edge
    gain_mid = 0.52 * (1.0 - flat) * (1.0 - 0.5 * edge)
    delta = (
        gain_edge * detail_f
        + gain_mid * coherent_mid
        - 0.68 * flat * detail_f
        + (0.30 * edge + 0.04 * (1.0 - 0.5 * flat)) * hf_t
    ) * m
    if float(np.max(np.abs(delta))) < 0.35:
        return False
    lightness = np.clip(l_f + delta, 0.0, 255.0)
    weight = flat * m * 0.75
    for chroma in (a_f, b_f):
        residual = cv2.GaussianBlur(chroma, (3, 3), 0) - chroma
        chroma += residual * weight * np.clip(
            (12.0 - np.abs(residual)) * 0.2, 0, 1
        )
    lab_f[:] = cv2.merge((lightness, a_f, b_f))
    return True


def _reference_sharpen_live_crop(
    face_bgr: np.ndarray, target_lab: np.ndarray, maskf: np.ndarray
) -> np.ndarray:
    if (
        face_bgr.ndim != 3
        or target_lab.ndim != 3
        or face_bgr.shape[:2] != target_lab.shape[:2]
        or maskf.shape[:2] != face_bgr.shape[:2]
    ):
        return face_bgr
    lab_f = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    if not _reference_sharpen_live_lab(lab_f, target_lab, maskf):
        return face_bgr
    return cv2.cvtColor(np.rint(lab_f).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _reference_shade_and_sharpen(
    face: np.ndarray,
    aligned: np.ndarray,
    target_lab: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    lab = ns._local_shading_lab(face, aligned, mask, 0.60, target_lab=target_lab)
    if lab is None:
        return _reference_sharpen_live_crop(face, target_lab, mask)
    _reference_sharpen_live_lab(lab, target_lab, mask)
    np.rint(lab, out=lab)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _reference_lab_color_stats(
    face_bgr: np.ndarray,
    maskf: np.ndarray,
    *,
    lab_img: np.ndarray | None = None,
) -> np.ndarray:
    m = np.asarray(maskf, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    sel = m > 0.5
    if not np.any(sel):
        sel = np.ones(m.shape, dtype=bool)
    lab = (
        np.asarray(lab_img, dtype=np.float32)
        if lab_img is not None
        else cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    )
    means, deviations = cv2.meanStdDev(lab, mask=sel.astype(np.uint8))
    return np.hstack((means, deviations)).astype(np.float32)


# ---------------------------------------------------------------------------
# Deterministic synthetic crops with tint, lighting, ROI and texture changes
# ---------------------------------------------------------------------------


def _make_crop_case(
    height: int,
    width: int,
    *,
    face_tint: tuple[float, float, float],
    face_gain: float,
    face_bias: float,
    target_tint: tuple[float, float, float],
    target_gain: float,
    target_bias: float,
    roi: tuple[float, float, float, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    low = (
        140.0
        + 26.0 * np.sin(xx / 17.0) * np.cos(yy / 21.0)
        - 0.10 * (yy - height / 2.0)
    )
    base = np.stack([low - 22.0, low + 5.0, low + 30.0], axis=2).astype(np.float32)
    pores = (
        rng.normal(0.0, 4.5, (height, width, 1)).astype(np.float32)
        + (2.8 * np.sin(xx / 2.3) * np.cos(yy / 2.7))[:, :, None]
    )
    face = np.clip(
        base * np.asarray(face_tint, dtype=np.float32) * face_gain
        + face_bias
        + pores,
        0.0,
        255.0,
    ).astype(np.uint8)
    # High-contrast eyes/brows/lips keep edge masking active.
    for fy0, fy1, fx0, fx1, colour in (
        (0.30, 0.39, 0.25, 0.42, (58, 74, 100)),
        (0.30, 0.39, 0.58, 0.75, (58, 74, 100)),
        (0.66, 0.74, 0.40, 0.60, (86, 90, 142)),
    ):
        y0, y1 = max(0, int(height * fy0)), max(1, int(height * fy1))
        x0, x1 = max(0, int(width * fx0)), max(1, int(width * fx1))
        face[y0:y1, x0:x1] = colour
    face = cv2.GaussianBlur(face, (3, 3), 0.45)

    target = np.clip(
        base * np.asarray(target_tint, dtype=np.float32) * target_gain
        + target_bias
        + rng.normal(0.0, 2.2, (height, width, 3)).astype(np.float32),
        0.0,
        255.0,
    ).astype(np.uint8)
    target = cv2.GaussianBlur(target, (5, 5), 0)

    x0f, y0f, x1f, y1f = roi
    mask = np.zeros((height, width), dtype=np.float32)
    cx = round(width * (x0f + x1f) * 0.5)
    cy = round(height * (y0f + y1f) * 0.5)
    ax = max(4, round(width * (x1f - x0f) * 0.5))
    ay = max(4, round(height * (y1f - y0f) * 0.5))
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
    mask = np.clip(
        cv2.GaussianBlur(mask, (0, 0), max(1.0, min(height, width) * 0.035)),
        0.0,
        1.0,
    )
    return face, target, mask


_CROP_CASES = [
    pytest.param(
        64, 64, (1.05, 1.00, 0.95), 1.00, 0.0,
        (0.92, 0.98, 1.07), 1.00, 4.0, (0.10, 0.12, 0.90, 0.88), 11,
        id="64x64-warm-face-cool-target",
    ),
    pytest.param(
        96, 128, (0.90, 0.96, 1.08), 1.05, -6.0,
        (1.08, 1.02, 0.94), 0.95, 10.0, (0.05, 0.10, 0.62, 0.72), 12,
        id="96x128-cool-face-warm-target-left-roi",
    ),
    pytest.param(
        128, 128, (1.00, 1.00, 1.00), 0.82, -4.0,
        (1.05, 1.00, 0.90), 1.18, 6.0, (0.35, 0.30, 0.96, 0.92), 13,
        id="128x128-dark-face-bright-target-right-roi",
    ),
    pytest.param(
        160, 120, (1.10, 1.02, 0.90), 1.15, 2.0,
        (0.90, 0.97, 1.08), 0.85, -2.0, (0.18, 0.10, 0.82, 0.90), 14,
        id="160x120-bright-face-dull-target-offcentre-roi",
    ),
    pytest.param(
        256, 256, (0.93, 0.98, 1.06), 1.00, 8.0,
        (1.06, 1.00, 0.92), 0.98, 5.0, (0.12, 0.08, 0.88, 0.86), 15,
        id="256x256-live-size",
    ),
]


def _lab_target(target_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


def _assert_unchanged(originals: list[np.ndarray], copies: list[np.ndarray]) -> None:
    for current, expected in zip(originals, copies, strict=True):
        np.testing.assert_array_equal(current, expected)


# ---------------------------------------------------------------------------
# Parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "height,width,face_tint,face_gain,face_bias,target_tint,target_gain,target_bias,roi,seed",
    _CROP_CASES,
)
def test_local_shading_live_matches_neural_swap_reference(
    height, width, face_tint, face_gain, face_bias,
    target_tint, target_gain, target_bias, roi, seed,
) -> None:
    face, target, mask = _make_crop_case(
        height, width,
        face_tint=face_tint, face_gain=face_gain, face_bias=face_bias,
        target_tint=target_tint, target_gain=target_gain, target_bias=target_bias,
        roi=roi, seed=seed,
    )
    lab_target = _lab_target(target)
    originals = [face, target, lab_target, mask]
    copies = [array.copy() for array in originals]

    expected = ns._local_shading_lab(
        face, target, mask, 0.60, target_lab=lab_target
    )
    actual = mod._local_shading_lab_live(
        face, target, mask, 0.60, target_lab=lab_target
    )
    assert expected is not None and actual is not None
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (height, width, 3) and actual.dtype == np.float32
    _assert_unchanged(originals, copies)

    # target_lab=None must compute the same field from target_bgr.
    expected_fallback = ns._local_shading_lab(
        face, target, mask, 0.60, target_lab=None
    )
    actual_fallback = mod._local_shading_lab_live(
        face, target, mask, 0.60, target_lab=None
    )
    np.testing.assert_array_equal(actual_fallback, expected_fallback)


@pytest.mark.parametrize(
    "height,width,face_tint,face_gain,face_bias,target_tint,target_gain,target_bias,roi,seed",
    _CROP_CASES,
)
def test_sharpen_live_lab_matches_reference_formula(
    height, width, face_tint, face_gain, face_bias,
    target_tint, target_gain, target_bias, roi, seed,
) -> None:
    face, target, mask = _make_crop_case(
        height, width,
        face_tint=face_tint, face_gain=face_gain, face_bias=face_bias,
        target_tint=target_tint, target_gain=target_gain, target_bias=target_bias,
        roi=roi, seed=seed,
    )
    lab_target = _lab_target(target)
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    expected_lab = lab.copy()
    actual_lab = lab.copy()
    originals = [lab_target, mask]
    copies = [array.copy() for array in originals]

    expected_changed = _reference_sharpen_live_lab(expected_lab, lab_target, mask)
    actual_changed = mod._sharpen_live_lab(actual_lab, lab_target, mask)
    assert actual_changed is expected_changed
    np.testing.assert_array_equal(actual_lab, expected_lab)
    if actual_changed:
        assert float(actual_lab.min()) >= 0.0
        assert float(actual_lab.max()) <= 255.0
    _assert_unchanged(originals, copies)


@pytest.mark.parametrize(
    "height,width,face_tint,face_gain,face_bias,target_tint,target_gain,target_bias,roi,seed",
    _CROP_CASES,
)
def test_sharpen_live_crop_and_combined_pass_match_reference(
    height, width, face_tint, face_gain, face_bias,
    target_tint, target_gain, target_bias, roi, seed,
) -> None:
    face, target, mask = _make_crop_case(
        height, width,
        face_tint=face_tint, face_gain=face_gain, face_bias=face_bias,
        target_tint=target_tint, target_gain=target_gain, target_bias=target_bias,
        roi=roi, seed=seed,
    )
    lab_target = _lab_target(target)
    originals = [face, target, lab_target, mask]
    copies = [array.copy() for array in originals]

    expected_sharpen = _reference_sharpen_live_crop(face, lab_target, mask)
    actual_sharpen = mod._sharpen_live_crop(face, lab_target, mask)
    np.testing.assert_array_equal(actual_sharpen, expected_sharpen)

    expected_combined = _reference_shade_and_sharpen(
        face, target, lab_target, mask
    )
    actual_combined = mod._shade_and_sharpen_live_crop(
        face, target, lab_target, mask
    )
    np.testing.assert_array_equal(actual_combined, expected_combined)
    assert actual_combined.shape == (height, width, 3)
    assert actual_combined.dtype == np.uint8
    _assert_unchanged(originals, copies)


def test_local_shading_degenerate_cases_match_reference() -> None:
    rng = np.random.default_rng(101)
    for height, width in ((64, 64), (48, 80)):
        face = rng.integers(20, 220, (height, width, 3), dtype=np.uint8)
        target = rng.integers(20, 220, (height, width, 3), dtype=np.uint8)
        lab_target = _lab_target(target)
        zeros = np.zeros((height, width), dtype=np.float32)
        small = np.zeros((height, width), dtype=np.float32)
        small[height // 2:height // 2 + 3, width // 2:width // 2 + 3] = 1.0
        for mask in (zeros, small):
            assert (
                mod._local_shading_lab_live(
                    face, target, mask, 0.60, target_lab=lab_target
                )
                is None
            )
            assert (
                ns._local_shading_lab(
                    face, target, mask, 0.60, target_lab=lab_target
                )
                is None
            )
        # strength <= 0 is a no-op regardless of mask.
        ones = np.ones((height, width), dtype=np.float32)
        assert (
            mod._local_shading_lab_live(
                face, target, ones, 0.0, target_lab=lab_target
            )
            is None
        )

    # 3-D mask uses channel 0, matching the reference implementation.
    face, target, mask = _make_crop_case(
        64, 64,
        face_tint=(1.0, 1.0, 1.0), face_gain=1.0, face_bias=0.0,
        target_tint=(1.05, 1.0, 0.95), target_gain=1.0, target_bias=4.0,
        roi=(0.1, 0.1, 0.9, 0.9), seed=102,
    )
    lab_target = _lab_target(target)
    mask_3d = np.stack([mask, mask * 0.25, mask * 0.0], axis=2)
    expected = ns._local_shading_lab(
        face, target, mask_3d, 0.60, target_lab=lab_target
    )
    actual = mod._local_shading_lab_live(
        face, target, mask_3d, 0.60, target_lab=lab_target
    )
    np.testing.assert_array_equal(actual, expected)


def test_sharpen_noop_early_exit_and_shape_guard() -> None:
    face = np.full((128, 128, 3), (120, 135, 150), dtype=np.uint8)
    target = face.copy()
    lab_target = _lab_target(target)
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    original = lab.copy()
    mask = np.ones((128, 128), dtype=np.float32)

    assert _reference_sharpen_live_lab(original.copy(), lab_target, mask) is False
    assert mod._sharpen_live_lab(lab, lab_target, mask) is False
    np.testing.assert_array_equal(lab, original)

    zero_mask = np.zeros((128, 128), dtype=np.float32)
    assert mod._sharpen_live_crop(face, lab_target, zero_mask) is face
    assert (
        mod._shade_and_sharpen_live_crop(face, target, lab_target, zero_mask)
        is face
    )
    # Shape mismatch guard returns the input object unchanged.
    assert mod._sharpen_live_crop(face, lab_target[:64], zero_mask) is face
    assert mod._sharpen_live_crop(face, lab_target, zero_mask[:64]) is face


def test_lab_color_stats_matches_reference_for_mask_variants() -> None:
    rng = np.random.default_rng(303)
    face = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    masks = [
        rng.random((96, 128)) > 0.3,
        rng.random((96, 128), dtype=np.float32),
        np.zeros((96, 128), dtype=np.float32),
        np.zeros((96, 128), dtype=bool),
        np.ones((96, 128), dtype=np.float32),
        rng.random((96, 128, 3)),
        rng.random((96, 128, 3), dtype=np.float32),
        rng.integers(0, 256, (96, 128), dtype=np.uint8),
    ]
    originals = [face, lab] + [np.asarray(mask).copy() for mask in masks]
    copies = [array.copy() for array in originals]
    for mask in masks:
        for lab_img in (lab, None):
            expected = _reference_lab_color_stats(face, mask, lab_img=lab_img)
            actual = mod.lab_color_stats(face, mask, lab_img=lab_img)
            assert actual.shape == (3, 2) and actual.dtype == np.float32
            np.testing.assert_array_equal(actual, expected)
    _assert_unchanged(originals, copies)


# ---------------------------------------------------------------------------
# Swap decision/metadata parity with reference postprocess
# ---------------------------------------------------------------------------


def _tpl_pts5(cx: float, cy: float, scale: float) -> np.ndarray:
    tpl = ns.ARC128_DST.astype(np.float64)
    return ((tpl - tpl.mean(axis=0)) * scale + np.array([cx, cy])).astype(np.float32)


def _build_synth_swapper(pts: np.ndarray, bbox: tuple[int, int, int, int]):
    sw = RealtimeFaceSwapper.__new__(RealtimeFaceSwapper)
    sw._filter = mod.OneEuroLandmarkFilter()
    sw._mask_cache = None
    sw._frames_since_mask = 0
    sw._prev_pts = None
    sw.stats = RealtimeStats()
    sw._lock = threading.Lock()
    sw._embedding = np.zeros((1, 512), np.float32)
    sw._mask_every = 4
    sw._jump_frac = 0.08
    sw.alignment_gate = True
    sw._tracker = mod.IouFaceTracker()
    sw._temporal = mod.TemporalSwapState(min_cutoff=1.4, beta=0.05)
    sw._prev_good_mat = None
    sw._reuse_streak = 0
    sw._prev_mask_full = None
    sw._prev_bbox = None
    sw._detect = lambda _f: (bbox, 0.95, np.asarray(pts, np.float32))
    return sw


_TIMING_META_KEYS = {
    "ms",
    "fps",
    "generator_ms",
    "postprocess_ms",
    "composite_ms",
    "fit_wait_ms",
    "generated_fit_ms",
    "surface_fit_ms",
    "organ_sync_ms",
    "r18_xseg_ms",
}


def _assert_value_equal(actual: object, expected: object, path: str) -> None:
    if isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and isinstance(expected, np.ndarray), path
        np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif isinstance(actual, dict):
        assert isinstance(expected, dict) and set(actual) == set(expected), path
        for key in actual:
            _assert_value_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(actual, (list, tuple)):
        assert isinstance(expected, (list, tuple)), path
        assert len(actual) == len(expected), path
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            _assert_value_equal(a, b, f"{path}[{index}]")
    else:
        assert actual == expected, path


def test_swap_decisions_and_metadata_match_reference_postprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", "0")
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHARPEN", "1")
    monkeypatch.setattr(
        ns, "_parse_crop_semantics", lambda *_a, **_k: (None, None, None, None)
    )
    monkeypatch.setattr(mod, "_hyper_session", lambda: None)

    def fake_hyper(_session, _embedding, aligned):
        base = aligned.astype(np.float32)
        generated = np.clip(
            base * np.array([0.92, 0.97, 1.06], dtype=np.float32)
            + 7.0
            + np.float32(2.0) * np.sin(base),
            0.0,
            255.0,
        ).astype(np.uint8)
        return generated, np.ones(aligned.shape[:2], dtype=np.float32)

    monkeypatch.setattr(mod, "_run_hyperswap", fake_hyper)

    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    field = 120.0 + 25.0 * np.sin(xx / 29.0) * np.cos(yy / 31.0)
    frame = np.clip(
        np.stack([field - 18.0, field + 4.0, field + 28.0], axis=2), 0.0, 255.0
    ).astype(np.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    pts = _tpl_pts5(160.0, 130.0, 0.9)
    bbox = (100, 60, 120, 130)
    mesh = np.zeros((478, 2), np.float32)

    def run_swap():
        swapper = _build_synth_swapper(pts, bbox)
        return swapper.swap(
            frame,
            crop_only=True,
            face_detection=(bbox, 0.95, pts),
            mesh_landmarks=mesh,
        )

    out_opt, meta_opt = run_swap()
    assert out_opt is not None and meta_opt["swapped"] is True
    assert meta_opt["crop_only"] is True
    assert meta_opt["face_crop"] is out_opt

    with monkeypatch.context() as patch:
        patch.setattr(
            mod, "_shade_and_sharpen_live_crop", _reference_shade_and_sharpen
        )
        out_ref, meta_ref = run_swap()

    assert out_ref is not None
    np.testing.assert_array_equal(out_opt, out_ref)
    assert set(meta_opt) == set(meta_ref)
    for key in sorted(meta_opt):
        if key in _TIMING_META_KEYS:
            continue
        _assert_value_equal(meta_opt[key], meta_ref[key], key)
    # Forensic/decision fields explicitly observed unchanged.
    for key in (
        "face",
        "swapped",
        "gate_ok",
        "gate_reason",
        "engine_selected",
        "engine_effective",
        "boost",
        "input_size",
        "bbox",
        "bbox_smooth",
        "face_id",
        "yaw_deg",
        "occlusion_frac",
        "restored",
        "glasses_rim",
        "mask_cached",
        "lab_stats",
        "landmarks",
    ):
        assert meta_opt[key] == meta_ref[key], key
    assert os.environ["IMAGEGUARD_LIVE_SHARPEN"] == "1"
