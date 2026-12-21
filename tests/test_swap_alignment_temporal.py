"""W1 (12/2026) — căn chỉnh Umeyama + cổng khung + tracker IoU + seam + temporal.

Toàn bộ test synthetic (cv2 + numpy thuần) — không cần model ONNX, không cần
ảnh mẫu, không dùng mạng. Số đo (jitter, seam score) được in ra stdout để đối
chiếu với claim trong WORKER_REPORT.md.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from imageguard.evaluation.neural_swap import (
    ALIGN_MAX_REPROJ_PX,
    ARC128_DST,
    NeuralFaceSwapper,
    align_face_gated,
    alignment_reprojection_error,
    seam_gradient_score,
    umeyama_similarity,
)
from imageguard.evaluation.realtime_swap import (
    GATE_MIN_FACE_SIDE,
    GATE_OCCLUSION,
    GATE_YAW_DEG,
    POSE_FOCAL_FACTOR,
    POSE_MODEL_3D_5,
    IouFaceTracker,
    TemporalSwapState,
    _bbox_iou,
    _translate_mask,
    _yaw_solvepnp,
    ema_update,
    frame_gate,
    jitter_hf,
    jitter_std,
    lab_color_stats,
)
from imageguard.evaluation.swap_goals import (
    IDENTITY_GATE_THRESHOLD,
    identity_ok,
)

RNG = np.random.default_rng(20261205)


# ---------------------------------------------------------------- fixtures
def _tpl_proportioned_pts5(cx: float, cy: float, scale: float) -> np.ndarray:
    """5 mốc có ĐÚNG tỉ lệ template arcface_128, đặt vào khung qua similarity.

    Đặt bằng similarity (quay 0 + tỉ lệ + tịnh) nên sai số tái chiếu Umeyama
    về template phải ≈ 0 — mô phỏng phát hiện mốc chuẩn trên mặt frontal.
    """
    tpl = ARC128_DST.astype(np.float64)
    return ((tpl - tpl.mean(axis=0)) * scale + np.array([cx, cy])).astype(np.float32)


_FRONTAL_PTS = _tpl_proportioned_pts5(cx=160.0, cy=130.0, scale=0.9)
_FRONTAL_BBOX = (100, 60, 120, 130)


def _profile_pts5() -> np.ndarray:
    """Mặt quay ~90°: hai mắt xích lại gần nhau, mũi hắt sang một bên."""
    return np.array(
        [
            [150.0, 100.0],
            [153.0, 100.5],
            [200.0, 128.0],
            [192.0, 155.0],
            [196.0, 155.0],
        ],
        dtype=np.float32,
    )


# ================================================================ item 1
def test_umeyama_similarity_recovers_known_transform() -> None:
    """Similarity đã biết (quay 8°, scale 1,3, tịnh) → Umeyama trả đúng 2x3."""
    src = RNG.uniform(0.0, 100.0, (5, 2))
    theta = math.radians(8.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    dst = 1.3 * (src @ rot.T) + np.array([5.0, -3.0])
    mat = umeyama_similarity(src, dst)
    assert mat.shape == (2, 3)
    assert mat.dtype == np.float32
    proj = src @ mat[:, :2].T + mat[:, 2]
    assert float(np.abs(proj - dst).max()) < 1e-3
    # định thức dương: không lọt phép phản chiếu
    assert float(np.linalg.det(mat[:, :2])) > 0.0


def test_umeyama_similarity_noisy_fit_beats_identity() -> None:
    """Có nhiễu: Umeyama vẫn là bình phương tối thiểu — lỗi nhỏ hơn ma trận đơn vị."""
    src = ARC128_DST.astype(np.float64) * 2.0
    dst = src + RNG.normal(0.0, 1.5, src.shape)
    mat = umeyama_similarity(src, dst)
    err_fit = alignment_reprojection_error(src, dst, mat)
    err_ident = alignment_reprojection_error(src, dst, np.eye(2, 3))
    assert err_fit < err_ident
    assert err_fit < 2.0


def test_umeyama_similarity_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError):
        umeyama_similarity(np.zeros((5, 2)), np.zeros((5, 2)))
    with pytest.raises(ValueError):
        umeyama_similarity(np.full((5, 2), np.nan), ARC128_DST)
    with pytest.raises(ValueError):
        umeyama_similarity(ARC128_DST[:2], ARC128_DST)


def test_alignment_reprojection_error_exact_and_shifted() -> None:
    err0 = alignment_reprojection_error(ARC128_DST, ARC128_DST, np.eye(2, 3))
    assert err0 == pytest.approx(0.0, abs=1e-6)
    shift = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    err2 = alignment_reprojection_error(ARC128_DST, ARC128_DST, shift)
    assert err2 == pytest.approx(2.0)


def test_align_face_gated_three_branches() -> None:
    """Ba nhánh của cổng căn chỉnh: tốt / xấu không có prev / xấu có prev."""
    img = cv2.cvtColor(
        np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (128, 1)),
        cv2.COLOR_GRAY2BGR,
    )
    good_pts = _tpl_proportioned_pts5(80.0, 80.0, 0.5)
    aligned, mat, meta = align_face_gated(img, good_pts, ARC128_DST, 128)
    assert aligned.shape == (128, 128, 3)
    assert mat.shape == (2, 3)
    assert meta["alignment_error_px"] <= ALIGN_MAX_REPROJ_PX
    assert meta["alignment_fallback"] is False
    assert meta["alignment_used_prev"] is False

    # Méo dạng giãn trục y (không phải similarity) → sai số tái chiếu > 3 px.
    bad = ARC128_DST.astype(np.float32).copy()
    bad[:, 1] *= 1.6
    _a2, _m2, meta2 = align_face_gated(img, bad, ARC128_DST, 128)
    assert meta2["alignment_error_px"] > ALIGN_MAX_REPROJ_PX
    assert meta2["alignment_fallback"] is True
    assert meta2["alignment_used_prev"] is False

    # Có ma trận tốt trước đó → tái dùng đúng ma trận đó, cờ fallback bật.
    _a3, m3, meta3 = align_face_gated(
        img, bad, ARC128_DST, 128, prev_matrix=np.asarray(mat)
    )
    assert meta3["alignment_fallback"] is True
    assert meta3["alignment_used_prev"] is True
    assert np.allclose(m3, mat)
    assert meta3["alignment_error_px"] == pytest.approx(meta2["alignment_error_px"])


def test_alignment_gate_is_boost_invariant() -> None:
    """Cùng một gương mặt ở boost 1 và boost 2 phải cho CÙNG quyết định cổng.

    Lý do (đo thật 26 ảnh camera, xem docs/reports/2026-12-05-round3): sai số tái
    chiếu thô trong không gian crop-256 có median 4,00 px nên cổng 3 px trượt
    26/26 khung thật; quy về template gốc 128 thì median 2,00 px và 22/26 đạt.
    Cổng vì thế xét ``alignment_error_norm_px``, không xét sai số thô.
    """
    rng = np.random.default_rng(424242)
    img = np.full((240, 320, 3), 120, np.uint8)
    pts = _tpl_proportioned_pts5(160.0, 130.0, 0.9)
    # Nhiễu mốc cỡ 5% khoảng cách hai mắt — mức nhiễu YuNet quan sát được trên ảnh thật.
    iod = float(np.linalg.norm(pts[0] - pts[1]))
    noisy = pts + rng.normal(0.0, 0.05 * iod, size=pts.shape).astype(np.float32)

    _a1, _m1, meta1 = align_face_gated(img, noisy, ARC128_DST, 128)
    _a2, _m2, meta2 = align_face_gated(img, noisy, ARC128_DST * 2.0, 256)

    # Sai số thô tỉ lệ thuận boost; sai số quy đổi thì bất biến.
    assert meta1["alignment_iod_scale"] == pytest.approx(1.0, rel=1e-3)
    assert meta2["alignment_iod_scale"] == pytest.approx(2.0, rel=1e-3)
    assert meta2["alignment_error_px"] == pytest.approx(
        2.0 * meta1["alignment_error_px"], rel=1e-2
    )
    assert meta2["alignment_error_norm_px"] == pytest.approx(
        meta1["alignment_error_norm_px"], rel=1e-2
    )
    # Nhiễu 5% IOD vẫn phải ĐẠT cổng (nếu không, cổng vô nghĩa trên ảnh thật).
    assert meta1["alignment_fallback"] is False
    assert meta1["alignment_fallback"] == meta2["alignment_fallback"]
    print(
        f"\n[align] err_norm boost1={meta1['alignment_error_norm_px']:.3f}px "
        f"boost2={meta2['alignment_error_norm_px']:.3f}px "
        f"(err thô {meta1['alignment_error_px']:.3f} / {meta2['alignment_error_px']:.3f})"
    )


def test_alignment_gate_still_trips_when_normalized() -> None:
    """Méo không phải similarity vẫn trượt cổng dù đã quy đổi (không nới lỏng)."""
    img = np.full((240, 320, 3), 90, np.uint8)
    bad = ARC128_DST.astype(np.float32).copy()
    bad[:, 1] *= 1.6
    _a, _m, meta = align_face_gated(img, bad, ARC128_DST * 2.0, 256)
    assert meta["alignment_error_norm_px"] > ALIGN_MAX_REPROJ_PX
    assert meta["alignment_fallback"] is True


# ================================================================ item 2
def _project_five_points(yaw: float, pitch: float, roll: float) -> np.ndarray:
    x, y, w, h = _FRONTAL_BBOX
    f = POSE_FOCAL_FACTOR * max(w, h)
    camera = np.array([[f, 0, x + w / 2], [0, f, y + h / 2], [0, 0, 1]])
    rx, ry, rz = (
        cv2.Rodrigues(axis * math.radians(angle))[0]
        for axis, angle in zip(np.eye(3), (pitch, yaw, roll), strict=True)
    )
    image, _ = cv2.projectPoints(
        POSE_MODEL_3D_5, rz @ ry @ rx, np.array([0., 0., 240.]), camera, None,
    )
    return image.reshape(5, 2)


@pytest.mark.parametrize("yaw", [-65, -35, 0, 35, 65])
@pytest.mark.parametrize(("pitch", "roll"), [(-12, 25), (0, 0), (12, -25)])
def test_five_point_yaw_separates_turn_from_roll(yaw: int, pitch: int, roll: int) -> None:
    points = _project_five_points(yaw, pitch, roll)
    assert _yaw_solvepnp(points, _FRONTAL_BBOX) == pytest.approx(yaw, abs=0.01)
    ok, measured, _, reason = frame_gate(points, _FRONTAL_BBOX)
    assert measured == pytest.approx(yaw, abs=0.01)
    # Compare against the original horizontal proxy, including rolled views.
    dx = abs(points[2, 0] - points[:2, 0].mean())
    ratio = dx / (0.62 * np.linalg.norm(points[1] - points[0]))
    unsafe_crop = math.degrees(math.asin(min(1.0, ratio))) > GATE_YAW_DEG
    assert ok == (abs(yaw) <= GATE_YAW_DEG and not unsafe_crop)
    assert reason == ("no_mask" if ok else "yaw")


def test_five_point_crop_veto_keeps_measured_angle_and_occlusion() -> None:
    # Mirror the same turn. Verify displacement, independently of the solver.
    pts = _project_five_points(-35, -12, -25)
    dx = abs(pts[2, 0] - pts[:2, 0].mean())
    assert dx > 0.62 * np.linalg.norm(pts[0] - pts[1]) * math.sin(math.radians(60))
    mask = np.zeros((130, 120), np.float32)
    ok, yaw, occ, reason = frame_gate(pts, _FRONTAL_BBOX, mask)
    assert not ok and reason == "yaw+occlusion"
    assert yaw == pytest.approx(-35, abs=0.01) and occ == 1.0


@pytest.mark.parametrize("yaw", [-65, -35, 35, 65])
@pytest.mark.parametrize(("pitch", "roll"), [(-12, 25), (12, -25)])
def test_five_point_fallback_recovers_projected_pose(monkeypatch, yaw, pitch, roll):
    points = _project_five_points(yaw, pitch, roll)
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **kw: (False, None, None))
    ok, measured, _, reason = frame_gate(points, _FRONTAL_BBOX)
    assert measured == pytest.approx(yaw, abs=0.02)
    if abs(yaw) > GATE_YAW_DEG:
        assert not ok and reason == "yaw"


@pytest.mark.parametrize("failure", ["empty", "error", "behind", "nonfinite"])
def test_five_point_missing_pose_must_not_accept_a_guessed_angle(monkeypatch, failure):
    def backup(*args, **kwargs):
        if failure == "error":
            raise cv2.error("no result")
        if failure == "empty":
            return 0, (), (), None
        return 1, (np.zeros((3, 1)),), (np.zeros((3, 1)),), None

    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **kw: (False, None, None))
    monkeypatch.setattr(cv2, "solvePnPGeneric", backup)
    depth = np.nan if failure == "nonfinite" else -300.0
    monkeypatch.setattr(cv2, "solvePnPRefineLM", lambda *a, **kw: (
        np.zeros((3, 1)), np.array([[0.0], [0.0], [depth]]),
    ))
    assert frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX) == (False, 0.0, 0.0, "degenerate")
    # A valid current metric pose is independent of either five-point solver.
    assert frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX, metric_yaw_deg=-34) == (True, -34.0, 0.0, "no_mask")


def test_five_point_fallback_tracks_eye_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object, **kwargs: object) -> None:
        raise cv2.error("unavailable")

    monkeypatch.setattr(cv2, "solvePnP", unavailable)
    for angle in (-35, 35):
        estimates = [
            frame_gate(_project_five_points(angle, 0, roll), _FRONTAL_BBOX)[1]
            for roll in (-25, 0, 25)
        ]
        assert estimates[0] * angle > 0
        assert estimates == pytest.approx([estimates[0]] * 3)


@pytest.mark.parametrize("depth", [-300., math.nan])
def test_five_point_invalid_pose_uses_fallback(monkeypatch: pytest.MonkeyPatch, depth: float) -> None:
    invalid = (True, np.zeros((3, 1)), np.array([[0.], [0.], [depth]]))
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **kw: invalid)
    assert _yaw_solvepnp(_FRONTAL_PTS, _FRONTAL_BBOX) is None
    assert frame_gate(_profile_pts5(), (110, 50, 140, 140))[3] == "yaw"


def test_frame_gate_frontal_ok() -> None:
    ok, yaw, occ, reason = frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX)
    assert ok is True
    assert abs(yaw) < 15.0
    assert occ == 0.0
    assert reason == "no_mask"


def test_frame_gate_profile_rejected_on_yaw() -> None:
    ok, yaw, _occ, reason = frame_gate(_profile_pts5(), (110, 50, 140, 140))
    assert ok is False
    assert abs(yaw) > GATE_YAW_DEG
    assert reason == "yaw"


def test_frame_gate_occlusion_rejected() -> None:
    h, w = 200, 320
    mask = np.zeros((h, w), dtype=np.float32)
    x, y, bw, bh = _FRONTAL_BBOX
    mask[y : y + bh // 2, x : x + bw] = 1.0  # che nửa trên bbox → occl ≈ 0.5
    ok, yaw, occ, reason = frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX, mask)
    assert ok is False
    assert occ > GATE_OCCLUSION
    assert reason == "occlusion"
    assert abs(yaw) < GATE_YAW_DEG  # chỉ bị từ chối vì che khuất


def test_frame_gate_full_cover_mask_ok() -> None:
    h, w = 200, 320
    mask = np.zeros((h, w), dtype=np.float32)
    x, y, bw, bh = _FRONTAL_BBOX
    mask[y : y + bh, x : x + bw] = 1.0
    ok, _yaw, occ, reason = frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX, mask)
    assert ok is True
    assert occ < 0.05
    assert reason == "ok"


def test_frame_gate_accepts_bbox_local_mask() -> None:
    local = np.ones((_FRONTAL_BBOX[3], _FRONTAL_BBOX[2]), dtype=np.float32)
    ok, _yaw, occ, reason = frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX, local)
    assert ok is True and occ == 0.0 and reason == "ok"


def test_frame_gate_yaw_and_occlusion_combined_reason() -> None:
    h, w = 200, 320
    mask = np.zeros((h, w), dtype=np.float32)
    ok, _yaw, _occ, reason = frame_gate(_profile_pts5(), (110, 50, 140, 140), mask)
    assert ok is False
    assert reason == "yaw+occlusion"


def test_frame_gate_degenerate_inputs() -> None:
    assert frame_gate(np.zeros((5, 2)), _FRONTAL_BBOX)[3] == "degenerate"
    assert frame_gate(np.full((5, 2), np.nan), _FRONTAL_BBOX)[3] == "degenerate"
    ok, _yaw, _occ, reason = frame_gate(_FRONTAL_PTS, (10, 10, 0, 0))
    assert ok is False and reason == "degenerate"


def test_frame_gate_reasons_are_stable_vocabulary() -> None:
    """reason chỉ nằm trong tập đã tài liệu — caller/HUD không phải đoán chuỗi."""
    vocab = {"ok", "no_mask", "small_face", "yaw", "occlusion", "yaw+occlusion", "degenerate"}
    cases = [
        frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX),
        frame_gate(_profile_pts5(), (110, 50, 140, 140)),
        frame_gate(_FRONTAL_PTS, _FRONTAL_BBOX, np.zeros((200, 320), np.float32)),
    ]
    assert all(r[3] in vocab for r in cases)


# ================================================================ item 3
def test_iou_tracker_keeps_id_under_jitter() -> None:
    tr = IouFaceTracker()
    first = tr.update((100, 100, 80, 80))
    ids = [first] + [
        tr.update((100 + int(RNG.normal(0, 3)), 100 + int(RNG.normal(0, 3)), 80, 80))
        for _ in range(30)
    ]
    assert len(set(ids)) == 1


def test_iou_tracker_switches_id_only_on_far_jump() -> None:
    tr = IouFaceTracker()
    a = tr.update((100, 100, 80, 80))
    # IoU < 0.3 nhưng tâm còn gần (<= 0.5 × max(w,h) = 40) → GIỮ id.
    b = tr.update((139, 100, 80, 80))
    assert b == a
    # Nhảy thật sự (tâm xa hơn nửa cạnh mặt) → id MỚI.
    c = tr.update((400, 400, 80, 80))
    assert c != a


def test_iou_tracker_hint_and_reset() -> None:
    tr = IouFaceTracker()
    assert tr.update((100, 100, 80, 80)) == 1
    assert tr.update((105, 100, 80, 80), face_id_hint=77) == 77
    assert tr.update((106, 100, 80, 80)) == 77  # hint đăng ký track mới
    tr.reset()
    assert tr.update((100, 100, 80, 80)) == 1  # đếm lại từ đầu


def test_bbox_iou_sanity() -> None:
    assert _bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert _bbox_iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert _bbox_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50.0 / 150.0)
    assert _bbox_iou((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0


# ================================================================ item 4
def _seam_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ảnh nền gradient mượt + patch sáng: cứng vs lông vũ cùng một vùng."""
    base = cv2.cvtColor(
        np.tile(np.linspace(90, 110, 256, dtype=np.uint8), (256, 1)),
        cv2.COLOR_GRAY2BGR,
    )
    patch = np.full((256, 256, 3), 190, dtype=np.uint8)
    mask_hard = np.zeros((256, 256), dtype=np.float32)
    mask_hard[64:192, 64:192] = 1.0
    alpha = cv2.GaussianBlur(mask_hard, (0, 0), 6.0)
    hard = base.copy()
    hard[64:192, 64:192] = patch[64:192, 64:192]
    soft = np.clip(
        np.rint(
            base.astype(np.float32) * (1.0 - alpha[:, :, None])
            + patch.astype(np.float32) * alpha[:, :, None]
        ),
        0,
        255,
    ).astype(np.uint8)
    return hard, soft, mask_hard, alpha  # type: ignore[return-value]


def test_seam_gradient_score_feathered_lower_than_hard() -> None:
    """Mask lông vũ phải cho seam score THẤP HƠN mask cứng (item 4)."""
    hard, soft, mask_hard, alpha = _seam_fixture()
    score_hard = seam_gradient_score(hard, mask_hard)
    score_soft = seam_gradient_score(soft, alpha)
    print(f"\n[seam] hard={score_hard:.2f} feathered={score_soft:.2f}")
    assert score_soft < score_hard


def test_seam_gradient_score_rejects_bad_mask_shape() -> None:
    img = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError):
        seam_gradient_score(img, np.zeros((32, 32), np.float32))


# ================================================================ item 5
def test_jitter_std_and_temporal_smoothing_reduction() -> None:
    """30 khung có jitter: làm mượt phải giảm boundary jitter std >= 30%.

    Số đo in ra stdout: raw/smoothed (px) và tỉ lệ giảm (%).
    """
    base = np.array(
        [
            [100.0, 100.0],
            [160.0, 100.0],
            [130.0, 130.0],
            [110.0, 160.0],
            [150.0, 160.0],
        ],
        dtype=np.float32,
    )
    seq = np.stack(
        [
            base + RNG.normal(0.0, 2.5, size=base.shape).astype(np.float32)
            for _ in range(30)
        ]
    )
    state = TemporalSwapState(fps=24.0)
    smoothed = np.stack([state.smooth_landmarks(p) for p in seq])
    raw_std = jitter_std(seq)
    smooth_std = jitter_std(smoothed)
    reduction = 100.0 * (1.0 - smooth_std / raw_std)
    print(
        f"\n[jitter] raw={raw_std:.3f}px smoothed={smooth_std:.3f}px "
        f"reduction={reduction:.1f}%"
    )
    assert reduction >= 30.0


def test_jitter_std_input_validation() -> None:
    with pytest.raises(ValueError):
        jitter_std(np.zeros((1, 5, 2)))
    with pytest.raises(ValueError):
        jitter_std(np.zeros((5, 2)))


def test_jitter_hf_is_motion_robust() -> None:
    """``jitter_std`` lẫn chuyển động thật; ``jitter_hf`` (sai phân bậc 2) thì không.

    Đo thật của Lead (12/2026): chuỗi 5 mốc tịnh tiến 12 px/khung + nhiễu 2 px cho
    ``jitter_std`` thô = 104,9 px — tức là đo chuyển động chứ không đo rung, và bật
    lọc chỉ "giảm" 0,4 %. Cổng "giảm ≥ 30 %" vì thế phải đo bằng ``jitter_hf``.
    """
    rng = np.random.default_rng(99)
    frames, speed = 60, 12.0
    t = np.arange(frames, dtype=np.float64)
    base5 = ARC128_DST.astype(np.float64) * 0.5
    truth = base5[None, :, :] + np.stack([speed * t, np.zeros(frames)], axis=1)[:, None, :]
    noisy = truth + rng.normal(0.0, 2.0, truth.shape)

    # jitter_std bị chuyển động chi phối
    assert jitter_std(noisy) > 50.0
    # jitter_hf chỉ còn nhiễu (sigma*sqrt(6) ≈ 4.90 với sigma=2)
    hf_raw = jitter_hf(noisy)
    assert hf_raw == pytest.approx(2.0 * math.sqrt(6.0), rel=0.15)

    state = TemporalSwapState(min_cutoff=1.2, beta=0.04, fps=15.0)
    smoothed = np.stack([state.smooth_landmarks(p) for p in noisy])
    red_abs = 100.0 * (1.0 - jitter_std(smoothed) / jitter_std(noisy))
    red_hf = 100.0 * (1.0 - jitter_hf(smoothed) / hf_raw)
    print(
        f"\n[jitter-moving] std: thô {jitter_std(noisy):.2f} → lọc {jitter_std(smoothed):.2f} "
        f"(giảm {red_abs:.1f}%) | hf: thô {hf_raw:.3f} → lọc {jitter_hf(smoothed):.3f} "
        f"(giảm {red_hf:.1f}%)"
    )
    assert red_hf >= 30.0


def test_jitter_hf_input_validation() -> None:
    with pytest.raises(ValueError):
        jitter_hf(np.zeros((2, 5, 2)))  # cần F >= 3
    with pytest.raises(ValueError):
        jitter_hf(np.zeros((5, 2)))


def test_one_euro_lag_within_one_frame_on_moving_sequence() -> None:
    """Cổng B: lag của bộ lọc phải <= 1 khung trên chuỗi chuyển động thật.

    Đo thật 12/2026: min_cutoff=1.2/beta=0.04 cho lag 3.52 px = 0.29 khung
    (speed 12 px/khung), jitter_hf giảm 49.3%. Khóa tham số mặc định không được
    vượt 1 khung lag, nếu không mặt sẽ trễ thấy rõ khi quay nhanh.
    """
    from imageguard.evaluation.neural_swap import OneEuroLandmarkFilter

    rng = np.random.default_rng(5)
    frames, speed = 60, 12.0
    t = np.arange(frames, dtype=np.float64)
    base = np.stack([speed * t, np.zeros(frames)], axis=1)
    truth = np.repeat(base[:, None, :], 5, axis=1)
    noisy = truth + rng.normal(0.0, 2.0, truth.shape)
    filt = OneEuroLandmarkFilter(min_cutoff=1.2, beta=0.04, fps=15.0)
    smoothed = np.stack([filt.filter(p) for p in noisy])
    lag_px = float(np.mean(np.linalg.norm(smoothed[-10:] - truth[-10:], axis=2)))
    lag_frames = lag_px / speed
    reduction = 100.0 * (1.0 - jitter_hf(smoothed) / jitter_hf(noisy))
    print(f"\n[lag] {lag_px:.2f}px = {lag_frames:.2f} frame | jitter_hf reduction {reduction:.1f}%")
    assert lag_frames <= 1.0
    assert reduction >= 30.0


def test_jitter_hf_matches_white_noise_theory_and_ignores_acceleration() -> None:
    """jitter_hf ≈ σ√6 với nhiễu trắng; gia tốc KHÔNG làm lệch (std của hằng số = 0).

    Đây là phép kiểm chứng độc lập cáo buộc của W4 cho rằng quỹ đạo bậc hai gây
    "nonzero baseline contamination": đo thật acc = 0/1/5 px/frame² đều cho
    jitter_hf = 4.873 (σ=2 → σ√6 = 4.899), bias ≈ 0.
    """
    t = np.arange(60, dtype=np.float64)
    vals = []
    for acc in (0.0, 1.0, 5.0):
        base = np.stack([0.5 * acc * t**2, np.zeros(60)], axis=1)
        truth = np.repeat(base[:, None, :], 5, axis=1)
        noisy = truth + np.random.default_rng(5).normal(0.0, 2.0, truth.shape)
        vals.append(jitter_hf(noisy))
    assert max(vals) - min(vals) < 1e-9  # gia tốc không ảnh hưởng
    assert vals[0] == pytest.approx(2.0 * math.sqrt(6.0), rel=0.05)


def test_frame_gate_abstains_on_small_face() -> None:
    """Advisor #4: mặt quá nhỏ → abstention, không phóng to ảnh đoán."""
    ok, _yaw, _occ, reason = frame_gate(_FRONTAL_PTS, (10, 10, 60, 70))
    assert ok is False and reason == "small_face"
    assert min(60, 70) < GATE_MIN_FACE_SIDE
    # ngay trên ngưỡng thì không bị loại vì kích thước
    _ok2, _y2, _o2, reason2 = frame_gate(_FRONTAL_PTS, (10, 10, 120, 130))
    assert reason2 != "small_face"


def test_translate_mask_compensates_bbox_motion() -> None:
    """Advisor #4: dịch mask khung trước theo delta bbox để không đo nhầm tịnh tiến."""
    m = np.zeros((200, 320), np.float32)
    m[60:160, 100:220] = 1.0
    shifted = _translate_mask(m, 20.0, -10.0)
    assert shifted.shape == m.shape
    # tâm blob dịch đúng (+20, -10)
    ys, xs = np.nonzero(shifted > 0.5)
    assert float(xs.mean()) == pytest.approx(float(np.nonzero(m > 0.5)[1].mean()) + 20.0, abs=1.0)
    assert float(ys.mean()) == pytest.approx(float(np.nonzero(m > 0.5)[0].mean()) - 10.0, abs=1.0)
    # không dịch thì giữ nguyên
    np.testing.assert_array_equal(_translate_mask(m, 0.0, 0.0), m)


def test_ema_update_semantics() -> None:
    cur = np.ones((4, 4), np.float32)
    assert np.allclose(ema_update(None, cur, 0.7), cur)
    prev = np.zeros((4, 4), np.float32)
    out = ema_update(prev, cur, 0.7)
    assert np.allclose(out, 0.7)
    # shape khác → khởi động lại từ cur
    out2 = ema_update(np.zeros((8, 8), np.float32), cur, 0.7)
    assert np.allclose(out2, cur)


def test_temporal_state_mask_ema_and_reset() -> None:
    st = TemporalSwapState(mask_alpha=0.7)
    m1 = np.zeros((64, 64), np.float32)
    m1[:32] = 1.0
    m2 = np.zeros((64, 64), np.float32)
    m2[32:] = 1.0
    assert np.allclose(st.smooth_mask(m1), m1)  # khung đầu: passthrough
    blended = st.smooth_mask(m2)
    assert float(np.abs(blended - m2).mean()) == pytest.approx(0.3, abs=1e-3)
    st.reset()
    assert np.allclose(st.smooth_mask(m1), m1)  # reset → passthrough lại


def test_temporal_state_smooth_bbox_reduces_jitter() -> None:
    st = TemporalSwapState(fps=24.0)
    raw_centers, sm_centers = [], []
    for _ in range(24):
        bb = (
            100.0 + float(RNG.normal(0.0, 4.0)),
            100.0 + float(RNG.normal(0.0, 4.0)),
            80,
            80,
        )
        raw_centers.append([bb[0] + 40.0, bb[1] + 40.0])
        sx, sy, sw, sh = st.smooth_bbox(bb)
        sm_centers.append([sx + sw / 2.0, sy + sh / 2.0])
    raw_std = float(np.std(np.asarray(raw_centers), axis=0).mean())
    sm_std = float(np.std(np.asarray(sm_centers), axis=0).mean())
    print(f"\n[bbox] center std raw={raw_std:.3f}px smoothed={sm_std:.3f}px")
    assert sm_std < raw_std


def test_temporal_state_smooth_color_stats() -> None:
    st = TemporalSwapState(color_alpha=0.5)
    mask = np.ones((64, 64), np.float32)
    bright = np.full((64, 64, 3), 200, np.uint8)
    dark = np.full((64, 64, 3), 60, np.uint8)
    s1 = st.smooth_color_stats(bright, mask)
    assert s1.shape == (3, 2)
    lab_b = lab_color_stats(bright, mask)
    assert np.allclose(s1, lab_b)  # khung đầu: passthrough
    s2 = st.smooth_color_stats(dark, mask)
    lab_d = lab_color_stats(dark, mask)
    # EMA nửa nửa: giá trị nằm giữa hai cực và BÉT hơn bước nhảy raw.
    jump_raw = float(np.abs(lab_d - lab_b).max())
    jump_smooth = float(np.abs(s2 - s1).max())
    assert jump_smooth < jump_raw
    assert float(s2[0, 0]) > float(lab_d[0, 0])  # chưa kịp rơi xuống tối


def test_temporal_state_smooth_landmarks_reset_clears_history() -> None:
    st = TemporalSwapState(fps=24.0)
    p = np.array(
        [[0.0, 0.0], [10.0, 0.0], [5.0, 5.0], [3.0, 8.0], [7.0, 8.0]], np.float32
    )
    out1 = st.smooth_landmarks(p)
    assert np.allclose(out1, p)
    st.reset()
    out2 = st.smooth_landmarks(p)
    assert np.allclose(out2, p)  # sau reset lại passthrough khung đầu


# ================================================================ item 6
def test_identity_ok_thresholds() -> None:
    assert identity_ok(0.8) is True
    assert identity_ok(0.5) is True  # biên: >= ngưỡng
    assert identity_ok(0.4999) is False
    assert identity_ok(None) is None  # không đo được → không claim
    assert identity_ok(0.45, threshold=0.4) is True
    assert IDENTITY_GATE_THRESHOLD == 0.5


def test_compute_facefit_metrics_surfaces_identity_gate() -> None:
    """Không có model: cos_src=None nhưng identity_ok/identity_threshold vẫn
    hiện diện trong payload — không giấu, không claim."""
    from imageguard.evaluation.swap_goals import compute_facefit_metrics

    img = np.zeros((64, 64, 3), np.uint8)
    out = compute_facefit_metrics(
        img, None, img, swap_meta={"blend_mode": "seamless", "boost": 2}
    )
    assert out["cos_src"] is None
    assert out["identity_ok"] is None
    assert out["identity_threshold"] == IDENTITY_GATE_THRESHOLD
    # khoá meta swap mới được xuyên qua payload
    assert out["blend_mode"] == "seamless"
    assert out["boost"] == 2
    assert isinstance(out["ssim"], float)


def test_neural_swapper_swap_alignment_gate_meta(monkeypatch) -> None:
    """swap(alignment_gate=True) chọc ma trận Umeyama vào generator và báo meta.

    Không cần model: monkeypatch detect + generator; các bước còn lại thuần cv2.
    """
    import cv2 as _cv2

    from imageguard.evaluation import neural_swap as ns_mod

    frame = _cv2.cvtColor(
        _cv2.normalize(
            np.arange(256 * 256, dtype=np.uint8).reshape(256, 256),
            None,
            0,
            255,
            _cv2.NORM_MINMAX,
        ),
        _cv2.COLOR_GRAY2BGR,
    )
    pts = _tpl_proportioned_pts5(128.0, 128.0, 0.8)
    monkeypatch.setattr(
        ns_mod,
        "detect_primary_face_details",
        lambda *_a, **_k: ((80, 48, 96, 104), 0.99, pts),
    )
    captured: dict[str, np.ndarray | None] = {}

    def _fake_run_generator(
        self, target_bgr, pts_arr, embedding, boost, *, align_matrix=None
    ):
        captured["align_matrix"] = align_matrix
        size = 256 * boost
        mat = (
            np.asarray(align_matrix, dtype=np.float32)
            if align_matrix is not None
            else np.eye(2, 3, dtype=np.float32)
        )
        aligned = _cv2.warpAffine(
            target_bgr, mat, (size, size), flags=_cv2.INTER_LINEAR
        )
        return np.full((size, size, 3), 200, np.uint8), aligned, mat, None, size

    monkeypatch.setattr(NeuralFaceSwapper, "_run_generator", _fake_run_generator)

    sw = NeuralFaceSwapper.__new__(NeuralFaceSwapper)
    sw.model = "hyperswap"
    source = {"embedding": np.zeros((1, 512), np.float32)}

    swapped, meta = sw.swap(frame, source, alignment_gate=True, nonrigid_align=False)
    assert swapped.shape == frame.shape
    assert meta["alignment_error_px"] <= ALIGN_MAX_REPROJ_PX
    assert meta["alignment_fallback"] is False
    assert meta["blend_mode"] == "laplacian"
    assert captured["align_matrix"] is not None

    # méo mốc + có ma trận tốt trước → tái dùng prev, fallback bật trong meta.
    bad_pts = pts.astype(np.float32).copy()
    bad_pts[:, 1] *= 1.6
    monkeypatch.setattr(
        ns_mod,
        "detect_primary_face_details",
        lambda *_a, **_k: ((80, 48, 96, 104), 0.99, bad_pts),
    )
    prev = np.asarray(captured["align_matrix"], dtype=np.float32)
    _sw2, meta2 = sw.swap(
        frame,
        source,
        alignment_gate=True,
        prev_matrix=prev,
        nonrigid_align=False,
    )
    assert meta2["alignment_fallback"] is True
    assert meta2["alignment_used_prev"] is True
    assert np.allclose(captured["align_matrix"], prev)
    assert meta2["alignment_error_px"] > ALIGN_MAX_REPROJ_PX


def test_arc128_dst_matches_arc_dst_shifted() -> None:
    """ARC128_DST phải khớp chuẩn ARC_DST + [8.0, 0.0] (không lệch khoé miệng phải)."""
    from imageguard.evaluation.neural_swap import ARC_DST

    assert ARC128_DST == pytest.approx(ARC_DST + np.array([8.0, 0.0], np.float32), abs=1e-3)


def test_neural_swapper_swap_alignment_gate_boost2_normalized(monkeypatch) -> None:
    """swap(boost=2, alignment_gate=True) phải xét cổng theo err_norm (bất biến boost)."""
    import cv2 as _cv2

    from imageguard.evaluation import neural_swap as ns_mod

    frame = np.full((320, 320, 3), 120, np.uint8)
    pts = _tpl_proportioned_pts5(160.0, 160.0, 1.0)
    # Nhiễu làm err_norm ≈ 2.2 px (< 3.0) nhưng err_px ở không gian boost=2 ≈ 4.5 px (> 3.0).
    pts_perturbed = pts.copy()
    pts_perturbed[2] += np.array([7.0, 0.0], np.float32)

    # Xác nhận trên template boost=2: err_px > 3.0 nhưng err_norm < 3.0.
    _a, _m, probe = align_face_gated(
        frame, pts_perturbed, ARC128_DST * 2.0, 256
    )
    assert probe["alignment_error_px"] > ALIGN_MAX_REPROJ_PX
    assert probe["alignment_error_norm_px"] <= ALIGN_MAX_REPROJ_PX
    assert probe["alignment_fallback"] is False

    monkeypatch.setattr(
        ns_mod,
        "detect_primary_face_details",
        lambda *_a, **_k: ((80, 60, 160, 180), 0.99, pts_perturbed),
    )

    def _fake_run_gen(self, target_bgr, pts_arr, embedding, boost, *, align_matrix=None):
        size = 128 * boost
        mat = np.asarray(align_matrix, dtype=np.float32)
        aligned = _cv2.warpAffine(target_bgr, mat, (size, size), flags=_cv2.INTER_LINEAR)
        return np.full((size, size, 3), 180, np.uint8), aligned, mat, None, size

    monkeypatch.setattr(NeuralFaceSwapper, "_run_generator", _fake_run_gen)
    sw = NeuralFaceSwapper.__new__(NeuralFaceSwapper)
    sw.model = "inswapper"
    source = {"embedding": np.zeros((1, 512), np.float32)}
    _out, meta = sw.swap(frame, source, boost=2, alignment_gate=True, nonrigid_align=False)
    assert meta["alignment_error_px"] > ALIGN_MAX_REPROJ_PX
    assert meta["alignment_error_norm_px"] <= ALIGN_MAX_REPROJ_PX
    assert meta["alignment_fallback"] is False
