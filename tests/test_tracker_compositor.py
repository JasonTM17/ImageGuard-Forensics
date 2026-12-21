"""FaceTrackerCompositor (``evaluation.tracker_compositor``) — 03/12.

Che độ trễ swap (~0,5 s): nền = khung camera mới, mặt = kết quả swap gần nhất
warp theo mốc hiện tại. Đo live trên 2 camera: 2 fps (cách cũ) → 16–18 fps.
"""

from __future__ import annotations

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    CHEEK_CONTOURS,
    INNER_LIP_CONTOUR,
    MESH_CONTROL_POINTS,
    NOSE_CONTOUR,
    OUTER_LIP_CONTOUR,
    TEXTURE_ANCHORS,
)
from imageguard.evaluation.tracker_compositor import (
    FaceTrackerCompositor,
    live_motion_reference,
)


def _textured_face_motion(
    dx: int, dy: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], np.ndarray]:
    previous = np.full((720, 1280, 3), 90, np.uint8)
    bbox = (440, 170, 320, 340)
    x, y, width, height = bbox
    noise = np.random.default_rng(23).integers(15, 240, (height, width), np.uint8)
    previous[y : y + height, x : x + width] = cv2.GaussianBlur(noise, (0, 0), 1.2)[..., None]
    landmarks = np.array(
        [[541, 280], [665, 281], [602, 337], [559, 405], [644, 402]],
        dtype=np.float32,
    )
    translation = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    current = cv2.warpAffine(previous, translation, (1280, 720))
    return previous, current, bbox, landmarks


def _frame_with_face(shift: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Khung 200×200, 'mặt' = ô vuông sáng tại (60+shift, 60); mốc 5 điểm quanh nó."""
    img = np.full((200, 200, 3), 40, np.uint8)
    cv2.rectangle(img, (60 + shift, 60), (120 + shift, 120), (180, 120, 90), -1)
    pts = np.array(
        [
            [80 + shift, 80],
            [100 + shift, 80],
            [90 + shift, 92],
            [84 + shift, 106],
            [96 + shift, 106],
        ],
        dtype=np.float32,
    )
    return img, pts


def test_no_swap_returns_original_frame() -> None:
    comp = FaceTrackerCompositor()
    img, pts = _frame_with_face()
    out, state = comp.composite(img, pts)
    assert state == "none"
    assert np.array_equal(out, img)


def test_pastes_face_on_new_frame() -> None:
    comp = FaceTrackerCompositor()
    swapped, pts = _frame_with_face()
    swapped = swapped.copy()
    swapped[70:110, 70:110] = (0, 0, 255)  # "mặt đã swap" = đỏ
    comp.update(swapped, pts)
    fresh, _ = _frame_with_face()  # khung mới: mặt gốc (chưa đỏ)
    out, state = comp.composite(fresh, pts)
    assert state == "pasted"
    assert int(out[90, 90, 2]) > 200  # pixel mặt = đỏ từ lần swap
    assert int(out[10, 10, 2]) < 60  # nền = khung mới (không đỏ)


def test_tracks_head_movement() -> None:
    """Đầu quay nhẹ (mốc dịch 6px): mặt vẫn bám theo, không bị bỏ."""
    comp = FaceTrackerCompositor()
    swapped, pts = _frame_with_face()
    swapped = swapped.copy()
    swapped[70:110, 70:110] = (0, 0, 255)
    comp.update(swapped, pts)
    fresh, pts_moved = _frame_with_face(shift=6)
    out, state = comp.composite(fresh, pts_moved)
    assert state == "pasted"
    assert int(out[90, 96, 2]) > 150  # mặt đỏ bám theo vị trí mới


def test_holds_back_on_big_jump() -> None:
    """Mốc nhảy quá xa (quay nhanh / mất mặt): không dán để tránh kéo mặt sai chỗ."""
    comp = FaceTrackerCompositor(max_jump=0.45)
    swapped, pts = _frame_with_face()
    comp.update(swapped, pts)
    fresh, pts_far = _frame_with_face(shift=60)
    _out, state = comp.composite(fresh, pts_far)
    assert state == "held"
    assert comp.stats["held_back"] == 1


def test_none_landmarks_holds() -> None:
    comp = FaceTrackerCompositor()
    swapped, pts = _frame_with_face()
    comp.update(swapped, pts)
    fresh, _ = _frame_with_face()
    out, state = comp.composite(fresh, None)
    assert state == "none"
    assert np.array_equal(out, fresh)


def test_reset_clears_state() -> None:
    comp = FaceTrackerCompositor()
    swapped, pts = _frame_with_face()
    comp.update(swapped, pts)
    comp.reset()
    assert comp.stats == {"frames": 0, "pasted": 0, "held_back": 0}
    _out, state = comp.composite(swapped, pts)
    assert state == "none"


def test_semantic_mask_blocks_hair_and_glasses_ghosting() -> None:
    """Khi truyền mask ngữ nghĩa, pixel ngoài mask (tóc/gọng kính) không bị kéo theo."""
    comp = FaceTrackerCompositor()
    swapped, pts = _frame_with_face()
    swapped = swapped.copy()
    # Vùng trong mặt [82:105, 82:105] được phép dán, vùng tóc/gọng kính [68:76, 82:105] ngoài mask.
    swapped[82:105, 82:105] = (0, 0, 255)
    swapped[66:74, 82:105] = (255, 0, 0)
    sem_mask = np.zeros(swapped.shape[:2], dtype=np.float32)
    sem_mask[80:108, 80:108] = 1.0
    comp.update(swapped, pts, mask=sem_mask)

    fresh, pts_moved = _frame_with_face(shift=5)
    out, state = comp.composite(fresh, pts_moved)
    assert state == "pasted"
    # Tâm mặt (95, 95) nhận màu đỏ đã swap.
    assert int(out[94, 96, 2]) > 180
    # Vùng ngoài mask (70, 95) giữ nguyên màu gốc (180, 120, 90), không bị dán màu xanh dương (255, 0, 0).
    assert int(out[70, 95, 0]) < 200
    assert int(out[70, 95, 1]) > 90


def test_clean_crop_preserves_glasses_rim_and_missed_frame_grace() -> None:
    """Clean crop mode tránh double-rim, giữ gọng kính frame mới và chịu mất mốc 1 khung."""
    comp = FaceTrackerCompositor(max_jump=1.15, smooth=True, max_missed_frames=2)
    swapped, pts = _frame_with_face()
    # Crop sinh thuần 64x64 màu đỏ
    crop = np.full((64, 64, 3), (0, 0, 255), dtype=np.uint8)
    mat = np.array([[1.0, 0.0, -58.0], [0.0, 1.0, -58.0]], dtype=np.float32)
    cmask = np.zeros((64, 64), dtype=np.float32)
    cmask[8:56, 8:56] = 1.0
    crim = np.zeros((64, 64), dtype=np.float32)
    # Gọng kính nằm ngang tại y=22 (tương ứng y=80 trong frame gốc)
    crim[20:24, 16:48] = 1.0

    comp.update(
        swapped,
        pts,
        face_crop=crop,
        crop_mat=mat,
        crop_mask=cmask,
        crop_rim=crim,
    )
    fresh, pts_moved = _frame_with_face(shift=10)
    # Đặt gọng kính xanh lá ở frame mới tại vùng mắt (y=80, x=84..116)
    fresh[79:82, 84:116] = (0, 220, 0)
    out, state = comp.composite(fresh, pts_moved)
    assert state == "pasted"
    # Vùng má dưới kính (y=96, x=100) lấy mặt đỏ đã swap
    assert int(out[96, 100, 2]) > 180
    # Vùng gọng kính xanh lá được giữ nguyên, không bị tô đỏ
    assert int(out[80, 100, 1]) > 150

    # Mất 1 khung (landmarks=None) trong hạn mức grace: không flash mặt thật
    out_grace, state_grace = comp.composite(fresh, None)
    assert state_grace == "pasted"
    assert int(out_grace[96, 100, 2]) > 180


def test_live_clean_crop_tracks_local_movement_between_swap_results() -> None:
    """The lip interior moves while all five outer detector points stay fixed."""
    size = 256
    yy, xx = np.indices((size, size), dtype=np.float32)
    noise = np.random.default_rng(31).integers(30, 224, (size, size), dtype=np.uint8)
    raw = cv2.cvtColor(cv2.GaussianBlur(noise, (0, 0), 2.0), cv2.COLOR_GRAY2BGR)
    cv2.ellipse(raw, (128, 170), (24, 6), 0, 0, 360, (50, 50, 50), -1)
    face = np.full_like(raw, 100)
    cv2.ellipse(face, (128, 170), (24, 6), 0, 0, 360, (0, 0, 255), -1)
    # Backward field that stretches the lip area independently of the eyes.
    offset = 12 * np.exp(-((xx - 128) ** 2 + (yy - 175) ** 2) / 37**2)
    current = cv2.remap(raw, xx, yy - offset, cv2.INTER_LINEAR)
    expected = cv2.remap(face, xx, yy - offset, cv2.INTER_LINEAR)
    pts = np.array(
        [[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32
    )
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (128, 130), (90, 100), 0, 0, 360, 1.0, -1)

    def render(image: np.ndarray, ref: np.ndarray | None) -> np.ndarray:
        comp = FaceTrackerCompositor(fade_seconds=0.0)
        comp.update(
            raw,
            pts,
            face_crop=face,
            crop_mat=np.eye(2, 3, dtype=np.float32),
            crop_mask=mask,
            motion_ref=ref,
        )
        output, state = comp.composite(image, pts)
        assert state == "pasted"
        return output

    reference = live_motion_reference(raw)
    rigid = render(current, None)
    tracked = render(current, reference)
    lips = np.s_[148:201, 96:160, 2]

    def lip_error(image: np.ndarray) -> float:
        return float(np.abs(image[lips].astype(np.float32) - expected[lips]).mean())

    assert lip_error(tracked) < 0.65 * lip_error(rigid)
    np.testing.assert_array_equal(tracked[:8], current[:8])
    # A fully covered crop has no valid correspondence.
    occluded = np.full_like(current, 98)
    np.testing.assert_array_equal(render(occluded, reference), render(occluded, None))


def test_live_mesh_retargets_mouth_without_texture_matches() -> None:
    size = 256
    frame = np.full((size, size, 3), 96, np.uint8)
    face = frame.copy()
    cv2.rectangle(face, (115, 169), (141, 174), (0, 0, 255), -1)
    cv2.circle(face, (128, 124), 3, (0, 255, 0), -1)
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (128, 130), (90, 100), 0, 0, 360, 1.0, -1)
    pts = np.array(
        [[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32
    )
    mesh = np.zeros((478, 2), np.float32)
    indices = list(MESH_CONTROL_POINTS)
    mesh[indices] = np.array(
        [
            [78, 86], [106, 86], [93, 81], [92, 90], [150, 86], [178, 86], [163, 81],
            [163, 90], [128, 124], [128, 98], [114, 123], [142, 123], [103, 169],
            [153, 169], [128, 161], [128, 183], [128, 168], [128, 174], [110, 171],
            [146, 171], [116, 163], [140, 163], [116, 177], [140, 177], [128, 50],
            [70, 63], [186, 63], [59, 125], [197, 125], [72, 178], [184, 178],
            [128, 215],
        ],
        np.float32,
    )
    moved = mesh.copy()
    moved[indices[12:24], 1] += 10
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        frame,
        pts,
        face_crop=face,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=mask,
        motion_ref=live_motion_reference(frame),
        mesh_landmarks=mesh,
    )
    rigid, _ = comp.composite(frame, pts)
    aligned, state = comp.composite(frame, pts, mesh_landmarks=moved)

    assert state == "pasted"
    assert int(rigid[181, 128, 2]) < 110
    assert int(aligned[181, 128, 2]) > 215
    assert int(aligned[171, 128, 2]) < 110
    across_turn = moved.copy()
    across_turn[[1, 6, 98, 327], 0] += 9
    across_turn[397, 0] -= 40  # Jaw outline moves faster than the inner features.
    profile, _ = comp.composite(frame, pts, mesh_landmarks=across_turn, mesh_current=True)
    stale, _ = comp.composite(frame, pts, mesh_landmarks=across_turn)
    assert int(profile[181, 128, 2]) > 215
    assert int(profile[124, 137, 1]) > 215
    np.testing.assert_array_equal(stale, rigid)

    moved[13, 1] += 80
    outlier, _ = comp.composite(frame, pts, mesh_landmarks=moved, mesh_current=True)
    np.testing.assert_array_equal(outlier, rigid)


def test_current_open_mouth_keeps_fresh_teeth_and_preserves_generated_outer_lip() -> None:
    size = 256
    frame = np.full((size, size, 3), 80, np.uint8)
    face = np.full_like(frame, (30, 45, 150))
    pts = np.array(
        [[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32
    )
    angle = np.arange(20) * np.pi / 10
    lip = np.column_stack((128 - 24 * np.cos(angle), 171 + 12 * np.sin(angle)))
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(INNER_LIP_CONTOUR)] = lip
    cv2.ellipse(frame, (128, 171), (24, 12), 0, 0, 360, (22, 22, 42), -1)
    cv2.rectangle(frame, (119, 163), (137, 168), (213, 225, 232), -1)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        frame, pts, face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((size, size), np.float32),
    )

    old, _ = comp.composite(frame, pts, mesh_landmarks=mesh)
    current, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)

    assert state == "pasted"
    np.testing.assert_array_equal(current[165, 128], frame[165, 128])
    np.testing.assert_array_equal(current[174, 128], frame[174, 128])
    np.testing.assert_array_equal(current[156, 128], old[156, 128])
    np.testing.assert_array_equal(old[165, 128], face[165, 128])
    mesh[list(INNER_LIP_CONTOUR), 1] = 171
    closed, _ = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    np.testing.assert_array_equal(closed, old)


def test_smile_tracks_donor_lip_but_keeps_teeth_and_occlusion(monkeypatch) -> None:
    frame = np.full((256, 256, 3), 62, np.uint8)
    frame[166:175, 114:140] = 222
    face = np.full_like(frame, 15)
    pts = np.float32([[85, 87], [171, 87], [128, 124], [90, 160], [166, 160]])
    mesh = np.zeros((478, 2), np.float32)
    theta = np.arange(20) * np.pi / 10
    for ids, width, height in ((INNER_LIP_CONTOUR, 40, 10), (OUTER_LIP_CONTOUR, 46, 18)):
        mesh[list(ids)] = np.column_stack(
            (128 - width * np.cos(theta), 161 + height * np.sin(theta) + 10 * np.sin(theta)**2)
        )
    donor = mesh.copy()
    donor[:, 0] += 18
    cv2.fillPoly(face, [np.int32(donor[list(OUTER_LIP_CONTOUR)])], (44, 51, 201))
    cv2.fillPoly(face, [np.int32(donor[list(INNER_LIP_CONTOUR)])], (5, 5, 5))
    mask = np.ones((256, 256), np.float32)
    mask[144:167, 114:142] = 0
    for enabled in (False, True):
        monkeypatch.setenv("IMAGEGUARD_LIVE_MODEL_SMILE", str(int(enabled)))
        comp = FaceTrackerCompositor(fade_seconds=0)
        comp.update(frame, pts, face_crop=face, crop_mat=np.eye(2, 3), crop_mask=mask,
                    generated_mesh=donor, generated_lip_opening=0.25)
        result, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
        assert state == "pasted"
        np.testing.assert_array_equal(result[170, 128], frame[170, 128])
        np.testing.assert_array_equal(result[157, 128], frame[157, 128])
        assert (int(result[185, 128, 2]) > 150) == enabled


def test_smile_does_not_trigger_for_speech_with_a_dropped_jaw() -> None:
    from imageguard.evaluation.live_smile import model_smile

    mask = np.ones((256, 256), np.float32)
    face = np.full((256, 256, 3), 120, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    theta = np.arange(20) * np.pi / 10
    for ids, width, height in ((INNER_LIP_CONTOUR, 40, 17), (OUTER_LIP_CONTOUR, 46, 23)):
        mesh[list(ids)] = np.column_stack(
            (128 - width * np.cos(theta), 161 + height * np.sin(theta) + 8 * np.sin(theta)**2)
        )
    assert model_smile(mesh, mesh, face, mask, 0, 0, 86) is None


def test_stale_generated_expression_preserves_current_lip_edge_in_both_directions() -> None:
    size = 256
    frame = np.full((size, size, 3), 80, np.uint8)
    face = np.full_like(frame, (30, 45, 150))
    pts = np.array([[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32)
    mesh = np.zeros((478, 2), np.float32)
    angle = np.arange(20) * np.pi / 10
    for inner_height, generated in ((10.0, 0.02), (1.0, 0.48)):
        mesh[list(INNER_LIP_CONTOUR)] = np.column_stack(
            (128 - 24 * np.cos(angle), 171 + inner_height * np.sin(angle))
        )
        mesh[list(OUTER_LIP_CONTOUR)] = np.column_stack(
            (128 - 28 * np.cos(angle), 171 + (inner_height + 5) * np.sin(angle))
        )
        comp = FaceTrackerCompositor(fade_seconds=0.0)
        comp.update(
            frame, pts, face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32),
            crop_mask=np.ones((size, size), np.float32), generated_lip_opening=generated,
        )

        current, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
        stale_mesh, _ = comp.composite(frame, pts, mesh_landmarks=mesh)
        outer_lip = (round(171 - inner_height - 2), 128)
        assert state == "pasted"
        np.testing.assert_array_equal(current[outer_lip], frame[outer_lip])
        np.testing.assert_array_equal(stale_mesh[outer_lip], face[outer_lip])
        np.testing.assert_array_equal(current[150, 128], face[150, 128])


def test_live_tone_follows_face_instead_of_sampling_phase():
    from imageguard.evaluation.tracker_compositor import _adapt_live_lighting

    # This skin patch has a repeating sensor pattern. Moving the crop origin
    # by one column changes neither its colour distribution nor its lighting.
    y, x = np.indices((128, 192))
    camera = np.stack([114 + 8 * (x % 3), 130 + y % 4, 160 - 6 * (x % 3)], axis=2).astype(np.uint8)
    face = np.full_like(camera, (100, 117, 141))
    alpha = np.zeros(x.shape, np.float32)
    alpha[13:-13, 12:-12] = 1
    camera[alpha == 0] = 250
    expected = _adapt_live_lighting(face, camera, alpha)
    assert np.all(expected[40, 40] > face[40, 40])
    for dx in (-1, 1):
        shifted = _adapt_live_lighting(face, np.roll(camera, dx, axis=1), np.roll(alpha, dx, axis=1))
        np.testing.assert_array_equal(shifted, expected)
    np.testing.assert_array_equal(_adapt_live_lighting(face, camera, alpha * 0.7), face)


def test_signed_luma_delta_saturates_each_channel_inside_strided_roi():
    from imageguard.evaluation.tracker_compositor import _add_luma_delta

    for step in (1, 2, -1):
        frame = np.full((6, 16, 3), (1, 99, 251), np.uint8)
        expected = frame.copy()
        roi = frame[1:5, 2:14][:, ::step]
        target = expected[1:5, 2:14][:, ::step]
        delta = np.resize(np.int16([-34, -12, 0, 1, 5, 12]), roi.shape[:2])
        target[:] = np.clip(target + delta[..., None], 0, 255)
        _add_luma_delta(roi, delta)
        np.testing.assert_array_equal(frame, expected)


def test_cheek_support_filters_only_visible_skin_and_needed_neighbors(monkeypatch):
    from imageguard.evaluation.tracker_compositor import _add_cheek_detail

    mesh = np.zeros((478, 2), np.float32)
    mesh[list(CHEEK_CONTOURS[0])] = [
        (10, 51), (21, 28), (58, 20), (95, 35), (94, 68), (62, 85), (16, 74),
    ]
    # Only a small rectangle remains visible behind an occluder. The
    # 11x11 erosion leaves a 9x5 centre with five pixels of input on each side.
    gray = np.tile(np.rint(124 + 10 * np.sin(np.arange(116) * np.pi / 3)), (106, 1)).astype(np.uint8)
    camera = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    alpha = np.zeros(gray.shape, np.float32)
    alpha[40:55, 37:56] = 0.75
    face = np.full_like(camera, (1, 120, 254))
    expected = face.copy()
    fine = cv2.GaussianBlur(gray, (5, 5), 0.65)
    coarse = cv2.GaussianBlur(gray, (11, 11), 2.0)
    detail = fine.astype(np.float32) - coarse
    gain = np.clip((10 - np.abs(detail)) / 5, 0, 1)
    grain = cv2.blur(cv2.absdiff(gray, fine).astype(np.float32), (7, 7))
    gain *= np.clip((3 - grain) / 1.8, 0.12, 1)
    core = np.zeros_like(gray)
    core[45:50, 42:51] = 255
    feather = cv2.GaussianBlur(core, (5, 5), 1.0) / 255.0
    feather[core == 0] = 0
    delta = np.rint(detail * gain * feather * 0.9).astype(np.int16)
    assert delta.any()
    expected[:] = np.clip(expected + delta[..., None], 0, 255)
    seen = []
    convert = cv2.cvtColor

    def record(image, code):
        seen.append(image.shape[:2])
        return convert(image, code)

    monkeypatch.setattr(cv2, "cvtColor", record)
    _add_cheek_detail(face, camera, alpha, mesh, 0, 0)
    np.testing.assert_array_equal(face, expected)
    assert seen == [(15, 19)]


def test_live_noise_cheeks_do_not_reinject_independent_sensor_grain():
    from imageguard.evaluation.tracker_compositor import _add_cheek_detail

    rng = np.random.default_rng(729)
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(CHEEK_CONTOURS[0])] = [
        (10, 51), (21, 28), (58, 20), (95, 35), (94, 68), (62, 85), (16, 74),
    ]
    results = []
    for _ in range(2):
        luminance = rng.normal(125, 6.0, (106, 116)).astype(np.uint8)
        camera = cv2.cvtColor(luminance, cv2.COLOR_GRAY2BGR)
        face = np.full_like(camera, 125)
        _add_cheek_detail(face, camera, np.ones(luminance.shape, np.float32), mesh, 0, 0)
        results.append(face[38:67, 28:80, 0].astype(np.float32))
    assert np.std(results[0] - results[1]) < 1.0


def test_live_cheek_detail_is_local_and_uses_only_matching_camera_frame() -> None:
    size = 256
    row = np.rint(135 + 10 * np.sin(np.arange(size) * np.pi / 3)).astype(np.uint8)
    gray = np.tile(row, (size, 1))
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    frame[122:135, 55:58] = 25
    face = np.full_like(frame, (95, 115, 145))
    pts = np.array([[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32)
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(CHEEK_CONTOURS[0])] = [
        (48, 129), (61, 121), (81, 117), (99, 124), (95, 144), (72, 154), (49, 146),
    ]
    rim = np.zeros((size, size), np.float32)
    rim[121:137, 52:61] = 1.0
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        frame, pts, face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((size, size), np.float32), crop_rim=rim, mesh_landmarks=mesh,
    )

    current, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    old, _ = comp.composite(frame, pts, mesh_landmarks=mesh)

    delta = current.astype(np.int16) - old.astype(np.int16)
    assert state == "pasted"
    assert 1 <= np.max(np.abs(delta[126:140, 73:87])) <= 5
    np.testing.assert_array_equal(delta[:, :, 0], delta[:, :, 2])
    np.testing.assert_array_equal(current[121:137, 52:61], old[121:137, 52:61])
    np.testing.assert_array_equal(current[:, :48], old[:, :48])
    np.testing.assert_array_equal(current[:, 100:], old[:, 100:])
    np.testing.assert_array_equal(current[155:], old[155:])


def test_live_nose_and_lips_use_actual_residual_after_crop_warp() -> None:
    size = 256
    frame = np.full((size, size, 3), 70, np.uint8)
    face = np.full_like(frame, 150)
    pts = np.array([[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32)
    mesh = np.zeros((478, 2), np.float32)
    angle = np.arange(20, dtype=np.float32) * np.pi / 10
    mesh[list(INNER_LIP_CONTOUR)] = np.column_stack(
        (128 - 24 * np.cos(angle), 171 + 1 * np.sin(angle))
    )
    mesh[list(OUTER_LIP_CONTOUR)] = np.column_stack(
        (128 - 28 * np.cos(angle), 171 + 7 * np.sin(angle))
    )
    mesh[list(NOSE_CONTOUR)] = [
        (128, 106), (118, 114), (114, 122), (111, 129), (114, 134), (122, 135),
        (128, 136), (134, 135), (142, 134), (145, 129), (142, 122), (138, 114),
    ]
    mesh[1] = (128, 124)
    displacement = np.zeros((size, size, 2), np.float32)
    displacement[..., 0] = 5
    comp = FaceTrackerCompositor(fade_seconds=0.0)

    def render(error: float, current: bool) -> np.ndarray:
        generated = np.take(mesh, TEXTURE_ANCHORS, axis=0) + (5 + error, 0)
        comp.update(
            frame, pts, face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32),
            crop_mask=np.ones((size, size), np.float32), crop_fit_offsets=displacement,
            generated_anchors=generated, generated_lip_opening=2 / 48,
        )
        return comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=current)[0]

    aligned = render(0, True)
    np.testing.assert_array_equal(aligned, render(24, False))
    assert aligned[124, 128, 0] == aligned[171, 128, 0] == 150

    mismatched = render(24, True)
    assert int(mismatched[124, 128, 0]) <= 80
    assert mismatched[171, 128, 0] == 70
    np.testing.assert_array_equal(mismatched[153, 128], aligned[153, 128])


def test_smooth_tracker_tracks_fast_head_motion_at_low_fps_without_heavy_lag(
    monkeypatch,
) -> None:
    """Với camera ~9 FPS và đầu di chuyển ngang, bộ lọc dùng dt thật không trễ >3px."""
    import imageguard.evaluation.tracker_compositor as tc_mod

    clock = [10.0]
    monkeypatch.setattr(tc_mod.time, "perf_counter", lambda: clock[0])

    comp = FaceTrackerCompositor(max_jump=1.2, smooth=True, max_missed_frames=2)
    swapped, pts = _frame_with_face(shift=0)
    comp.update(swapped, pts)
    for step in range(1, 10):
        clock[0] += 0.11  # ~9 FPS
        fresh, moved = _frame_with_face(shift=step * 2)
        out, state = comp.composite(fresh, moved)
        assert state == "pasted"
        assert isinstance(out, np.ndarray)
    assert comp._last_pts is not None
    final_moved = _frame_with_face(shift=18)[1]
    lag = float(np.max(np.abs(comp._last_pts - final_moved)))
    assert lag < 3.0


def test_hold_grace_extrapolates_through_jump_burst_then_holds() -> None:
    """hold_grace: chuỗi khung mốc nhảy xa vẫn dán mặt (ngoại suy) rồi mới hold."""
    comp = FaceTrackerCompositor(max_jump=0.45, hold_grace=2)
    swapped, pts = _frame_with_face()
    comp.update(swapped, pts)
    fresh, pts_far = _frame_with_face(shift=60)
    _o1, s1 = comp.composite(fresh, pts_far)
    _o2, s2 = comp.composite(fresh, pts_far)
    assert s1 == "pasted"
    assert s2 == "pasted"
    _o3, s3 = comp.composite(fresh, pts_far)
    assert s3 == "held"
    assert comp.stats["held_back"] == 1


def test_hold_grace_covers_missed_landmarks_without_max_missed() -> None:
    """Mất mốc liên tiếp vẫn dán mặt trong hạn mức grace rồi mới trả khung gốc."""
    comp = FaceTrackerCompositor(hold_grace=3)
    swapped, pts = _frame_with_face()
    comp.update(swapped, pts)
    fresh, _ = _frame_with_face()
    _o0, s0 = comp.composite(fresh, pts)
    assert s0 == "pasted"
    states = [comp.composite(fresh, None)[1] for _ in range(4)]
    assert states[:3] == ["pasted", "pasted", "pasted"]
    assert states[3] == "none"


def test_late_swap_preserves_live_anchor_and_missed_frame_limit() -> None:
    comp = FaceTrackerCompositor(max_jump=1.2, max_missed_frames=1, hold_grace=2)
    swapped, old = _frame_with_face()
    swapped[70:110, 70:110] = (0, 0, 255)
    comp.update(swapped, old)

    fresh, current = _frame_with_face(shift=16)
    assert comp.composite(fresh, current)[1] == "pasted"

    # Inference finishes on the old frame while the current detection is absent.
    comp.update(swapped, old)
    out, state = comp.composite(fresh, None)
    assert state == "pasted"
    assert int(out[90, 120, 2]) > 220
    assert comp.composite(fresh, None)[1] == "pasted"
    comp.update(swapped, old)
    assert comp.composite(fresh, None)[1] == "pasted"
    assert comp.composite(fresh, None)[1] == "none"

    # A valid swap can seed a new anchor when the hold budget has expired.
    new_swap = fresh.copy()
    new_swap[70:110, 86:126] = (0, 0, 255)
    comp.update(new_swap, current)
    out, state = comp.composite(fresh, None)
    assert state == "pasted"
    assert int(out[90, 120, 2]) > 220
    np.testing.assert_array_equal(fresh, _frame_with_face(shift=16)[0])


def test_grace_extrapolation_follows_head_velocity(monkeypatch) -> None:
    """Mất mốc sau chuỗi chuyển động đều: mặt ngoại suy tiếp đà, không đứng khựng."""
    import imageguard.evaluation.tracker_compositor as tc_mod

    clock = [10.0]
    monkeypatch.setattr(tc_mod.time, "perf_counter", lambda: clock[0])
    comp = FaceTrackerCompositor(hold_grace=2, smooth=False)
    swapped, pts = _frame_with_face(shift=0)
    swapped = swapped.copy()
    swapped[70:110, 70:110] = (0, 0, 255)
    comp.update(swapped, pts)
    for step in (2, 4, 6):
        clock[0] += 0.1
        fresh, moved = _frame_with_face(shift=step)
        _out, state = comp.composite(fresh, moved)
        assert state == "pasted"
    clock[0] += 0.1
    fresh, _ = _frame_with_face(shift=8)
    out, state = comp.composite(fresh, None)
    assert state == "pasted"
    xs = np.nonzero(out[90, :, 2].astype(int) > 150)[0]
    assert xs.size > 0
    # Tâm mặt đỏ ≈ 90 + shift ngoại suy (8); dung sai 6 px cho feather mask.
    assert abs(float(xs.mean()) - 98.0) <= 6.0


def test_crossfade_blends_between_swap_updates(monkeypatch) -> None:
    """Giữa hai lần swap, mặt cũ và mới pha dần thay vì bật tắt đột ngột."""
    import imageguard.evaluation.tracker_compositor as tc_mod

    clock = [10.0]
    monkeypatch.setattr(tc_mod.time, "perf_counter", lambda: clock[0])
    comp = FaceTrackerCompositor(fade_seconds=0.2)
    swapped, pts = _frame_with_face()
    mat = np.array([[1.0, 0.0, -58.0], [0.0, 1.0, -58.0]], dtype=np.float32)
    cmask = np.ones((64, 64), dtype=np.float32)

    def _crop(color: tuple[int, int, int]) -> np.ndarray:
        return np.full((64, 64, 3), color, dtype=np.uint8)

    comp.update(swapped, pts, face_crop=_crop((0, 0, 255)), crop_mat=mat, crop_mask=cmask)
    fresh, _ = _frame_with_face()
    _o0, s0 = comp.composite(fresh, pts)
    assert s0 == "pasted"
    clock[0] = 10.05
    comp.update(swapped, pts, face_crop=_crop((255, 0, 0)), crop_mat=mat, crop_mask=cmask)
    clock[0] = 10.1
    out_mid, s1 = comp.composite(fresh, pts)
    assert s1 == "pasted"
    # Đỏ cũ pha 25% xanh mới, sai số tối đa một mức do làm tròn uint8.
    np.testing.assert_allclose(out_mid[90, 90], [63.75, 0, 191.25], atol=1)
    clock[0] = 10.4
    out_end, s2 = comp.composite(fresh, pts)
    assert s2 == "pasted"
    px2 = out_end[90, 90].astype(int)  # hết fade: thuần mặt mới
    assert px2[0] > 200
    assert px2[2] < 60


def test_live_immediate_crop_keeps_only_the_new_expression_edge(monkeypatch) -> None:
    import imageguard.evaluation.tracker_compositor as tc_mod

    clock = [10.0]
    monkeypatch.setattr(tc_mod.time, "perf_counter", lambda: clock[0])
    frame, pts = _frame_with_face()
    mat = np.array([[1, 0, -58], [0, 1, -58]], dtype=np.float32)
    mask = np.ones((64, 64), np.float32)
    previous = np.full((64, 64, 3), 220, np.uint8)
    current = previous.copy()
    previous[32:38, 18:23] = 20
    current[32:38, 43:48] = 20

    with_fade = FaceTrackerCompositor()
    immediate = FaceTrackerCompositor(fade_seconds=0.0)
    for comp in (with_fade, immediate):
        clock[0] = 10.0
        comp.update(frame, pts, face_crop=previous, crop_mat=mat, crop_mask=mask)
        clock[0] = 10.11
        comp.update(frame, pts, face_crop=current, crop_mat=mat, crop_mask=mask)

    clock[0] = 10.16
    mixed, mixed_state = with_fade.composite(frame, pts)
    fresh, fresh_state = immediate.composite(frame, pts)

    assert mixed_state == fresh_state == "pasted"
    assert int(mixed[93, 78, 0]) < 150
    assert int(mixed[93, 103, 0]) > 100
    assert int(fresh[93, 78, 0]) > 210
    assert int(fresh[93, 103, 0]) < 30
    assert immediate._prev_patched is None


def test_live_motion_skips_reverse_flow_when_no_vectors_can_pass() -> None:
    from imageguard.evaluation.tracker_compositor import LIVE_MOTION_SIZE

    class ZeroFlow:
        calls = 0

        def calc(self, current, _reference, _initial):
            self.calls += 1
            return np.zeros((*current.shape, 2), dtype=np.float32)

    n = LIVE_MOTION_SIZE
    compositor = FaceTrackerCompositor()
    flow = ZeroFlow()
    compositor._motion_flow = flow
    reference = np.full((n, n), 40, dtype=np.uint8)
    current = np.full((n, n, 3), 140, dtype=np.uint8)
    support = np.ones((n, n), dtype=bool)
    map_to_frame = np.eye(2, 3, dtype=np.float32)

    assert compositor._flow_motion(current, reference, support, map_to_frame) is None
    assert flow.calls == 1


def test_face_oval_clip_and_large_mesh_motion_on_head_turn() -> None:
    """Current-frame 36-point face oval clips stale border and mesh motion handles >10 px shifts."""
    from imageguard.evaluation.face_mesh import FACE_OVAL_CONTOUR

    size = 256
    frame = np.full((size, size, 3), 40, np.uint8)
    face = np.full_like(frame, (80, 120, 210))
    pts = np.array([[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32)
    mesh = np.zeros((478, 2), np.float32)
    indices = list(MESH_CONTROL_POINTS)
    mesh[indices] = np.array(
        [
            [78, 86], [106, 86], [93, 81], [92, 90], [150, 86], [178, 86], [163, 81],
            [163, 90], [128, 124], [128, 98], [114, 123], [142, 123], [103, 169],
            [153, 169], [128, 161], [128, 183], [128, 168], [128, 174], [110, 171],
            [146, 171], [116, 163], [140, 163], [116, 177], [140, 177], [128, 50],
            [70, 63], [186, 63], [59, 125], [197, 125], [72, 178], [184, 178],
            [128, 215],
        ],
        np.float32,
    )
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL_CONTOUR), endpoint=False)
    mesh[list(FACE_OVAL_CONTOUR)] = np.column_stack(
        (128 + 68 * np.cos(angles), 132 + 84 * np.sin(angles))
    ).astype(np.float32)

    # Simulate a wide turn where the right cheek moves inward by 22 px on 256-crop (11 px on 128-grid).
    turned = mesh.copy()
    for idx in FACE_OVAL_CONTOUR:
        if turned[idx, 0] > 160:
            turned[idx, 0] -= 28
    turned[list(INNER_LIP_CONTOUR), 1] += 18
    turned[13, 1] += 18
    turned[14, 1] += 18

    comp = FaceTrackerCompositor(fade_seconds=0.0, live_relight=True)
    comp.update(
        frame,
        pts,
        face_crop=face,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((size, size), np.float32),
        motion_ref=live_motion_reference(frame),
        mesh_landmarks=mesh,
    )
    out, state = comp.composite(frame, pts, mesh_landmarks=turned, mesh_current=True)
    assert state == "pasted"
    # Outside the turned right cheek (x=192, y=132), background must remain clipped near 40 (not 210).
    assert int(out[132, 192, 2]) < 80
    # Interior nose/cheek stays swapped.
    assert int(out[124, 128, 2]) > 140


def test_live_relight_adapts_luminance_to_camera_shift() -> None:
    """With live_relight=True, a brighter live camera frame lifts the swapped face tone."""
    size = 160
    pts = np.array([[52, 54], [108, 54], [80, 80], [64, 108], [96, 108]], np.float32)
    face = np.full((size, size, 3), 100, np.uint8)
    mask = np.ones((size, size), np.float32)
    dark_cam = np.full((size, size, 3), 100, np.uint8)
    bright_cam = np.full((size, size, 3), 185, np.uint8)

    comp = FaceTrackerCompositor(fade_seconds=0.0, live_relight=True)
    comp.update(
        dark_cam, pts, face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32), crop_mask=mask
    )
    out_dark, _ = comp.composite(dark_cam, pts)
    out_bright, _ = comp.composite(bright_cam, pts)
    assert float(out_bright[80, 80].mean()) > float(out_dark[80, 80].mean()) + 15.0


def test_current_dark_rims_protect_bridge_and_leave_eyes_and_background_untouched():
    from imageguard.evaluation.live_eyewear import protect_dark_rims

    frame = np.full((112, 214, 3), 168, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263]] = [[58, 73], [86, 73], [138, 73], [166, 73]]
    opacity = np.ones(frame.shape[:2], np.float32)
    for x in (62, 142):
        cv2.ellipse(frame, (x, 50), (33, 24), 0, 0, 360, (35, 35, 35), 4)
        cv2.circle(frame, (x, 47), 5, (20, 20, 20), -1)
    no_bridge = frame.copy()
    cv2.line(frame, (94, 41), (110, 41), (25, 25, 25), 5)
    assert protect_dark_rims(frame, opacity, mesh, 10, 26)
    assert opacity[41, 102] < 0.1
    assert opacity[74, 62] < 0.25 and opacity[74, 142] < 0.25
    assert opacity[47, 62] == opacity[47, 142] == opacity[98, 150] == 1
    for negative in (no_bridge, np.full_like(frame, 120)):
        opacity.fill(1)
        assert not protect_dark_rims(negative, opacity, mesh, 10, 26)
        assert np.all(opacity == 1)
    mesh[33, 0] = np.nan
    assert not protect_dark_rims(frame, opacity, mesh, 10, 26)
