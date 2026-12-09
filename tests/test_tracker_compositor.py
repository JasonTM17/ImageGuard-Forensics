"""FaceTrackerCompositor (``evaluation.tracker_compositor``) — 03/12.

Che độ trễ swap (~0,5 s): nền = khung camera mới, mặt = kết quả swap gần nhất
warp theo mốc hiện tại. Đo live trên 2 camera: 2 fps (cách cũ) → 16–18 fps.
"""

from __future__ import annotations

import cv2
import numpy as np

from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor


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
    px = out_mid[90, 90].astype(int)  # đỏ cũ pha 25% xanh mới
    assert 120 < px[2] < 240
    assert 30 < px[0] < 140
    clock[0] = 10.4
    out_end, s2 = comp.composite(fresh, pts)
    assert s2 == "pasted"
    px2 = out_end[90, 90].astype(int)  # hết fade: thuần mặt mới
    assert px2[0] > 200
    assert px2[2] < 60
