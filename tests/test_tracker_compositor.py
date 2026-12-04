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
