"""Regression: concurrent FaceMeshTracker creation must never overlap in native code.

Deadlock evidence (e2e faulthandler dump): ``LiveFaceDetector`` stuck forever inside
``FaceMeshTracker.__init__`` -> mediapipe ``create_from_options`` while the neural
worker thread lazily constructed a second landmarker in ``realtime_swap``. Two
concurrent native creations deadlock inside mediapipe/xnnpack, silently killing
live detection. Creation must be serialized process-wide.
"""

from __future__ import annotations

import sys
import threading
import time
import types


def _fake_mediapipe(overlap_log: list, hold: float = 0.05):
    active = {"n": 0}
    active_lock = threading.Lock()

    def create_from_options(options):
        with active_lock:
            active["n"] += 1
            if active["n"] > 1:
                overlap_log.append("overlap")
        time.sleep(hold)  # simulate slow native creation
        with active_lock:
            active["n"] -= 1

        class _Engine:
            def detect(self, image):
                return None

            def detect_for_video(self, image, ms):
                return None

            def close(self):
                return None

        return _Engine()

    mp = types.ModuleType("mediapipe")
    tasks = types.SimpleNamespace()
    vision = types.SimpleNamespace(
        FaceLandmarker=types.SimpleNamespace(create_from_options=create_from_options),
        FaceLandmarkerOptions=lambda **kw: kw,
        RunningMode=types.SimpleNamespace(IMAGE="image", VIDEO="video"),
    )
    tasks.vision = vision
    tasks.BaseOptions = lambda **kw: kw
    mp.tasks = tasks
    mp.Image = lambda *a, **kw: None
    mp.ImageFormat = types.SimpleNamespace(SRGB="srgb")
    return mp


def test_concurrent_tracker_creation_is_serialized(monkeypatch) -> None:
    overlap_log: list = []
    monkeypatch.setitem(sys.modules, "mediapipe", _fake_mediapipe(overlap_log))
    # checksum guard bypassed: construction must reach creation path
    import imageguard.evaluation.face_mesh as fm

    monkeypatch.setattr(fm, "cached_sha256_file", lambda p: fm.FACE_MESH_SHA256)

    errors: list = []
    barrier = threading.Barrier(2)

    def build(still: bool) -> None:
        try:
            barrier.wait(timeout=5)
            tracker = fm.FaceMeshTracker(still=still)
            tracker.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=build, args=(False,)),
        threading.Thread(target=build, args=(True,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    assert not errors, f"construction errors: {errors}"
    assert not overlap_log, "two native landmarker creations overlapped -> deadlock risk"
