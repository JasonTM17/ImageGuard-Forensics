"""Synthetic tab inputs only. No desktop capture or real browser."""

import http.client
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import Verdict
from imageguard.forensics.ml import deepfake_effort
from imageguard.forensics.video import FrameScanResult, MethodOutcome
from imageguard.forensics.video.meeting import verify_meeting_frame
from imageguard.ui.widgets import meeting_guard_dialog as guard
from imageguard.ui.widgets.meeting_tab import TabReceiver

HIT = Verdict.SUSPICIOUS_INDICATION
GRAY = Verdict.INCONCLUSIVE
OK = Verdict.NO_INDICATION
LEFT = (40, 32, 80, 90)
RIGHT = (190, 36, 80, 90)


def post(server, path, body=b"", **headers):
    conn = http.client.HTTPConnection(server.host, timeout=3)
    try:
        conn.request("POST", path, body, {
            "Origin": "http://" + server.host,
            "X-Session": server.key,
            "Content-Type": "image/png",
            **headers,
        })
        return conn.getresponse().status
    finally:
        conn.close()


def png(level):
    return cv2.imencode(".png", np.full((180, 320, 3), level, np.uint8))[1].tobytes()


def test_receiver_origin_session_freshness_and_stop():
    s = TabReceiver()
    try:
        assert s.server_address[0] == "127.0.0.1"
        assert post(s, "/start", Origin="https://example.org") == 403
        assert post(s, "/start", Host="example.org") == 403
        assert post(s, "/start", **{"X-Session": "other"}) == 403
        assert post(s, "/frame", png(30)) == 409
        assert post(s, "/start") == 204
        assert post(s, "/start") == 409
        assert post(s, "/frame", b"bad") == 400
        assert post(s, "/frame", b"", **{"Content-Length": "10000000"}) == 413
        assert post(s, "/frame", png(30)) == 204
        assert post(s, "/frame", png(90)) == 204
        assert s.latest(preview=True).mean() == 90
        assert s.latest().mean() == 90
        assert s.latest() is None
        assert post(s, "/frame", png(55)) == 204
        s._received -= 5
        assert s.latest() is None
        assert post(s, "/stop") == 204
        assert post(s, "/frame", png(30)) == 410
        assert s.latest(preview=True) is None
    finally:
        s.close()


def result(verdict=HIT, boxes=(LEFT, RIGHT)):
    return FrameScanResult(
        frame_index=1, timestamp_s=1, frame_sha256="a" * 64,
        width=320, height=180, face_count=len(boxes), face_boxes=list(boxes),
        verdict=verdict,
    )


def test_tab_background_source_no_screen_fallback(qtbot, monkeypatch, tmp_path):
    seen = []
    opened = []

    class Analyzer:
        def __init__(self, methods, cfg):
            self.methods, self.degraded = methods, []

        def analyze(self, frame, **kwargs):
            seen.append(frame.mean())
            r = result(OK)
            r.frame_index = kwargs["frame_index"]
            return r

    monkeypatch.setattr(guard, "FrameAnalyzer", Analyzer)
    monkeypatch.setattr(guard, "data_root", lambda: tmp_path)
    monkeypatch.setattr(guard, "list_visible_windows", list)
    monkeypatch.setattr(guard, "grab_screen_bgr", lambda *_: pytest.fail("screen"))
    monkeypatch.setattr(guard, "grab_window_bgr", lambda *_: pytest.fail("window"))
    monkeypatch.setattr(guard, "QDesktopServices", SimpleNamespace(
        openUrl=lambda url: opened.append(url.toString()) or True
    ))
    d = guard.MeetingGuardDialog(load_thresholds())
    qtbot.addWidget(d)
    d.btn_tab.click()
    d.chk_save.setChecked(False)
    d._start()
    s = d._tab
    try:
        assert opened == [s.url]
        assert d._started_source == "browser-tab"
        for _ in range(7):
            d._begin_scan()
        assert not seen and d._running and d._failed_scans == 0
        d.showMinimized()
        assert post(s, "/start") == 204
        assert post(s, "/frame", png(80)) == 204
        qtbot.waitUntil(lambda: len(d._records) == 1, timeout=3500)
        d._begin_scan()
        assert not d._scanning and seen == [80]
        assert post(s, "/frame", png(120)) == 204
        qtbot.waitUntil(lambda: len(d._records) == 2, timeout=3500)
        assert seen == [80, 120]
        assert post(s, "/stop") == 204
        qtbot.waitUntil(lambda: not d._running)
        assert d._tab is None and s.ended.is_set()
        assert s.key not in (d._session_dir / "meeting_guard.json").read_text("utf-8")
        assert not list(tmp_path.rglob("*.png"))
    finally:
        d.close()


def test_alert_does_not_pool_unrelated_regions(qtbot):
    d = guard.MeetingGuardDialog(load_thresholds())
    qtbot.addWidget(d)
    r = result()
    assert d._regional_hits(r, [LEFT]) == 1
    assert d._regional_hits(r, [RIGHT]) == 1
    assert d._regional_hits(r, [(45, 32, 80, 90)]) == 2
    r.timestamp_s += 90
    assert d._regional_hits(r, [LEFT]) == 1
    assert d._regional_hits(r, []) == 0
    d._recent_suspicious.clear()
    d.btn_tab.click()
    assert d._regional_hits(r, [LEFT]) == 1
    assert d._regional_hits(r, [LEFT]) == 1
    r.frame_sha256 = "b" * 64
    assert d._regional_hits(r, [LEFT]) >= 2


def test_regional_hits_does_not_expire_between_slow_consecutive_scans(qtbot):
    from imageguard.forensics.video.scan import MethodOutcome

    d = guard.MeetingGuardDialog(load_thresholds())
    qtbot.addWidget(d)
    d.spin_interval.setValue(3)
    frame_result = result()
    frame_result.timestamp_s = 1.0
    frame_result.outcomes = [
        MethodOutcome("deepfake_effort", HIT, duration_ms=25_000)
    ]
    assert d._regional_hits(frame_result, [LEFT]) == 1
    next_result = result()
    next_result.timestamp_s = 29.0
    next_result.outcomes = [
        MethodOutcome("deepfake_effort", HIT, duration_ms=25_000)
    ]
    assert d._regional_hits(next_result, [LEFT]) == 2


@pytest.mark.parametrize("close", [True, False])
def test_retired_capture_never_starts(qtbot, monkeypatch, close):
    title = "Meet - test - Google Chrome"
    queued, captured = [], []
    monkeypatch.setattr(guard, "list_visible_windows", lambda: [guard.WindowInfo(12, title, True)])
    monkeypatch.setattr(guard, "window_exists", lambda _: True)
    monkeypatch.setattr(guard, "window_minimized", lambda _: False)
    monkeypatch.setattr(guard, "window_caption", lambda _: title)
    monkeypatch.setattr(guard, "grab_window_bgr", captured.append)
    d = guard.MeetingGuardDialog(load_thresholds())
    qtbot.addWidget(d)
    d._pool = SimpleNamespace(start=queued.append)
    d.show()
    d._start()
    d._request_window()
    assert len(queued) == 1
    d.close() if close else d._stop()
    queued[0].run()
    assert captured == []


def test_close_never_waits_for_busy_analyzer(qtbot, monkeypatch):
    from time import monotonic

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    class Analyzer:
        def __init__(self, *_):
            pass

        def analyze(self, frame, **kwargs):
            entered.set()
            release.wait(3)
            finished.set()
            return result()

    monkeypatch.setattr(guard, "FrameAnalyzer", Analyzer)
    monkeypatch.setattr(guard, "list_visible_windows", list)
    monkeypatch.setattr(guard, "grab_screen_bgr", lambda _: np.zeros((180, 320, 3), np.uint8))
    d = guard.MeetingGuardDialog(load_thresholds())
    qtbot.addWidget(d)
    d.show()
    d._start()
    try:
        qtbot.waitUntil(entered.is_set)
        t = monotonic()
        d.close()
        assert monotonic() - t < 0.5
    finally:
        release.set()
    assert finished.wait(2)
    assert not d._records


@pytest.mark.parametrize("raw,extra,expected", [
    (HIT, [0.60, 0.65], GRAY),
    (GRAY, [0.92, 0.88], HIT),
    (HIT, [0.95, 0.6], HIT),
])
def test_views_and_multi_face_localization(monkeypatch, raw, extra, expected):
    r = result(raw)
    evidence = [
        {"roi_rect": LEFT, "fake_prob": 0.1, "verdict": OK.value},
        {"roi_rect": RIGHT, "fake_prob": 0.9 if raw == HIT else 0.7, "verdict": raw.value},
    ]
    r.outcomes = [MethodOutcome("deepfake_effort", raw, evidence_summary={
        "per_face_scores": evidence,
    })]
    monkeypatch.setattr(deepfake_effort, "infer_fake_prob", lambda _: extra.pop(0))
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    assert r.verdict == expected
    assert guard._select_suspicious_boxes(r) == ([RIGHT] if expected == HIT else None)


def test_digital_coc_alone_and_unusable_methods_do_not_decide():
    frame = np.zeros((180, 320, 3), np.uint8)
    cfg = load_thresholds()
    r = result()
    r.outcomes = [MethodOutcome("deepfake_screen", HIT), MethodOutcome("deepfake_effort", OK)]
    assert verify_meeting_frame(r, frame, cfg).verdict is GRAY
    effort = r.outcomes[1]
    effort.verdict = GRAY
    effort.evidence_summary["per_face_scores"] = [
        {"roi_rect": LEFT, "verdict": OK.value, "fake_prob": 0.1}
    ]
    screen = r.outcomes[0]
    screen.verdict = r.verdict = HIT
    screen.evidence_summary["per_face_scores"] = [
        {"roi_rect": LEFT, "verdict": HIT.value},
        {"roi_rect": RIGHT, "verdict": HIT.value},
    ]
    verify_meeting_frame(r, frame, cfg)
    assert guard._select_suspicious_boxes(r) == [RIGHT]
    r.outcomes = [MethodOutcome("deepfake_effort", Verdict.ERROR)]
    r.verdict = OK
    assert verify_meeting_frame(r, frame, cfg).verdict is GRAY


def test_desktop_close_terminates_pending_watch(monkeypatch):
    s = TabReceiver()
    assert post(s, "/start") == 204
    waiting = threading.Event()
    original = s.ended.wait

    def wait(timeout):
        waiting.set()
        return original(timeout)

    monkeypatch.setattr(s.ended, "wait", wait)
    replies = []
    t = threading.Thread(target=lambda: replies.append(post(s, "/watch")))
    t.start()
    try:
        assert waiting.wait(2)
    finally:
        s.close()
        t.join(timeout=3)
    assert replies == [204]


def test_preview_runs_during_inference_and_scan_clock_includes_work(qtbot, monkeypatch, tmp_path):
    import time

    entered, release = threading.Event(), threading.Event()
    capture_threads, shown = [], []
    title = "Meet - test - Google Chrome"

    def grab(wid):
        capture_threads.append(threading.get_ident())
        return np.full((180, 320, 3), len(capture_threads) % 255, np.uint8)

    class Analyzer:
        def __init__(self, methods, cfg):
            self.methods, self.degraded = methods, []

        def analyze(self, frame, **kwargs):
            entered.set()
            assert release.wait(5)
            r = result(HIT, (LEFT,))
            r.timestamp_s = kwargs["timestamp_s"]
            return r

    monkeypatch.setattr(guard, "FrameAnalyzer", Analyzer)
    monkeypatch.setattr(guard, "data_root", lambda: tmp_path)
    monkeypatch.setattr(guard, "list_visible_windows", lambda: [guard.WindowInfo(12, title, True)])
    monkeypatch.setattr(guard, "window_minimized", lambda _: False)
    monkeypatch.setattr(guard, "window_exists", lambda _: True)
    monkeypatch.setattr(guard, "window_caption", lambda _: title)
    monkeypatch.setattr(guard, "grab_window_bgr", grab)
    d = guard.MeetingGuardDialog(load_thresholds())
    qtbot.addWidget(d)
    d.show()
    d.spin_interval.setValue(3)
    monkeypatch.setattr(d, "_show_frame", lambda f: shown.append(int(f[0, 0, 0])))
    d._start()
    try:
        qtbot.waitUntil(entered.is_set)
        started = time.monotonic()
        qtbot.waitUntil(lambda: len(set(shown)) >= 7, timeout=2500)
        assert d._scanning and threading.get_ident() not in capture_threads
        release.set()
        qtbot.waitUntil(lambda: len(d._records) == 1)
        elapsed = time.monotonic() - started
        assert d._next_scan_timer.remainingTime() <= 3200 - 1000 * elapsed
        assert not d._last_overlay_until
        n = len(shown)
        qtbot.waitUntil(lambda: len(shown) >= n + 2, timeout=1200)
        print("preview frames", n, "during seconds", round(elapsed, 3))
    finally:
        release.set()
        d.close()
