"""Two persistent camera readers and one latest-pair detector. No Qt or recording."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.evaluation.live_comparison import (
    ComparisonError,
    FaceComparison,
    ModelFrame,
)
from imageguard.ingest.camera import (
    _is_valid_bgr_frame,
    has_camera_signal,
    open_camera_capture,
)

MAX_GAP = 0.150  # host read completion, not exposure synchronization
MAX_AGE = 1.0
MIN_INTERVAL = 0.40
_DARK_LIMIT = 3
_DARK_GRACE_S = 0.150
_FRAME_PERIOD = 1 / 30
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Feed:
    seq: int = 0
    when: float = 0.0
    frame: np.ndarray | None = None
    issue: str = "Đang mở camera…"
    original: np.ndarray | None = None
    model_label: str = ""


@dataclass(frozen=True)
class Scan:
    number: int
    when: float
    gap: float
    duration: float
    result: dict[str, Any]


def pair_issue(feeds: tuple[Feed, Feed], now: float) -> str:
    for role, feed in zip(("Chính", "Phụ"), feeds, strict=True):
        if feed.issue:
            return f"{role} · {feed.issue}"
        if feed.frame is None or now - feed.when > MAX_AGE:
            return f"{role} · Đang chờ hình mới"
    gap = abs(feeds[0].when - feeds[1].when)
    if gap > MAX_GAP:
        return f"Hai lượt đọc lệch {gap * 1000:.0f} ms · Đang chờ cặp gần nhau hơn"
    return ""


class LivePair:
    """Single-use session. Only the reader that opened a capture may release it."""

    def __init__(
        self,
        indices: tuple[int, int],
        cfg: ThresholdSet,
        *,
        comparison: FaceComparison | None = None,
    ):
        self.comparison = comparison
        self.single = bool(comparison and comparison.single)
        if (
            len(indices) != 2
            or min(indices) < 0
            or (indices[0] == indices[1]) != self.single
        ):
            raise ValueError("Cần chọn hai camera khác nhau.")
        self.indices = indices
        self.cfg = cfg
        self.cancel = threading.Event()
        self._lock = threading.Lock()
        self._feeds = [Feed(), Feed()]
        self._rendered: tuple[Feed, Feed] | None = None
        self._texture = None
        self._render_note = "Đang chuẩn bị khuôn mặt nguồn…"
        self._epoch = 0
        self._source_epoch = 0
        self._dark_runs: list[tuple[int, float] | None] = [None, None]
        self._scan: Scan | None = None
        self._status = "Đang chờ hai nguồn"
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        if self._threads or self.cancel.is_set():
            raise RuntimeError("Phiên quét đã dùng.")
        sources = self.indices[:1] if self.single else self.indices
        jobs = [(self._read, (side, idx)) for side, idx in enumerate(sources)]
        if self.comparison:
            jobs.append((self._generate, ()))
            if self.single:
                jobs.append((self._render, ()))
        jobs.append((self._analyze, ()))
        try:
            for fn, args in jobs:
                thread = threading.Thread(target=fn, args=args, daemon=True)
                thread.start()
                self._threads.append(thread)
        except RuntimeError:
            self.stop()
            raise

    def stop(self) -> None:
        self.cancel.set()
        with self._lock:
            self._feeds = [Feed(), Feed()]
            self._rendered = None
            self._texture = None
            self._scan = None

    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def _visible_pair(self) -> tuple[Feed, Feed]:
        if not self.comparison:
            return self._feeds[0], self._feeds[1]
        left, right = self._feeds
        if self.single:
            right = left
        now = time.monotonic()
        self._expire_dark_locked(now)
        if right.issue or now - right.when > MAX_AGE:
            return left, Feed(issue=right.issue or "Đang chờ hình mới")
        if self._rendered and now - self._rendered[1].when <= MAX_AGE:
            return self._rendered
        return left, Feed(issue=self._render_note)

    def snapshot(self):
        with self._lock:
            feeds = self._visible_pair()
            issue = pair_issue(feeds, time.monotonic())
            return feeds, None if issue else self._scan, issue or self._status

    def _expire_dark_locked(self, now: float) -> None:
        # A covered reader can block before delivering a third black frame.
        for side, run in enumerate(self._dark_runs):
            if run and (run[0] >= _DARK_LIMIT or now - run[1] >= _DARK_GRACE_S):
                self._dark_runs[side] = None
                self._source_epoch += 1
                self._texture = None

    def _publish(self, side: int, feed: Feed, *, dark: bool = False) -> None:
        with self._lock:
            if self.cancel.is_set():
                return
            old = self._feeds[side]
            if dark:
                run = self._dark_runs[side]
                self._dark_runs[side] = (run[0] + 1, run[1]) if run else (1, feed.when)
            # Check the elapsed budget on the first good frame too, before
            # ending a dark run. Each camera has its own exposure history.
            self._expire_dark_locked(feed.when)
            if not dark:
                self._dark_runs[side] = None
            if feed.issue or (old.when and feed.when - old.when > MAX_AGE):
                self._epoch += 1
                self._rendered = None
                self._scan = None
                # Every gap invalidates the visible pair and any pending scan.
                # Only brief exposure dips can retain the private texture.
                if feed.issue and not dark:
                    self._source_epoch += 1
                    self._texture = None
            self._feeds[side] = feed

    def _read(self, side: int, index: int) -> None:
        cap = None
        seq = 0
        try:
            if self.cancel.is_set():
                return
            cap = open_camera_capture(index)
            if not cap.isOpened():
                self._publish(
                    side, Feed(issue="Không mở được · Kiểm tra USB hoặc ứng dụng khác")
                )
                return
            while not self.cancel.is_set():
                before_read = time.monotonic()
                ok, frame = cap.read()
                stamp = time.monotonic()
                if not ok or not _is_valid_bgr_frame(frame):
                    self._publish(side, Feed(issue="Mất tín hiệu · Kiểm tra kết nối"))
                    if self.cancel.wait(0.25):
                        break
                    continue
                seq += 1
                issue = (
                    ""
                    if has_camera_signal(frame)
                    else "Ảnh đen · Kiểm tra nắp che và ánh sáng"
                )
                self._publish(
                    side, Feed(seq, stamp, None if issue else frame.copy(), issue),
                    dark=bool(issue),
                )
                # Count the driver's blocking read toward the frame period.
                self.cancel.wait(max(0.0, _FRAME_PERIOD - (time.monotonic() - before_read)))
        except (cv2.error, OSError, RuntimeError, ValueError):
            log.warning("Camera %d stopped reading", index)
            self._publish(side, Feed(issue="Lỗi đọc · Dừng và dò lại thiết bị"))
        finally:
            if cap is not None:
                cap.release()

    def _generate(self) -> None:
        renderer = self.comparison
        assert renderer is not None
        try:
            renderer.prepare()
        except Exception:  # noqa: BLE001 - optional ONNX runtime or invalid donor
            with self._lock:
                self._render_note = (
                    "Kiểm tra CUDA, ảnh nguồn và mô hình ghép mặt"
                    if getattr(renderer, "provider", "") == "cuda"
                    else "Kiểm tra ảnh nguồn và mô hình ghép mặt"
                )
            return
        previous = 0
        initial_attempt = True
        delay = 0.0
        while not self.cancel.wait(delay):
            delay = _FRAME_PERIOD
            with self._lock:
                now = time.monotonic()
                self._expire_dark_locked(now)
                target = self._feeds[0 if self.single else 1]
                if (
                    target.issue or target.seq == previous or target.frame is None
                    or self._feeds[0].issue or now - target.when > MAX_AGE
                ):
                    continue
                left = self._feeds[0]
                pair_epoch = self._epoch
                if not self.single and (issue := pair_issue((left, target), now)):
                    self._render_note = issue
                    continue
                previous = target.seq
                epoch = self._source_epoch
                if initial_attempt:
                    self._render_note = "Đang tạo mặt bằng mô hình…"
                    initial_attempt = False
            started = time.monotonic()
            try:
                texture = renderer.generate(target.frame)
                if not self.single and texture is not None:
                    output = renderer.render(target.frame, texture)
                    if output is None:
                        texture = None
                note = "Chưa ghép được mặt · Hãy nhìn thẳng vào camera và kiểm tra ánh sáng"
                # Charge inference to the frame period. A slow model can pick
                # up the newest capture immediately, never replay a backlog.
                delay = (
                    max(0.0, _FRAME_PERIOD - (time.monotonic() - started))
                    if texture is not None else 0.12
                )
            except ComparisonError as exc:
                texture = None
                note = str(exc)
                delay = 1.0
            except Exception:  # noqa: BLE001 - model errors must not publish raw frames
                texture = None
                note = (
                    "Lỗi ghép mặt · Kiểm tra CUDA và bộ nhớ GPU"
                    if getattr(renderer, "provider", "") == "cuda" else "Lỗi mô hình ghép mặt"
                )
                delay = 1.0
            with self._lock:
                if self.cancel.is_set():
                    return
                self._expire_dark_locked(time.monotonic())
                if epoch != self._source_epoch:
                    continue
                if not self.single:
                    # Publish the exact inputs captured before inference. Never
                    # project a previous expression onto a newer camera frame.
                    if pair_epoch != self._epoch:
                        continue
                    if texture is not None:
                        if not pair_issue((left, target), time.monotonic()):
                            label = texture.label if isinstance(texture, ModelFrame) else ""
                            self._rendered = (
                                left, Feed(target.seq, target.when, output, "", target.frame, label)
                            )
                            continue
                        texture = None
                        note = "Ghép chậm · Chờ khung mới"
                else:
                    self._texture = texture
                if texture is None:
                    self._epoch += 1
                    self._rendered = None
                    self._scan = None
                    self._render_note = note

    def _render(self) -> None:
        renderer = self.comparison
        assert renderer is not None
        previous = 0
        while not self.cancel.wait(0.01):
            with self._lock:
                texture = self._texture
                if texture is None:
                    continue
                left, target = self._feeds
                if self.single:
                    target = left
                epoch = self._epoch
                issue = pair_issue((left, target), time.monotonic())
                if issue:
                    self._render_note = "Chờ hai nguồn có hình gần nhau"
                    continue
                if target.seq == previous:
                    continue
                previous = target.seq
                self._render_note = "Đang ghép mặt…"
            assert target.frame is not None
            try:
                output = renderer.render(target.frame, texture)
                note = "Nhìn thẳng vào camera để ghép mặt"
            except Exception:  # noqa: BLE001 - do not substitute a raw frame on failure
                output = None
                note = "Lỗi ghép mặt · Kiểm tra mô hình"
                self.cancel.wait(0.5)
            with self._lock:
                if self.cancel.is_set():
                    return
                if epoch != self._epoch:
                    continue
                if output is None:
                    self._epoch += 1
                    self._rendered = None
                    self._scan = None
                    self._render_note = note
                    continue
                if time.monotonic() - target.when > MAX_AGE:
                    self._render_note = "Ghép chậm · Chờ khung mới"
                    continue
                self._rendered = (
                    left,
                    Feed(target.seq, target.when, output, "", target.frame),
                )

    def _analyze(self) -> None:
        from imageguard.forensics.ml.multi_camera_forensics import (
            analyze_dual_camera_pair,
        )

        previous = (0, 0)
        count = 0
        while not self.cancel.wait(0.02):
            with self._lock:
                a, b = self._visible_pair()
                start = time.monotonic()
                if (
                    pair_issue((a, b), start)
                    or a.seq == previous[0]
                    or b.seq == previous[1]
                ):
                    continue
                previous = (a.seq, b.seq)
                epoch = self._epoch
                self._status = "Đang phân tích cặp ảnh…"
            try:
                assert a.frame is not None and b.frame is not None
                result = analyze_dual_camera_pair(
                    a.frame,
                    b.frame,
                    self.cfg,
                    self.cancel,
                    left_label=f"Chính [{self.indices[0]}]",
                    right_label=f"Phụ [{self.indices[1]}]",
                )
            except Exception:  # noqa: BLE001 - isolate optional model failures in the worker
                if self.cancel.is_set():
                    return
                log.warning("Live dual-camera analysis failed", exc_info=False)
                with self._lock:
                    self._scan = None
                    self._status = "Lỗi phân tích · Kiểm tra mô hình, đang thử lại"
                self.cancel.wait(2)
                continue
            end = time.monotonic()
            with self._lock:
                if self.cancel.is_set():
                    return
                if epoch != self._epoch:
                    self._status = "Đang chờ cặp mới"
                    continue
                count += 1
                self._scan = Scan(
                    count,
                    max(a.when, b.when),
                    abs(a.when - b.when),
                    end - start,
                    result,
                )
                self._status = "Đang quét liên tục"
            self.cancel.wait(max(0.0, MIN_INTERVAL - (end - start)))
