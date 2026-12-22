"""Keep native model loading and inference outside the Qt interpreter."""

from __future__ import annotations

import multiprocessing as mp
import os
import tempfile
import time
from contextlib import suppress
from pathlib import Path


def _run(sender, stop, video, out, options):
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control
    from imageguard.ui.error_redaction import sanitize_exception_text

    def progress(fraction, stage):
        sender.send(("progress", (fraction, stage)))

    try:
        import cv2

        cv2.setNumThreads(2)
        os.environ.setdefault("IMAGEGUARD_ORT_INTRA_THREADS", "4")
        result = run_video_deepfake_control(
            video, out, **options, cancel=stop, progress_cb=progress,
        )
        sender.send(("done", result))
    except Exception as exc:  # noqa: BLE001 - never transport native exceptions
        if not stop.is_set():
            message = (
                "Không đủ bộ nhớ để đối chứng. Hãy dừng bớt tác vụ AI và thử lại."
                if isinstance(exc, MemoryError) else sanitize_exception_text(exc)
            )
            sender.send(("error", message))
    finally:
        sender.close()


def run_isolated(video: Path, parent: Path, progress, cancel, **options):
    """Run one control at a time per dialog. Never overwrite a prior recording."""
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Đã hủy đối chứng")
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="control-", dir=parent.resolve()))
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_run, args=(writer, stop, video, out, options))
    complete = False
    try:
        child.start()
        writer.close()
        fraction, stage = 0.0, "Đang nạp mô hình"
        started = last = stage_started = time.monotonic()
        while True:
            if cancel is not None and cancel.is_set():
                stop.set()
                raise InterruptedError("Đã hủy đối chứng")
            if reader.poll(0.10):
                try:
                    kind, value = reader.recv()
                except EOFError:
                    break
                if kind == "done":
                    value["out_dir"] = str(out)
                    complete = True
                    return value
                if kind == "error":
                    raise RuntimeError(value)
                if value != (fraction, stage):
                    stage_started = time.monotonic()
                fraction, stage = value
            elif not child.is_alive():
                if reader.poll():
                    continue
                break
            elif time.monotonic() - last < 1:
                continue
            last = time.monotonic()
            if progress is not None:
                elapsed = int(last - started)
                stalled = int(last - stage_started)
                if stalled >= 15:
                    progress(
                        fraction,
                        f"{stage} · Đã chờ {stalled} s ở bước này. "
                        "Có thể bấm Hủy và thử lại khi máy bớt tải.",
                    )
                else:
                    progress(fraction, f"{stage} · {elapsed} s")
        raise RuntimeError(
            "Đối chứng dừng trước khi có kết quả. Kiểm tra bộ nhớ và thử lại."
        )
    finally:
        writer.close()
        if child.pid is not None:
            child.join(0.5)
            if child.is_alive():
                child.terminate()
                child.join(1)
        reader.close()
        child.close()
        if not complete:
            with suppress(OSError):
                _discard_partial(out, video.stem)


def _discard_partial(out: Path, stem: str) -> None:
    """Only remove this worker's files, even after a forced stop inside native code."""
    if not out.is_dir() or out.resolve() != out:
        return
    for suffix in ("_deepfake.mkv", "_deepfake.avi", "_deepfake.mp4",
                   "_control_plate.png", "_control.json", "_control.md"):
        target = out / (stem + suffix)
        if not target.name.lower().startswith(".env.") and target.resolve() == target:
            target.unlink(missing_ok=True)
    if not any(out.iterdir()):
        out.rmdir()
