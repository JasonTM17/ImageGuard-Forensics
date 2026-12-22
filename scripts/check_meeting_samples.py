"""Compare raw and meeting decisions, in memory, on labeled local samples."""

from collections import Counter
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from imageguard.core.enums import Verdict
from imageguard.forensics.video import FrameAnalyzer
from imageguard.forensics.video.meeting import verify_meeting_frame
from imageguard.ui.widgets.meeting_guard_dialog import _MEETING_DEFAULT_METHODS
from scripts.demo_meeting_guard import compose_meeting

DATA = Path(__file__).resolve().parents[1] / "data"


def samples():
    for label in ("real", "fake"):
        for path in sorted((DATA / "coc_samples" / label).glob(f"coc_{label}_*.png")):
            yield "CoC", label, int(path.stem.split("_")[-1]) <= 3, path
        for path in sorted((DATA / "deepfake_test_pack" / label).glob("sdfvd_*.png")):
            index = int(path.stem.split("_")[-1].lstrip("vs"))
            yield "SDFVD", label, index in (10, 11, 13), path


def main():
    model = FrameAnalyzer(_MEETING_DEFAULT_METHODS)
    if model.degraded:
        raise RuntimeError("Thiếu bộ dò mặc định")
    counts = Counter()
    timings = []
    for dataset, label, dev, path in samples():
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        frame = compose_meeting(image, "Guest")
        result = model.analyze(frame, source_name="meeting-screen")
        if any(m.verdict is Verdict.ERROR for m in result.outcomes):
            raise RuntimeError("Bộ dò không trả được kết quả")
        key = ("dev" if dev else "held", dataset, label)
        counts[key, "raw", result.verdict.value] += 1
        start = monotonic()
        verify_meeting_frame(result, frame, model.cfg, peer_review=True)
        timings.append(monotonic() - start)
        counts[key, "checked", result.verdict.value] += 1
        if not dev and (label == "fake") != (result.verdict is Verdict.SUSPICIOUS_INDICATION):
            print("review", path.stem, result.verdict.value, flush=True)
    if not timings:
        raise RuntimeError("Không có bộ ảnh kiểm tra cục bộ")
    for key, count in sorted(counts.items()):
        print(*key, count)
    print("n", len(timings), "extra seconds mean", round(float(np.mean(timings)), 3))


if __name__ == "__main__":
    main()
