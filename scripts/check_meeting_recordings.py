"""Replay the fixed six paired recordings, then score extra controls separately."""
from collections import Counter

import cv2

from imageguard.core.enums import Verdict
from imageguard.forensics.ml.multi_camera_forensics import analyze_dual_camera_pair
from imageguard.forensics.video import FrameAnalyzer
from imageguard.forensics.video.meeting import _box_iou, verify_meeting_frame
from imageguard.ui.widgets.meeting_guard_dialog import _MEETING_DEFAULT_METHODS
from imageguard.ui.widgets.video_deepfake_dialog import _select_suspicious_boxes
from scripts.check_meeting_samples import DATA
from scripts.demo_meeting_guard import compose_meeting

PAIRED = (
    "bao_cao_webcam", "clip_goc_4s", "inswapper_blink-brow",
    "inswapper_glasses", "inswapper_smile-mouth", "inswapper_speech-turn",
)


def recording_groups(folder):
    """Snapshot completed videos. Do not count in-progress exports or mix cohorts."""
    def available(subdir, tag):
        paths = {}
        for path in sorted((folder / subdir).glob(f"*_{tag}.*")):
            if not path.stem.endswith(f"_{tag}") or path.suffix.lower() not in (
                ".mp4", ".mkv", ".avi", ".mov", ".webm",
            ):
                continue
            key = path.stem[:-2]
            if key.startswith("sdfvd_"):
                continue
            if key in paths:
                raise RuntimeError(f"Trùng nguồn video {key}")
            paths[key] = path
        return paths

    originals = available("01_video_goc", "O")
    swaps = available("02_video_deepfake", "F")
    for key in PAIRED:
        if key not in originals or key not in swaps:
            raise RuntimeError(f"Thiếu cặp video {key}")
        yield [("original", originals[key]), ("swap", swaps[key])]
    for key in sorted(originals.keys() | swaps.keys()):
        if key in PAIRED:
            continue
        cohort = "extra" if key.startswith(("bench_", "yaw_")) else "additional"
        pair = []
        if key in originals:
            pair.append((cohort + "_real", originals[key]))
        if key in swaps:
            pair.append((cohort + "_swap", swaps[key]))
        yield pair


def frames(path):
    stream = cv2.VideoCapture(str(path))
    try:
        n = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        for fraction in (0.2, 0.5, 0.8):
            stream.set(cv2.CAP_PROP_POS_FRAMES, int(n * fraction))
            ok, image = stream.read()
            if not ok:
                raise RuntimeError("Không đọc được khung kiểm tra")
            yield image
    finally:
        stream.release()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--additional", action="store_true", help="Only later exports")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    folder = DATA / "bo_mau_chuan" / "08_video_goc_va_deepfake"
    groups = list(recording_groups(folder))
    model = FrameAnalyzer(_MEETING_DEFAULT_METHODS)
    if model.degraded:
        raise RuntimeError("Thiếu bộ dò mặc định")
    counts = Counter()
    seen = set()
    for sources in groups:
        if sources[0][0].startswith("additional_") != args.additional:
            continue
        pair = []
        for label, video in sources:
            votes = []
            for index, frame in enumerate(frames(video)):
                if index == 1:
                    pair.append(frame)
                screen = compose_meeting(frame, "Guest")
                result = model.analyze(screen, source_name="meeting-screen")
                if any(m.verdict is Verdict.ERROR for m in result.outcomes):
                    raise RuntimeError("Lỗi bộ dò chính")
                verify_meeting_frame(result, screen, model.cfg, peer_review=True)
                if result.frame_sha256 in seen:
                    counts[label, "duplicate"] += 1
                    continue
                seen.add(result.frame_sha256)
                counts[label, result.verdict.value] += 1
                votes.append(_select_suspicious_boxes(result) or [])
            repeated = any(
                _box_iou(a, b) >= 0.5 for i, boxes in enumerate(votes)
                for a in boxes for later in votes[i+1:] for b in later
            )
            decision = "repeat" if repeated else "no_repeat"
            if len(votes) < 2:
                decision = "insufficient_unique_frames"
            counts[label, decision] += 1
            print(video.stem, [len(v) for v in votes], decision, flush=True)
        if len(sources) == 1:
            continue
        prefix = sources[0][0].removesuffix("real") if sources[0][0] != "original" else ""
        ok, data = cv2.imencode(".jpg", pair[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Không nén được ảnh đối chứng")
        for kind, other in [("same_jpeg", cv2.imdecode(data, 1)), ("paired_swap", pair[1])]:
            result = analyze_dual_camera_pair(pair[0], other, model.cfg)
            counts[prefix + kind, result["verdict"].value] += 1
            counts[prefix + kind, "side_" + result["suspect_camera"]] += 1
            print(kind, result["identity_status"], result["suspect_camera"], flush=True)
    for key, n in sorted(counts.items()):
        print(*key, n)


if __name__ == "__main__":
    main()
