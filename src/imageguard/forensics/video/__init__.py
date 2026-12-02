"""Video forensics — quét deepfake từng khung trên file video."""

from imageguard.forensics.video.scan import (
    FrameScanResult,
    MethodOutcome,
    VideoDeepfakeScanner,
    VideoScanReport,
    video_scan_report_to_dict,
)

__all__ = [
    "FrameScanResult",
    "MethodOutcome",
    "VideoDeepfakeScanner",
    "VideoScanReport",
    "video_scan_report_to_dict",
]
