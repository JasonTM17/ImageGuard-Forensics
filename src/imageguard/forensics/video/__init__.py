"""Video forensics — quét deepfake từng khung trên file video."""

from imageguard.forensics.video.scan import (
    FrameAnalyzer,
    FrameScanResult,
    MethodOutcome,
    VideoDeepfakeScanner,
    VideoScanReport,
    video_scan_report_to_dict,
)

__all__ = [
    "FrameAnalyzer",
    "FrameScanResult",
    "MethodOutcome",
    "VideoDeepfakeScanner",
    "VideoScanReport",
    "video_scan_report_to_dict",
]
