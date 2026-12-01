"""Error taxonomy — mọi nhánh lỗi trả về mã có tên, không crash stack."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

_RE_URL = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"']+")
_RE_QUOTED_PATH = re.compile(
    r'"(?:[A-Za-z]:[\\/]|\\\\|/)[^"]*"|'
    r"'(?:[A-Za-z]:[\\/]|\\\\|/)[^']*'"
)
_RE_UNC_PATH = re.compile(r"\\\\[^\\]+(?:\\[^\\\"'\n\r]+)+")
_RE_WIN_ABS_PATH = re.compile(r"[A-Za-z]:(?:[\\/][^\\/\"'\n\r]+)+")
_RE_POSIX_ABS_PATH = re.compile(r"(?<![A-Za-z0-9._-])/(?:[^/\\\"'\n\r]+(?:/[^/\\\"'\n\r]+)+)")


def _path_match_to_basename(match: re.Match[str]) -> str:
    token = match.group(0).strip("\"'")
    return Path(token.replace("\\", "/")).name


def redact_paths_in_message(raw: str) -> str:
    """Thay URL và đường dẫn tuyệt đối bằng placeholder/tên file an toàn (Qt-free)."""
    if raw is None:
        raise ValueError("message must be a string")
    out = _RE_URL.sub("<url>", raw)
    for pattern in (
        _RE_QUOTED_PATH,
        _RE_UNC_PATH,
        _RE_WIN_ABS_PATH,
        _RE_POSIX_ABS_PATH,
    ):
        out = pattern.sub(_path_match_to_basename, out)
    return out


class ErrorCode(str, Enum):
    PATH_INVALID = "PATH_INVALID"  # không tồn tại / không phải file
    FILE_UNREADABLE = "FILE_UNREADABLE"  # không đọc được bytes (permission, khóa)
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"  # magic bytes không khớp
    FILE_TOO_LARGE = "FILE_TOO_LARGE"  # vượt MAX_FILE_BYTES
    TOO_MANY_PIXELS = "TOO_MANY_PIXELS"  # header khai > MAX_PIXELS (bomb)
    IMAGE_TOO_SMALL = "IMAGE_TOO_SMALL"  # cạnh < MIN_SIDE
    DECODE_FAILED = "DECODE_FAILED"  # decoder không giải mã được (corrupt/truncated)
    INTERNAL = "INTERNAL"  # lỗi không phân loại được


@dataclass(slots=True)
class ErrorResult:
    """Kết quả lỗi trả về caller — UI/history vẫn lưu được, không raise."""

    code: ErrorCode
    message: str
    detail: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message}"


class ImageGuardError(Exception):
    """Exception nội bộ nếu cần raise sớm; boundary (service/UI) phải bắt
    và chuyển thành ErrorResult trước khi lên tới caller."""

    def __init__(self, code: ErrorCode, message: str, **detail: object) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail
