"""Redact host paths and URLs before exception text reaches the UI."""

from __future__ import annotations

import re

from imageguard.core.errors import redact_paths_in_message
from imageguard.ui import strings

_RE_PATH_LIKE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|tmp|var|etc)(?:/|\\))"
)


def sanitize_exception_text(exc: BaseException) -> str:
    """Rút gọn thông báo lỗi — không lộ URL hoặc đường dẫn host."""
    raw = str(exc).strip()
    if not raw:
        return f"{type(exc).__name__}: {strings.MSG_EXCEPTION_PATH_REDACTED}"
    sanitized = redact_paths_in_message(raw)
    if _RE_PATH_LIKE.search(sanitized):
        return f"{type(exc).__name__}: {strings.MSG_EXCEPTION_PATH_REDACTED}"
    return f"{type(exc).__name__}: {sanitized}"
