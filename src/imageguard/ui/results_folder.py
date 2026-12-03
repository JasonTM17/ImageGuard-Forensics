"""Mở thư mục bằng chứng Plate / Markdown / JSON sau một lượt demo."""

from __future__ import annotations

from pathlib import Path


def open_results_directory(folder: Path) -> bool:
    """Mở ``folder`` bằng trình quản lý tệp của hệ điều hành.

    Trả ``False`` khi thư mục không tồn tại hoặc hệ điều hành từ chối mở.
    """
    path = Path(folder)
    if not path.is_dir():
        return False
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))))
