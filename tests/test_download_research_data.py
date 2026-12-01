"""Offline tests for scripts/download_research_data.py (Zip-Slip, symlink, SHA-256)."""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path

import pytest

from scripts import download_research_data as drd


def test_safe_extract_zip_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(ValueError, match="không hợp lệ"):
        drd.safe_extract_zip(evil_zip, tmp_path / "out")

    link_zip = tmp_path / "link.zip"
    with zipfile.ZipFile(link_zip, "w") as zf:
        zi = zipfile.ZipInfo("data/sym")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        drd.safe_extract_zip(link_zip, tmp_path / "out2")


def test_safe_extract_zip_writes_and_respects_force(tmp_path: Path) -> None:
    ok_zip = tmp_path / "ok.zip"
    with zipfile.ZipFile(ok_zip, "w") as zf:
        zf.writestr("reports/sample.txt", "v1")
    out = tmp_path / "dest"
    assert drd.safe_extract_zip(ok_zip, out) == (1, 0)
    assert (out / "reports" / "sample.txt").read_text(encoding="utf-8") == "v1"

    with zipfile.ZipFile(ok_zip, "w") as zf:
        zf.writestr("reports/sample.txt", "v2")
    assert drd.safe_extract_zip(ok_zip, out, force=False) == (0, 1)
    assert (out / "reports" / "sample.txt").read_text(encoding="utf-8") == "v1"
    assert drd.safe_extract_zip(ok_zip, out, force=True) == (1, 0)
    assert (out / "reports" / "sample.txt").read_text(encoding="utf-8") == "v2"


def test_select_data_specs() -> None:
    assert [s.key for s in drd.select_data_specs("reports")] == ["reports"]
    assert [s.key for s in drd.select_data_specs(None)] == ["synthetic", "reports"]
    with pytest.raises(ValueError):
        drd.select_data_specs("bogus")
