"""Tests script fetch mẫu video deepfake SDFVD (pin sha256 + labeled scan).

Offline-safe: mọi test cần file/mạng đều skip khi thiếu; không fake kết quả.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path("scripts/fetch_deepfake_video_samples.py")


def _load_module():
    if not _SCRIPT.is_file():
        pytest.skip("thiếu scripts/fetch_deepfake_video_samples.py")
    spec = importlib.util.spec_from_file_location("fetch_samples", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fetch_samples"] = module
    spec.loader.exec_module(module)
    return module


def test_sample_specs_pinned_and_paired() -> None:
    module = _load_module()
    assert len(module.SAMPLE_SPECS) >= 8
    for spec in module.SAMPLE_SPECS:
        assert spec.label in {"real", "fake"}
        assert spec.size > 0
        assert len(spec.sha256) == 64
        assert spec.remote.startswith(("Real/", "Fake/"))
        assert spec.filename.startswith(f"sdfvd_{spec.label}_")
    # mỗi pair_id phải có đủ 1 real + 1 fake
    pairs: dict[int, set[str]] = {}
    for spec in module.SAMPLE_SPECS:
        pairs.setdefault(spec.pair_id, set()).add(spec.label)
    for pair_id, labels in pairs.items():
        assert labels == {"real", "fake"}, f"cặp {pair_id} thiếu nhãn: {labels}"
    # pin sha256 duy nhất từng file
    shas = [s.sha256 for s in module.SAMPLE_SPECS]
    assert len(set(shas)) == len(shas)


def test_verify_rejects_corrupt_local_copy(tmp_path: Path) -> None:
    module = _load_module()
    spec = module.SAMPLE_SPECS[0]
    bad = tmp_path / spec.filename
    bad.write_bytes(b"\x00" * spec.size)
    ok, reason = module._verify(bad, spec)
    assert ok is False and "sha256_mismatch" in reason

    short = tmp_path / "short.bin"
    short.write_bytes(b"\x00" * 16)
    ok2, reason2 = module._verify(short, spec)
    assert ok2 is False and "size_mismatch" in reason2


def test_fetch_spec_refuses_redirect_downgrade(tmp_path: Path) -> None:
    """fetch_spec phải từ chối redirect HTTP thường (HTTPS-only handler)."""
    import urllib.request

    module = _load_module()
    handler = module._HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://example.com")
    with pytest.raises(ValueError, match="HTTPS"):
        handler.redirect_request(req, None, 302, "Found", {},
                                  "http://insecure.example.com/x")


def test_scan_samples_needs_verified_files(tmp_path: Path) -> None:
    module = _load_module()
    empty = tmp_path / "videos"
    empty.mkdir()
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="chưa sẵn sàng"):
        module.scan_samples(empty, out, max_frames=2)


def test_https_base_url_is_dataset_page_host() -> None:
    module = _load_module()
    assert module.DATASET_URL.startswith(
        "https://huggingface.co/datasets/Hemgg/SDFVD-video-dataset/resolve/main"
    )
