"""Offline unit tests for scripts/download_models.py (pinned SHA-256 & HTTPS checks)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from scripts import download_models as dm


def test_model_specs_match_pinned_runtime_hashes() -> None:
    from imageguard.enhancement import nafnet
    from imageguard.forensics.ml import (
        deepfake_genconvit,
        deepfake_screen_coc,
        face_detect,
    )

    by_key = {s.key: s for s in dm.MODEL_SPECS}
    assert set(by_key) == {"yunet", "genconvit", "coc", "nafnet", "lama"}
    assert by_key["yunet"].sha256 == face_detect.YUNET_MODEL_SHA256
    assert by_key["genconvit"].sha256 == deepfake_genconvit.MODEL_SHA256
    assert by_key["coc"].sha256 == deepfake_screen_coc.MODEL_SHA256
    assert by_key["nafnet"].sha256 == nafnet.MODEL_SHA256


def test_verify_and_download_rejects_bad_hash_and_writes_valid_atomically(tmp_path: Path) -> None:
    payload = b"onnx-fake-test-bytes-12345"
    spec = dm.ModelSpec(
        key="toy",
        filename="toy.onnx",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        license_note="MIT",
        role="test",
    )

    class _FakeOpener:
        def __init__(self, blob: bytes, final_url: str = "https://objects.githubusercontent.com/toy.onnx") -> None:
            self.blob = blob
            self.final_url = final_url
            self.calls = 0

        def open(self, _req, timeout: float = 60.0):
            self.calls += 1
            url = self.final_url

            class _Resp(io.BytesIO):
                def geturl(self) -> str:
                    return url

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    self.close()

            return _Resp(self.blob)

    # Corrupted payload must fail and clean up temp files
    bad_opener = _FakeOpener(b"X" * len(payload))
    with pytest.raises(ValueError, match="SHA-256"):
        dm.download_one(spec, tmp_path, opener=bad_opener)
    assert not (tmp_path / "toy.onnx").exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # Non-HTTPS redirect URL must be rejected
    http_opener = _FakeOpener(payload, final_url="http://insecure.example/toy.onnx")
    with pytest.raises(ValueError, match="HTTPS"):
        dm.download_one(spec, tmp_path, opener=http_opener)
    assert not (tmp_path / "toy.onnx").exists()

    # Valid payload downloads atomically and second call skips network
    good_opener = _FakeOpener(payload)
    assert dm.download_one(spec, tmp_path, opener=good_opener) == "downloaded"
    assert (tmp_path / "toy.onnx").read_bytes() == payload
    assert dm.download_one(spec, tmp_path, opener=good_opener) == "verified_existing"
    assert good_opener.calls == 1


def test_select_specs_and_url_validation() -> None:
    specs = dm.select_specs("yunet,coc", skip_lama=True)
    assert [s.key for s in specs] == ["yunet", "coc"]
    assert "lama" not in [s.key for s in dm.select_specs(None, skip_lama=True)]
    with pytest.raises(ValueError):
        dm.select_specs("unknown_model", skip_lama=False)
    with pytest.raises(ValueError):
        dm.release_asset_url("bad repo", "models-v0.2", "a.onnx")
    with pytest.raises(ValueError):
        dm.release_asset_url(dm.DEFAULT_RELEASE_REPO, "models-v0.2", "../evil.onnx")


def test_optional_model_specs_match_runtime_constants() -> None:
    from imageguard.forensics.ml import (
        deepfake_effort,
        deepfake_sbi,
        splicing_trufor,
    )

    opt_by_key = {s.key: s for s in dm.OPTIONAL_MODEL_SPECS}
    assert set(opt_by_key) == {"effort", "trufor", "sbi"}
    assert opt_by_key["effort"].size == deepfake_effort.MODEL_BYTES
    assert opt_by_key["effort"].sha256 == deepfake_effort.MODEL_SHA256
    assert opt_by_key["trufor"].size == splicing_trufor.MODEL_BYTES
    assert opt_by_key["trufor"].sha256 == splicing_trufor.MODEL_SHA256
    assert opt_by_key["sbi"].size == deepfake_sbi.MODEL_BYTES
    assert opt_by_key["sbi"].sha256 == deepfake_sbi.MODEL_SHA256

    all_specs = dm.select_specs(None, skip_lama=False, include_optional=True)
    assert len(all_specs) == 8
    only_opt = dm.select_specs("effort,trufor", skip_lama=False)
    assert [s.key for s in only_opt] == ["effort", "trufor"]
