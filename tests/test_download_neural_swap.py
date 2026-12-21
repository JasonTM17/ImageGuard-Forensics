"""Offline tests for opt-in tracker and live parser downloads."""

import hashlib
import io
import zipfile
from dataclasses import replace
from unittest.mock import Mock

import pytest

from imageguard.evaluation.face_3dmm import resolve_3d_model_paths
from scripts import download_neural_swap as dl


def _pin(spec, payload):
    return replace(spec, size=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def test_bisenet18_only_by_request_and_no_clobber(monkeypatch, tmp_path):
    assert all(item.spec.key != "bisenet18" for item in dl.NEURAL_SPECS)
    payload = b"parser"
    spec = replace(dl.BISENET18, spec=_pin(dl.BISENET18.spec, payload))
    monkeypatch.setattr(dl, "BISENET18", spec)
    monkeypatch.setattr(dl, "_models_dir", lambda: tmp_path)
    opener = Mock()
    opener.open.side_effect = lambda *_args, **_kwargs: io.BytesIO(payload)
    monkeypatch.setattr("urllib.request.build_opener", lambda *_args: opener)
    assert dl.main(["--bisenet18", "--check"]) == 1
    with pytest.raises(SystemExit):
        dl.main(["--bisenet18", "--tracker-3d"])
    path = tmp_path / spec.spec.filename
    with path.open("xb") as stream:
        stream.write(b"custom")
    assert dl.main(["--bisenet18"]) == 1
    assert path.read_bytes() == b"custom"
    opener.open.assert_not_called()
    assert dl.main(["--bisenet18", "--force"]) == 0
    assert dl.main(["--bisenet18", "--check"]) == 0
    assert dl.main(["--bisenet18"]) == 0
    opener.open.assert_called_once()
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == payload


@pytest.mark.parametrize("race", [True, False])
def test_bisenet18_publish_only_when_absent(monkeypatch, tmp_path, race):
    data = b"R18 test"
    spec = replace(dl.BISENET18, spec=_pin(dl.BISENET18.spec, data))
    target = tmp_path / spec.spec.filename

    def download(*args, **kwargs):
        if race:
            with target.open("xb") as stream:
                stream.write(b"local file")
        return io.BytesIO(data)

    opener = Mock()
    opener.open.side_effect = download
    monkeypatch.setattr("urllib.request.build_opener", lambda *_args: opener)
    if race:
        with pytest.raises(FileExistsError):
            dl.fetch(spec, tmp_path)
        assert target.read_bytes() == b"local file"
    else:
        assert dl.fetch(spec, tmp_path) == "downloaded"
        assert target.read_bytes() == data
    assert list(tmp_path.iterdir()) == [target]


@pytest.fixture
def bundle(monkeypatch, tmp_path):
    paths = resolve_3d_model_paths(tmp_path)
    payload = io.BytesIO()
    members = {}
    with zipfile.ZipFile(payload, "w") as archive:
        for name, spec in dl.TRACKER_MEMBERS.items():
            assert paths[spec.key].name == spec.filename
            data = spec.key.encode()
            members[name] = _pin(spec, data)
            archive.writestr(name, data)
        archive.writestr("../ignore.bin", b"skip")
        archive.writestr("buffalo_m/w600k_r50.onnx", b"skip")
    packed = payload.getvalue()
    monkeypatch.setattr(dl, "TRACKER_MEMBERS", members)
    monkeypatch.setattr(dl, "TRACKER_ARCHIVE", replace(dl.TRACKER_ARCHIVE, spec=_pin(dl.TRACKER_ARCHIVE.spec, packed)))
    monkeypatch.setattr(dl, "_models_dir", lambda: tmp_path)
    opener = Mock()
    opener.open.side_effect = lambda *_args, **_kwargs: io.BytesIO(packed)
    monkeypatch.setattr("urllib.request.build_opener", lambda *_args: opener)
    return opener


def test_download_neural_swap_only_selected_members(bundle, tmp_path):
    assert dl.main(["--tracker-3d", "--check"]) == 1
    bundle.open.assert_not_called()
    assert dl.main(["--tracker-3d"]) == 0
    assert dl.main(["--tracker-3d", "--check"]) == 0
    assert dl.main(["--tracker-3d"]) == 0
    bundle.open.assert_called_once()
    assert {item.name for item in tmp_path.iterdir()} == {m.filename for m in dl.TRACKER_MEMBERS.values()}
    assert not (tmp_path.parent / "ignore.bin").exists()
    assert all(spec.spec.key not in {"scrfd", "1k3d68", "2d106det"} for spec in dl.NEURAL_SPECS)


@pytest.mark.parametrize("bad", ["archive", "member", "missing", "size"])
def test_download_neural_swap_rejects_bad_bundle_before_publication(bundle, tmp_path, monkeypatch, bad):
    existing = tmp_path / "scrfd_2.5g_bnkps.onnx"
    with existing.open("xb") as stream:
        stream.write(b"keep")
    last = next(reversed(dl.TRACKER_MEMBERS))
    spec = dl.TRACKER_MEMBERS[last]
    if bad == "archive":
        bundle.open.side_effect = lambda *_args, **_kwargs: io.BytesIO(b"short")
    elif bad == "missing":
        monkeypatch.setitem(dl.TRACKER_MEMBERS, "absent.onnx", replace(spec, filename="missing.onnx"))
    else:
        invalid = replace(spec, sha256="0" * 64) if bad == "member" else replace(spec, size=spec.size + 1)
        monkeypatch.setitem(dl.TRACKER_MEMBERS, last, invalid)
    assert dl.main(["--tracker-3d", "--force"]) == 1
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep"
