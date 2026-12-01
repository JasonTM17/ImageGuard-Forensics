from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from imageguard.ingest import http_pull
from imageguard.ingest.http_pull import pull_due


@pytest.fixture(autouse=True)
def _reset_pull_due_state() -> Iterator[None]:
    with http_pull._LAST_ATTEMPTS_LOCK:
        state = getattr(pull_due, "_last_attempts", None)
        if state is not None:
            state.clear()
    yield


def _config(url: str, **overrides: object) -> dict:
    config = {
        "enabled": True,
        "interval_s": 30,
        "timeout_s": 2,
        "max_retries": 0,
        "allow_loopback": True,
        "allow_link_local": False,
        "hosts": ["127.0.0.1"],
        "urls": [url],
        "username_env": "",
        "password_env": "",
        "secrets_file": "",
    }
    config.update(overrides)
    return config


@contextmanager
def _serve(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    "hostname",
    [
        "metadata.google.internal",
        "metadata.google.com",
    ],
)
def test_metadata_hostnames_blocked_even_when_link_local_allowed(
    tmp_path: Path,
    hostname: str,
) -> None:
    result = pull_due(
        _config(
            f"http://{hostname}/latest/meta-data/",
            hosts=[hostname],
            allow_link_local=True,
        ),
        tmp_path,
    )

    assert result == [{"status": "refused", "reason": "metadata_blocked"}]
    assert list(tmp_path.iterdir()) == []


def test_metadata_link_local_ip_blocked_even_when_link_local_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        http_pull.socket,
        "getaddrinfo",
        lambda host, port, type: [
            (http_pull.socket.AF_INET, http_pull.socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))
        ],
    )
    result = pull_due(
        _config(
            "http://camera.example/shot.jpg",
            hosts=["camera.example"],
            allow_link_local=True,
        ),
        tmp_path,
    )

    assert result == [{"status": "refused", "reason": "metadata_blocked"}]
    assert list(tmp_path.iterdir()) == []


def test_non_metadata_link_local_allowed_when_flag_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        http_pull.socket,
        "getaddrinfo",
        lambda host, port, type: [
            (http_pull.socket.AF_INET, http_pull.socket.SOCK_STREAM, 6, "", ("169.254.10.2", port))
        ],
    )
    parsed, host, port = http_pull._validate_target(
        "http://camera.example/shot.jpg",
        {"camera.example"},
        allow_loopback=False,
        allow_link_local=True,
    )

    assert host == "camera.example"
    assert port == 80
    assert parsed.hostname == "camera.example"


def test_total_attempt_deadline_stops_trickling_body(tmp_path: Path) -> None:
    payload = b"\xff\xd8\xff" + b"x" * 50

    class TrickleHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            for offset in range(len(payload)):
                self.wfile.write(payload[offset : offset + 1])
                self.wfile.flush()
                time.sleep(0.15)

        def log_message(self, format: str, *args: object) -> None:
            return

    with _serve(TrickleHandler) as base_url:
        started = time.monotonic()
        result = pull_due(
            _config(f"{base_url}/slow.jpg", timeout_s=1, max_retries=0),
            tmp_path,
        )
        elapsed = time.monotonic() - started

    assert result == [{"status": "refused", "reason": "timeout"}]
    assert elapsed < 5.0
    assert list(tmp_path.glob("*.jpg")) == []


def test_one_attempt_rejects_non_positive_timeout(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        http_pull._one_attempt(
            "http://127.0.0.1:9/missing.jpg",
            tmp_path,
            allowed_hosts={"127.0.0.1"},
            allow_loopback=True,
            allow_link_local=False,
            timeout_s=0,
            authorization=None,
            initial_origin=("http", "127.0.0.1", 9),
            max_bytes=1024,
            secret_values=(),
        )


def test_private_ip_blocked_when_allow_private_false_and_ipv6_metadata_always_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        http_pull.socket,
        "getaddrinfo",
        lambda host, port, type: [
            (http_pull.socket.AF_INET, http_pull.socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))
        ],
    )
    with pytest.raises(http_pull._Refusal) as exc_priv:
        http_pull._validate_target(
            "http://cam.local/shot.jpg",
            {"cam.local"},
            allow_loopback=False,
            allow_link_local=False,
            allow_private=False,
        )
    assert exc_priv.value.reason == "private_ip_blocked"

    monkeypatch.setattr(
        http_pull.socket,
        "getaddrinfo",
        lambda host, port, type: [
            (http_pull.socket.AF_INET6, http_pull.socket.SOCK_STREAM, 6, "", ("fd00:ec2::254", port, 0, 0))
        ],
    )
    with pytest.raises(http_pull._Refusal) as exc_meta:
        http_pull._validate_target(
            "http://meta.local/shot.jpg",
            {"meta.local"},
            allow_loopback=True,
            allow_link_local=True,
            allow_private=True,
        )
    assert exc_meta.value.reason == "metadata_blocked"


@pytest.mark.parametrize(
    ("ip_str", "expected_reason", "allow_priv"),
    [
        ("0.0.0.0", "unspecified_blocked", True),
        ("::", "unspecified_blocked", True),
        ("::ffff:0.0.0.0", "unspecified_blocked", True),
        ("224.0.0.1", "multicast_blocked", True),
        ("100.64.0.1", "private_ip_blocked", False),
    ],
)
def test_unspecified_multicast_and_cgnat_blocked(
    monkeypatch: pytest.MonkeyPatch, ip_str: str, expected_reason: str, allow_priv: bool
) -> None:
    family = http_pull.socket.AF_INET6 if ":" in ip_str else http_pull.socket.AF_INET
    addr = (ip_str, 80, 0, 0) if family == http_pull.socket.AF_INET6 else (ip_str, 80)
    monkeypatch.setattr(
        http_pull.socket,
        "getaddrinfo",
        lambda host, port, type: [(family, http_pull.socket.SOCK_STREAM, 6, "", addr)],
    )
    with pytest.raises(http_pull._Refusal) as exc_info:
        http_pull._validate_target(
            "http://target.local/shot.jpg",
            {"target.local"},
            allow_loopback=False,
            allow_link_local=False,
            allow_private=allow_priv,
        )
    assert exc_info.value.reason == expected_reason


def test_ingest_config_rejects_non_bool_http_security_flags(tmp_path) -> None:
    from imageguard.ingest.config import IngestConfigError, load_ingest_config

    cfg_path = tmp_path / "ingest.yaml"
    cfg_path.write_text(
        'camera_label: "Gate"\n'
        "max_pending: 2\n"
        "methods: [keypoint]\n"
        "data_dir: data\n"
        "http:\n"
        "  enabled: true\n"
        '  allow_private: "false"\n'
        "  hosts: [target.local]\n"
        "  urls: [https://target.local/shot.jpg]\n",
        encoding="utf-8",
    )
    with pytest.raises(IngestConfigError, match="http.allow_private must be a boolean"):
        load_ingest_config(cfg_path)


def test_pull_due_fails_closed_on_non_bool_allow_private(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(
        http_pull.socket,
        "getaddrinfo",
        lambda host, port, type: [
            (http_pull.socket.AF_INET, http_pull.socket.SOCK_STREAM, 6, "", ("10.0.0.8", port))
        ],
    )
    res = http_pull.pull_due(
        {
            "enabled": True,
            "interval_s": 5,
            "timeout_s": 5,
            "max_retries": 0,
            "allow_private": "false",
            "hosts": ["cam.local"],
            "urls": ["http://cam.local/shot.jpg"],
        },
        tmp_path,
        now=100.0,
        last_at=0.0,
    )
    assert res == [{"status": "refused", "reason": "private_ip_blocked"}]
