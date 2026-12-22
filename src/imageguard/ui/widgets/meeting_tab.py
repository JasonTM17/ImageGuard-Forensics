"""Local tab capture. One explicit browser share per desktop session."""

from __future__ import annotations

import io
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from imageguard.ui.widgets.meeting_tab_page import PAGE, SCRIPT


class TabReceiver(ThreadingHTTPServer):
    """Keep just the latest frame and never count a preview as a scan."""

    allow_reuse_address = False
    request_queue_size = 8

    def __init__(self):
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(8)
        self.ended = threading.Event()
        self.started = False
        self.key = secrets.token_urlsafe(32)
        self._frame = None
        self._received = 0.0
        self._consumed = False
        super().__init__(("127.0.0.1", 0), _Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}/#{self.key}"
        self._thread = threading.Thread(
            target=self.serve_forever, args=(0.05,), daemon=True
        )
        self._thread.start()

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        request.settimeout(5)
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def begin(self):
        with self._lock:
            if self.started or self.ended.is_set():
                return False
            self.started = True
            return True

    def receive(self, raw: bytes):
        try:
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                if not (64 <= image.width <= 1920 and 64 <= image.height <= 1080):
                    return False
                frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        except (Image.DecompressionBombError, OSError, ValueError, SyntaxError):
            return False
        with self._lock:
            if not self.started or self.ended.is_set():
                return False
            self._frame = frame
            self._received = time.monotonic()
            self._consumed = False
            return True

    def latest(self, *, preview=False):
        with self._lock:
            if self.ended.is_set() or time.monotonic() - self._received > 4:
                return None
            if not preview:
                if self._consumed:
                    return None
                self._consumed = True
            return self._frame

    def close(self):
        self.ended.set()
        self.shutdown()
        self.server_close()
        with self._lock:
            self._frame = None


class _Handler(BaseHTTPRequestHandler):
    server: TabReceiver

    def log_message(self, *_args):
        pass

    def _reply(self, code, body="", mime="text/plain"):
        content = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", (
            "default-src 'none'; script-src 'self'; connect-src 'self'; "
            "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        ))
        self.end_headers()
        if content:
            self.wfile.write(content)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self._reply(403)
        if self.path == "/":
            return self._reply(200, PAGE, "text/html")
        if self.path == "/tab.js":
            return self._reply(200, SCRIPT, "text/javascript")
        return self._reply(404)

    def do_POST(self):
        s = self.server
        if (self.headers.get("Host") != s.host
                or self.headers.get("Origin") != f"http://{s.host}"
                or not secrets.compare_digest(
                    self.headers.get("X-Session", "").encode(), s.key.encode()
                )):
            return self._reply(403)
        if s.ended.is_set():
            return self._reply(410)
        if self.path == "/start":
            return self._reply(204 if s.begin() else 409)
        if self.path == "/stop":
            s.ended.set()
            return self._reply(204)
        if not s.started:
            return self._reply(409)
        if self.path == "/watch":
            # Renew before an idle HTTP connection can time out on a long call.
            return self._reply(204 if s.ended.wait(20) else 202)
        if self.path != "/frame" or self.headers.get("Content-Type") != "image/png":
            return self._reply(400)
        length = self.headers.get("Content-Length", "")
        if (not length.isascii() or not length.isdecimal() or len(length) > 8
                or not 0 < int(length) <= 9_000_000):
            return self._reply(413)
        raw = self.rfile.read(int(length))
        return self._reply(204 if len(raw) == int(length) and s.receive(raw) else 400)
