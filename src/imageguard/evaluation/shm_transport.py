"""Zero-copy double-buffered SharedMemory transport for the live swap worker.

The parent owns a :class:`LiveSharedArena` segment with two identical slots
(``slot = seq & 1``) so frame ``t + 1`` never overwrites frame ``t`` while the
child still reads it.  Pixel/mesh payloads never travel through pickle: only a
compact fixed-size :class:`ShmHeader` (<= 256 bytes with the arena name) is
written over the existing Pipe. Each slot has a bounded side record for the
request pose, then the reply's motion reference, glasses and scalar metadata.

Public API (parent / child integration)
---------------------------------------
- :func:`make_arena_name` -> ``ig_live_{pid}_{gen}_{nonce}`` unique per session.
- :func:`shm_transport_enabled` -> environment gate (``IMAGEGUARD_LIVE_SHM=0``
  disables SHM so callers keep the compact pickled Pipe transport).
- :class:`LiveSharedArena`:
  - parent: ``LiveSharedArena.create(generation=..., input_shape=...)``,
    ``write_request(...) -> ShmHeader``, ``read_reply(header) -> SharedReply``;
  - child: ``LiveSharedArena.attach(name)``,
    ``with arena.borrow_request(header) as req: ...``,
    ``write_reply(request_header, crop=..., crop_mask=..., geom=..., aux=...)``.
- :func:`pack_header`, :func:`unpack_header`, :func:`pack_control`,
  :func:`unpack_control` for the compact Pipe control frame.
- ``arena.close()`` is idempotent, BufferError-safe, unlinks creator-owned
  segments on POSIX, and open arenas are also cleaned at interpreter exit.

Lifecycle rules (Python 3.13/3.14 Windows & POSIX)
--------------------------------------------------
Views built on ``shm.buf`` are created only inside the arena's own short-lived
helpers.  ``borrow_request`` yields a request context whose views are released
in ``__exit__`` (callers must not keep them).  ``read_reply`` returns owned
copies, so no exported ``memoryview``/``ndarray`` pointer ever survives to
``shm.close()`` and Python 3.14 cannot raise
``BufferError: cannot close exported pointers exist``.  ``close()`` still
defers/retries a failing close and never raises.  Child processes attach with
``track=False`` (when supported) so the POSIX resource tracker does not report
attached segments as leaked; if the child crashes or is terminated, its OS
handles are released and the parent's close/unlink reaps the segment.
"""

from __future__ import annotations

import atexit
import contextlib
import gc
import json
import math
import os
import re
import secrets
import struct
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any, ClassVar, Self

import numpy as np

PROTOCOL_VERSION = 1
SHM_CONTROL_LIMIT = 256

KIND_REQUEST = 0
KIND_REPLY = 1

FLAG_CROP_ONLY = 1 << 0
FLAG_HAS_MESH = 1 << 1
FLAG_HAS_DETECTION = 1 << 2
FLAG_HAS_GEOM = 1 << 3
FLAG_HAS_AUX = 1 << 4
FLAG_FIELDS = 1 << 5

SLOT_COUNT = 2
MAX_GEOM_ROWS = 478
MAX_GEOM_COLS = 3
MAX_CROP_SIDE = 256
AUX_BYTES = 512 * 1024
DEFAULT_INPUT_SHAPE = (512, 512, 3)

SHM_NAME_PREFIX = "ig_live_"
_NAME_RE = re.compile(r"^ig_live_[A-Za-z0-9_.-]{1,56}$")
_HEADER_MAGIC = b"IGSH"
_MANIFEST_MAGIC = b"IGAM"
_MANIFEST_VERSION = 2
_MANIFEST_STRUCT = struct.Struct("<4sBBH3II")
_MANIFEST_SIZE = 64

# Same serial request/reply, same slot. The worker finishes reading the pose
# before it writes the reply. Never deserialize executable objects from SHM.
_FIELDS_PREFIX = struct.Struct("<BQI")
_FIELDS_META_BYTES = 32 * 1024
_FIELDS_ARRAY_BYTES = 384 * 1024
_FIELD_DTYPES = {np.dtype(t).str: np.dtype(t) for t in (np.uint8, np.float16, np.float32, np.float64)}

# bbox/confidence are doubles and the five landmark points are float32 so a
# control frame stays compact (header = 172 bytes; with an ``ig_live_*`` name
# comfortably below the 256-byte control budget) while round-tripping exactly.
_HEADER_STRUCT = struct.Struct("<4sBBBBQ4I3I3I2I2II3IBBH5d10f")
_HEADER_SIZE = _HEADER_STRUCT.size

# dtype code tables for masks and auxiliary arrays (small fixed enums so the
# header stays compact; only item sizes <= 4 bytes are supported).
_DTYPE_TO_CODE: dict[np.dtype[Any], int] = {
    np.dtype(np.float32): 0,
    np.dtype(np.float16): 1,
    np.dtype(np.uint8): 2,
}
_CODE_TO_DTYPE: dict[int, np.dtype[Any]] = {
    0: np.dtype(np.float32),
    1: np.dtype(np.float16),
    2: np.dtype(np.uint8),
}

_AUX_KIND_UNKNOWN = 0
_AUX_KIND_FIT_OFFSETS = 1
_AUX_KIND_RIM = 2
_AUX_KIND_MOTION_REF = 3

_OPEN_ARENAS: weakref.WeakSet[LiveSharedArena] = weakref.WeakSet()
_ATEXIT_REGISTERED = False


def shm_transport_enabled() -> bool:
    """Whether the SharedMemory fast path is enabled (``IMAGEGUARD_LIVE_SHM``).

    Defaults to enabled; explicit ``0``/``false``/``no``/``off``/``disable``
    (or ``disabled``) forces the existing compact Pipe transport fallback.
    """
    raw = os.environ.get("IMAGEGUARD_LIVE_SHM", "").strip().lower()
    if not raw:
        return True
    return raw not in {"0", "false", "no", "off", "disable", "disabled"}


def make_arena_name(
    generation: int = 0,
    *,
    pid: int | None = None,
    nonce: str | None = None,
) -> str:
    """Return a unique SharedMemory name ``ig_live_{pid}_{gen}_{nonce}``."""
    owner_pid = int(os.getpid() if pid is None else pid)
    gen = max(0, int(generation))
    token = nonce if nonce is not None else secrets.token_hex(4)
    token = re.sub(r"[^0-9a-fA-F]", "", str(token))[:16] or "0"
    name = f"{SHM_NAME_PREFIX}{owner_pid}_{gen}_{token}"
    validate_arena_name(name)
    return name


def validate_arena_name(name: str) -> str:
    """Validate a live arena name; returns it unchanged or raises ValueError."""
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(f"Tên SharedMemory không hợp lệ: {name!r}")
    return name


@dataclass(frozen=True, slots=True)
class ShmHeader:
    """Fixed-slot control metadata shared through the Pipe (<= 256 bytes)."""

    kind: int = KIND_REQUEST
    slot: int = 0
    seq: int = 0
    flags: int = 0
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    in_shape: tuple[int, int, int] = (0, 0, 0)
    crop_shape: tuple[int, int, int] = (0, 0, 0)
    mask_shape: tuple[int, int] = (0, 0)
    mask_dtype: int = 0
    geom_shape: tuple[int, int] = (0, 0)
    aux_shape: tuple[int, int, int] = (0, 0, 0)
    aux_dtype: int = 0
    aux_kind: int = 0
    aux_ndim: int = 0
    detection: tuple[float, ...] | None = None

    @property
    def crop_only(self) -> bool:
        return bool(self.flags & FLAG_CROP_ONLY)

    @property
    def has_mesh(self) -> bool:
        return bool(self.flags & FLAG_HAS_MESH)

    @property
    def has_detection(self) -> bool:
        return bool(self.flags & FLAG_HAS_DETECTION)

    @property
    def has_geom(self) -> bool:
        return bool(self.flags & FLAG_HAS_GEOM)

    @property
    def has_aux(self) -> bool:
        return bool(self.flags & FLAG_HAS_AUX)


@dataclass(slots=True)
class SharedRequest:
    """Request payload borrowed from the arena while inside the context.

    ``release()`` clears every mapped array reference; callers must not keep
    the arrays after the ``borrow_request`` context exits.
    """

    roi: Any
    bounds: tuple[int, int, int, int]
    crop_only: bool
    mesh_landmarks: Any
    detection: tuple[tuple[float, float, float, float], float, np.ndarray] | None
    seq: int
    slot: int

    def release(self) -> None:
        self.roi = None
        self.mesh_landmarks = None


@dataclass(frozen=True, slots=True)
class SharedReply:
    """Copied-out reply payload owned by the caller (safe after close)."""

    crop: np.ndarray
    crop_mask: np.ndarray
    geom: np.ndarray | None
    aux: np.ndarray | None
    seq: int
    slot: int


def _validate_header(header: ShmHeader) -> None:
    if header.kind not in (KIND_REQUEST, KIND_REPLY):
        raise ValueError(f"ShmHeader kind không hợp lệ: {header.kind!r}")
    if header.slot not in (0, SLOT_COUNT - 1):
        raise ValueError(f"ShmHeader slot không hợp lệ: {header.slot!r}")
    if header.seq < 0:
        raise ValueError("ShmHeader seq phải >= 0")
    if header.slot != (header.seq & 1):
        raise ValueError("ShmHeader slot phải bằng seq & 1 (double-buffer)")
    if any(int(v) < 0 for v in header.bounds):
        raise ValueError("ShmHeader bounds không hợp lệ")
    if any(int(v) < 0 for v in (*header.in_shape, *header.crop_shape)):
        raise ValueError("ShmHeader shape không hợp lệ")
    if any(int(v) < 0 for v in (*header.mask_shape, *header.geom_shape, *header.aux_shape)):
        raise ValueError("ShmHeader shape không hợp lệ")
    if header.detection is not None and len(header.detection) != 15:
        raise ValueError("ShmHeader detection phải có đúng 15 số thực")


def pack_header(header: ShmHeader) -> bytes:
    """Serialize a header to its fixed 172-byte struct."""
    _validate_header(header)
    detection = header.detection if header.detection is not None else (0.0,) * 15
    if len(detection) != 15:
        raise ValueError("ShmHeader detection phải có đúng 15 số thực")
    x0, y0, bh, bw = (int(v) for v in header.bounds)
    values: list[Any] = [
        _HEADER_MAGIC,
        PROTOCOL_VERSION,
        int(header.kind),
        int(header.slot),
        int(header.flags),
        int(header.seq),
        x0,
        y0,
        bh,
        bw,
        *(int(v) for v in header.in_shape),
        *(int(v) for v in header.crop_shape),
        *(int(v) for v in header.mask_shape),
        *(int(v) for v in header.geom_shape),
        int(header.mask_dtype),
        *(int(v) for v in header.aux_shape),
        int(header.aux_dtype),
        int(header.aux_kind),
        int(header.aux_ndim),
        *(float(v) for v in detection),
    ]
    return _HEADER_STRUCT.pack(*values)


def unpack_header(data: bytes | bytearray | memoryview) -> ShmHeader:
    """Parse a fixed header from the first 172 bytes of ``data``."""
    raw = bytes(data)
    if len(raw) < _HEADER_SIZE:
        raise ValueError("Thiếu dữ liệu ShmHeader")
    (
        magic,
        version,
        kind,
        slot,
        flags,
        seq,
        x0,
        y0,
        bh,
        bw,
        ih,
        iw,
        ic,
        ch,
        cw,
        cc,
        mh,
        mw,
        gh,
        gw,
        mask_dtype,
        a0,
        a1,
        a2,
        aux_dtype,
        aux_kind,
        aux_ndim,
        *det,
    ) = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != _HEADER_MAGIC:
        raise ValueError("Sai magic ShmHeader")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"Phiên bản ShmHeader không hỗ trợ: {version}")
    header = ShmHeader(
        kind=int(kind),
        slot=int(slot),
        seq=int(seq),
        flags=int(flags),
        bounds=(int(x0), int(y0), int(bh), int(bw)),
        in_shape=(int(ih), int(iw), int(ic)),
        crop_shape=(int(ch), int(cw), int(cc)),
        mask_shape=(int(mh), int(mw)),
        mask_dtype=int(mask_dtype),
        geom_shape=(int(gh), int(gw)),
        aux_shape=(int(a0), int(a1), int(a2)),
        aux_dtype=int(aux_dtype),
        aux_kind=int(aux_kind),
        aux_ndim=int(aux_ndim),
        detection=tuple(float(v) for v in det) if flags & FLAG_HAS_DETECTION else None,
    )
    _validate_header(header)
    return header


def pack_control(header: ShmHeader, arena_name: str) -> bytes:
    """Pack header + arena name into a compact control frame (< 256 bytes)."""
    validate_arena_name(arena_name)
    control = pack_header(header) + arena_name.encode("ascii")
    if len(control) > SHM_CONTROL_LIMIT:
        raise ValueError(
            f"Control metadata {len(control)} bytes vượt giới hạn {SHM_CONTROL_LIMIT}"
        )
    return control


def unpack_control(data: bytes | bytearray | memoryview) -> tuple[ShmHeader, str]:
    """Parse the compact control frame produced by :func:`pack_control`."""
    raw = bytes(data)
    if len(raw) <= _HEADER_SIZE or len(raw) > SHM_CONTROL_LIMIT:
        raise ValueError("Kích thước control Shm không hợp lệ")
    header = unpack_header(raw[:_HEADER_SIZE])
    try:
        arena_name = raw[_HEADER_SIZE:].decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("Tên SharedMemory không phải ASCII") from exc
    validate_arena_name(arena_name)
    return header, arena_name


def is_shm_control(data: bytes) -> bool:
    """Raw arena control frames are distinct from legacy binary pickle frames."""
    return data.startswith(_HEADER_MAGIC)


def _json_field(value: Any, depth: int = 0) -> bool:
    """Use the pipe for metadata whose types or keys JSON would silently change."""
    if value is None or type(value) in (str, int, float, bool):
        return True
    if depth >= 12:
        return False
    if type(value) is list:
        return all(_json_field(item, depth + 1) for item in value)
    if type(value) is dict:
        return all(type(k) is str and _json_field(v, depth + 1) for k, v in value.items())
    return False


def _align8(value: int) -> int:
    return (int(value) + 7) & ~7


@dataclass(frozen=True, slots=True)
class _Layout:
    input_shape: tuple[int, int, int]
    max_geom_rows: int
    slot_size: int
    in_image_offset: int
    in_geom_offset: int
    out_crop_offset: int
    out_mask_offset: int
    out_geom_offset: int
    out_aux_offset: int
    fields_offset: int
    total_size: int

    def slot_base(self, slot: int) -> int:
        return _MANIFEST_SIZE + int(slot) * self.slot_size


def _build_layout(input_shape: tuple[int, int, int], max_geom_rows: int) -> _Layout:
    ih, iw, ic = (int(v) for v in input_shape)
    if ih <= 0 or iw <= 0 or ic != 3:
        raise ValueError(f"input_shape phải là (h, w, 3) dương, nhận {input_shape!r}")
    geom_rows = int(max_geom_rows)
    if geom_rows <= 0 or geom_rows > MAX_GEOM_ROWS:
        raise ValueError(f"max_geom_rows phải trong 1..{MAX_GEOM_ROWS}")
    in_image_bytes = ih * iw * ic
    in_geom_bytes = geom_rows * MAX_GEOM_COLS * 4
    out_crop_bytes = MAX_CROP_SIDE * MAX_CROP_SIDE * 3
    out_mask_bytes = MAX_CROP_SIDE * MAX_CROP_SIDE * 4
    out_geom_bytes = geom_rows * MAX_GEOM_COLS * 4
    out_aux_bytes = AUX_BYTES

    offset = 0
    in_image_offset = offset
    offset = _align8(offset + in_image_bytes)
    in_geom_offset = offset
    offset = _align8(offset + in_geom_bytes)
    out_crop_offset = offset
    offset = _align8(offset + out_crop_bytes)
    out_mask_offset = offset
    offset = _align8(offset + out_mask_bytes)
    out_geom_offset = offset
    offset = _align8(offset + out_geom_bytes)
    out_aux_offset = offset
    offset = _align8(offset + out_aux_bytes)
    fields_offset = offset
    offset += _FIELDS_META_BYTES + _FIELDS_ARRAY_BYTES
    return _Layout(
        input_shape=(ih, iw, ic),
        max_geom_rows=geom_rows,
        slot_size=offset,
        in_image_offset=in_image_offset,
        in_geom_offset=in_geom_offset,
        out_crop_offset=out_crop_offset,
        out_mask_offset=out_mask_offset,
        out_geom_offset=out_geom_offset,
        out_aux_offset=out_aux_offset,
        fields_offset=fields_offset,
        total_size=_MANIFEST_SIZE + SLOT_COUNT * offset,
    )


def _register_open_arena(arena: LiveSharedArena) -> None:
    global _ATEXIT_REGISTERED
    _OPEN_ARENAS.add(arena)
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_open_arenas)
        _ATEXIT_REGISTERED = True


def _cleanup_open_arenas() -> None:
    for arena in list(_OPEN_ARENAS):
        with contextlib.suppress(Exception):
            arena.close()


class LiveSharedArena:
    """Double-buffered SharedMemory arena (two slots, ``slot = seq & 1``)."""

    slot_count: ClassVar[int] = SLOT_COUNT

    def __init__(
        self,
        shm: shared_memory.SharedMemory,
        layout: _Layout,
        *,
        creator: bool,
    ) -> None:
        self._shm: shared_memory.SharedMemory | None = shm
        self._layout = layout
        self._creator = bool(creator)
        self._name = str(shm.name)
        self._size = int(shm.size)
        self._closed = False
        self._seq = 0
        _register_open_arena(self)

    @classmethod
    def create(
        cls,
        *,
        generation: int = 0,
        input_shape: tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
        name: str | None = None,
        max_geom_rows: int = MAX_GEOM_ROWS,
    ) -> LiveSharedArena:
        """Create a new parent-owned arena; raises on OS refusal (caller falls back)."""
        shape = tuple(int(v) for v in input_shape)
        if len(shape) != 3:
            raise ValueError("input_shape phải có 3 chiều")
        shape_t = (shape[0], shape[1], shape[2])
        arena_name = make_arena_name(generation) if name is None else validate_arena_name(name)
        layout = _build_layout(shape_t, max_geom_rows)
        shm: shared_memory.SharedMemory | None = None
        try:
            try:
                shm = shared_memory.SharedMemory(
                    name=arena_name, create=True, size=layout.total_size, track=True
                )
            except TypeError:  # pragma: no cover - Python < 3.13 compat
                shm = shared_memory.SharedMemory(
                    name=arena_name, create=True, size=layout.total_size
                )
            manifest = _MANIFEST_STRUCT.pack(
                _MANIFEST_MAGIC,
                _MANIFEST_VERSION,
                0,
                0,
                shape_t[0],
                shape_t[1],
                shape_t[2],
                int(max_geom_rows),
            )
            mv = shm.buf[: _MANIFEST_SIZE]
            try:
                mv[:] = manifest + bytes(_MANIFEST_SIZE - len(manifest))
            finally:
                mv.release()
            return cls(shm, layout, creator=True)
        except BaseException:
            if shm is not None:
                with contextlib.suppress(Exception):
                    shm.close()
                with contextlib.suppress(Exception):
                    shm.unlink()
            raise

    @classmethod
    def attach(cls, name: str) -> LiveSharedArena:
        """Attach to an existing arena created by the parent process."""
        arena_name = validate_arena_name(name)
        shm: shared_memory.SharedMemory | None = None
        try:
            try:
                shm = shared_memory.SharedMemory(
                    name=arena_name, create=False, size=0, track=False
                )
            except TypeError:  # pragma: no cover - Python < 3.13 compat
                shm = shared_memory.SharedMemory(name=arena_name, create=False, size=0)
            mv = shm.buf[: _MANIFEST_SIZE]
            try:
                raw = bytes(mv[:_MANIFEST_STRUCT.size])
            finally:
                mv.release()
            magic, version, _reserved, _flags, ih, iw, ic, max_geom_rows = (
                _MANIFEST_STRUCT.unpack(raw)
            )
            if magic != _MANIFEST_MAGIC or version != _MANIFEST_VERSION:
                raise ValueError("Manifest SharedMemory không hợp lệ")
            if ic != 3 or ih <= 0 or iw <= 0 or max_geom_rows <= 0:
                raise ValueError("Manifest SharedMemory bị hỏng")
            layout = _build_layout((int(ih), int(iw), int(ic)), int(max_geom_rows))
            if int(shm.size) < layout.total_size:
                raise ValueError("SharedMemory nhỏ hơn layout mong đợi")
            return cls(shm, layout, creator=False)
        except BaseException:
            if shm is not None:
                with contextlib.suppress(Exception):
                    shm.close()
            raise

    @property
    def name(self) -> str:
        return self._name

    @property
    def size(self) -> int:
        return self._size

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def current_seq(self) -> int:
        """Next sequence number that :meth:`write_request` will issue."""
        return self._seq

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return self._layout.input_shape

    def _require_open(self) -> shared_memory.SharedMemory:
        if self._closed or self._shm is None:
            raise RuntimeError("SharedMemory arena đã đóng.")
        return self._shm

    def _write_region(
        self,
        offset: int,
        shape: tuple[int, ...],
        dtype: np.dtype[Any] | type[Any],
        source: np.ndarray,
    ) -> None:
        shm = self._require_open()
        view = np.ndarray(shape=shape, dtype=dtype, buffer=shm.buf, offset=offset)
        try:
            np.copyto(view, source, casting="no")
        finally:
            del view

    def _read_region_copy(
        self,
        offset: int,
        shape: tuple[int, ...],
        dtype: np.dtype[Any] | type[Any],
    ) -> np.ndarray:
        shm = self._require_open()
        view = np.ndarray(shape=shape, dtype=dtype, buffer=shm.buf, offset=offset)
        try:
            return np.array(view, copy=True)
        finally:
            del view

    def write_fields(self, header: ShmHeader, fields: dict[str, Any]) -> None:
        """Copy named numeric arrays once and describe them with bounded JSON."""
        _validate_header(header)
        shm = self._require_open()
        start = self._layout.slot_base(header.slot) + self._layout.fields_offset
        _FIELDS_PREFIX.pack_into(shm.buf, start, 0, 0, 0)
        scalars: dict[str, Any] = {}
        arrays = {}
        used = 0
        for key, value in fields.items():
            if type(key) is not str:
                raise TypeError("Invalid field name")
            if not isinstance(value, np.ndarray):
                if not _json_field(value):
                    raise TypeError("Unsupported shared field")
                scalars[key] = value
                continue
            if (value.dtype.str not in _FIELD_DTYPES or not 1 <= value.ndim <= 3
                    or not value.size or used + value.nbytes > _FIELDS_ARRAY_BYTES):
                raise ValueError("Invalid shared array")
            arrays[key] = (value.dtype.str, value.shape)
            self._write_region(start + _FIELDS_META_BYTES + used, value.shape, value.dtype, value)
            used = _align8(used + value.nbytes)
        encoded = json.dumps((scalars, arrays), allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _FIELDS_META_BYTES - _FIELDS_PREFIX.size:
            raise ValueError("Shared metadata exceeds slot capacity")
        pos = start + _FIELDS_PREFIX.size
        shm.buf[pos:pos + len(encoded)] = encoded
        _FIELDS_PREFIX.pack_into(shm.buf, start, header.kind, header.seq, len(encoded))

    def read_fields(self, header: ShmHeader) -> dict[str, Any]:
        """Return detached values, enforcing the current slot and array extent."""
        _validate_header(header)
        shm = self._require_open()
        start = self._layout.slot_base(header.slot) + self._layout.fields_offset
        kind, seq, length = _FIELDS_PREFIX.unpack_from(shm.buf, start)
        if (kind != header.kind or seq != header.seq
                or not 0 < length <= _FIELDS_META_BYTES - _FIELDS_PREFIX.size):
            raise ValueError("Stale or invalid shared metadata")
        pos = start + _FIELDS_PREFIX.size
        result, arrays = json.loads(bytes(shm.buf[pos:pos + length]))
        if not isinstance(result, dict) or not isinstance(arrays, dict):
            raise TypeError("Invalid shared metadata")
        used = 0
        for key, (code, dims) in arrays.items():
            dtype = _FIELD_DTYPES.get(code)
            if (key in result or dtype is None or not isinstance(dims, list) or not 1 <= len(dims) <= 3
                    or not all(type(d) is int and d > 0 for d in dims)):
                raise ValueError("Invalid shared array descriptor")
            size = math.prod(dims) * dtype.itemsize
            if used + size > _FIELDS_ARRAY_BYTES:
                raise ValueError("Shared array exceeds slot capacity")
            result[key] = self._read_region_copy(start + _FIELDS_META_BYTES + used, tuple(dims), dtype)
            used = _align8(used + size)
        return result

    def write_request(
        self,
        roi: np.ndarray,
        bounds: tuple[int, int, int, int],
        *,
        mesh_landmarks: np.ndarray | None = None,
        crop_only: bool = True,
        detection: Any = None,
    ) -> ShmHeader:
        """Write a frame ROI (+ optional mesh/detection) into slot ``seq & 1``.

        Raises ``ValueError`` when a payload does not fit or is unsupported; the
        caller should then fall back to the compact pickled Pipe transport for
        this request without disturbing previous valid slots.
        """
        layout = self._layout
        self._require_open()
        roi_arr = np.asarray(roi)
        if (
            roi_arr.ndim != 3
            or roi_arr.shape[2] != 3
            or roi_arr.dtype != np.uint8
            or roi_arr.size == 0
        ):
            raise ValueError("ROI phải là mảng uint8 HxWx3 không rỗng")
        rh, rw = int(roi_arr.shape[0]), int(roi_arr.shape[1])
        max_h, max_w = layout.input_shape[0], layout.input_shape[1]
        if rh > max_h or rw > max_w:
            raise ValueError("ROI vượt dung lượng arena")
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
            raise ValueError("bounds phải có 4 giá trị (x0, y0, h, w)")
        x0, y0, bh, bw = (int(v) for v in bounds)
        if x0 < 0 or y0 < 0 or bh <= 0 or bw <= 0:
            raise ValueError("bounds không hợp lệ")

        mesh_arr: np.ndarray | None = None
        geom_shape = (0, 0)
        if mesh_landmarks is not None:
            mesh_arr = np.asarray(mesh_landmarks)
            if (
                mesh_arr.ndim != 2
                or mesh_arr.shape[1] not in (2, MAX_GEOM_COLS)
                or mesh_arr.shape[0] <= 0
                or mesh_arr.shape[0] > layout.max_geom_rows
                or mesh_arr.dtype != np.float32
                or not np.isfinite(mesh_arr).all()
            ):
                raise ValueError("mesh_landmarks không tương thích SharedMemory")
            geom_shape = (int(mesh_arr.shape[0]), int(mesh_arr.shape[1]))
            mesh_arr = np.ascontiguousarray(mesh_arr, dtype=np.float32)

        detection_values: tuple[float, ...] | None = None
        if detection is not None:
            try:
                bbox, conf, raw_pts = detection
                bbox_t = tuple(float(v) for v in bbox)
                pts = np.asarray(raw_pts, dtype=np.float32).reshape(5, 2)
            except (TypeError, ValueError) as exc:
                raise ValueError("detection không hợp lệ cho SharedMemory") from exc
            if len(bbox_t) != 4:
                raise ValueError("bbox phải có 4 giá trị")
            vals = (
                *bbox_t,
                float(conf),
                *(float(v) for v in pts.ravel()),
            )
            if len(vals) != 15 or not all(map(math.isfinite, vals)):
                raise ValueError("detection chứa giá trị không hợp lệ")
            detection_values = vals

        seq = self._seq
        slot = seq & 1
        flags = 0
        if crop_only:
            flags |= FLAG_CROP_ONLY
        if mesh_arr is not None:
            flags |= FLAG_HAS_MESH
        if detection_values is not None:
            flags |= FLAG_HAS_DETECTION
        header = ShmHeader(
            kind=KIND_REQUEST,
            slot=slot,
            seq=seq,
            flags=flags,
            bounds=(x0, y0, bh, bw),
            in_shape=(rh, rw, 3),
            geom_shape=geom_shape,
            detection=detection_values,
        )
        base = layout.slot_base(slot)
        _FIELDS_PREFIX.pack_into(self._require_open().buf, base + layout.fields_offset, 0, 0, 0)
        self._write_region(
            base + layout.in_image_offset, (rh, rw, 3), np.uint8, roi_arr
        )
        if mesh_arr is not None:
            self._write_region(
                base + layout.in_geom_offset, geom_shape, np.float32, mesh_arr
            )
        self._seq = seq + 1
        return header

    def _map_request(self, header: ShmHeader) -> SharedRequest:
        layout = self._layout
        shm = self._require_open()
        _validate_header(header)
        if header.kind != KIND_REQUEST:
            raise ValueError("Header không phải request")
        ih, iw, ic = header.in_shape
        if ic != 3 or ih <= 0 or iw <= 0:
            raise ValueError("in_shape không hợp lệ")
        if ih > layout.input_shape[0] or iw > layout.input_shape[1]:
            raise ValueError("in_shape vượt dung lượng arena")
        base = layout.slot_base(header.slot)
        roi: np.ndarray | None = None
        mesh: np.ndarray | None = None
        try:
            roi = np.ndarray(
                shape=(ih, iw, 3),
                dtype=np.uint8,
                buffer=shm.buf,
                offset=base + layout.in_image_offset,
            )
            if header.has_mesh:
                gh, gw = header.geom_shape
                if gh <= 0 or gw not in (2, MAX_GEOM_COLS) or gh > layout.max_geom_rows:
                    raise ValueError("geom_shape không hợp lệ")
                mesh = np.ndarray(
                    shape=(gh, gw),
                    dtype=np.float32,
                    buffer=shm.buf,
                    offset=base + layout.in_geom_offset,
                )
            detection = _decode_detection(header.detection) if header.has_detection else None
            return SharedRequest(
                roi=roi,
                bounds=header.bounds,
                crop_only=header.crop_only,
                mesh_landmarks=mesh,
                detection=detection,
                seq=header.seq,
                slot=header.slot,
            )
        except BaseException:
            roi = None
            mesh = None
            raise

    @contextmanager
    def borrow_request(self, header: ShmHeader) -> Iterator[SharedRequest]:
        """Yield mapped request views; all exported views are released on exit."""
        request = self._map_request(header)
        try:
            yield request
        finally:
            request.release()
            del request

    def write_reply(
        self,
        request_header: ShmHeader,
        *,
        crop: np.ndarray,
        crop_mask: np.ndarray,
        geom: np.ndarray | None = None,
        aux: np.ndarray | None = None,
        aux_kind: int = _AUX_KIND_UNKNOWN,
    ) -> ShmHeader:
        """Write child reply arrays into the request's slot and return its header."""
        layout = self._layout
        self._require_open()
        _validate_header(request_header)
        if request_header.kind != KIND_REQUEST:
            raise ValueError("write_reply cần request header")
        crop_arr = np.asarray(crop)
        if (
            crop_arr.ndim != 3
            or crop_arr.shape[2] != 3
            or crop_arr.dtype != np.uint8
            or crop_arr.size == 0
        ):
            raise ValueError("crop phải là mảng uint8 HxWx3 không rỗng")
        ch, cw = int(crop_arr.shape[0]), int(crop_arr.shape[1])
        if ch > MAX_CROP_SIDE or cw > MAX_CROP_SIDE:
            raise ValueError("crop vượt dung lượng arena")
        mask_arr = np.asarray(crop_mask)
        if mask_arr.ndim != 2 or mask_arr.shape != (ch, cw):
            raise ValueError("crop_mask phải cùng HxW với crop")
        mask_code = _DTYPE_TO_CODE.get(mask_arr.dtype)
        if mask_code is None:
            raise ValueError(f"crop_mask dtype không hỗ trợ: {mask_arr.dtype}")
        if mask_arr.nbytes > MAX_CROP_SIDE * MAX_CROP_SIDE * 4:
            raise ValueError("crop_mask vượt dung lượng arena")
        mask_arr = np.ascontiguousarray(mask_arr)

        geom_arr: np.ndarray | None = None
        geom_shape = (0, 0)
        if geom is not None:
            geom_arr = np.asarray(geom)
            if (
                geom_arr.ndim != 2
                or geom_arr.shape[0] <= 0
                or geom_arr.shape[1] not in (2, MAX_GEOM_COLS)
                or geom_arr.shape[0] > layout.max_geom_rows
                or geom_arr.dtype != np.float32
            ):
                raise ValueError("geom không tương thích SharedMemory")
            geom_shape = (int(geom_arr.shape[0]), int(geom_arr.shape[1]))
            geom_arr = np.ascontiguousarray(geom_arr, dtype=np.float32)

        aux_arr: np.ndarray | None = None
        aux_shape = (0, 0, 0)
        aux_dtype_code = 0
        aux_ndim = 0
        if aux is not None:
            aux_arr = np.asarray(aux)
            if aux_arr.ndim < 1 or aux_arr.ndim > 3 or aux_arr.size == 0:
                raise ValueError("aux phải là mảng 1..3 chiều không rỗng")
            aux_dtype_code = _DTYPE_TO_CODE.get(aux_arr.dtype, -1)
            if aux_dtype_code < 0:
                raise ValueError(f"aux dtype không hỗ trợ: {aux_arr.dtype}")
            if aux_arr.nbytes > AUX_BYTES:
                raise ValueError("aux vượt dung lượng arena")
            aux_shape = tuple(int(v) for v in aux_arr.shape) + (0,) * (3 - aux_arr.ndim)
            aux_shape = (aux_shape[0], aux_shape[1], aux_shape[2])
            aux_ndim = int(aux_arr.ndim)
            aux_arr = np.ascontiguousarray(aux_arr)

        seq = request_header.seq
        slot = request_header.slot
        flags = 0
        if geom_arr is not None:
            flags |= FLAG_HAS_GEOM
        if aux_arr is not None:
            flags |= FLAG_HAS_AUX
        header = ShmHeader(
            kind=KIND_REPLY,
            slot=slot,
            seq=seq,
            flags=flags,
            bounds=request_header.bounds,
            in_shape=request_header.in_shape,
            crop_shape=(ch, cw, 3),
            mask_shape=(ch, cw),
            mask_dtype=mask_code,
            geom_shape=geom_shape,
            aux_shape=aux_shape,
            aux_dtype=aux_dtype_code,
            aux_kind=int(aux_kind),
            aux_ndim=aux_ndim,
            detection=None,
        )
        base = layout.slot_base(slot)
        _FIELDS_PREFIX.pack_into(self._require_open().buf, base + layout.fields_offset, 0, 0, 0)
        self._write_region(
            base + layout.out_crop_offset, (ch, cw, 3), np.uint8, crop_arr
        )
        self._write_region(
            base + layout.out_mask_offset, (ch, cw), mask_arr.dtype, mask_arr
        )
        if geom_arr is not None:
            self._write_region(
                base + layout.out_geom_offset, geom_shape, np.float32, geom_arr
            )
        if aux_arr is not None:
            self._write_region(
                base + layout.out_aux_offset, aux_arr.shape, aux_arr.dtype, aux_arr
            )
        return header

    def read_reply(self, header: ShmHeader) -> SharedReply:
        """Copy reply arrays out of the arena into caller-owned numpy arrays."""
        layout = self._layout
        self._require_open()
        _validate_header(header)
        if header.kind != KIND_REPLY:
            raise ValueError("Header không phải reply")
        ch, cw, cc = header.crop_shape
        if cc != 3 or ch <= 0 or cw <= 0 or ch > MAX_CROP_SIDE or cw > MAX_CROP_SIDE:
            raise ValueError("crop_shape không hợp lệ")
        mh, mw = header.mask_shape
        if (mh, mw) != (ch, cw):
            raise ValueError("mask_shape không khớp crop_shape")
        mask_dtype = _CODE_TO_DTYPE.get(header.mask_dtype)
        if mask_dtype is None:
            raise ValueError("mask dtype không hợp lệ")
        base = layout.slot_base(header.slot)
        crop = self._read_region_copy(
            base + layout.out_crop_offset, (ch, cw, 3), np.uint8
        )
        mask = self._read_region_copy(
            base + layout.out_mask_offset, (mh, mw), mask_dtype
        )
        geom: np.ndarray | None = None
        if header.has_geom:
            gh, gw = header.geom_shape
            if gh <= 0 or gw not in (2, MAX_GEOM_COLS) or gh > layout.max_geom_rows:
                raise ValueError("geom_shape không hợp lệ")
            geom = self._read_region_copy(
                base + layout.out_geom_offset, (gh, gw), np.float32
            )
        aux: np.ndarray | None = None
        if header.has_aux:
            aux_dtype = _CODE_TO_DTYPE.get(header.aux_dtype)
            if aux_dtype is None or not 1 <= header.aux_ndim <= 3:
                raise ValueError("aux dtype/shape không hợp lệ")
            shape = tuple(int(v) for v in header.aux_shape[: header.aux_ndim])
            if any(v <= 0 for v in shape) or math.prod(shape) * aux_dtype.itemsize > AUX_BYTES:
                raise ValueError("aux_shape không hợp lệ")
            aux = self._read_region_copy(
                base + layout.out_aux_offset, shape, aux_dtype
            )
        return SharedReply(
            crop=crop,
            crop_mask=mask,
            geom=geom,
            aux=aux,
            seq=header.seq,
            slot=header.slot,
        )

    def close(self) -> None:
        """Close (and unlink if creator) idempotently; never raises BufferError."""
        if self._closed and self._shm is None:
            return
        self._closed = True
        shm = self._shm
        if shm is None:
            return
        closed = False
        for _ in range(3):
            try:
                shm.close()
                closed = True
                break
            except BufferError:
                gc.collect()
            except OSError:
                closed = True
                break
        if closed:
            self._shm = None
        if self._creator:
            with contextlib.suppress(FileNotFoundError, OSError):
                shm.unlink()
        if not closed:
            # Keep reference so __del__/atexit can retry after external views die.
            self._shm = shm

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def _decode_detection(
    values: tuple[float, ...] | None,
) -> tuple[tuple[float, float, float, float], float, np.ndarray] | None:
    if values is None or len(values) != 15:
        return None
    bbox = (float(values[0]), float(values[1]), float(values[2]), float(values[3]))
    conf = float(values[4])
    pts = np.asarray(values[5:15], dtype=np.float32).reshape(5, 2)
    return bbox, conf, pts


__all__ = [
    "AUX_BYTES",
    "DEFAULT_INPUT_SHAPE",
    "FLAG_CROP_ONLY",
    "FLAG_FIELDS",
    "FLAG_HAS_AUX",
    "FLAG_HAS_DETECTION",
    "FLAG_HAS_GEOM",
    "FLAG_HAS_MESH",
    "KIND_REPLY",
    "KIND_REQUEST",
    "MAX_CROP_SIDE",
    "MAX_GEOM_COLS",
    "MAX_GEOM_ROWS",
    "PROTOCOL_VERSION",
    "SHM_CONTROL_LIMIT",
    "SHM_NAME_PREFIX",
    "SLOT_COUNT",
    "LiveSharedArena",
    "SharedReply",
    "SharedRequest",
    "ShmHeader",
    "is_shm_control",
    "make_arena_name",
    "pack_control",
    "pack_header",
    "shm_transport_enabled",
    "unpack_control",
    "unpack_header",
    "validate_arena_name",
]
