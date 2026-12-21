"""Offline soak/replay harness for the real live v2 3D face-swap pipeline.

Replays a recorded clip through the same real components used by the v2 live
path (``Unified3DTracker(use_insightface=True, hybrid_dense=True)`` +
``LiveSwapProcess`` with HyperSwap + ``FaceTrackerCompositor`` +
``render_metric_frame``) without OBS Virtual Camera or a meeting client.
This is an offline clip replay, not a live OBS/Meet soak.
For constant-rate clips with known FPS, tracking follows the video timeline.
Elapsed time, throughput and the optional pacing limit use the host clock.

Usage:
    .\\.venv\\Scripts\\python.exe -B scripts\\soak_live_3d_replay.py \\
        --seconds 60 --output C:\\path\\outside\\repo\\soak.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CLIP_REL = (
    "data/live_benchmark/model-dispatch/capture-clock/motion-control/glasses/source.mkv"
)
DEFAULT_DONOR_REL = "data/demo_output/sources/web_portrait_vn_01.png"
SCHEMA_VERSION = "soak-live-3d-replay/v1"
PROVIDER_ENV = "IMAGEGUARD_SWAP_PROVIDER"
VALID_PROVIDERS = frozenset(
    {"auto", "cpu", "cuda", "dml", "directml", "tensorrt", "trt", "coreml"}
)
_PROTECTED_PATH_PARTS = frozenset(
    {".git", ".ssh", ".aws", ".gnupg", ".gitconfig", ".npmrc", ".netrc"}
)
_PROTECTED_FILENAMES = frozenset({"id_rsa", "id_ed25519", ".htpasswd"})
_PROTECTED_SUFFIXES = (".pem", ".key")
_CAP_PROP_POS_FRAMES = 1
_MAX_CONSECUTIVE_ERRORS = 5


class SoakError(Exception):
    """Base error for the soak harness."""


class SoakConfigError(SoakError):
    """Invalid CLI arguments, inputs, or output path (exit code 2)."""


class OutputPathError(SoakConfigError):
    """Refused output path or failed atomic JSON write."""


class ReplaySetupError(SoakError):
    """Real pipeline components could not be constructed."""


@dataclass(frozen=True)
class ReplayConfig:
    clip: Path
    donor: Path
    seconds: float = 60.0
    max_frames: int | None = None
    provider: str = "auto"
    model: str = "hyperswap"
    output: Path | None = None
    fps: float | None = None
    start_frame: int = 0


@dataclass
class ReplayComponents:
    """Pipeline handles used by :func:`run_replay`.

    Tests can inject tiny fakes for every field. ``render_frame`` defaults to
    the real ``render_metric_frame`` when omitted.
    """

    capture: Any
    tracker: Any
    process: Any
    compositor: Any
    foreground: Any = None
    render_frame: Callable[..., Any] | None = None
    providers: dict[str, Any] | None = None
    clip_info: dict[str, Any] | None = None


def _display_path(path: Path) -> str:
    """Repo-relative label when possible; never leak absolute host paths."""
    try:
        resolved = Path(path).resolve()
    except (OSError, ValueError):
        return Path(path).name
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _resolve_input(raw: str | Path | None, default_rel: str, repo_root: Path) -> Path:
    if raw is None:
        return (Path(repo_root) / default_rel).resolve()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def validate_output_path(
    output_path: str | Path,
    *,
    protected_paths: Iterable[str | Path] = (),
) -> Path:
    raw = str(output_path).strip()
    if not raw:
        raise OutputPathError("output path is empty")
    if raw.endswith(("/", "\\")):
        raise OutputPathError(
            f"output must be a JSON file path, not a directory: {raw}"
        )
    try:
        resolved = Path(raw).expanduser().resolve()
    except (OSError, ValueError) as exc:
        raise OutputPathError(f"invalid output path: {exc}") from exc
    if resolved == resolved.parent:
        raise OutputPathError(f"refusing to write output to a filesystem root: {raw}")
    for part in resolved.parts:
        lowered = part.lower()
        if (
            lowered.startswith(".env")
            or lowered in _PROTECTED_PATH_PARTS
            or lowered in _PROTECTED_FILENAMES
            or lowered.endswith(_PROTECTED_SUFFIXES)
        ):
            raise OutputPathError(f"refusing sensitive output path: {raw}")
    if resolved.suffix.lower() != ".json":
        raise OutputPathError(f"output must use a .json suffix: {raw}")
    if resolved.exists() and not resolved.is_file():
        raise OutputPathError(f"output path is not a regular file: {raw}")
    for protected in protected_paths:
        try:
            protected_resolved = Path(protected).expanduser().resolve()
        except (OSError, ValueError):
            continue
        if resolved == protected_resolved:
            raise OutputPathError(
                f"output path must not overwrite an input file: {raw}"
            )
    return resolved


def write_report_json(
    report: Mapping[str, Any],
    output_path: str | Path,
    *,
    protected_paths: Iterable[str | Path] = (),
) -> Path:
    target = validate_output_path(output_path, protected_paths=protected_paths)
    try:
        payload = (
            json.dumps(
                report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        raise OutputPathError(f"cannot serialize output JSON: {exc}") from exc
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputPathError(f"cannot create output directory: {exc}") from exc
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    except OSError as exc:
        raise OutputPathError(f"cannot write output JSON: {exc}") from exc
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip",
        default=None,
        help=(f"Recorded clip to replay (default: repo-relative {DEFAULT_CLIP_REL})"),
    )
    parser.add_argument(
        "--donor",
        default=None,
        help=(f"Donor image (default: repo-relative {DEFAULT_DONOR_REL})"),
    )
    parser.add_argument(
        "--seconds", type=float, default=60.0, help="Replay duration (> 0)"
    )
    parser.add_argument(
        "--max-frames", type=int, default=None, help="Stop after N frames"
    )
    parser.add_argument(
        "--provider",
        default=None,
        help=(f"Swap/tracker execution provider (default: ${PROVIDER_ENV} or auto)"),
    )
    parser.add_argument("--model", default="hyperswap")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    parser.add_argument("--fps", type=float, default=None, help="Optional pacing limit")
    parser.add_argument("--start-frame", type=int, default=0)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def validate_config(
    args: argparse.Namespace,
    *,
    repo_root: Path = REPO_ROOT,
    env: Mapping[str, str] | None = None,
) -> ReplayConfig:
    environ = os.environ if env is None else env
    try:
        seconds = float(args.seconds)
    except (TypeError, ValueError) as exc:
        raise SoakConfigError("--seconds must be a finite number > 0") from exc
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise SoakConfigError("--seconds must be a finite number > 0")

    max_frames = args.max_frames
    if max_frames is not None and (
        isinstance(max_frames, bool)
        or not isinstance(max_frames, int)
        or max_frames < 1
    ):
        raise SoakConfigError("--max-frames must be an integer >= 1")

    fps = args.fps
    if fps is not None:
        try:
            fps = float(fps)
        except (TypeError, ValueError) as exc:
            raise SoakConfigError("--fps must be a finite number > 0") from exc
        if not math.isfinite(fps) or fps <= 0.0:
            raise SoakConfigError("--fps must be a finite number > 0")

    start_frame = args.start_frame
    if (
        isinstance(start_frame, bool)
        or not isinstance(start_frame, int)
        or start_frame < 0
    ):
        raise SoakConfigError("--start-frame must be an integer >= 0")

    model = str(args.model).strip()
    if not model:
        raise SoakConfigError("--model must not be empty")

    raw_provider = args.provider
    if raw_provider is None or not str(raw_provider).strip():
        raw_provider = str(environ.get(PROVIDER_ENV, "") or "").strip() or "auto"
    provider = str(raw_provider).strip().lower()
    if provider not in VALID_PROVIDERS:
        raise SoakConfigError(
            f"--provider must be one of {sorted(VALID_PROVIDERS)}, got {provider!r}"
        )

    clip = _resolve_input(getattr(args, "clip", None), DEFAULT_CLIP_REL, repo_root)
    donor = _resolve_input(getattr(args, "donor", None), DEFAULT_DONOR_REL, repo_root)
    if not clip.is_file():
        raise SoakConfigError(f"clip not found or not a file: {_display_path(clip)}")
    if not donor.is_file():
        raise SoakConfigError(f"donor not found or not a file: {_display_path(donor)}")

    output: Path | None = None
    if args.output is not None:
        output = validate_output_path(args.output, protected_paths=[clip, donor])

    return ReplayConfig(
        clip=clip,
        donor=donor,
        seconds=seconds,
        max_frames=max_frames,
        provider=provider,
        model=model,
        output=output,
        fps=fps,
        start_frame=start_frame,
    )


@contextlib.contextmanager
def _swap_provider_environment(provider: str):
    previous = os.environ.get(PROVIDER_ENV)
    os.environ[PROVIDER_ENV] = provider
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(PROVIDER_ENV, None)
        else:
            os.environ[PROVIDER_ENV] = previous


def _rss_via_psutil() -> tuple[int, str] | None:
    try:
        import psutil
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None
    try:
        return int(psutil.Process().memory_info().rss), "psutil"
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None


def _rss_via_win32() -> tuple[int, str] | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        )
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        if ok:
            return int(counters.WorkingSetSize), "win32_psapi"
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None
    return None


def _rss_via_procfs() -> tuple[int, str] | None:
    try:
        text = Path("/proc/self/status").read_text(encoding="ascii", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) * 1024, "procfs"
                except ValueError:
                    return None
    return None


def _rss_via_resource() -> tuple[int, str] | None:
    try:
        import resource

        usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        scale = 1 if sys.platform == "darwin" else 1024
        return usage * scale, "resource_maxrss"
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None


def _default_rss_reader() -> tuple[int | None, str]:
    for probe in (_rss_via_psutil, _rss_via_win32, _rss_via_procfs, _rss_via_resource):
        result = probe()
        if result is not None:
            return result
    return None, "unavailable"


def _read_rss(
    reader: Callable[[], float | int | None] | None,
) -> tuple[float | None, str]:
    if reader is None:
        value, source = _default_rss_reader()
        return (float(value) if value is not None else None), source
    try:
        value = reader()
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None, "injected_error"
    if value is None:
        return None, "unavailable"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "injected_error"
    if not math.isfinite(number) or number < 0.0:
        return None, "injected_error"
    return number, "injected"


def _to_mb(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value / (1024.0 * 1024.0), 3)


def _parse_nvidia_smi(text: str) -> dict[str, float] | None:
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            used = float(parts[0])
            total = float(parts[1])
        except ValueError:
            continue
        if (
            not (math.isfinite(used) and math.isfinite(total))
            or used < 0.0
            or total <= 0.0
        ):
            continue
        return {"used_mb": round(used, 1), "total_mb": round(total, 1)}
    return None


def _default_vram_reader() -> dict[str, float] | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": 3.0,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [
                executable,
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            **kwargs,
        )
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None
    if proc.returncode != 0:
        return None
    return _parse_nvidia_smi(proc.stdout or "")


def _read_vram(
    reader: Callable[[], Mapping[str, Any] | None] | None,
) -> tuple[dict[str, float] | None, str | None]:
    if reader is None:
        info = _default_vram_reader()
        if info is None:
            return None, None
        return {
            "used_mb": float(info["used_mb"]),
            "total_mb": float(info["total_mb"]),
        }, "nvidia-smi"
    try:
        info = reader()
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None, None
    if not isinstance(info, Mapping):
        return None, None
    try:
        used = float(info["used_mb"])
        total = float(info["total_mb"])
    except (KeyError, TypeError, ValueError):
        return None, None
    if not (math.isfinite(used) and math.isfinite(total)) or used < 0.0 or total <= 0.0:
        return None, None
    return {"used_mb": round(used, 1), "total_mb": round(total, 1)}, "injected"


def _git_info() -> dict[str, Any]:
    info: dict[str, Any] = {"sha": None, "dirty": None}
    executable = shutil.which("git")
    if not executable:
        return info
    kwargs: dict[str, Any] = {
        "cwd": str(REPO_ROOT),
        "capture_output": True,
        "text": True,
        "timeout": 5.0,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        head = subprocess.run([executable, "rev-parse", "HEAD"], check=False, **kwargs)
        if head.returncode == 0:
            info["sha"] = head.stdout.strip() or None
        status = subprocess.run(
            [executable, "status", "--porcelain", "--untracked-files=no"],
            check=False,
            **kwargs,
        )
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return info
    return info


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _round_or_none(value: float | None, digits: int = 3) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _positive_int(value: Any) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return round(number)


def _positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return round(number, 3)


def _safe_attr(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return None


def _jsonable_scalar(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    return str(value)[:200]


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _session_provider_map(sessions: Any) -> dict[str, list[str]] | None:
    if not isinstance(sessions, dict) or not sessions:
        return None
    providers: dict[str, list[str]] = {}
    for key, session in sessions.items():
        getter = getattr(session, "get_providers", None)
        if not callable(getter):
            providers[str(key)] = ["unavailable"]
            continue
        try:
            providers[str(key)] = [str(item) for item in getter()]
        except Exception:  # noqa: BLE001 - optional runtime introspection
            providers[str(key)] = ["unreadable"]
    return providers or None


def _empty_tracker_stats() -> dict[str, Any]:
    return {
        "backend": None,
        "using_fallback": None,
        "fallback_reason": None,
        "onnx_frames": None,
        "fallback_frames": None,
    }


def _tracker_stats(components: ReplayComponents | None) -> dict[str, Any]:
    tracker = _safe_attr(components, "tracker")
    stats = _empty_tracker_stats()
    if tracker is None:
        return stats
    backend = _safe_attr(tracker, "backend")
    if backend is None:
        backend = _safe_attr(tracker, "active_backend")
    using_fallback = _safe_attr(tracker, "using_fallback")
    stats.update(
        {
            "backend": _jsonable_scalar(backend),
            "using_fallback": using_fallback
            if isinstance(using_fallback, bool)
            else None,
            "fallback_reason": _jsonable_scalar(_safe_attr(tracker, "fallback_reason")),
            "onnx_frames": _int_or_none(_safe_attr(tracker, "onnx_frames")),
            "fallback_frames": _int_or_none(_safe_attr(tracker, "fallback_frames")),
        }
    )
    return stats


def _provider_info(
    components: ReplayComponents | None, requested: str
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "requested": requested,
        "swap": None,
        "swap_engine_effective": None,
        "tracker": None,
    }
    static = _safe_attr(components, "providers")
    if isinstance(static, dict):
        for key in ("swap", "swap_engine_effective", "tracker"):
            if key in static:
                info[key] = static[key]
    process = _safe_attr(components, "process")
    snapshot = _safe_attr(process, "provider_snapshot")
    if callable(snapshot):
        try:
            observed = snapshot()
        except Exception:  # noqa: BLE001 - optional runtime introspection
            observed = None
        if isinstance(observed, dict):
            for key in ("swap", "swap_engine_effective"):
                if observed.get(key) is not None:
                    info[key] = observed[key]
    tracker_models = _safe_attr(_safe_attr(components, "tracker"), "models")
    if info.get("tracker") is None and tracker_models is not None:
        info["tracker"] = _session_provider_map(_safe_attr(tracker_models, "sessions"))
    if tracker_models is not None:
        try:
            from imageguard.evaluation.neural_swap import active_session_providers

            info["parent_active"] = active_session_providers() or None
        except Exception:  # noqa: BLE001 - optional runtime introspection
            info["parent_active"] = None
    return info


class _ObservingSwapProcess:
    """Record the real worker provider metadata returned by ``swap``."""

    def __init__(self, target: Any) -> None:
        self._target = target
        self._providers: dict[str, list[str]] | None = None
        self._engine_effective: str | None = None

    def swap(self, frame: Any, **kwargs: Any) -> Any:
        result = self._target.swap(frame, **kwargs)
        if (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[1], dict)
        ):
            meta = result[1]
            providers = meta.get("providers")
            if isinstance(providers, dict) and providers:
                self._providers = {
                    str(key): [str(item) for item in value]
                    if isinstance(value, (list, tuple))
                    else value
                    for key, value in providers.items()
                }
            engine = meta.get("engine_effective")
            if engine:
                self._engine_effective = str(engine)
        return result

    def provider_snapshot(self) -> dict[str, Any]:
        return {
            "swap": self._providers,
            "swap_engine_effective": self._engine_effective,
        }

    def close(self, *, wait: bool = False) -> None:
        return self._target.close(wait=wait)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def _default_render_frame() -> Callable[..., Any]:
    from imageguard.evaluation.live_3d_frame import render_metric_frame

    return render_metric_frame


def _default_foreground() -> Any:
    from imageguard.evaluation.live_3d_frame import LiveForeground

    return LiveForeground()


def _build_real_components(config: ReplayConfig) -> ReplayComponents:
    try:
        import cv2
    except (ImportError, OSError) as exc:
        raise ReplaySetupError(f"OpenCV unavailable: {exc}") from exc
    from imageguard.evaluation.face_3dmm import Unified3DTracker
    from imageguard.evaluation.live_3d_frame import LiveForeground, render_metric_frame
    from imageguard.evaluation.live_swap_process import LiveSwapProcess
    from imageguard.evaluation.neural_swap import neural_swap_error
    from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
    from scripts.send_live_deepfake_camera import tracker_session_factory

    error = neural_swap_error(config.model)
    if error is not None:
        raise ReplaySetupError(f"swap model {config.model!r} not ready: {error}")
    if not config.clip.is_file():
        raise ReplaySetupError(f"clip not found: {_display_path(config.clip)}")
    if not config.donor.is_file():
        raise ReplaySetupError(f"donor not found: {_display_path(config.donor)}")

    capture = cv2.VideoCapture(str(config.clip))
    if not capture.isOpened():
        capture.release()
        raise ReplaySetupError(f"cannot open clip: {_display_path(config.clip)}")
    clip_info = {
        "width": _positive_int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": _positive_int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "source_fps": _positive_float(capture.get(cv2.CAP_PROP_FPS)),
        "reported_frames": _positive_int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    if config.start_frame > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(config.start_frame))

    process: Any = None
    tracker: Any = None
    try:
        process = LiveSwapProcess()
        process.prepare_realtime(config.donor, config.model, False, 1)
        tracker = Unified3DTracker(
            model_dir=None,
            use_insightface=True,
            hybrid_dense=True,
            session_factory=tracker_session_factory,
        )
        models = tracker.models
        compositor = FaceTrackerCompositor(
            max_jump=1.15,
            smooth=True,
            max_missed_frames=3,
            fade_seconds=0.0,
            live_relight=True,
            coherent_3d_mode=True,
            model_eyes=True,
        )
        observed = _ObservingSwapProcess(process)
        providers = {
            "swap": None,
            "swap_engine_effective": None,
            "tracker": _session_provider_map(getattr(models, "sessions", None)),
        }
        return ReplayComponents(
            capture=capture,
            tracker=tracker,
            process=observed,
            compositor=compositor,
            foreground=LiveForeground(),
            render_frame=render_metric_frame,
            providers=providers,
            clip_info=clip_info,
        )
    except BaseException:
        if process is not None:
            with contextlib.suppress(Exception):
                process.close(wait=True)
        if tracker is not None:
            with contextlib.suppress(Exception):
                tracker.close()
        with contextlib.suppress(Exception):
            capture.release()
        raise


def _empty_loop_metrics() -> dict[str, Any]:
    return {
        "started": False,
        "frames_read": 0,
        "frames_processed": 0,
        "pasted": 0,
        "not_pasted": 0,
        "errors": 0,
        "error_reasons": {},
        "last_error": None,
        "frame_ms": [],
        "first_frame_ms": None,
        "first_paste_ms": None,
        "rewinds": 0,
        "consecutive_errors": 0,
        "loop_seconds": 0.0,
        "fatal_error": None,
        "interrupted": False,
        "stop_reason": None,
    }


def _rewind_capture(capture: Any, start_frame: int) -> bool:
    setter = getattr(capture, "set", None)
    if not callable(setter):
        return False
    try:
        return bool(setter(_CAP_PROP_POS_FRAMES, int(start_frame)))
    except Exception:  # noqa: BLE001 - optional runtime introspection
        return False


def _replay_loop(
    config: ReplayConfig,
    components: ReplayComponents,
    render: Callable[..., Any],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    log: Callable[[str], None],
) -> dict[str, Any]:
    metrics = _empty_loop_metrics()
    metrics["started"] = True
    t_loop_start = clock()
    deadline = t_loop_start + config.seconds
    next_frame_at = t_loop_start
    capture = components.capture
    foreground = components.foreground
    clip_info = getattr(components, "clip_info", None) or {}
    source_fps = _positive_float(clip_info.get("source_fps"))
    frame_period_ms = max(1.0, 1000.0 / source_fps) if source_fps else None

    def _finish_frame(frame_start: float, frame_end: float, frame_output: Any) -> None:
        duration_ms = max(0.0, (frame_end - frame_start) * 1000.0)
        metrics["frame_ms"].append(duration_ms)
        if metrics["first_frame_ms"] is None:
            metrics["first_frame_ms"] = max(0.0, (frame_end - t_loop_start) * 1000.0)
        if frame_output is not None and metrics["first_paste_ms"] is None:
            metrics["first_paste_ms"] = max(0.0, (frame_end - t_loop_start) * 1000.0)

    try:
        while True:
            now = clock()
            if now >= deadline:
                metrics["stop_reason"] = "seconds"
                break
            if (
                config.max_frames is not None
                and metrics["frames_processed"] >= config.max_frames
            ):
                metrics["stop_reason"] = "max_frames"
                break

            try:
                ok, frame = capture.read()
            except Exception as exc:  # noqa: BLE001 - report frame failure and continue
                metrics["fatal_error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc)[:500],
                }
                metrics["stop_reason"] = "clip_read_failed"
                break
            except KeyboardInterrupt:
                metrics["interrupted"] = True
                metrics["fatal_error"] = {
                    "type": "KeyboardInterrupt",
                    "message": "interrupted",
                }
                metrics["stop_reason"] = "interrupted"
                break

            if not ok or frame is None:
                if metrics["frames_read"] == 0:
                    metrics["fatal_error"] = {
                        "type": "ClipReadError",
                        "message": "could not decode a frame from the clip",
                    }
                    metrics["stop_reason"] = "clip_read_failed"
                    break
                if not _rewind_capture(capture, config.start_frame):
                    metrics["stop_reason"] = "clip_exhausted"
                    break
                metrics["rewinds"] += 1
                try:
                    ok, frame = capture.read()
                except Exception as exc:  # noqa: BLE001 - failure is recorded
                    metrics["fatal_error"] = {
                        "type": type(exc).__name__,
                        "message": str(exc)[:500],
                    }
                    metrics["stop_reason"] = "clip_read_failed"
                    break
                if not ok or frame is None:
                    metrics["stop_reason"] = "clip_exhausted"
                    break

            metrics["frames_read"] += 1
            frame_start = clock()
            # Zero means no capture time to the swapper. Count decoded frames
            # across rewinds and failed renders, rounding only the final offset.
            if frame_period_ms is not None:
                timestamp_ms = 1 + round((metrics["frames_read"] - 1) * frame_period_ms)
            else:
                timestamp_ms = max(0, round((frame_start - t_loop_start) * 1000.0))
            metrics["frames_processed"] += 1
            frame_output: Any = None
            failed = False
            fatal_now = False
            try:
                frame_output = render(
                    frame,
                    components.tracker,
                    components.process,
                    components.compositor,
                    timestamp_ms=timestamp_ms,
                    foreground=foreground,
                )
            except KeyboardInterrupt:
                metrics["interrupted"] = True
                metrics["fatal_error"] = {
                    "type": "KeyboardInterrupt",
                    "message": "interrupted during frame processing",
                }
                metrics["stop_reason"] = "interrupted"
                metrics["errors"] += 1
                metrics["error_reasons"]["KeyboardInterrupt"] = (
                    metrics["error_reasons"].get("KeyboardInterrupt", 0) + 1
                )
                metrics["last_error"] = "KeyboardInterrupt"
                metrics["consecutive_errors"] += 1
                failed = True
                fatal_now = True
            except Exception as exc:  # noqa: BLE001 - report frame failure and continue
                reason = type(exc).__name__
                metrics["errors"] += 1
                metrics["error_reasons"][reason] = (
                    metrics["error_reasons"].get(reason, 0) + 1
                )
                metrics["last_error"] = f"{reason}: {str(exc)[:300]}"
                metrics["consecutive_errors"] += 1
                failed = True
                if metrics["consecutive_errors"] >= _MAX_CONSECUTIVE_ERRORS:
                    metrics["fatal_error"] = {
                        "type": "ConsecutiveFrameErrors",
                        "message": (
                            f"{metrics['consecutive_errors']} consecutive frame errors; "
                            f"last: {metrics['last_error']}"
                        ),
                    }
                    metrics["stop_reason"] = "consecutive_errors"
                    fatal_now = True
            else:
                metrics["consecutive_errors"] = 0
                if frame_output is not None:
                    metrics["pasted"] += 1
                else:
                    metrics["not_pasted"] += 1

            frame_end = clock()
            _finish_frame(frame_start, frame_end, None if failed else frame_output)
            if metrics["frames_processed"] % 10 == 1:
                elapsed = frame_end - t_loop_start
                current_fps = metrics["frames_processed"] / max(elapsed, 1e-9)
                log(
                    f"SOAK frames={metrics['frames_processed']} pasted={metrics['pasted']} "
                    f"errors={metrics['errors']} elapsed_s={elapsed:.2f} fps={current_fps:.1f}"
                )
            if fatal_now:
                break

            if config.fps is not None:
                next_frame_at += 1.0 / config.fps
                now = clock()
                if next_frame_at > now:
                    if now >= deadline:
                        metrics["stop_reason"] = "seconds"
                        break
                    delay = min(next_frame_at - now, deadline - now)
                    if delay > 0.0:
                        try:
                            sleep(delay)
                        except KeyboardInterrupt:
                            metrics["interrupted"] = True
                            metrics["fatal_error"] = {
                                "type": "KeyboardInterrupt",
                                "message": "interrupted during pacing sleep",
                            }
                            metrics["stop_reason"] = "interrupted"
                            break
    except KeyboardInterrupt:
        metrics["interrupted"] = True
        metrics["fatal_error"] = {"type": "KeyboardInterrupt", "message": "interrupted"}
        metrics["stop_reason"] = "interrupted"

    metrics["loop_seconds"] = max(0.0, clock() - t_loop_start)
    return metrics


def _cleanup_components(
    components: ReplayComponents, cleanup_errors: list[dict[str, Any]]
) -> None:
    def _attempt(label: str, action: Callable[[], Any]) -> None:
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - report frame failure and continue
            cleanup_errors.append(
                {"step": label, "type": type(exc).__name__, "message": str(exc)[:300]}
            )

    process = getattr(components, "process", None)
    if process is not None and callable(getattr(process, "close", None)):
        _attempt("process.close", lambda: process.close(wait=True))
    tracker = getattr(components, "tracker", None)
    if tracker is not None and callable(getattr(tracker, "close", None)):
        _attempt("tracker.close", tracker.close)
    compositor = getattr(components, "compositor", None)
    if compositor is not None and callable(getattr(compositor, "reset", None)):
        _attempt("compositor.reset", compositor.reset)
    capture = getattr(components, "capture", None)
    if capture is not None and callable(getattr(capture, "release", None)):
        _attempt("capture.release", capture.release)


def _build_report(
    *,
    config: ReplayConfig,
    generated_at: str,
    git: dict[str, Any],
    components_mode: str,
    setup_fatal: dict[str, Any] | None,
    setup_interrupted: bool,
    setup_stop_reason: str | None,
    metrics: dict[str, Any],
    tracker_stats: dict[str, Any],
    providers: dict[str, Any],
    clip_info: dict[str, Any],
    memory: dict[str, Any],
    startup_ms: float,
    total_seconds: float,
    cleanup_errors: list[dict[str, Any]],
) -> dict[str, Any]:
    fatal_error = setup_fatal if setup_fatal is not None else metrics.get("fatal_error")
    interrupted = bool(setup_interrupted or metrics.get("interrupted"))
    stop_reason = metrics.get("stop_reason") or setup_stop_reason

    frames_processed = int(metrics["frames_processed"])
    pasted = int(metrics["pasted"])
    errors = int(metrics["errors"])
    if interrupted:
        status, exit_code, exit_reason = "interrupted", 130, "interrupted"
    elif fatal_error is not None:
        status, exit_code, exit_reason = "failed", 1, "fatal_error"
    elif cleanup_errors:
        status, exit_code, exit_reason = "failed", 1, "cleanup_error"
    elif frames_processed == 0:
        status, exit_code, exit_reason = "failed", 1, "no_frames_processed"
    elif pasted == 0:
        status, exit_code, exit_reason = "failed", 1, "no_frames_pasted"
    else:
        status, exit_code, exit_reason = "ok", 0, None

    frame_ms_values = list(metrics["frame_ms"])
    loop_seconds = float(metrics["loop_seconds"])
    if loop_seconds > 0.0:
        fps_value: float | None = round(frames_processed / loop_seconds, 3)
    elif frames_processed == 0:
        fps_value = 0.0
    else:
        fps_value = None
    mean_ms = sum(frame_ms_values) / len(frame_ms_values) if frame_ms_values else None
    max_ms = max(frame_ms_values) if frame_ms_values else None

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "git": {"sha": git.get("sha"), "dirty": git.get("dirty")},
        "harness": {
            "mode": "offline_clip_replay",
            "components": components_mode,
            "pipeline": "v2_metric_3d",
        },
        "config": {
            "clip": _display_path(config.clip),
            "donor": _display_path(config.donor),
            "model": config.model,
            "provider": config.provider,
            "requested_seconds": config.seconds,
            "max_frames": config.max_frames,
            "start_frame": config.start_frame,
            "fps_limit": config.fps,
        },
        "clip": {
            "width": clip_info.get("width"),
            "height": clip_info.get("height"),
            "source_fps": clip_info.get("source_fps"),
            "reported_frames": clip_info.get("reported_frames"),
        },
        "timing": {
            "actual_seconds": _round_or_none(loop_seconds),
            "total_seconds": _round_or_none(total_seconds),
            "startup_ms": _round_or_none(startup_ms),
            "first_frame_ms": _round_or_none(metrics.get("first_frame_ms")),
            "first_paste_ms": _round_or_none(metrics.get("first_paste_ms")),
            "frames_read": int(metrics["frames_read"]),
            "frames_processed": frames_processed,
            "pasted": pasted,
            "not_pasted": int(metrics["not_pasted"]),
            "errors": errors,
            "error_reasons": dict(metrics["error_reasons"]),
            "last_error": metrics.get("last_error"),
            "fps": fps_value,
            "frame_ms": {
                "count": len(frame_ms_values),
                "p50": _round_or_none(_percentile(frame_ms_values, 0.5)),
                "p95": _round_or_none(_percentile(frame_ms_values, 0.95)),
                "mean": _round_or_none(mean_ms),
                "max": _round_or_none(max_ms),
            },
            "rewinds": int(metrics["rewinds"]),
        },
        "tracker": tracker_stats,
        "providers": providers,
        "memory": memory,
        "result": {
            "status": status,
            "exit_code": exit_code,
            "exit_reason": exit_reason,
            "stop_reason": stop_reason,
            "fatal_error": fatal_error,
            "interrupted": interrupted,
            "cleanup_errors": cleanup_errors,
        },
    }


def run_replay(
    config: ReplayConfig,
    *,
    components: ReplayComponents | None = None,
    components_factory: Callable[[ReplayConfig], ReplayComponents] | None = None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    rss_reader: Callable[[], float | int | None] | None = None,
    vram_reader: Callable[[], Mapping[str, Any] | None] | None = None,
    git_info: Mapping[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if components is not None and components_factory is not None:
        raise ValueError("pass either components or components_factory, not both")
    clock_fn = clock or time.perf_counter
    sleep_fn = sleep or time.sleep
    log_fn = log if log is not None else (lambda _message: None)
    use_real = components is None and components_factory is None
    factory = (
        components_factory
        if components_factory is not None
        else (_build_real_components if use_real else None)
    )
    components_mode = "real" if use_real else "injected"
    generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    git = (
        _git_info()
        if git_info is None
        else {"sha": git_info.get("sha"), "dirty": git_info.get("dirty")}
    )
    t_run_start = clock_fn()
    rss_start, rss_source_start = _read_rss(rss_reader)
    vram_start, vram_source_start = _read_vram(vram_reader)
    log_fn(
        f"SOAK start clip={_display_path(config.clip)} donor={_display_path(config.donor)} "
        f"model={config.model} provider={config.provider} seconds={config.seconds:g} "
        f"max_frames={config.max_frames} fps={config.fps}"
    )

    comp = components
    metrics = _empty_loop_metrics()
    setup_fatal: dict[str, Any] | None = None
    setup_interrupted = False
    setup_stop_reason: str | None = None
    startup_ms = 0.0
    tracker_stats = _empty_tracker_stats()
    providers = _provider_info(comp, config.provider)
    clip_info: dict[str, Any] = {}
    cleanup_errors: list[dict[str, Any]] = []
    rss_end: float | None = None
    rss_source_end = rss_source_start
    vram_end: dict[str, float] | None = None
    vram_source_end = vram_source_start
    end_measured = False

    env_context = (
        _swap_provider_environment(config.provider)
        if use_real
        else contextlib.nullcontext()
    )
    try:
        with env_context:
            t_setup_start = clock_fn()
            if comp is None:
                if factory is not None:
                    try:
                        comp = factory(config)
                    except KeyboardInterrupt:
                        setup_interrupted = True
                        setup_stop_reason = "interrupted"
                        setup_fatal = {
                            "type": "KeyboardInterrupt",
                            "message": "interrupted during setup",
                        }
                    except Exception as exc:  # noqa: BLE001 - setup failure is recorded
                        setup_stop_reason = "setup_error"
                        setup_fatal = {
                            "type": type(exc).__name__,
                            "message": str(exc)[:500],
                        }
                startup_ms = max(0.0, (clock_fn() - t_setup_start) * 1000.0)

            if comp is not None:
                try:
                    if getattr(comp, "clip_info", None) is not None:
                        clip_info = dict(comp.clip_info)
                    tracker_stats = _tracker_stats(comp)
                    if comp.foreground is None:
                        comp.foreground = _default_foreground()
                    render = comp.render_frame or _default_render_frame()
                    log_fn(
                        f"SOAK ready startup_ms={startup_ms:.1f} "
                        f"tracker_backend={tracker_stats['backend']}"
                    )
                    metrics = _replay_loop(
                        config, comp, render, clock_fn, sleep_fn, log_fn
                    )
                except KeyboardInterrupt:
                    metrics["interrupted"] = True
                    metrics["fatal_error"] = {
                        "type": "KeyboardInterrupt",
                        "message": "interrupted",
                    }
                    metrics["stop_reason"] = "interrupted"
                except Exception as exc:  # noqa: BLE001 - failure is recorded
                    setup_fatal = {
                        "type": type(exc).__name__,
                        "message": str(exc)[:500],
                    }
                    metrics["stop_reason"] = "runtime_error"
                finally:
                    try:
                        tracker_stats = _tracker_stats(comp)
                        providers = _provider_info(comp, config.provider)
                    finally:
                        rss_end, rss_source_end = _read_rss(rss_reader)
                        vram_end, vram_source_end = _read_vram(vram_reader)
                        end_measured = True
                        _cleanup_components(comp, cleanup_errors)
    finally:
        if not end_measured:
            rss_end, rss_source_end = _read_rss(rss_reader)
            vram_end, vram_source_end = _read_vram(vram_reader)
        total_seconds = max(0.0, clock_fn() - t_run_start)

    rss_start_mb = _to_mb(rss_start)
    rss_end_mb = _to_mb(rss_end)
    rss_delta_mb = (
        round(rss_end_mb - rss_start_mb, 3)
        if rss_start_mb is not None and rss_end_mb is not None
        else None
    )
    vram_start_used = vram_start.get("used_mb") if vram_start else None
    vram_end_used = vram_end.get("used_mb") if vram_end else None
    vram_total = (
        vram_end.get("total_mb")
        if vram_end
        else (vram_start.get("total_mb") if vram_start else None)
    )
    vram_delta = (
        round(vram_end_used - vram_start_used, 1)
        if vram_start_used is not None and vram_end_used is not None
        else None
    )
    vram_source = vram_source_end or vram_source_start
    memory = {
        "rss_source": rss_source_end or rss_source_start,
        "rss_start_mb": rss_start_mb,
        "rss_end_mb": rss_end_mb,
        "rss_delta_mb": rss_delta_mb,
        "vram_source": vram_source,
        "vram_start_mb": vram_start_used,
        "vram_end_mb": vram_end_used,
        "vram_delta_mb": vram_delta,
        "vram_total_mb": vram_total,
    }

    report = _build_report(
        config=config,
        generated_at=generated_at,
        git=git,
        components_mode=components_mode,
        setup_fatal=setup_fatal,
        setup_interrupted=setup_interrupted,
        setup_stop_reason=setup_stop_reason,
        metrics=metrics,
        tracker_stats=tracker_stats,
        providers=providers,
        clip_info=clip_info,
        memory=memory,
        startup_ms=startup_ms,
        total_seconds=total_seconds,
        cleanup_errors=cleanup_errors,
    )
    result = report["result"]
    log_fn(
        f"SOAK done status={result['status']} exit={result['exit_code']} "
        f"frames={report['timing']['frames_processed']} pasted={report['timing']['pasted']} "
        f"errors={report['timing']['errors']} actual_s={report['timing']['actual_seconds']} "
        f"fps={report['timing']['fps']}"
    )
    return report


def main(
    argv: list[str] | None = None,
    *,
    components_factory: Callable[[ReplayConfig], ReplayComponents] | None = None,
    components: ReplayComponents | None = None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    rss_reader: Callable[[], float | int | None] | None = None,
    vram_reader: Callable[[], Mapping[str, Any] | None] | None = None,
    git_info: Mapping[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
    err: Callable[[str], None] | None = None,
) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2
    err_fn = (
        err if err is not None else (lambda message: print(message, file=sys.stderr))
    )
    try:
        config = validate_config(args)
    except SoakConfigError as exc:
        err_fn(f"[ERROR] {exc}")
        return 2
    log_fn = log if log is not None else print
    report = run_replay(
        config,
        components=components,
        components_factory=components_factory,
        clock=clock,
        sleep=sleep,
        rss_reader=rss_reader,
        vram_reader=vram_reader,
        git_info=git_info,
        log=log_fn,
    )
    if config.output is not None:
        try:
            write_report_json(
                report, config.output, protected_paths=[config.clip, config.donor]
            )
        except OutputPathError as exc:
            err_fn(f"[ERROR] {exc}")
            return 2
    return int(report["result"]["exit_code"])


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
