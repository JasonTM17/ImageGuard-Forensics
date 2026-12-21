"""Offline unit tests for the soak/replay harness with injected fakes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts import soak_live_3d_replay as soak


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt

    def sleep(self, dt: float) -> None:
        self.sleeps.append(dt)
        self.t += dt


class FakeCapture:
    def __init__(self, frames, events, *, rewindable: bool = True) -> None:
        self.frames = list(frames)
        self.events = events
        self.rewindable = rewindable
        self.index = 0
        self.released = False
        self.set_calls: list[tuple[int, int]] = []

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def set(self, prop: int, value: int) -> bool:
        self.set_calls.append((prop, value))
        if prop != 1 or not self.rewindable:
            return False
        if 0 <= int(value) <= len(self.frames):
            self.index = int(value)
            return True
        return False

    def release(self) -> None:
        self.released = True
        self.events.append(("capture.release",))


class FakeTracker:
    def __init__(self, events) -> None:
        self.events = events
        self.backend = "hybrid_onnx_mediapipe"
        self.using_fallback = False
        self.fallback_reason = None
        self.onnx_frames = 0
        self.fallback_frames = 0
        self.closed = False

    def close(self) -> None:
        self.closed = True
        self.events.append(("tracker.close",))


class FakeProcess:
    def __init__(self, events) -> None:
        self.events = events
        self.closed = False
        self.wait: bool | None = None

    def close(self, *, wait: bool = False) -> None:
        self.closed = True
        self.wait = wait
        self.events.append(("process.close", wait))


class FailingCloseProcess(FakeProcess):
    def close(self, *, wait: bool = False) -> None:
        self.closed = True
        self.wait = wait
        self.events.append(("process.close", wait))
        raise OSError("cannot close worker")


class FakeCompositor:
    def __init__(self, events) -> None:
        self.events = events
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self.events.append(("compositor.reset",))


class ScriptedRender:
    def __init__(
        self, clock: FakeClock, tracker: FakeTracker, specs, *, advance: float
    ) -> None:
        self.clock = clock
        self.tracker = tracker
        self.specs = list(specs)
        self.advance = advance
        self.calls: list[tuple[object, int, object]] = []

    def __call__(
        self, frame, tracker, process, compositor, *, timestamp_ms=None, foreground=None
    ):
        self.calls.append((frame, timestamp_ms, foreground))
        self.clock.advance(self.advance)
        spec = self.specs.pop(0) if self.specs else "ok"
        if isinstance(spec, BaseException):
            raise spec
        if spec == "ok":
            self.tracker.onnx_frames += 1
            return frame
        return None


class FakePipeline:
    def __init__(
        self,
        frames,
        outputs,
        *,
        advance: float = 0.1,
        rewindable: bool = True,
        process_cls=FakeProcess,
    ) -> None:
        self.clock = FakeClock()
        self.events: list[tuple] = []
        self.capture = FakeCapture(frames, self.events, rewindable=rewindable)
        self.tracker = FakeTracker(self.events)
        self.process = process_cls(self.events)
        self.compositor = FakeCompositor(self.events)
        self.foreground = object()
        self.render = ScriptedRender(self.clock, self.tracker, outputs, advance=advance)
        self.factory_calls = []

    def factory(self, config):
        self.factory_calls.append(config)
        return soak.ReplayComponents(
            capture=self.capture,
            tracker=self.tracker,
            process=self.process,
            compositor=self.compositor,
            foreground=self.foreground,
            render_frame=self.render,
        )

    def assert_cleaned_up(self) -> None:
        assert self.process.closed and self.process.wait is True
        assert self.tracker.closed
        assert self.capture.released
        assert self.compositor.reset_calls == 1
        assert self.events == [
            ("process.close", True),
            ("tracker.close",),
            ("compositor.reset",),
            ("capture.release",),
        ]


def _rss_sequence(start_mb: float = 100.0, end_mb: float = 112.0):
    values = iter([start_mb * 1024 * 1024, end_mb * 1024 * 1024])
    return lambda: next(values)


def _vram_sequence(
    start_mb: float = 200.0, end_mb: float = 260.0, total_mb: float = 6144.0
):
    values = iter(
        [
            {"used_mb": start_mb, "total_mb": total_mb},
            {"used_mb": end_mb, "total_mb": total_mb},
        ]
    )
    return lambda: next(values)


def _write_inputs(tmp_path):
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"fake-clip")
    donor = tmp_path / "donor.png"
    donor.write_bytes(b"fake-donor")
    return clip, donor


def _create_fake_repo(repo: Path) -> None:
    for rel in (soak.DEFAULT_CLIP_REL, soak.DEFAULT_DONOR_REL):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake")


def _run_fake(
    tmp_path,
    bundle: FakePipeline,
    *,
    seconds: float = 0.35,
    max_frames=None,
    fps=None,
    start_frame: int = 0,
    rss_start_mb: float = 100.0,
    rss_end_mb: float = 112.0,
    logs=None,
):
    clip, donor = _write_inputs(tmp_path)
    config = soak.ReplayConfig(
        clip=clip,
        donor=donor,
        seconds=seconds,
        max_frames=max_frames,
        fps=fps,
        start_frame=start_frame,
    )
    report = soak.run_replay(
        config,
        components_factory=bundle.factory,
        clock=bundle.clock.now,
        sleep=bundle.clock.sleep,
        rss_reader=_rss_sequence(rss_start_mb, rss_end_mb),
        vram_reader=_vram_sequence(),
        git_info={"sha": "abc123", "dirty": False},
        log=(logs.append if logs is not None else None),
    )
    return report, config


def test_percentile_and_nvidia_smi_helpers():
    assert soak._percentile([], 0.5) is None
    assert soak._percentile([10.0], 0.95) == 10.0
    assert soak._percentile([10.0, 20.0, 30.0, 40.0], 0.5) == 25.0
    assert soak._percentile([10.0, 20.0, 30.0, 40.0], 0.95) == pytest.approx(38.5)
    assert soak._parse_nvidia_smi("2048, 6144\n") == {
        "used_mb": 2048.0,
        "total_mb": 6144.0,
    }
    assert soak._parse_nvidia_smi("garbage\n1024, 6144\n2048, 6144") == {
        "used_mb": 1024.0,
        "total_mb": 6144.0,
    }
    assert soak._parse_nvidia_smi("") is None
    assert soak._parse_nvidia_smi("-1, 6144") is None
    assert soak._parse_nvidia_smi("100, 0") is None
    assert (
        soak._display_path(soak.REPO_ROOT / soak.DEFAULT_CLIP_REL)
        == soak.DEFAULT_CLIP_REL
    )


def test_validate_config_resolves_repo_defaults_and_provider_env(tmp_path):
    fake_repo = tmp_path / "repo"
    _create_fake_repo(fake_repo)
    config = soak.validate_config(soak.parse_args([]), repo_root=fake_repo, env={})
    assert config.clip == (fake_repo / soak.DEFAULT_CLIP_REL).resolve()
    assert config.donor == (fake_repo / soak.DEFAULT_DONOR_REL).resolve()
    assert config.provider == "auto"
    assert config.seconds == 60.0
    assert config.max_frames is None
    assert config.fps is None
    assert config.start_frame == 0
    assert config.model == "hyperswap"
    assert config.output is None

    from_env = soak.validate_config(
        soak.parse_args([]), repo_root=fake_repo, env={soak.PROVIDER_ENV: " CUDA "}
    )
    assert from_env.provider == "cuda"

    explicit = soak.validate_config(
        soak.parse_args(["--provider", "CPU", "--start-frame", "5"]),
        repo_root=fake_repo,
        env={soak.PROVIDER_ENV: "cuda"},
    )
    assert explicit.provider == "cpu"
    assert explicit.start_frame == 5


def test_validate_config_resolves_explicit_relative_inputs(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    _create_fake_repo(fake_repo)
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    (cwd / "local_clip.mkv").write_bytes(b"x")
    (cwd / "local_donor.png").write_bytes(b"y")
    monkeypatch.chdir(cwd)
    config = soak.validate_config(
        soak.parse_args(["--clip", "local_clip.mkv", "--donor", "local_donor.png"]),
        repo_root=fake_repo,
        env={},
    )
    assert config.clip == (cwd / "local_clip.mkv").resolve()
    assert config.donor == (cwd / "local_donor.png").resolve()


@pytest.mark.parametrize(
    "argv",
    [
        ["--seconds", "0"],
        ["--seconds", "-1"],
        ["--seconds", "nan"],
        ["--seconds", "inf"],
        ["--max-frames", "0"],
        ["--max-frames", "-3"],
        ["--fps", "0"],
        ["--fps", "-2"],
        ["--fps", "nan"],
        ["--start-frame", "-1"],
        ["--model", "   "],
        ["--provider", "bogus"],
        ["--output", "report.txt"],
        ["--output", ".env"],
    ],
)
def test_validate_config_rejects_invalid_arguments(tmp_path, argv):
    fake_repo = tmp_path / "repo"
    _create_fake_repo(fake_repo)
    with pytest.raises(soak.SoakConfigError):
        soak.validate_config(soak.parse_args(argv), repo_root=fake_repo, env={})


def test_validate_config_rejects_missing_or_invalid_inputs(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    args = soak.parse_args(["--clip", str(clip), "--donor", str(donor)])
    assert soak.validate_config(args, env={}).clip == clip.resolve()

    missing = tmp_path / "missing.mkv"
    with pytest.raises(soak.SoakConfigError, match="clip"):
        soak.validate_config(
            soak.parse_args(["--clip", str(missing), "--donor", str(donor)]), env={}
        )
    with pytest.raises(soak.SoakConfigError, match="donor"):
        soak.validate_config(
            soak.parse_args(
                ["--clip", str(clip), "--donor", str(tmp_path / "nope.png")]
            ),
            env={},
        )
    directory = tmp_path / "dir.mkv"
    directory.mkdir()
    with pytest.raises(soak.SoakConfigError, match="clip"):
        soak.validate_config(
            soak.parse_args(["--clip", str(directory), "--donor", str(donor)]), env={}
        )
    with pytest.raises(soak.SoakConfigError, match="provider"):
        soak.validate_config(args, env={soak.PROVIDER_ENV: "not-a-provider"})


def test_validate_config_accepts_output_and_protects_inputs(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    out = tmp_path / "nested" / "report.json"
    config = soak.validate_config(
        soak.parse_args(
            ["--clip", str(clip), "--donor", str(donor), "--output", str(out)]
        ),
        env={},
    )
    assert config.output == out.resolve()
    with pytest.raises(soak.OutputPathError):
        soak.validate_config(
            soak.parse_args(
                ["--clip", str(clip), "--donor", str(donor), "--output", str(clip)]
            ),
            env={},
        )


@pytest.mark.parametrize(
    "relative",
    [
        ".env",
        ".env.local",
        ".env.example.json",
        "nested/.env.production",
        ".git/config.json",
        "nested/.git/hooks.json",
        "keys/server.pem",
        "keys/server.key",
        ".ssh/authorized_keys.json",
        "id_rsa",
        ".htpasswd",
        "report.txt",
        "no_suffix",
    ],
)
def test_validate_output_path_rejects_sensitive_or_non_json_paths(tmp_path, relative):
    with pytest.raises(soak.OutputPathError):
        soak.validate_output_path(tmp_path / relative)


def test_validate_output_path_rejects_dirs_roots_trailing_sep_and_protected(tmp_path):
    directory = tmp_path / "folder.json"
    directory.mkdir()
    with pytest.raises(soak.OutputPathError):
        soak.validate_output_path(directory)
    with pytest.raises(soak.OutputPathError):
        soak.validate_output_path(str(tmp_path / "out.json") + os.sep)
    with pytest.raises(soak.OutputPathError):
        soak.validate_output_path(tmp_path.anchor)
    with pytest.raises(soak.OutputPathError):
        soak.validate_output_path("   ")
    clip = tmp_path / "clip.json"
    clip.write_text("input", encoding="utf-8")
    with pytest.raises(soak.OutputPathError, match="input"):
        soak.validate_output_path(clip, protected_paths=[clip])
    assert clip.read_text(encoding="utf-8") == "input"


def test_write_report_json_is_atomic_and_sorted(tmp_path):
    target = tmp_path / "nested" / "report.json"
    report = {"b": 1, "a": {"x": "Tiếng Việt"}}
    written = soak.write_report_json(report, target)
    assert written == target.resolve()
    expected = (
        json.dumps(
            report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    )
    assert target.read_text(encoding="utf-8") == expected
    assert list(target.parent.iterdir()) == [target]

    soak.write_report_json({"a": 2}, target)
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 2}
    assert list(target.parent.iterdir()) == [target]


def test_write_report_json_cleans_temp_on_serialization_or_replace_failure(
    tmp_path, monkeypatch
):
    target = tmp_path / "report.json"
    with pytest.raises(soak.OutputPathError):
        soak.write_report_json({"bad": object()}, target)
    with pytest.raises(soak.OutputPathError):
        soak.write_report_json({"bad": float("nan")}, target)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []

    target.write_text("old", encoding="utf-8")

    def boom(_src, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr(soak.os, "replace", boom)
    with pytest.raises(soak.OutputPathError):
        soak.write_report_json({"new": 1}, target)
    assert target.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.iterdir()) == [target]


def test_run_replay_injected_success_schema_stats_and_cleanup(tmp_path):
    frames = [
        np.zeros((4, 4, 3), np.uint8),
        np.ones((4, 4, 3), np.uint8),
    ]
    bundle = FakePipeline(frames, ["ok", "ok", None, "ok"], advance=0.1)
    logs: list[str] = []
    report, _config = _run_fake(tmp_path, bundle, seconds=0.35, logs=logs)

    assert report["schema_version"] == soak.SCHEMA_VERSION
    assert report["generated_at"].endswith("Z")
    assert report["git"] == {"sha": "abc123", "dirty": False}
    assert report["harness"] == {
        "mode": "offline_clip_replay",
        "components": "injected",
        "pipeline": "v2_metric_3d",
    }
    assert report["config"]["clip"] == "clip.mkv"
    assert report["config"]["donor"] == "donor.png"
    assert report["config"]["model"] == "hyperswap"
    assert report["config"]["provider"] == "auto"
    assert report["config"]["requested_seconds"] == 0.35
    assert report["config"]["max_frames"] is None
    assert report["config"]["start_frame"] == 0
    assert report["config"]["fps_limit"] is None
    assert report["clip"] == {
        "width": None,
        "height": None,
        "source_fps": None,
        "reported_frames": None,
    }

    timing = report["timing"]
    assert timing["actual_seconds"] == pytest.approx(0.4)
    assert timing["total_seconds"] == pytest.approx(0.4)
    assert timing["startup_ms"] == 0.0
    assert timing["first_frame_ms"] > 0.0
    assert timing["first_paste_ms"] == timing["first_frame_ms"]
    assert timing["frames_read"] == 4
    assert timing["frames_processed"] == 4
    assert timing["pasted"] == 3
    assert timing["not_pasted"] == 1
    assert timing["errors"] == 0
    assert timing["error_reasons"] == {}
    assert timing["last_error"] is None
    assert timing["fps"] == pytest.approx(10.0)
    assert timing["frame_ms"] == {
        "count": 4,
        "p50": 100.0,
        "p95": 100.0,
        "mean": 100.0,
        "max": 100.0,
    }
    assert timing["rewinds"] == 1
    assert (
        timing["frames_processed"]
        == timing["pasted"] + timing["not_pasted"] + timing["errors"]
    )

    assert report["tracker"] == {
        "backend": "hybrid_onnx_mediapipe",
        "using_fallback": False,
        "fallback_reason": None,
        "onnx_frames": 3,
        "fallback_frames": 0,
    }
    assert report["providers"]["requested"] == "auto"
    assert report["providers"]["swap"] is None
    assert report["memory"] == {
        "rss_source": "injected",
        "rss_start_mb": 100.0,
        "rss_end_mb": 112.0,
        "rss_delta_mb": 12.0,
        "vram_source": "injected",
        "vram_start_mb": 200.0,
        "vram_end_mb": 260.0,
        "vram_delta_mb": 60.0,
        "vram_total_mb": 6144.0,
    }
    assert report["result"] == {
        "status": "ok",
        "exit_code": 0,
        "exit_reason": None,
        "stop_reason": "seconds",
        "fatal_error": None,
        "interrupted": False,
        "cleanup_errors": [],
    }

    assert [call[1] for call in bundle.render.calls] == [0, 100, 200, 300]
    assert all(call[2] is bundle.foreground for call in bundle.render.calls)
    assert bundle.render.calls[0][0] is frames[0]
    assert bundle.render.calls[1][0] is frames[1]
    assert bundle.render.calls[2][0] is frames[0]
    assert bundle.capture.set_calls == [(1, 0)]
    assert bundle.factory_calls and bundle.factory_calls[0].seconds == 0.35
    bundle.assert_cleaned_up()
    assert any("SOAK start" in line for line in logs)
    assert any("SOAK ready" in line for line in logs)
    assert any("SOAK done status=ok exit=0" in line for line in logs)


@pytest.mark.parametrize("processing_s", [0.001, 0.29])
def test_replay_source_clock_preserves_clip_cadence_across_rewinds(tmp_path, processing_s):
    bundle = FakePipeline([1, 2], ["ok", ValueError("drop")], advance=processing_s)
    config = soak.ReplayConfig(
        clip=tmp_path / "clip.mkv",
        donor=tmp_path / "source.png",
        seconds=5,
        max_frames=6,
        fps=10.0,
    )
    components = bundle.factory(config)
    components.clip_info = {"source_fps": 29.97}
    metrics = soak._replay_loop(
        config, components, bundle.render, bundle.clock.now, bundle.clock.sleep, lambda _: None
    )
    stamps = [call[1] for call in bundle.render.calls]
    assert stamps[0] > 0
    assert [t - stamps[0] for t in stamps] == [0, 33, 67, 100, 133, 167]
    assert metrics["rewinds"] == 2 and metrics["errors"] == 1
    assert metrics["frame_ms"] == pytest.approx([processing_s * 1000] * 6)


def test_run_replay_accounts_for_frame_errors_and_continues(tmp_path):
    frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(3)]
    bundle = FakePipeline(frames, ["ok", RuntimeError("boom"), "ok"], advance=0.05)
    report, _config = _run_fake(tmp_path, bundle, seconds=10.0, max_frames=3)
    timing = report["timing"]
    assert timing["frames_processed"] == 3
    assert timing["pasted"] == 2
    assert timing["not_pasted"] == 0
    assert timing["errors"] == 1
    assert timing["error_reasons"] == {"RuntimeError": 1}
    assert timing["last_error"] == "RuntimeError: boom"
    assert timing["first_frame_ms"] == pytest.approx(50.0)
    assert timing["first_paste_ms"] == pytest.approx(50.0)
    assert report["tracker"]["onnx_frames"] == 2
    assert report["result"]["status"] == "ok"
    assert report["result"]["exit_code"] == 0
    assert report["result"]["stop_reason"] == "max_frames"
    assert report["result"]["fatal_error"] is None
    bundle.assert_cleaned_up()


def test_run_replay_zero_pasted_frames_exits_nonzero(tmp_path):
    frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(2)]
    bundle = FakePipeline(frames, [None, None], advance=0.05)
    report, _config = _run_fake(tmp_path, bundle, seconds=10.0, max_frames=2)
    timing = report["timing"]
    assert timing["frames_processed"] == 2
    assert timing["pasted"] == 0
    assert timing["not_pasted"] == 2
    assert timing["errors"] == 0
    assert report["result"]["status"] == "failed"
    assert report["result"]["exit_code"] == 1
    assert report["result"]["exit_reason"] == "no_frames_pasted"
    assert report["result"]["fatal_error"] is None
    bundle.assert_cleaned_up()


def test_run_replay_consecutive_errors_are_fatal_and_cleanup_runs(tmp_path):
    frames = [np.zeros((2, 2, 3), np.uint8)]
    bundle = FakePipeline(
        frames, [ValueError(f"bad{index}") for index in range(10)], advance=0.01
    )
    report, _config = _run_fake(tmp_path, bundle, seconds=10.0, max_frames=10)
    timing = report["timing"]
    assert timing["frames_processed"] == 5
    assert timing["pasted"] == 0
    assert timing["errors"] == 5
    assert timing["error_reasons"] == {"ValueError": 5}
    assert timing["last_error"] == "ValueError: bad4"
    assert timing["frame_ms"]["count"] == 5
    result = report["result"]
    assert result["status"] == "failed"
    assert result["exit_code"] == 1
    assert result["exit_reason"] == "fatal_error"
    assert result["stop_reason"] == "consecutive_errors"
    assert result["fatal_error"]["type"] == "ConsecutiveFrameErrors"
    assert "5 consecutive frame errors" in result["fatal_error"]["message"]
    bundle.assert_cleaned_up()


def test_run_replay_keyboard_interrupt_cleans_up_and_exits_130(tmp_path):
    frames = [np.zeros((2, 2, 3), np.uint8)]
    bundle = FakePipeline(frames, [KeyboardInterrupt()], advance=0.02)
    report, _config = _run_fake(tmp_path, bundle, seconds=10.0, max_frames=3)
    timing = report["timing"]
    assert timing["frames_processed"] == 1
    assert timing["errors"] == 1
    assert timing["error_reasons"] == {"KeyboardInterrupt": 1}
    assert report["result"]["status"] == "interrupted"
    assert report["result"]["exit_code"] == 130
    assert report["result"]["exit_reason"] == "interrupted"
    assert report["result"]["stop_reason"] == "interrupted"
    assert report["result"]["interrupted"] is True
    assert report["result"]["fatal_error"]["type"] == "KeyboardInterrupt"
    bundle.assert_cleaned_up()


def test_run_replay_setup_failure_reports_fatal_error(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    calls = []

    def factory(config):
        calls.append(config)
        raise RuntimeError("gpu exploded")

    config = soak.ReplayConfig(clip=clip, donor=donor, seconds=1.0, max_frames=1)
    report = soak.run_replay(
        config,
        components_factory=factory,
        clock=FakeClock().now,
        rss_reader=_rss_sequence(50.0, 55.0),
        vram_reader=_vram_sequence(),
        git_info={"sha": "abc123", "dirty": True},
    )
    assert len(calls) == 1
    timing = report["timing"]
    assert timing["frames_processed"] == 0
    assert timing["frames_read"] == 0
    assert timing["pasted"] == 0
    assert report["tracker"]["backend"] is None
    assert report["memory"]["rss_delta_mb"] == 5.0
    result = report["result"]
    assert result["status"] == "failed"
    assert result["exit_code"] == 1
    assert result["exit_reason"] == "fatal_error"
    assert result["stop_reason"] == "setup_error"
    assert result["fatal_error"] == {"type": "RuntimeError", "message": "gpu exploded"}
    assert result["cleanup_errors"] == []


def test_run_replay_unreadable_and_exhausted_clip(tmp_path):
    bundle = FakePipeline([], [], advance=0.05)
    report, _config = _run_fake(tmp_path, bundle, seconds=1.0)
    assert report["timing"]["frames_read"] == 0
    assert report["timing"]["frames_processed"] == 0
    assert report["result"]["exit_code"] == 1
    assert report["result"]["fatal_error"]["type"] == "ClipReadError"
    assert report["result"]["stop_reason"] == "clip_read_failed"
    bundle.assert_cleaned_up()

    frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(2)]
    exhausted = FakePipeline(frames, ["ok", "ok"], advance=0.1, rewindable=False)
    report2, _config2 = _run_fake(tmp_path, exhausted, seconds=10.0)
    assert report2["timing"]["frames_processed"] == 2
    assert report2["timing"]["pasted"] == 2
    assert report2["timing"]["rewinds"] == 0
    assert report2["result"]["stop_reason"] == "clip_exhausted"
    assert report2["result"]["exit_code"] == 0
    exhausted.assert_cleaned_up()


def test_run_replay_fps_pacing_limits_frames_by_deadline(tmp_path):
    frames = [np.zeros((2, 2, 3), np.uint8)]
    bundle = FakePipeline(frames, ["ok"] * 10, advance=0.03125)
    report, _config = _run_fake(tmp_path, bundle, seconds=0.5, fps=8.0)
    timing = report["timing"]
    assert timing["frames_processed"] == 4
    assert timing["pasted"] == 4
    assert timing["actual_seconds"] == pytest.approx(0.5)
    assert timing["fps"] == pytest.approx(8.0)
    assert report["result"]["stop_reason"] == "seconds"
    assert report["result"]["exit_code"] == 0
    assert len(bundle.clock.sleeps) == 4
    assert all(pytest.approx(0.09375) == delay for delay in bundle.clock.sleeps)
    assert sum(bundle.clock.sleeps) == pytest.approx(0.375)
    bundle.assert_cleaned_up()


def test_run_replay_cleanup_failure_is_attempted_and_reported(tmp_path):
    frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(2)]
    bundle = FakePipeline(
        frames, ["ok", "ok"], advance=0.05, process_cls=FailingCloseProcess
    )
    report, _config = _run_fake(tmp_path, bundle, seconds=10.0, max_frames=2)
    assert report["timing"]["pasted"] == 2
    assert report["result"]["status"] == "failed"
    assert report["result"]["exit_code"] == 1
    assert report["result"]["exit_reason"] == "cleanup_error"
    assert report["result"]["cleanup_errors"] == [
        {"step": "process.close", "type": "OSError", "message": "cannot close worker"}
    ]
    assert bundle.process.closed and bundle.process.wait is True
    assert bundle.tracker.closed
    assert bundle.capture.released
    assert bundle.compositor.reset_calls == 1


def test_main_writes_report_json_and_returns_exit_code(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    out = tmp_path / "reports" / "soak.json"
    frames = [np.zeros((4, 4, 3), np.uint8)]
    bundle = FakePipeline(frames, ["ok", "ok"], advance=0.05)
    logs: list[str] = []
    errors: list[str] = []
    before = {
        path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file()
    }
    code = soak.main(
        [
            "--clip",
            str(clip),
            "--donor",
            str(donor),
            "--seconds",
            "5",
            "--max-frames",
            "2",
            "--provider",
            "cpu",
            "--output",
            str(out),
        ],
        components_factory=bundle.factory,
        clock=bundle.clock.now,
        sleep=bundle.clock.sleep,
        rss_reader=_rss_sequence(100.0, 110.0),
        vram_reader=_vram_sequence(200.0, 230.0),
        git_info={"sha": "abc123", "dirty": False},
        log=logs.append,
        err=errors.append,
    )
    assert code == 0
    assert errors == []
    assert out.is_file()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema_version"] == soak.SCHEMA_VERSION
    assert report["harness"]["components"] == "injected"
    assert report["config"]["clip"] == "clip.mkv"
    assert report["config"]["donor"] == "donor.png"
    assert report["config"]["provider"] == "cpu"
    assert report["timing"]["frames_processed"] == 2
    assert report["timing"]["pasted"] == 2
    assert report["timing"]["actual_seconds"] == pytest.approx(0.1)
    assert report["timing"]["fps"] == pytest.approx(20.0)
    assert report["memory"]["rss_delta_mb"] == 10.0
    assert report["memory"]["vram_delta_mb"] == 30.0
    assert report["result"]["exit_code"] == 0
    assert report["result"]["stop_reason"] == "max_frames"
    assert any("SOAK done status=ok exit=0" in line for line in logs)
    after = {
        path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file()
    }
    assert after - before == {out.relative_to(tmp_path)}
    assert list(out.parent.iterdir()) == [out]
    bundle.assert_cleaned_up()


def test_main_failure_still_writes_json_and_returns_nonzero(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    out = tmp_path / "soak_fail.json"
    frames = [np.zeros((4, 4, 3), np.uint8)]
    bundle = FakePipeline(frames, [None, None], advance=0.05)
    errors: list[str] = []
    code = soak.main(
        [
            "--clip",
            str(clip),
            "--donor",
            str(donor),
            "--seconds",
            "5",
            "--max-frames",
            "2",
            "--provider",
            "cpu",
            "--output",
            str(out),
        ],
        components_factory=bundle.factory,
        clock=bundle.clock.now,
        sleep=bundle.clock.sleep,
        rss_reader=_rss_sequence(),
        vram_reader=_vram_sequence(),
        git_info={"sha": "abc123", "dirty": False},
        log=lambda _line: None,
        err=errors.append,
    )
    assert code == 1
    assert errors == []
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["result"]["exit_code"] == 1
    assert report["result"]["exit_reason"] == "no_frames_pasted"
    bundle.assert_cleaned_up()


def test_main_rejects_sensitive_output_and_missing_inputs_without_running(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    bundle = FakePipeline([np.zeros((2, 2, 3), np.uint8)], ["ok"])
    errors: list[str] = []
    sensitive = tmp_path / ".env"
    code = soak.main(
        [
            "--clip",
            str(clip),
            "--donor",
            str(donor),
            "--provider",
            "cpu",
            "--output",
            str(sensitive),
        ],
        components_factory=bundle.factory,
        log=lambda _line: None,
        err=errors.append,
    )
    assert code == 2
    assert any("sensitive" in message for message in errors)
    assert not sensitive.exists()
    assert bundle.factory_calls == []

    errors.clear()
    code = soak.main(
        [
            "--clip",
            str(tmp_path / "missing.mkv"),
            "--donor",
            str(donor),
            "--provider",
            "cpu",
            "--output",
            str(tmp_path / "out.json"),
        ],
        components_factory=bundle.factory,
        log=lambda _line: None,
        err=errors.append,
    )
    assert code == 2
    assert any("clip" in message for message in errors)
    assert not (tmp_path / "out.json").exists()
    assert bundle.factory_calls == []

    json_clip = tmp_path / "clip.json"
    json_clip.write_text("keep", encoding="utf-8")
    errors.clear()
    code = soak.main(
        [
            "--clip",
            str(json_clip),
            "--donor",
            str(donor),
            "--provider",
            "cpu",
            "--output",
            str(json_clip),
        ],
        components_factory=bundle.factory,
        log=lambda _line: None,
        err=errors.append,
    )
    assert code == 2
    assert any("input" in message for message in errors)
    assert json_clip.read_text(encoding="utf-8") == "keep"
    assert bundle.factory_calls == []


def test_main_rejects_bad_cli_arguments_with_exit_code_2(tmp_path, capsys):
    clip, donor = _write_inputs(tmp_path)
    bundle = FakePipeline([], [])
    errors: list[str] = []
    code = soak.main(
        ["--clip", str(clip), "--donor", str(donor), "--seconds", "not-a-number"],
        components_factory=bundle.factory,
        log=lambda _line: None,
        err=errors.append,
    )
    assert code == 2
    assert bundle.factory_calls == []
    captured = capsys.readouterr()
    assert "invalid float value" in captured.err


def test_write_report_json_rejects_unwritable_parent(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(soak.OutputPathError):
        soak.write_report_json({"a": 1}, blocker / "report.json")
    assert blocker.read_text(encoding="utf-8") == "file"


def test_main_write_failure_returns_nonzero(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    bundle = FakePipeline([np.zeros((2, 2, 3), np.uint8)], ["ok"])
    errors: list[str] = []
    code = soak.main(
        [
            "--clip",
            str(clip),
            "--donor",
            str(donor),
            "--seconds",
            "1",
            "--max-frames",
            "1",
            "--provider",
            "cpu",
            "--output",
            str(blocker / "report.json"),
        ],
        components_factory=bundle.factory,
        clock=bundle.clock.now,
        sleep=bundle.clock.sleep,
        rss_reader=_rss_sequence(),
        vram_reader=_vram_sequence(),
        git_info={"sha": "abc123", "dirty": False},
        log=lambda _line: None,
        err=errors.append,
    )
    assert code == 2
    assert any("output" in message.lower() for message in errors)
    assert blocker.read_text(encoding="utf-8") == "file"
    bundle.assert_cleaned_up()


def test_run_replay_rejects_ambiguous_component_injection(tmp_path):
    clip, donor = _write_inputs(tmp_path)
    config = soak.ReplayConfig(clip=clip, donor=donor)
    empty = FakePipeline([], [])
    components = empty.factory(config)
    with pytest.raises(ValueError, match="either"):
        soak.run_replay(
            config,
            components=components,
            components_factory=empty.factory,
        )


def test_fake_clock_sanity():
    clock = FakeClock()
    clock.sleep(0.5)
    assert clock.now() == 0.5
    assert clock.t == 0.5


class _FakeTrackerSession:
    def __init__(self, providers=("CUDAExecutionProvider",)):
        self._providers = list(providers)

    def get_providers(self):
        return list(self._providers)


def _write_fake_model_paths(tmp_path):
    from imageguard.evaluation import face_3dmm

    paths = {spec.key: tmp_path / spec.filename for spec in face_3dmm.MODEL_3D_SPECS}
    for key in ("scrfd", "1k3d68", "2d106det"):
        paths[key].write_bytes(b"fake-model")
    return paths


def _registered_tracker_sessions():
    from imageguard.evaluation import face_3dmm

    return [
        session
        for entries in face_3dmm._ACTIVE_3D_SESSIONS.values()
        for _model, session in entries
    ]


@pytest.mark.parametrize("mode", ["graph", "ordinary", "mediapipe"])
def test_build_real_components_uses_graph_preferred_tracker_and_closes_sessions(
    monkeypatch, tmp_path, mode,
):
    import cv2

    from imageguard.evaluation import (
        face_3dmm,
        insight_tracker,
        live_3d_frame,
        live_swap_process,
        neural_swap,
        tracker_compositor,
    )

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    paths = _write_fake_model_paths(tmp_path)
    monkeypatch.setattr(
        face_3dmm,
        "resolve_3d_model_paths",
        lambda _model_dir=None: paths,
    )
    keys = ["scrfd", "1k3d68", "2d106det"]
    graph_calls, ordinary_calls = [], []
    graph_sessions, ordinary_sessions = {}, {}

    def graph_session(key, path):
        graph_calls.append((key, path))
        if mode == "graph":
            session = _FakeTrackerSession()
            graph_sessions[key] = session
            return session
        raise RuntimeError("graph capture unavailable")

    def ordinary_session(path, *, prefer_gpu=True):
        ordinary_calls.append((path, prefer_gpu))
        if mode == "ordinary":
            session = _FakeTrackerSession()
            ordinary_sessions[path] = session
            return session
        raise RuntimeError("ordinary CUDA unavailable")

    monkeypatch.setattr(insight_tracker, "tracker_graph_session", graph_session)
    monkeypatch.setattr(face_3dmm, "_create_onnx_session", ordinary_session)
    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _model: None)

    class FakeProcess:
        def __init__(self):
            self.prepared = None
            self.closed = None

        def prepare_realtime(self, *args):
            self.prepared = args

        def swap(self, frame, **kwargs):
            return frame, {}

        def close(self, *, wait=False):
            self.closed = wait

    processes = []

    def make_process():
        process = FakeProcess()
        processes.append(process)
        return process

    class FakeCompositor:
        def __init__(self, **kwargs):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1

    class FakeForeground:
        pass

    class FakeCapture:
        def __init__(self, _path):
            self.released = False

        def isOpened(self):
            return True

        def get(self, _prop):
            return 0

        def set(self, _prop, _value):
            return True

        def release(self):
            self.released = True

    captures = []

    def make_capture(path):
        capture = FakeCapture(path)
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", make_capture)
    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", make_process)
    monkeypatch.setattr(tracker_compositor, "FaceTrackerCompositor", FakeCompositor)
    monkeypatch.setattr(live_3d_frame, "LiveForeground", FakeForeground)
    monkeypatch.setattr(live_3d_frame, "render_metric_frame", lambda *a, **k: None)

    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"fake-clip")
    donor = tmp_path / "donor.png"
    donor.write_bytes(b"fake-donor")
    config = soak.ReplayConfig(clip=clip, donor=donor, seconds=1.0, max_frames=1)

    components = soak._build_real_components(config)
    assert graph_calls == [(key, paths[key]) for key in keys]
    expected_providers = {key: ["CUDAExecutionProvider"] for key in keys}
    if mode == "graph":
        assert ordinary_calls == []
        assert components.tracker.backend == "hybrid_onnx_mediapipe"
        assert components.providers["tracker"] == expected_providers
        sessions = list(graph_sessions.values())
    elif mode == "ordinary":
        assert ordinary_calls == [(paths[key], True) for key in keys]
        assert components.tracker.backend == "hybrid_onnx_mediapipe"
        assert components.providers["tracker"] == expected_providers
        sessions = list(ordinary_sessions.values())
    else:
        assert ordinary_calls == [(paths[key], True) for key in keys]
        assert components.tracker.backend == "mediapipe_fallback"
        assert components.tracker.using_fallback is True
        assert components.providers["tracker"] is None
        sessions = []
    assert all(session in _registered_tracker_sessions() for session in sessions)

    cleanup_errors = []
    soak._cleanup_components(components, cleanup_errors)
    assert cleanup_errors == []
    assert processes[0].closed is True
    assert components.tracker.models.sessions == {}
    assert captures[0].released is True
    assert components.compositor.reset_calls == 1
    assert not any(session in _registered_tracker_sessions() for session in sessions)
