"""CLI entry: `python -m imageguard [eval | gui | analyze | ingest ...]`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from imageguard import __version__
from imageguard.forensics.registry import METHOD_SPECS
from imageguard.forensics.registry import load_method as _load_method
from imageguard.services.analysis_service import DEFAULT_METHODS

_DIRECT_CMDS = {"eval", "gui", "analyze", "ingest", "video"}
_METHODS_DEFAULT_STR = ",".join(DEFAULT_METHODS)
_VIDEO_METHODS_DEFAULT_STR = (
    "deepfake_physics,deepfake,deepfake_ml,deepfake_effort,deepfake_screen"
)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) > 1 and not sys.argv[1].startswith("-") and sys.argv[1] not in _DIRECT_CMDS:
        sys.argv.insert(1, "gui")

    _ver = argparse.ArgumentParser(add_help=False)
    _ver.add_argument("--version", action="version",
                      version=f"ImageGuard Forensics v{__version__}")
    ap = argparse.ArgumentParser(prog="imageguard", parents=[_ver])
    sub = ap.add_subparsers(dest="cmd")
    ev = sub.add_parser("eval", help="chạy evaluation trên dataset",
                        parents=[_ver])
    ev.add_argument("--dataset", choices=["synth", "comofod"], required=True)
    ev.add_argument("--root", type=Path, required=True)
    ev.add_argument("--split", choices=["dev", "test"], default="dev")
    ev.add_argument("--methods", default="keypoint,block")
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--out", type=Path, default=Path("reports"))
    gui_p = sub.add_parser("gui", help="mở desktop app (PySide6)", parents=[_ver])
    gui_p.add_argument("image", nargs="?", type=Path, help="ảnh mở sẵn")
    analyze_p = sub.add_parser(
        "analyze",
        help="phân tích một ảnh, in báo cáo JSON (dấu hiệu) ra stdout",
        parents=[_ver],
    )
    analyze_p.add_argument("file", type=Path, help="file ảnh cần phân tích")
    analyze_p.add_argument("--config", type=Path, help="cấu hình ngưỡng cố định dùng khi huấn luyện/đánh giá")
    analyze_p.add_argument("--deepfake-model", type=Path,
                           help="mô hình DIP JSON đã học trên dev; cần --methods deepfake hoặc deepfake_ensemble")
    analyze_p.add_argument(
        "--methods",
        default=_METHODS_DEFAULT_STR,
        metavar="LIST",
        help=(
            "danh sách method, phân cách bằng dấu phẩy "
            f"(mặc định: {_METHODS_DEFAULT_STR}; "
            f"hợp lệ: {', '.join(sorted(METHOD_SPECS))})"
        ),
    )
    analyze_p.add_argument(
        "--no-persist",
        action="store_true",
        help="không ghi cơ sở dữ liệu hay artifacts",
    )
    analyze_p.add_argument(
        "--fusion-policy",
        choices=["any", "corroborated"],
        default="any",
        help="luật gộp verdict ('any' mặc định, hoặc 'corroborated' hạ cảnh báo keypoint đơn lẻ)",
    )
    video_p = sub.add_parser(
        "video",
        help=("quét deepfake từng khung trên file video, in báo cáo JSON "
              "ra stdout (không lưu DB)"),
        parents=[_ver],
    )
    video_p.add_argument("file", type=Path, help="file video cần quét (mp4/avi/mkv…)")
    video_p.add_argument(
        "--methods",
        default=_VIDEO_METHODS_DEFAULT_STR,
        metavar="LIST",
        help=(
            "danh sách method dò deepfake, phân cách bằng dấu phẩy "
            f"(mặc định: {_VIDEO_METHODS_DEFAULT_STR}; "
            f"hợp lệ: {', '.join(sorted(METHOD_SPECS))})"
        ),
    )
    video_p.add_argument(
        "--max-frames",
        type=int,
        default=48,
        metavar="N",
        help="số khung tối đa lấy mẫu chia đều (mặc định 48, trần 600)",
    )
    video_p.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help=(
            "file JSON calibration (scripts/calibrate_video_deepfake.py) — "
            "áp ngưỡng đã hiệu chuẩn cho bộ dò, không sửa thresholds.yaml"
        ),
    )
    ingest_p = sub.add_parser("ingest", help="theo dõi thư mục ảnh tĩnh", parents=[_ver])
    ingest_sub = ingest_p.add_subparsers(dest="ingest_mode", required=True)
    for mode in ("watch", "once"):
        mode_p = ingest_sub.add_parser(mode, parents=[_ver])
        mode_p.add_argument("directory", type=Path)
        mode_p.add_argument("--config", type=Path, help="tệp cấu hình ingest")
    args = ap.parse_args()

    if args.cmd in (None, "gui"):
        try:
            from imageguard.ui.app import main as gui_main
        except ImportError as e:
            print(f"GUI khong kha dung ({e}); dung: python -m imageguard eval --help")
            return
        sys.exit(gui_main(getattr(args, "image", None)))

    if args.cmd == "eval":
        from imageguard.core.config import load_thresholds
        from imageguard.evaluation.comofod import CoMoFoDAdapter
        from imageguard.evaluation.datasets import SynthAdapter
        from imageguard.evaluation.runner import run_eval

        specs = [m.strip() for m in args.methods.split(",") if m.strip()]
        if not specs:
            valid = ", ".join(sorted(METHOD_SPECS))
            print(
                "error: --methods must name at least one method; valid: "
                f"{valid}",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
        methods = []
        for spec in specs:
            try:
                methods.append(_load_method(spec))
            except KeyError:
                valid = ", ".join(sorted(METHOD_SPECS))
                print(
                    f"error: unknown eval method {spec!r}; valid: {valid}",
                    file=sys.stderr,
                )
                raise SystemExit(2) from None

        # run_eval accumulates results per method name, so a repeated name
        # would double-count samples and metrics for that method.
        duplicates = [name for name in dict.fromkeys(specs) if specs.count(name) > 1]
        if duplicates:
            names = ", ".join(repr(name) for name in duplicates)
            print(
                f"error: duplicate eval method(s): {names}; "
                "each method may be named at most once",
                file=sys.stderr,
            )
            raise SystemExit(2) from None

        cfg = load_thresholds()
        adapter = (SynthAdapter(args.root) if args.dataset == "synth"
                   else CoMoFoDAdapter(args.root))
        report = run_eval(adapter, methods, cfg, args.split, args.seed)
        jp, cp = report.save(args.out)
        print(f"experiment_id: {report.experiment_id}")
        print(f"saved: {jp} | {cp}")
        for name, d in report.per_method.items():
            print(f"  {name}: f1={d['f1']} iou_macro={d['pixel_macro']['iou']} "
                  f"n={d['n']} excl={d['n_excluded']} inconc={d['n_inconclusive']} "
                  f"na={d['n_not_applicable']} err={d['n_error']}")
        return

    if args.cmd == "analyze":
        _run_analyze_command(args)
        return

    if args.cmd == "video":
        _run_video_command(args)
        return

    if args.cmd == "ingest":
        from imageguard.ingest.commands import run_ingest

        raise SystemExit(
            run_ingest(args.ingest_mode, args.directory, args.config)
        )
    print(f"ImageGuard Forensics v{__version__} — python -m imageguard eval --help")


def _run_analyze_command(args: argparse.Namespace) -> None:
    from yaml import YAMLError

    from imageguard.core.config import load_thresholds
    from imageguard.core.errors import ErrorResult
    from imageguard.core.models import ForensicReport
    from imageguard.core.paths import data_root
    from imageguard.services.analysis_service import (
        AnalysisRequest,
        AnalysisService,
        reclaim_orphan_artifacts,
        report_to_dict,
    )
    from imageguard.storage.artifacts import ArtifactStore
    from imageguard.storage.db import make_session_factory
    from imageguard.storage.repository import AnalysisRepository, ImageRepository

    try:
        cfg = load_thresholds(getattr(args, "config", None))
    except (OSError, ValueError, YAMLError) as error:
        print(f"error: cannot load configuration: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods:
        methods = list(DEFAULT_METHODS)
    for m in methods:
        if m not in METHOD_SPECS:
            valid = ", ".join(sorted(METHOD_SPECS))
            print(
                f"error: unknown analyze method {m!r}; valid: {valid}",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
    duplicates = [name for name in dict.fromkeys(methods) if methods.count(name) > 1]
    if duplicates:
        names = ", ".join(repr(name) for name in duplicates)
        print(
            f"error: duplicate analyze method(s): {names}; "
            "each method may be named at most once",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    model_path = getattr(args, "deepfake_model", None)
    model_sha256 = None
    if model_path is not None:
        from imageguard.forensics.auxiliary.deepfake_model import (
            config_digest,
            load_model,
        )

        if not {"deepfake", "deepfake_ensemble"} & set(methods):
            print("error: --deepfake-model requires --methods deepfake or deepfake_ensemble", file=sys.stderr)
            raise SystemExit(2)
        try:
            model = load_model(model_path, expected_config_sha256=config_digest(cfg.raw))
            model_sha256 = model["model_sha256"]
        except (OSError, ValueError) as error:
            print(f"error: cannot use deepfake model: {error}", file=sys.stderr)
            raise SystemExit(2) from error

    sf = None
    if args.no_persist:
        svc = AnalysisService(cfg)
    else:
        root = data_root()
        db_path = root / "imageguard.db"
        sf = make_session_factory(db_path)
        store = ArtifactStore(root / "artifacts")
        analyses_repo = AnalysisRepository(sf)
        # Thu hồi dir mồ côi từ crash lần trước (fail-closed, không xóa gì
        # khi DB không đọc được).
        reclaim_orphan_artifacts(store, analyses_repo)
        svc = AnalysisService(cfg, ImageRepository(sf), analyses_repo, store)

    try:
        req = AnalysisRequest(
            path=args.file,
            methods=methods,
            deepfake_model_path=model_path,
            deepfake_model_sha256=model_sha256,
            fusion_policy=getattr(args, "fusion_policy", "any"),
        )
        result = svc.analyze(req)
    finally:
        if sf is not None:
            bind = sf.kw.get("bind")
            if bind is not None:
                bind.dispose()

    if isinstance(result, ForensicReport):
        payload = report_to_dict(result)
        print(json.dumps(payload, ensure_ascii=False, default=str, indent=1))
        sys.exit(0)
    if isinstance(result, ErrorResult):
        err_payload = {
            "code": result.code.value,
            "message": result.message,
            "detail": result.detail,
        }
        print(json.dumps(err_payload, ensure_ascii=False, default=str, indent=1))
        sys.exit(1)
    print(json.dumps(
        {"code": "INTERNAL", "message": "Unexpected result type",
         "detail": {"type": type(result).__name__}},
        ensure_ascii=False, default=str, indent=1,
    ))
    sys.exit(1)


def _run_video_command(args: argparse.Namespace) -> None:
    """Quét deepfake từng khung trên video — JSON ra stdout, không persist."""
    from yaml import YAMLError

    from imageguard.core.config import load_thresholds
    from imageguard.core.errors import ErrorResult
    from imageguard.forensics.video import (
        VideoDeepfakeScanner,
        video_scan_report_to_dict,
    )

    try:
        cfg = load_thresholds(getattr(args, "config", None))
    except (OSError, ValueError, YAMLError) as error:
        print(f"error: cannot load configuration: {error}", file=sys.stderr)
        raise SystemExit(2) from error

    calibration = None
    overrides = None
    calib_path = getattr(args, "calibration", None)
    if calib_path is not None:
        from imageguard.core.config import clone_with_overrides

        try:
            calibration = json.loads(Path(calib_path).read_text(encoding="utf-8"))
            overrides = calibration.get("recommended_overrides") or {}
            cfg = clone_with_overrides(cfg, overrides)
        except (OSError, ValueError, TypeError) as error:
            print(f"error: cannot load calibration: {error}", file=sys.stderr)
            raise SystemExit(2) from error
        if calibration.get("kind") != "video_deepfake_calibration":
            print("error: file không phải video_deepfake_calibration", file=sys.stderr)
            raise SystemExit(2)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    max_frames = int(args.max_frames)
    if max_frames < 1:
        print("error: --max-frames must be >= 1", file=sys.stderr)
        raise SystemExit(2)

    scanner = VideoDeepfakeScanner(cfg)
    try:
        result = scanner.scan(args.file, methods=methods, max_frames=max_frames)
    except Exception as exc:  # noqa: BLE001 - ranh giới CLI: mọi lỗi engine phải ra JSON, không traceback
        print(json.dumps(
            {
                "code": "INTERNAL",
                "message": "video scan lỗi không phân loại được",
                "detail": {"type": type(exc).__name__},
            },
            ensure_ascii=False, default=str, indent=1,
        ))
        sys.exit(1)

    if isinstance(result, ErrorResult):
        err_payload = {
            "code": result.code.value,
            "message": result.message,
            "detail": result.detail,
        }
        print(json.dumps(err_payload, ensure_ascii=False, default=str, indent=1))
        sys.exit(1)

    payload = video_scan_report_to_dict(result)
    if calibration is not None:
        payload["calibration"] = {
            "file": Path(calib_path).name,
            "overrides": overrides,
        }
    print(json.dumps(
        payload, ensure_ascii=False, default=str, indent=1,
    ))
    sys.exit(0)


if __name__ == "__main__":
    main()
