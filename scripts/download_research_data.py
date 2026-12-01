"""Tải và giải nén an toàn dữ liệu tổng hợp & báo cáo benchmark cho đồng nghiệp.

Tải từ GitHub Release ``research-data-v0.2`` với kiểm tra HTTPS, kích thước byte,
mã băm SHA-256 và chống Zip-Slip / symlink khi giải nén. Không phân phối lại các
bộ dữ liệu bên thứ ba có điều khoản hạn chế (CASIA, CoMoFoD, CoC) hay ảnh camera thật.
"""

from __future__ import annotations

import argparse
import os
import stat
import sys
import tempfile
import urllib.error
import zipfile
from pathlib import Path, PurePosixPath

try:
    from scripts.download_models import DEFAULT_RELEASE_REPO, ModelSpec, download_one
except ModuleNotFoundError:
    from download_models import DEFAULT_RELEASE_REPO, ModelSpec, download_one

DEFAULT_DATA_TAG = "research-data-v0.2"

DATA_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="synthetic",
        filename="synthetic-benchmarks-v0.2.zip",
        size=18_415_639,
        sha256="8084c16d4fc75a9bc3c13e863dfeaeda64e1d64b89201215bed0494df7513835",
        license_note="MIT (ImageGuard synthetic output)",
        role="synth_eval + modelforge_audit_train_fixed + modelforge_audit_holdout_fixed",
    ),
    ModelSpec(
        key="reports",
        filename="research-reports-v0.2.zip",
        size=49_398,
        sha256="4ea7e5476a1107b0a2f27a4e21fad2e0d0a1ee68fe21466955833adc5e12d8c1",
        license_note="MIT (ImageGuard audit & benchmark outputs)",
        role="reports/* + docs/evidence/cloud_stability_2026-11-27.json + verify_deepfake_ml_samples.py",
    ),
)

_SPEC_BY_KEY = {spec.key: spec for spec in DATA_SPECS}


def safe_extract_zip(zip_path: Path, dest_root: Path, *, force: bool = False) -> tuple[int, int]:
    """Giải nén ZIP an toàn (chặn path traversal, drive prefix và symlink)."""
    root = dest_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename.replace("\\", "/")
            posix = PurePosixPath(raw_name)
            if (
                not raw_name
                or posix.is_absolute()
                or ":" in raw_name
                or ".." in posix.parts
                or any(part in {"", "."} for part in posix.parts if raw_name != "./")
            ):
                if info.is_dir() and raw_name.endswith("/"):
                    clean_parts = [p for p in posix.parts if p not in {"", "."}]
                    if ".." in clean_parts or any(":" in p for p in clean_parts):
                        raise ValueError(f"đường dẫn không hợp lệ trong zip: {info.filename!r}")
                else:
                    raise ValueError(f"đường dẫn không hợp lệ trong zip: {info.filename!r}")

            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"từ chối symlink trong zip: {info.filename!r}")

            target = (root / Path(*posix.parts)).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"entry thoát khỏi thư mục đích: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            if target.exists() and not force:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=".unzip-",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                try:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        tmp_fh.write(chunk)
                    tmp_fh.flush()
                    os.fsync(tmp_fh.fileno())
                except BaseException:
                    tmp_fh.close()
                    tmp_path.unlink(missing_ok=True)
                    raise
            os.replace(tmp_path, target)
            written += 1
    return written, skipped


def select_data_specs(only: str | None) -> list[ModelSpec]:
    """Chọn gói dữ liệu theo tham số ``--only``."""
    if not only:
        return list(DATA_SPECS)
    keys = [k.strip().lower() for k in only.split(",") if k.strip()]
    unknown = [k for k in keys if k not in _SPEC_BY_KEY]
    if unknown or not keys:
        valid = ", ".join(sorted(_SPEC_BY_KEY))
        raise ValueError(f"gói dữ liệu không hợp lệ: {only!r}; hợp lệ: {valid}")
    return [_SPEC_BY_KEY[k] for k in dict.fromkeys(keys)]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest-root", type=Path, default=Path("."))
    ap.add_argument("--repo", default=DEFAULT_RELEASE_REPO)
    ap.add_argument("--tag", default=DEFAULT_DATA_TAG)
    ap.add_argument("--only", help="chọn gói: synthetic,reports")
    ap.add_argument("--cache-dir", type=Path, help="thư mục giữ bản zip tải về (mặc định: tạm)")
    ap.add_argument("--force", action="store_true", help="ghi đè file đã có nếu trùng tên")
    args = ap.parse_args(argv)

    try:
        specs = select_data_specs(args.only)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    all_ok = True
    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="ig-data-")
        if args.cache_dir is None
        else None
    )
    try:
        cache_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.cache_dir
        assert cache_dir is not None
        for spec in specs:
            try:
                download_one(
                    spec,
                    cache_dir,
                    repo=args.repo,
                    tag=args.tag,
                    force=args.force,
                )
                zip_path = cache_dir / spec.filename
                written, skipped = safe_extract_zip(zip_path, args.dest_root, force=args.force)
                print(
                    f"[PASS] {spec.filename} ({spec.size:,} B, SHA-256 {spec.sha256[:12]}…) "
                    f"→ giải nén {written} tệp, bỏ qua {skipped} tệp đã tồn tại"
                )
            except (OSError, urllib.error.URLError, ValueError, zipfile.BadZipFile) as exc:
                print(f"[FAIL] {spec.filename} — {type(exc).__name__}: {exc}", file=sys.stderr)
                all_ok = False
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
