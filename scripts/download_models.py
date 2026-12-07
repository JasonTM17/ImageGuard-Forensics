"""Tải và xác thực 5 tệp trọng số ONNX tùy chọn từ GitHub Release (`models-v0.2`).

Mỗi tệp được kiểm tra kích thước byte chính xác và băm SHA-256 trước khi đặt vào
``models/``. Không tự chạy lúc phân tích — chỉ chạy khi người dùng chủ động gọi
script này để tải ngoại tuyến một lần.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import ssl
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_RELEASE_REPO = "JasonTM17/ImageGuard-Forensics"
DEFAULT_RELEASE_TAG = "models-v0.2"
_CHUNK_BYTES = 1024 * 1024
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    filename: str
    size: int
    sha256: str
    license_note: str
    role: str
    source_note: str = ""


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yunet",
        filename="face_detection_yunet_2023mar.onnx",
        size=232_589,
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        license_note="MIT (OpenCV Zoo)",
        role="Face + 5-landmark detection (YuNet)",
    ),
    ModelSpec(
        key="genconvit",
        filename="genconvit_ed_inference.onnx",
        size=122_433_215,
        sha256="59605cda6b03322d1c2d892b4ba058d0a004b6c79b886fdbc2f420c897f7b9ae",
        license_note="CC BY-NC 4.0 (phi thương mại)",
        role="Deepfake classifier (deepfake_ml)",
    ),
    ModelSpec(
        key="coc",
        filename="coc_xception_screen_deepfake.onnx",
        size=83_165_816,
        sha256="800dff109c5bbb165b9b0404e1e1207bc521ec75fc51926247cbae2abe271b1e",
        license_note="CC BY-NC 4.0 (phi thương mại)",
        role="Screen-recapture deepfake (deepfake_screen)",
    ),
    ModelSpec(
        key="nafnet",
        filename="deblurring_nafnet_2025may.onnx",
        size=91_736_251,
        sha256="07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587",
        license_note="MIT (OpenCV Zoo)",
        role="Deblurring viewer (Enhance tab)",
    ),
    ModelSpec(
        key="lama",
        filename="lama_fp32.onnx",
        size=208_044_816,
        sha256="1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        license_note="Apache-2.0 (LaMa upstream)",
        role="Synthetic inpainting generator (ModelForge)",
    ),
)

OPTIONAL_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="effort",
        filename="deepfake_effort_clip_l14.onnx",
        size=606_827_883,
        sha256="1fadad09e1a63878f5b9ee26a17d084180650c5cf9077531bf2412449d799a44",
        license_note="CLIP / Effort FF++ — nghiên cứu phi thương mại (ADR-048)",
        role="Deepfake CLIP ViT-L/14 SVD (deepfake_effort)",
        source_note=(
            "Checkpoint gốc: huggingface.co/boom2511/effort "
            "(effort_clip_L14_trainOn_FaceForensic.pth); xuất ONNX FP16 vào "
            "models/deepfake_effort_clip_l14.onnx (xem docs/third-party-models.md §7.1)."
        ),
    ),
    ModelSpec(
        key="trufor",
        filename="splicing_trufor.onnx",
        size=138_940_233,
        sha256="47b7eeb809a0d450a6debd2319f2d107160951ec3837ad9a8a7164615b31e9c1",
        license_note="GRIP-UNINA Non-Profit License — nghiên cứu / học thuật (ADR-050)",
        role="Splicing localization RGB + Noiseprint++ (splicing_trufor)",
        source_note=(
            "Checkpoint gốc: grip-unina/TruFor (trufor.pth.tar); xuất ONNX FP16 vào "
            "models/splicing_trufor.onnx (xem docs/third-party-models.md §7.3)."
        ),
    ),
    ModelSpec(
        key="sbi",
        filename="deepfake_sbi_efficientnet_b0.onnx",
        size=16_034_277,
        sha256="699a4124d479d7e28258b2f986c7af9a0c4b782fbc90449bf7255dea39c41a40",
        license_note="Tự huấn luyện trên CelebA-HQ — nghiên cứu phi thương mại",
        role="Self-Blended Images EfficientNet-B0 (deepfake_sbi)",
        source_note=(
            "Tự huấn luyện theo Shiohara & Yamasaki (CVPR 2022) bằng "
            "scripts/train_sbi_detector.py trên CelebA-HQ rồi xuất "
            "models/deepfake_sbi_efficientnet_b0.onnx (xem docs/third-party-models.md §7.2)."
        ),
    ),
)

_SPEC_BY_KEY = {spec.key: spec for spec in (*MODEL_SPECS, *OPTIONAL_MODEL_SPECS)}


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Từ chối mọi HTTP redirect hạ cấp xuống HTTP thường."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise ValueError(f"chặn redirect không phải HTTPS: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify_local_file(path: Path, spec: ModelSpec) -> tuple[bool, str]:
    """Kiểm tra file cục bộ khớp đúng ``size`` và ``sha256`` đã pin."""
    if not path.is_file():
        return False, "missing"
    try:
        actual_size = path.stat().st_size
    except OSError as exc:
        return False, f"stat_error:{type(exc).__name__}"
    if actual_size != spec.size:
        return False, f"size_mismatch ({actual_size} != {spec.size})"
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    actual_sha = digest.hexdigest()
    if actual_sha != spec.sha256:
        return False, f"sha256_mismatch ({actual_sha[:16]} != {spec.sha256[:16]})"
    return True, "ok"


def release_asset_url(repo: str, tag: str, filename: str) -> str:
    """Tạo HTTPS URL tải trực tiếp asset từ GitHub Release."""
    if not _REPO_RE.fullmatch(repo):
        raise ValueError(f"repo GitHub không hợp lệ: {repo!r}")
    if not _TAG_RE.fullmatch(tag):
        raise ValueError(f"tag Release không hợp lệ: {tag!r}")
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise ValueError(f"tên tệp không hợp lệ: {filename!r}")
    return f"https://github.com/{repo}/releases/download/{tag}/{filename}"


def _safe_dest_path(models_dir: Path, filename: str) -> Path:
    root = models_dir.resolve()
    dest = (root / filename).resolve()
    if dest.parent != root or dest.name != filename:
        raise ValueError(f"đường dẫn đích vượt khỏi models_dir: {dest}")
    return dest


def download_one(
    spec: ModelSpec,
    models_dir: Path,
    *,
    repo: str = DEFAULT_RELEASE_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    force: bool = False,
    timeout: float = 60.0,
    opener: urllib.request.OpenerDirector | None = None,
) -> str:
    """Tải một model nếu chưa hợp lệ; kiểm tra size + SHA-256 trước khi đổi tên."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = _safe_dest_path(models_dir, spec.filename)
    if not force:
        ok, _reason = verify_local_file(dest, spec)
        if ok:
            return "verified_existing"

    url = release_asset_url(repo, tag, spec.filename)
    if opener is None:
        ctx = ssl.create_default_context()
        opener = urllib.request.build_opener(
            _HttpsOnlyRedirectHandler(),
            urllib.request.HTTPSHandler(context=ctx),
        )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ImageGuard-ModelFetcher/1.0"},
    )
    tmp_path: Path | None = None
    digest = hashlib.sha256()
    written = 0
    try:
        with opener.open(req, timeout=timeout) as resp:
            final_url = getattr(resp, "geturl", lambda: url)()
            if urllib.parse.urlsplit(str(final_url)).scheme.lower() != "https":
                raise ValueError(f"URL phản hồi không dùng HTTPS: {final_url!r}")
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{spec.key}-",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                while True:
                    chunk = resp.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > spec.size:
                        raise ValueError(
                            f"{spec.filename}: vượt kích thước pin ({written} > {spec.size})"
                        )
                    digest.update(chunk)
                    tmp_fh.write(chunk)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
        if written != spec.size:
            raise ValueError(
                f"{spec.filename}: kích thước tải không khớp ({written} != {spec.size})"
            )
        actual_sha = digest.hexdigest()
        if actual_sha != spec.sha256:
            raise ValueError(
                f"{spec.filename}: SHA-256 không khớp ({actual_sha} != {spec.sha256})"
            )
        os.replace(tmp_path, dest)
        tmp_path = None
        return "downloaded"
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def select_specs(
    only: str | None,
    *,
    skip_lama: bool,
    include_optional: bool = False,
) -> list[ModelSpec]:
    """Lọc danh sách model cần xử lý theo tham số CLI."""
    if only:
        keys = [k.strip().lower() for k in only.split(",") if k.strip()]
        if not keys:
            raise ValueError("tham số --only không được rỗng")
        unknown = [k for k in keys if k not in _SPEC_BY_KEY]
        if unknown:
            valid = ", ".join(sorted(_SPEC_BY_KEY))
            raise ValueError(f"model không hợp lệ: {unknown}; hợp lệ: {valid}")
        specs = [_SPEC_BY_KEY[k] for k in dict.fromkeys(keys)]
    else:
        specs = list(MODEL_SPECS)
        if include_optional:
            specs.extend(OPTIONAL_MODEL_SPECS)
    if skip_lama:
        specs = [s for s in specs if s.key != "lama"]
    return specs


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--repo", default=DEFAULT_RELEASE_REPO)
    ap.add_argument("--tag", default=DEFAULT_RELEASE_TAG)
    ap.add_argument(
        "--only",
        help="chỉ chọn một số model theo key (yunet,genconvit,coc,nafnet,lama,effort,trufor,sbi)",
    )
    ap.add_argument(
        "--include-optional",
        action="store_true",
        help="bao gồm các model SOTA tùy chọn (effort, trufor, sbi)",
    )
    ap.add_argument(
        "--skip-lama",
        action="store_true",
        help="bỏ qua lama_fp32.onnx (~208 MB, chỉ dùng sinh dữ liệu ModelForge)",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="chỉ kiểm tra SHA-256 và kích thước các file hiện có trong models/",
    )
    ap.add_argument("--force", action="store_true", help="tải lại kể cả khi file đã khớp SHA-256")
    args = ap.parse_args(argv)

    try:
        specs = select_specs(
            args.only,
            skip_lama=args.skip_lama,
            include_optional=args.include_optional,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    all_ok = True
    for spec in specs:
        dest = _safe_dest_path(args.models_dir, spec.filename)
        if args.verify_only:
            ok, reason = verify_local_file(dest, spec)
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {spec.filename} ({spec.size:,} B) — {reason}")
            if not ok:
                if spec.source_note:
                    print(f"       nguồn: {spec.source_note}")
                all_ok = False
            continue
        try:
            action = download_one(
                spec,
                args.models_dir,
                repo=args.repo,
                tag=args.tag,
                force=args.force,
            )
            print(
                f"[PASS] {spec.filename} — {action} ({spec.size:,} B, "
                f"SHA-256 {spec.sha256[:12]}…, {spec.license_note})"
            )
        except (OSError, urllib.error.URLError, ValueError) as exc:
            print(f"[FAIL] {spec.filename} — {type(exc).__name__}: {exc}", file=sys.stderr)
            if spec.source_note:
                print(f"       nguồn: {spec.source_note}", file=sys.stderr)
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
