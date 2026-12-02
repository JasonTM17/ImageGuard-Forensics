"""Tải & xác thực mẫu video deepfake CÓ NHÃN từ dataset SDFVD (HuggingFace).

Nguồn: ``Hemgg/SDFVD-video-dataset`` — SDFVD (Small Deepfake Video Dataset):
106 clip (53 thật + 53 giả face-swap Remaker AI), video thật nguồn Pexels,
720p, ~4–5s mỗi clip. Repo KHÔNG gated; mô tả dataset và license xem trang
dataset. Không phân phối lại ngoài máy local của người chạy (data/ gitignored).

Chạy:
  python scripts/fetch_deepfake_video_samples.py            # tải/verify 8 mẫu
  python scripts/fetch_deepfake_video_samples.py --check    # chỉ verify sha256
  python scripts/fetch_deepfake_video_samples.py --scan     # quét labeled:
      # với từng cặp (real vs fake cùng nguồn) bằng VideoDeepfakeScanner
      # và in bảng phát hiện + ghi evidence JSON vào data/video_demo/

Mỗi tệp được pin KÍCH THƯỚC + SHA-256; sai một byte là từ chối. HTTPS-only
redirect handler giữ đúng chuẩn ``download_models.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imageguard import __version__
from imageguard.core.paths import data_root

DATASET_URL = "https://huggingface.co/datasets/Hemgg/SDFVD-video-dataset/resolve/main"
DATASET_PAGE = "https://huggingface.co/datasets/Hemgg/SDFVD-video-dataset"
_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class SampleSpec:
    label: str  # "real" | "fake"
    remote: str  # path trong repo HF (Real/v13.mp4 | Fake/vs13.mp4)
    filename: str
    size: int
    sha256: str
    pair_id: int  # id video nguồn — real N và fake vsN cùng nguồn


# 4 cặp đầu của SDFVD (khớp đôi theo pair_id), pin sau lần tải đầu 2026-12-02.
SAMPLE_SPECS: tuple[SampleSpec, ...] = (
    SampleSpec("real", "Real/v13.mp4", "sdfvd_real_v13.mp4", 417_111,
               "332f81bb7826da7a2cf19bb6c09ab2bb9616252178fff3e1cad51e866b844d83", 13),
    SampleSpec("fake", "Fake/vs13.mp4", "sdfvd_fake_vs13.mp4", 409_410,
               "9139bed22150de7a261d15d9d7870f4608e2c15af0ced354664c8bd2a84b38a9", 13),
    SampleSpec("real", "Real/v14.mp4", "sdfvd_real_v14.mp4", 1_706_910,
               "84877c7476843e767f9334fb6adf20699ed9a82149d32556a5fa3d5a2a98c11f", 14),
    SampleSpec("fake", "Fake/vs14.mp4", "sdfvd_fake_vs14.mp4", 1_690_970,
               "e661c7067d338b6cb1feed574f0e2c5238535d59084afced17398273e073447b", 14),
    SampleSpec("real", "Real/v16.mp4", "sdfvd_real_v16.mp4", 1_889_852,
               "5dcbbe3d3216fa1fa052806f33530e37c341e0afbfa476adc9b9999cc96113a0", 16),
    SampleSpec("fake", "Fake/vs16.mp4", "sdfvd_fake_vs16.mp4", 1_804_164,
               "39e852748a5f7e352fcf04cb0414cf8b5c2ee66b39c07089143be90d2f457825", 16),
    SampleSpec("real", "Real/v17.mp4", "sdfvd_real_v17.mp4", 1_247_917,
               "64d9c8753cfbcb7badc9ea37d2ed01e11f134e0a6dca6016f6a56237e778c9e7", 17),
    SampleSpec("fake", "Fake/vs17.mp4", "sdfvd_fake_vs17.mp4", 1_045_503,
               "5a40522491626ddf6b1aa89c48507a48ba4882ec6bb797a3b7cbe7476708d428", 17),
)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise ValueError(f"chặn redirect không phải HTTPS: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def samples_dir() -> Path:
    return data_root() / "external" / "deepfake_videos"


def _verify(path: Path, spec: SampleSpec) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    if path.stat().st_size != spec.size:
        return False, f"size_mismatch ({path.stat().st_size} != {spec.size})"
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            digest.update(chunk)
    if digest.hexdigest() != spec.sha256:
        return False, "sha256_mismatch"
    return True, "ok"


def fetch_spec(spec: SampleSpec, dest_dir: Path, force: bool = False) -> str:
    """Tải một mẫu nếu chưa hợp lệ; kiểm size + sha256 trước khi đổi tên."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec.filename
    ok, _reason = _verify(dest, spec)
    if ok and not force:
        return "verified_existing"
    if dest.resolve().parent != dest_dir.resolve():
        raise ValueError(f"đường dẫn đích vượt khỏi thư mục mẫu: {dest}")

    url = f"{DATASET_URL}/{urllib.parse.quote(spec.remote)}"
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(
        _HttpsOnlyRedirectHandler(), urllib.request.HTTPSHandler(context=ctx),
    )
    req = urllib.request.Request(
        url, headers={"User-Agent": "ImageGuard-SampleFetcher/1.0"},
    )
    digest = hashlib.sha256()
    written = 0
    tmp_path: Path | None = None
    try:
        with opener.open(req, timeout=120) as resp:
            final = str(getattr(resp, "geturl", lambda: url)())
            if urllib.parse.urlsplit(final).scheme.lower() != "https":
                raise ValueError(f"URL phản hồi không HTTPS: {final!r}")
            with tempfile.NamedTemporaryFile(
                dir=dest.parent, prefix=f".{spec.filename}-", suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                while True:
                    chunk = resp.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > spec.size:
                        raise ValueError(f"{spec.filename}: vượt size pin")
                    digest.update(chunk)
                    tmp_fh.write(chunk)
                tmp_fh.flush()
        if written != spec.size:
            raise ValueError(f"{spec.filename}: size tải {written} != pin {spec.size}")
        if digest.hexdigest() != spec.sha256:
            raise ValueError(f"{spec.filename}: sha256 không khớp pin")
        tmp_path.replace(dest)
        return "downloaded"
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def scan_samples(dest_dir: Path, out_dir: Path, max_frames: int = 12) -> dict:
    """Quét từng video mẫu có nhãn → bảng phát hiện + evidence JSON."""
    from imageguard.core.config import load_thresholds
    from imageguard.forensics.video import (
        VideoDeepfakeScanner,
        video_scan_report_to_dict,
    )

    scanner = VideoDeepfakeScanner(load_thresholds())
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for spec in SAMPLE_SPECS:
        path = dest_dir / spec.filename
        ok, reason = _verify(path, spec)
        if not ok:
            raise SystemExit(f"mẫu {spec.filename} chưa sẵn sàng ({reason}) — chạy fetch trước")
        scan = scanner.scan(path, methods=["deepfake", "deepfake_ml"], max_frames=max_frames)
        payload = video_scan_report_to_dict(scan) if not hasattr(scan, "code") else {
            "error": str(scan),
        }
        payload["label"] = spec.label
        payload["pair_id"] = spec.pair_id
        results.append(payload)
        n_susp = payload.get("suspicious_frames", 0)
        n = payload.get("sampled_frames", 0)
        mean_ml = (payload.get("per_method", {}).get("deepfake_ml", {}) or {}).get("mean_score")
        print(f"  {spec.label:>4s} {spec.filename:<26s} "
              f"{payload.get('overall_screening', '?'):<22s} "
              f"{n_susp}/{n} khung  GenConViT TB "
              f"{'—' if mean_ml is None else f'{mean_ml:.3f}'}")

    by_label: dict[str, list[dict]] = {"real": [], "fake": []}
    for r in results:
        by_label.setdefault(r.get("label", "?"), []).append(r)

    def _hit(leg: list[dict]) -> str:
        if not leg:
            return "—"
        hits = sum(1 for r in leg if r.get("overall_screening") == "suspicious_indication")
        return f"{hits}/{len(leg)}"

    summary = {
        "kind": "sdfvd_labeled_video_scan",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "dataset": DATASET_PAGE,
        "n_pairs": len({s.pair_id for s in SAMPLE_SPECS}),
        "max_frames_per_video": max_frames,
        "video_level_hits": {
            "real_suspicious": _hit(by_label.get("real", [])),
            "fake_suspicious": _hit(by_label.get("fake", [])),
        },
        "results": results,
        "limitations": [
            ("SDFVD là bộ deepfake face-swap thương mại (Remaker AI) — "
             "không đại diện mọi loại deepfake/diffusion"),
            ("4 cặp video đầu của dataset — số liệu minh hoạ, không phải "
             "benchmark độ chính xác có ý nghĩa thống kê"),
            "verdict video là sàng lọc dấu hiệu, không phải phán quyết sự thật",
        ],
    }
    out_path = out_dir / "sdfvd_video_scan.json"
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8",
    )
    print(f"video-level: real suspicious {_hit(by_label.get('real', []))} "
          f"| fake suspicious {_hit(by_label.get('fake', []))}")
    print(f"evidence: {out_path}")
    return summary


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="chỉ verify, không tải")
    ap.add_argument("--scan", action="store_true",
                    help="quét labeled các mẫu đã tải và in bảng phát hiện")
    ap.add_argument("--force", action="store_true", help="tải lại dù đã hợp lệ")
    ap.add_argument("--max-frames", type=int, default=12,
                    help="số khung lấy mẫu mỗi video khi --scan (mặc định 12)")
    args = ap.parse_args()

    dest = samples_dir()
    if args.scan:
        print(f"Quét labeled SDFVD: {dest}")
        scan_samples(dest, data_root() / "video_demo", args.max_frames)
        return 0

    failures = 0
    for spec in SAMPLE_SPECS:
        path = dest / spec.filename
        if args.check:
            ok, reason = _verify(path, spec)
            print(f"{'OK ' if ok else 'BAD'} {spec.filename}: {reason}")
            failures += 0 if ok else 1
            continue
        try:
            status = fetch_spec(spec, dest, force=args.force)
            print(f"{status:17s} {spec.filename} ({spec.size} bytes)")
        except (ValueError, urllib.error.URLError) as exc:
            print(f"FAIL             {spec.filename}: {exc}")
            failures += 1
    if failures:
        print(f"{failures} mẫu thất bại", file=sys.stderr)
        return 1
    if not args.check:
        print(f"xong — mẫu tại {dest}; chạy lại với --scan để quét labeled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
