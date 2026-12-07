"""Dựng benchmark deepfake đa generator trên danh tính TEST (chạy trong môi trường GPU).

    C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\build_generator_benchmark.py

Hai nguồn ảnh đích (target):
- ``pool``  : ảnh từ split ``test`` của ``data/sbi_real/split.json`` — danh tính
  chưa từng xuất hiện lúc train (CelebA-HQ, crop ngữ cảnh).
- ``camera``: khung PNG lossless thật từ webcam laptop (dev0) và camera USB
  (dev1) của đồ án — một người, chưa từng xuất hiện lúc train.

Ảnh nguồn (donor) lấy từ split ``train``. Với mỗi generator, sinh một ảnh giả
PNG lossless cho mỗi ảnh đích rồi ghi ``bench_manifest.json``. Biến đổi
(JPEG, nhòe, xoay) áp lúc đánh giá trong ``scripts/eval_sbi_detector.py`` cho
CẢ ảnh thật lẫn ảnh giả.

Generator (đúng engine của đồ án):
- ``inswapper``   — InSwapper-128 + pixel-boost 2 + khớp chi tiết (CUDA).
- ``hyperswap``   — HyperSwap-256 + pixel-boost 2 (CUDA).
- ``poisson``     — ghép cổ điển CIELab + Laplacian/Poisson (CPU).
- ``liveportrait``— reenactment LivePortrait (nếu ``models/liveportrait`` có).

Licence: chỉ dùng nghiên cứu phi thương mại; ảnh không được phân phối lại
(``data/`` đã gitignore).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

DATA = REPO / "data" / "sbi_real"
BENCH = REPO / "data" / "sbi_bench"
GENERATORS = ("inswapper", "hyperswap", "poisson", "liveportrait")
SOURCES = ("pool", "camera")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(".png", bgr)[1].tobytes())


def pool_targets(split: dict[str, Any], meta: Any, n: int) -> list[dict[str, Any]]:
    """Chọn ``n`` ảnh test, ưu tiên một ảnh cho mỗi danh tính (cụm ArcFace)."""
    cluster = split["cluster"]
    by_cluster: dict[int, list[str]] = {}
    for name in split["test"]:
        by_cluster.setdefault(int(cluster[name]), []).append(name)
    lm = meta["landmarks"]
    name_to_idx = {str(v): i for i, v in enumerate(meta["names"])}
    for items in by_cluster.values():
        items.sort(
            key=lambda nm: -float(np.ptp(lm[name_to_idx[nm], :, 0]) * np.ptp(lm[name_to_idx[nm], :, 1]))
        )
    order = sorted(by_cluster, key=lambda c: (-len(by_cluster[c]), c))
    picked: list[dict[str, Any]] = []
    r = 0
    while len(picked) < n and any(r < len(by_cluster[c]) for c in order):
        for c in order:
            if r < len(by_cluster[c]) and len(picked) < n:
                picked.append({"name": by_cluster[c][r], "cluster": f"pool_{c}"})
        r += 1
    for t in picked:
        t["real"] = str((DATA / "pool" / t["name"]).relative_to(REPO)).replace("\\", "/")
    return picked


def camera_targets() -> list[dict[str, Any]]:
    """Khung PNG lossless thật của đồ án (bỏ các khung tháng 11 nghi quay màn hình)."""
    caps = REPO / "data" / "captures"
    demo = REPO / "data" / "camera_demo"
    paths = sorted(caps.glob("camera_burst_dev0_f*_20261124T*.png"))
    one = caps / "camera_dev0_20261124T133733Z_bd08a084.png"
    if one.is_file():
        paths.append(one)
    paths += sorted((demo / "dev0").glob("camera_orig_f*.png"))
    paths += sorted((demo / "dev1").glob("camera_orig_f*.png"))
    out: list[dict[str, Any]] = []
    for p in paths:
        dev = "dev1" if "dev1" in p.parent.name else "dev0"
        # Tên phải duy nhất: dev0 và dev1 có file trùng tên (camera_orig_f00.png).
        unique = p.name if p.parent == caps else f"{dev}__{p.name}"
        out.append(
            {
                "name": unique,
                "cluster": f"camera_{dev}",
                "real": str(p.relative_to(REPO)).replace("\\", "/"),
            }
        )
    return out


def pick_donors(split: dict[str, Any], meta: Any, n: int) -> list[str]:
    """``n`` ảnh nguồn, mỗi ảnh một danh tính train (mặt lớn nhất của cụm)."""
    cluster = split["cluster"]
    best: dict[int, tuple[float, str]] = {}
    lm = meta["landmarks"]
    name_to_idx = {str(v): i for i, v in enumerate(meta["names"])}
    for name in split["train"]:
        i = name_to_idx[name]
        area = float(np.ptp(lm[i, :, 0]) * np.ptp(lm[i, :, 1]))
        c = int(cluster[name])
        if c not in best or area > best[c][0]:
            best[c] = (area, name)
    ranked = sorted(best.values(), key=lambda t: -t[0])
    step = max(1, len(ranked) // max(n, 1))
    return [ranked[k * step][1] for k in range(min(n, len(ranked) // step))]


class GenRunner:
    """Sinh ảnh giả cho danh sách đích với một donor đã nạp sẵn."""

    def __init__(self, generator: str, donor_bgr: np.ndarray) -> None:
        self.generator = generator
        self._sw: Any = None
        self._prepared: Any = None
        self._synthesize: Any = None
        if generator in ("inswapper", "hyperswap"):
            from live_gpu_swap import GpuRealtimeSwapper

            self._sw = GpuRealtimeSwapper(donor_bgr, model=generator, boost=2, detail_match=True)
        elif generator == "poisson":
            from imageguard.evaluation.face_swap_demo import (
                prepare_source_face,
                synthesize_face_swap_prepared,
            )

            self._prepared = prepare_source_face(donor_bgr)
            self._synthesize = synthesize_face_swap_prepared
        elif generator == "liveportrait":
            from liveportrait_swap import LivePortraitReenactor

            self._sw = LivePortraitReenactor(donor_bgr, expression_mode="absolute")
        else:
            raise ValueError(f"generator không hỗ trợ: {generator!r}")

    def run(self, target_bgr: np.ndarray) -> np.ndarray | None:
        if self.generator in ("inswapper", "hyperswap"):
            self._sw.reset_cache()
            out, _meta = self._sw.swap(target_bgr)
            return out
        if self.generator == "poisson":
            out, _meta = self._synthesize(
                target_bgr, self._prepared, blend_mode="poisson", enhance_realism=True
            )
            return out
        self._sw.reset()
        out, _meta = self._sw.reenact(target_bgr)
        return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", choices=SOURCES, default="pool")
    p.add_argument("--targets", type=int, default=1000)
    p.add_argument("--donors", type=int, default=32)
    p.add_argument("--generators", nargs="*", default=list(GENERATORS))
    p.add_argument(
        "--liveportrait-targets",
        type=int,
        default=300,
        help="Số ảnh đích tối đa cho LivePortrait (chậm ~2 s/ảnh); 0 = không giới hạn",
    )
    args = p.parse_args(argv)

    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    meta = np.load(DATA / "pool_meta.npz", allow_pickle=False)
    targets = (
        pool_targets(split, meta, args.targets)
        if args.source == "pool"
        else camera_targets()
    )
    donor_names = pick_donors(split, meta, args.donors)
    _log(
        f"source={args.source} targets={len(targets)} "
        f"({len({t['cluster'] for t in targets})} cụm) | donors={len(donor_names)}"
    )

    manifest_path = BENCH / f"bench_manifest_{args.source}.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    manifest["source"] = args.source
    manifest["targets"] = targets
    manifest["donors"] = donor_names
    assign = {t["name"]: donor_names[k % len(donor_names)] for k, t in enumerate(targets)}
    manifest["donor_assignment"] = assign
    manifest.setdefault("fakes", {})

    for gen in args.generators:
        t0 = time.time()
        made = failed = 0
        gen_targets = targets
        if gen == "liveportrait" and args.liveportrait_targets > 0:
            # Lấy mẫu đều theo bước để vẫn phủ đủ mọi donor.
            step = max(1, -(-len(targets) // args.liveportrait_targets))
            gen_targets = targets[::step]
        for d_name in donor_names:
            todo = [t for t in gen_targets if assign[t["name"]] == d_name]
            if not todo:
                continue
            out_paths = {
                t["name"]: BENCH / "fakes" / args.source / gen / f"{Path(t['name']).stem}.png"
                for t in todo
            }
            if all(pth.is_file() for pth in out_paths.values()):
                made += len(todo)
                continue
            donor_bgr = _read(DATA / "pool" / d_name)
            if donor_bgr is None:
                failed += len(todo)
                continue
            try:
                runner = GenRunner(gen, donor_bgr)
            except Exception as exc:  # noqa: BLE001 - generator thiếu model
                _log(f"[{gen}] không nạp được ({type(exc).__name__}: {exc}) — bỏ qua generator")
                break
            for t in todo:
                if out_paths[t["name"]].is_file():
                    made += 1
                    continue
                target_bgr = _read(REPO / t["real"])
                if target_bgr is None:
                    failed += 1
                    continue
                try:
                    fake = runner.run(target_bgr)
                except Exception:  # noqa: BLE001 - một ảnh lỗi không dừng vòng
                    fake = None
                if fake is None or fake.shape != target_bgr.shape:
                    failed += 1
                    continue
                _write_png(out_paths[t["name"]], fake)
                made += 1
            del runner
        manifest["fakes"][gen] = {
            "made": made,
            "failed": failed,
            "seconds": round(time.time() - t0, 1),
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        _log(f"[{gen}] made={made} failed={failed} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
