"""Tải & xác thực 2 model neural face-swap vào ``models/`` (pin SHA-256).

- ``inswapper_128.onnx`` — InsightFace inswapper (face-swap generator, ONNX CPU)
- ``w600k_r50.onnx`` — ArcFace w600k (embedding mặt nguồn cho inswapper)

Nguồn mirror cộng đồng trên HuggingFace; trọng số gốc InsightFace phát hành
cho **nghiên cứu phi thương mại** (xem docs/third-party-models.md). Không tự
tải lúc runtime — chỉ chạy script này một lần.

  .\\.venv\\Scripts\\python.exe scripts\\download_neural_swap.py
  .\\.venv\\Scripts\\python.exe scripts\\download_neural_swap.py --check
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imageguard.core.paths import model_root

try:  # chạy trực tiếp (scripts/) hoặc import qua package test
    from scripts.download_models import (
        ModelSpec,
        _HttpsOnlyRedirectHandler,
        _safe_dest_path,
        verify_local_file,
    )
except ModuleNotFoundError:  # pragma: no cover - đường chạy script trực tiếp
    from download_models import (  # type: ignore[no-redef]
        ModelSpec,
        _HttpsOnlyRedirectHandler,
        _safe_dest_path,
        verify_local_file,
    )


@dataclass(frozen=True, slots=True)
class HfSpec:
    spec: ModelSpec
    url: str | None = None


NEURAL_SPECS: tuple[HfSpec, ...] = (
    HfSpec(
        ModelSpec(
            key="inswapper",
            filename="inswapper_128.onnx",
            size=554_253_681,
            sha256="e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af",
            license_note="InsightFace inswapper — nghiên cứu phi thương mại",
            role="Neural face-swap generator (engine neural)",
        ),
        "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="arcface",
            filename="w600k_r50.onnx",
            size=174_383_860,
            sha256="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
            license_note="InsightFace ArcFace w600k — nghiên cứu phi thương mại",
            role="Face embedding cho inswapper",
        ),
        "https://huggingface.co/richarrrddd/w600k_r50_v1/resolve/main/w600k_r50.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="inswapper_fusion",
            filename="inswapper_128_fusion.onnx",
            size=555_303_150,
            sha256="a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
            license_note="InsightFace inswapper — nghiên cứu phi thương mại",
            role="Neural face-swap 128px kèm emap (initializer cuối)",
        ),
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="hyperswap",
            filename="hyperswap_1a_256.onnx",
            size=402_742_682,
            sha256="c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
            license_note="FaceFusion hyperswap — ResearchRAIL",
            role="Neural face-swap 256px dự phòng",
        ),
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="hyperswap_1c",
            filename="hyperswap_1c_256.onnx",
            size=402_742_682,
            sha256="5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5",
            license_note="FaceFusion hyperswap — ResearchRAIL",
            role="Neural face-swap 256px ưu tiên (độ nét & danh tính cao hơn 1a — ADR-047)",
        ),
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1c_256.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="facedancer",
            filename="facedancer_c_hq.onnx",
            size=89_952_460,
            sha256="05e6ace697492224333030e966ff93683cee8df63ae2e57f20e32e4cc70bc8d6",
            license_note="FaceDancer (Rosberg et al. WACV 2023) — CC BY-NC-SA 4.0",
            role="Neural face-swap 256px giữ biểu cảm (engine facedancer)",
            source_note="Export cục bộ từ felixrosberg/FaceDancer (không có URL tải trực tiếp).",
        ),
        None,
    ),
    HfSpec(
        ModelSpec(
            key="facedancer_arcface",
            filename="facedancer_arcface_r50.onnx",
            size=161_117_420,
            sha256="e0912ca2b5faa9c7854fa5a6a1e60e6851310f7920408ba692739e2bee64abb9",
            license_note="FaceDancer ArcFace R50 (Rosberg et al. WACV 2023) — CC BY-NC-SA 4.0",
            role="ArcFace R50 embedding đồng bộ cho facedancer_c_hq.onnx",
            source_note="Export cục bộ đồng bộ với facedancer_c_hq.onnx (không có URL tải trực tiếp).",
        ),
        None,
    ),
    HfSpec(
        ModelSpec(
            key="gfpgan",
            filename="gfpgan_1.4.onnx",
            size=340_299_087,
            sha256="accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
            license_note="GFPGAN 1.4 (Tencent ARC) — Apache-2.0",
            role="Face enhancer phục hồi chi tiết sau swap",
        ),
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="bisenet",
            filename="bisenet_resnet_34.onnx",
            size=93_632_546,
            sha256="4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96",
            license_note="BiSeNet ResNet-34 (FaceFusion) — MIT",
            role="Semantic face parser 19 lớp (tách da/kính/tóc/cổ)",
        ),
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/bisenet_resnet_34.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="xseg",
            filename="xseg_1.onnx",
            size=70_324_286,
            sha256="c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3",
            license_note="XSeg-1 (DeepFaceLab / FaceFusion) — GPL-3.0 / nghiên cứu",
            role="Occlusion-aware face mask (giữ kính, tay, tóc che mặt)",
        ),
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/xseg_1.onnx",
    ),
    HfSpec(
        ModelSpec(
            key="fan68",
            filename="2dfan4.onnx",
            size=97_904_803,
            sha256="678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285",
            license_note=(
                "2DFAN-4 (Bulat & Tzimiropoulos ICCV 2017 / FaceFusion) — BSD-3-Clause"
            ),
            role="68-point facial landmark refinement & jawline contour",
        ),
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/2dfan4.onnx",
    ),
)


def _models_dir() -> Path:
    target = model_root() / "models"
    target.mkdir(parents=True, exist_ok=True)
    return target


def fetch(spec: HfSpec, models_dir: Path, force: bool = False) -> str:
    import hashlib
    import os
    import ssl
    import tempfile
    import urllib.parse
    import urllib.request

    dest = _safe_dest_path(models_dir, spec.spec.filename)
    ok, reason = verify_local_file(dest, spec.spec)
    if spec.url is None:
        if ok:
            return "verified_existing"
        if reason == "missing":
            return "local_only_missing"
        raise ValueError(f"{spec.spec.filename}: xác thực cục bộ thất bại ({reason})")
    if ok and not force:
        return "verified_existing"
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(
        _HttpsOnlyRedirectHandler(),
        urllib.request.HTTPSHandler(context=ctx),
    )
    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "ImageGuard-NeuralFetcher/1.0"},
    )
    digest = hashlib.sha256()
    written = 0
    tmp_path: Path | None = None
    try:
        with opener.open(req, timeout=180) as resp:
            final = str(getattr(resp, "geturl", lambda: spec.url)())
            if urllib.parse.urlsplit(final).scheme.lower() != "https":
                raise ValueError(f"URL phản hồi không HTTPS: {final!r}")
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{spec.spec.key}-",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                while chunk := resp.read(1024 * 1024):
                    written += len(chunk)
                    if written > spec.spec.size:
                        raise ValueError(f"{spec.spec.filename}: vượt size pin")
                    digest.update(chunk)
                    tmp_fh.write(chunk)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
        if written != spec.spec.size:
            raise ValueError(
                f"{spec.spec.filename}: size {written} != pin {spec.spec.size}"
            )
        if digest.hexdigest() != spec.spec.sha256:
            raise ValueError(f"{spec.spec.filename}: sha256 không khớp pin")
        tmp_path.replace(dest)
        return "downloaded"
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="chỉ verify, không tải")
    ap.add_argument("--force", action="store_true", help="tải lại")
    args = ap.parse_args(argv)

    dest_dir = _models_dir()
    failures = 0
    for spec in NEURAL_SPECS:
        dest = _safe_dest_path(dest_dir, spec.spec.filename)
        if args.check:
            ok, reason = verify_local_file(dest, spec.spec)
            if ok:
                print(f"OK   {spec.spec.filename}: {reason}")
            elif spec.url is None and reason == "missing":
                note = spec.spec.source_note or "không có URL tải trực tiếp"
                print(f"SKIP {spec.spec.filename}: local_only_missing ({note})")
            else:
                print(f"BAD  {spec.spec.filename}: {reason}")
                failures += 1
            continue
        try:
            status = fetch(spec, dest_dir, force=args.force)
            if status == "local_only_missing":
                note = spec.spec.source_note or "không có URL tải trực tiếp"
                print(f"{status:18s} {spec.spec.filename} ({note})")
            else:
                print(f"{status:18s} {spec.spec.filename} ({spec.spec.size} bytes)")
        except Exception as exc:  # noqa: BLE001 - báo gọn cho CLI
            print(f"FAIL               {spec.spec.filename}: {exc}")
            failures += 1
    if failures:
        print(f"{failures} mục thất bại", file=sys.stderr)
        return 1
    if not args.check:
        print(
            f"xong — model tại {dest_dir}; dùng "
            "scripts/demo_camera_video_deepfake.py --neural"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
