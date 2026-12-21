"""Khung nghiên cứu fine-tune generator 3D-Aware (tài liệu 6 hàm loss).

Mục tiêu Phase 4: đặc tả pipeline tinh chỉnh LoRA / decoder cho các generator
3D-Aware (HifiFace / GHOST / ReSwapper) trên tập dữ liệu riêng của nhóm. Đây
là **research scaffold** — script KHÔNG chạy huấn luyện thật trong môi trường
thiếu PyTorch/CUDA và KHÔNG bao giờ bịa loss/metric/checkpoint.

Sáu hàm loss tổng hợp (xem ``LOSS_SPECS``):

1. ``L_id``      — ``E[1 - cos(f_arc(I_swap), f_arc(I_target))]``, ArcFace
   ``w600k_r50`` đóng băng (danh tính nguồn).
2. ``L_3dmm``    — ``||beta_hat - beta_src||_1 + ||psi_hat - psi_target||_1``
   trên hệ số 3DMM hình dạng nguồn / biểu cảm đích (khung 3DMM Phase 3).
3. ``L_blink``   — ``||EAR(I_swap) - EAR(I_target)||_2^2 + BCE(closure)``
   đồng bộ nháy mắt từng bên (kể cả nháy 1 mắt).
4. ``L_gaze``    — ``1 - <g_hat, g_target> + ||c_pupil_hat - c_pupil_target||_2^2``
   hướng liếc và tâm đồng tử (retargeting mắt Phase 5).
5. ``L_lip``     — ``|MAR_hat - MAR_target| + ||lmk_48:68_hat - lmk_48:68_target||_1``
   khẩu hình trong-môi, không hở răng khi đích khép miệng.
6. ``L_temporal`` — ``||I_hat_{t+1} - warp(I_hat_t, F_{t->t+1})||_1 +
   lambda_age * max(0, texture_age_ms - 35)`` chống trễ texture (Zero-Stale-Warp).

Manifest dữ liệu (``--manifest PATH``, JSONL — mỗi dòng một JSON object; dòng
trống được bỏ qua):

- Bắt buộc:
  - ``identity_id``: chuỗi không rỗng, định danh chủ thể/danh tính.
  - ``source_image``: đường dẫn ảnh nguồn (đuôi hỗ trợ: .jpg/.jpeg/.png/.bmp/
    .webp/.tif/.tiff).
  - ``target_image``: đường dẫn khung ảnh đích.
- Tùy chọn:
  - ``id``: mã mẫu duy nhất (nếu bỏ qua, tự sinh ``<identity_id>#<dòng>``).
  - ``split``: ``"train"`` hoặc ``"val"`` (áp dụng theo identity; xung đột
    cùng identity bị từ chối).
  - ``target_landmarks``, ``expression``, ``pose``: metadata JSON tùy ý.
- Đường dẫn tương đối được resolve theo thư mục chứa manifest.
- Trùng ``id`` hoặc trùng bộ ``(identity_id, source_image, target_image)`` bị
  từ chối; manifest rỗng bị từ chối.
- Identity không khai báo ``split`` được chia train/val tất định bằng ngưỡng
  băm SHA-256 của ``identity_id`` theo ``--val-fraction`` (mặc định 0.2).
  Một identity không bao giờ xuất hiện ở cả hai tập.

Cách dùng an toàn không cần torch/CUDA:
    python scripts/finetune_3d_aware_swapper.py --check
    python scripts/finetune_3d_aware_swapper.py --dry-run
    python scripts/finetune_3d_aware_swapper.py --check --manifest data.jsonl
    python scripts/finetune_3d_aware_swapper.py --dry-run --manifest data.jsonl \\
        --output plan.json
    python scripts/finetune_3d_aware_swapper.py --plan --manifest data.jsonl

Ở môi trường hiện tại (Python 3.14 ``.venv``, không torch), ``--check`` /
``--dry-run`` / ``--plan`` in trạng thái ``BLOCKED`` / ``NOT_RUN`` và mã thoát
0 (chỉ báo cáo/lập kế hoạch). Gọi chế độ huấn luyện khi thiếu torch/CUDA trả
mã 2 kèm ``BLOCKED``; khi có đủ torch/CUDA vẫn trả ``NOT_RUN`` (mã 3) vì vòng
lặp trainer chưa được triển khai trong phạm vi scaffold này. Manifest hoặc
tham số không hợp lệ trả mã 2 kèm thông báo lỗi rõ ràng.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VALID_SPLITS = ("train", "val")
PLAN_SCHEMA_VERSION = "finetune-3d-aware-plan/v1"
KNOWN_METADATA_FIELDS = ("target_landmarks", "expression", "pose")
PROTECTED_PATH_PARTS = frozenset(
    {".git", ".ssh", ".aws", ".gnupg", ".gitconfig", ".npmrc", ".netrc"}
)


class ManifestError(ValueError):
    """Lỗi manifest dữ liệu huấn luyện (CLI trả mã thoát 2)."""


class PlanOutputError(ValueError):
    """Lỗi đường dẫn/ghi file kế hoạch JSON (CLI trả mã thoát 2)."""


@dataclass(frozen=True)
class LossSpec:
    key: str
    symbol: str
    formula: str
    supervision: str
    default_weight: float
    notes: str


LOSS_SPECS: tuple[LossSpec, ...] = (
    LossSpec(
        key="identity",
        symbol="L_id",
        formula="E[1 - cos(f_arc(I_swap), f_arc(I_target))]",
        supervision="ArcFace w600k_r50 (models/w600k_r50.onnx) đóng băng + cặp ảnh ID",
        default_weight=1.0,
        notes="Giữ cos_src median >= 0.74 (|yaw| <= 15°) và >= 0.68 (15° < |yaw| <= 45°).",
    ),
    LossSpec(
        key="shape_3dmm",
        symbol="L_3dmm",
        formula="||beta_hat - beta_src||_1 + ||psi_hat - psi_target||_1",
        supervision="Hệ số 3DMM shape (beta) nguồn + expression (psi) đích từ tracker Phase 3",
        default_weight=1.5,
        notes="Tách hình dạng hộp sọ nguồn khỏi biểu cảm đích; chuẩn hoá theo IOD.",
    ),
    LossSpec(
        key="blink_eye",
        symbol="L_blink",
        formula="||EAR(I_swap) - EAR(I_target)||_2^2 + BCE(eyelid_closure)",
        supervision="Mốc mắt 68/203-kp + nhãn mí mắt (kể cả nháy một bên)",
        default_weight=1.2,
        notes="Tỷ lệ tái tạo chớp mắt >= 95% trên Eyeblink8/speech-turn.",
    ),
    LossSpec(
        key="gaze",
        symbol="L_gaze",
        formula="1 - <g_hat, g_target> + ||c_pupil_hat - c_pupil_target||_2^2",
        supervision="Hướng gaze + tâm đồng tử từ Phase 5 / landmark mắt",
        default_weight=0.8,
        notes="Đồng bộ liếc mắt, tránh lệch con ngươi dưới mí.",
    ),
    LossSpec(
        key="lip",
        symbol="L_lip",
        formula="|MAR_hat - MAR_target| + ||lmk_48:68_hat - lmk_48:68_target||_1",
        supervision="20 mốc miệng trong (iBUG 48:68) + MAR nội môi",
        default_weight=1.0,
        notes="Khẩu hình khép miệng đích không lộ răng/khe sáng của nguồn.",
    ),
    LossSpec(
        key="temporal",
        symbol="L_temporal",
        formula="||I_hat_{t+1} - warp(I_hat_t, F_{t->t+1})||_1 + lambda_age*max(0, texture_age_ms - 35)",
        supervision="Cặp khung liên tiếp + optical flow F_{t->t+1} + đồng hồ texture_age",
        default_weight=0.6,
        notes="Zero-Stale-Warp: texture_age p95 <= 38 ms, seq_gap p95 <= 1 khung.",
    ),
)

TOTAL_LOSS_FORMULA = " + ".join(
    f"{spec.default_weight:g} * {spec.symbol}" for spec in LOSS_SPECS
)

REQUIRED_TORCH = ">=2.2"
REQUIRED_CUDA = "CUDA GPU (khuyến nghị >= 6 GB VRAM cho 256px + ArcFace)"


@dataclass(frozen=True)
class ManifestSample:
    """Một dòng manifest đã được validate và resolve đường dẫn."""

    sample_id: str
    identity_id: str
    source_image: Path
    target_image: Path
    split: str
    explicit_split: str | None
    line_number: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetManifest:
    """Manifest đã chia train/val tất định theo identity."""

    manifest_path: Path
    manifest_sha256: str
    val_fraction: float
    samples: tuple[ManifestSample, ...]
    train_samples: tuple[ManifestSample, ...]
    val_samples: tuple[ManifestSample, ...]
    train_identity_ids: tuple[str, ...]
    val_identity_ids: tuple[str, ...]
    explicit_split_identity_ids: tuple[str, ...]
    hashed_split_identity_ids: tuple[str, ...]

    def summary(self) -> dict[str, Any]:
        """Tóm tắt dataset deterministic để đưa vào training plan."""
        all_identity_ids = tuple(sorted({sample.identity_id for sample in self.samples}))
        return {
            "manifest_path": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "val_fraction": self.val_fraction,
            "total_rows": len(self.samples),
            "total_identities": len(all_identity_ids),
            "train_rows": len(self.train_samples),
            "val_rows": len(self.val_samples),
            "train_identities": len(self.train_identity_ids),
            "val_identities": len(self.val_identity_ids),
            "explicit_split_identities": len(self.explicit_split_identity_ids),
            "hashed_split_identities": len(self.hashed_split_identity_ids),
            "split_identity_ids": {
                "train": list(self.train_identity_ids),
                "val": list(self.val_identity_ids),
            },
            "explicit_split_identity_ids": list(self.explicit_split_identity_ids),
            "hashed_split_identity_ids": list(self.hashed_split_identity_ids),
        }


def loss_registry() -> list[dict[str, Any]]:
    """Danh sách 6 loss dạng dict dễ serialize cho báo cáo/CLI."""
    return [
        {
            "index": idx,
            "key": spec.key,
            "symbol": spec.symbol,
            "formula": spec.formula,
            "supervision": spec.supervision,
            "default_weight": spec.default_weight,
            "notes": spec.notes,
        }
        for idx, spec in enumerate(LOSS_SPECS, start=1)
    ]


def _probe_torch() -> dict[str, Any]:
    """Dò torch/CUDA theo cách an toàn (không import torch ở top-level)."""
    info: dict[str, Any] = {
        "torch_available": False,
        "torch_version": None,
        "torch_error": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_device_name": None,
    }
    if importlib.util.find_spec("torch") is None:
        info["torch_error"] = "ModuleNotFoundError: torch không được cài trong interpreter này"
        return info
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = str(getattr(torch, "__version__", "unknown"))
        cuda = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda
        if cuda:
            count = int(torch.cuda.device_count())
            info["cuda_device_count"] = count
            if count > 0:
                info["cuda_device_name"] = str(torch.cuda.get_device_name(0))
    except Exception as exc:  # noqa: BLE001 - môi trường thiếu/hỏng torch
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return info


def environment_report(
    *, data_dir: Path | None = None, output_dir: Path | None = None
) -> dict[str, Any]:
    """Trạng thái môi trường + quyết định BLOCKED/NOT_RUN cho scaffold."""
    torch_info = _probe_torch()
    reasons: list[str] = []
    if not torch_info["torch_available"]:
        reasons.append("torch_unavailable")
        status = "BLOCKED"
        training_status = "NOT_RUN"
    elif not torch_info["cuda_available"]:
        reasons.append("cuda_unavailable")
        status = "BLOCKED"
        training_status = "NOT_RUN"
    else:
        status = "READY_FOR_IMPLEMENTATION"
        training_status = "NOT_RUN"
        reasons.append("trainer_scaffold_only")
    report: dict[str, Any] = {
        "status": status,
        "training_status": training_status,
        "reasons": reasons,
        "torch": torch_info,
        "required_torch": REQUIRED_TORCH,
        "required_cuda": REQUIRED_CUDA,
        "loss_count": len(LOSS_SPECS),
        "total_loss_formula": TOTAL_LOSS_FORMULA,
        "data_dir": {
            "path": str(data_dir) if data_dir is not None else None,
            "exists": bool(data_dir.is_dir()) if data_dir is not None else False,
        },
        "output_dir": {
            "path": str(output_dir) if output_dir is not None else None,
            "exists": bool(output_dir.is_dir()) if output_dir is not None else False,
        },
    }
    return report


def identity_hash_unit(identity_id: str) -> float:
    """Ánh xạ identity_id -> [0, 1) bằng SHA-256 ổn định (không phụ thuộc seed)."""
    digest = hashlib.sha256(identity_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _require_non_empty_string(row: dict[str, Any], key: str, line_number: int) -> str:
    if key not in row:
        raise ManifestError(f"dòng {line_number}: thiếu trường bắt buộc '{key}'")
    value = row[key]
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(
            f"dòng {line_number}: trường '{key}' phải là chuỗi không rỗng"
        )
    return value.strip()


def _resolve_image_path(
    raw_path: str, key: str, line_number: int, base_dir: Path
) -> Path:
    try:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        resolved = candidate.resolve()
    except (OSError, ValueError) as exc:
        raise ManifestError(
            f"dòng {line_number}: đường dẫn '{key}' không hợp lệ: {exc}"
        ) from exc
    if resolved.suffix.lower() not in IMAGE_SUFFIXES:
        raise ManifestError(
            f"dòng {line_number}: '{key}' có đuôi ảnh không hỗ trợ "
            f"({resolved.suffix or '<trống>'}); cho phép: "
            f"{', '.join(sorted(IMAGE_SUFFIXES))}"
        )
    if not resolved.is_file():
        raise ManifestError(
            f"dòng {line_number}: '{key}' không tồn tại hoặc không phải file: {raw_path}"
        )
    return resolved


def load_dataset_manifest(
    manifest_path: Path, *, val_fraction: float = 0.2
) -> DatasetManifest:
    """Đọc, validate JSONL manifest và chia train/val tất định theo identity."""
    if not math.isfinite(val_fraction) or not (0.0 <= val_fraction < 1.0):
        raise ManifestError("val_fraction phải nằm trong [0.0, 1.0)")
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise ManifestError(f"không tìm thấy manifest: {manifest_path}")
    if not manifest_path.is_file():
        raise ManifestError(f"manifest không phải file: {manifest_path}")

    raw_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ManifestError(f"manifest không phải UTF-8 hợp lệ: {exc}") from exc

    resolved_manifest = manifest_path.resolve()
    base_dir = resolved_manifest.parent

    pending: list[dict[str, Any]] = []
    seen_sample_ids: dict[str, int] = {}
    seen_image_triples: dict[tuple[str, Path, Path], int] = {}
    explicit_splits: dict[str, tuple[str, int]] = {}

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ManifestError(
                f"dòng {line_number}: JSON không hợp lệ ({exc.msg} tại cột {exc.colno})"
            ) from exc
        if not isinstance(row, dict):
            raise ManifestError(f"dòng {line_number}: mỗi dòng phải là JSON object")

        identity_id = _require_non_empty_string(row, "identity_id", line_number)
        source_raw = _require_non_empty_string(row, "source_image", line_number)
        target_raw = _require_non_empty_string(row, "target_image", line_number)

        explicit_id: str | None = None
        if "id" in row and row["id"] is not None:
            explicit_id = _require_non_empty_string(row, "id", line_number)
            if explicit_id in seen_sample_ids:
                raise ManifestError(
                    f"dòng {line_number}: trùng id mẫu '{explicit_id}' "
                    f"(đã xuất hiện ở dòng {seen_sample_ids[explicit_id]})"
                )
            sample_id = explicit_id
        else:
            sample_id = f"{identity_id}#{line_number}"
        if sample_id in seen_sample_ids:
            raise ManifestError(
                f"dòng {line_number}: trùng id mẫu '{sample_id}' "
                f"(đã xuất hiện ở dòng {seen_sample_ids[sample_id]})"
            )
        seen_sample_ids[sample_id] = line_number

        row_split: str | None = None
        if "split" in row and row["split"] is not None:
            raw_split = row["split"]
            if not isinstance(raw_split, str) or raw_split.strip().lower() not in VALID_SPLITS:
                raise ManifestError(
                    f"dòng {line_number}: 'split' phải là 'train' hoặc 'val'"
                )
            row_split = raw_split.strip().lower()
            previous = explicit_splits.get(identity_id)
            if previous is not None and previous[0] != row_split:
                raise ManifestError(
                    f"dòng {line_number}: identity '{identity_id}' khai báo split "
                    f"xung đột ('{row_split}' vs '{previous[0]}' ở dòng {previous[1]}); "
                    "một identity không được nằm ở cả train và val"
                )
            explicit_splits.setdefault(identity_id, (row_split, line_number))

        source_path = _resolve_image_path(source_raw, "source_image", line_number, base_dir)
        target_path = _resolve_image_path(target_raw, "target_image", line_number, base_dir)

        triple = (identity_id, source_path, target_path)
        if triple in seen_image_triples:
            raise ManifestError(
                f"dòng {line_number}: trùng cặp (identity_id, source_image, target_image) "
                f"với dòng {seen_image_triples[triple]}"
            )
        seen_image_triples[triple] = line_number

        metadata = {
            key: row[key] for key in KNOWN_METADATA_FIELDS if key in row and row[key] is not None
        }
        pending.append(
            {
                "sample_id": sample_id,
                "identity_id": identity_id,
                "source_image": source_path,
                "target_image": target_path,
                "explicit_split": row_split,
                "line_number": line_number,
                "metadata": metadata,
            }
        )

    if not pending:
        raise ManifestError("manifest rỗng: cần ít nhất một dòng dữ liệu hợp lệ")

    resolved_samples: list[ManifestSample] = []
    hashed_identity_ids: set[str] = set()
    for item in pending:
        identity_id = item["identity_id"]
        explicit = explicit_splits.get(identity_id)
        if explicit is not None:
            final_split = explicit[0]
        else:
            hashed_identity_ids.add(identity_id)
            final_split = (
                "val" if identity_hash_unit(identity_id) < val_fraction else "train"
            )
        resolved_samples.append(
            ManifestSample(
                sample_id=item["sample_id"],
                identity_id=identity_id,
                source_image=item["source_image"],
                target_image=item["target_image"],
                split=final_split,
                explicit_split=item["explicit_split"],
                line_number=item["line_number"],
                metadata=dict(item["metadata"]),
            )
        )

    samples = tuple(resolved_samples)
    train_samples = tuple(sample for sample in samples if sample.split == "train")
    val_samples = tuple(sample for sample in samples if sample.split == "val")
    train_identity_ids = tuple(sorted({sample.identity_id for sample in train_samples}))
    val_identity_ids = tuple(sorted({sample.identity_id for sample in val_samples}))
    overlap = set(train_identity_ids) & set(val_identity_ids)
    if overlap:  # phòng thủ: bất biến không tách identity qua hai tập
        raise ManifestError(f"identity bị chia qua cả train và val: {sorted(overlap)}")

    return DatasetManifest(
        manifest_path=resolved_manifest,
        manifest_sha256=manifest_sha256,
        val_fraction=val_fraction,
        samples=samples,
        train_samples=train_samples,
        val_samples=val_samples,
        train_identity_ids=train_identity_ids,
        val_identity_ids=val_identity_ids,
        explicit_split_identity_ids=tuple(sorted(explicit_splits)),
        hashed_split_identity_ids=tuple(sorted(hashed_identity_ids)),
    )


def build_training_plan(
    manifest: DatasetManifest,
    *,
    steps: int,
    lr: float,
    lora_rank: int,
    batch_size: int,
    seed: int,
    chunk_d: int,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tạo training plan deterministic (không chạy huấn luyện, không ghi weight)."""
    if report is None:
        report = environment_report(data_dir=None, output_dir=None)
    train_rows = len(manifest.train_samples)
    steps_per_epoch = (
        (train_rows + batch_size - 1) // batch_size if train_rows > 0 else 0
    )
    epochs = (
        (steps + steps_per_epoch - 1) // steps_per_epoch
        if steps_per_epoch > 0
        else None
    )
    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "steps": steps,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "lora_rank": lora_rank,
        "seed": seed,
        "chunk_d": chunk_d,
        "val_fraction": manifest.val_fraction,
        "loss_weights": {spec.key: spec.default_weight for spec in LOSS_SPECS},
        "losses": [
            {
                "index": idx,
                "key": spec.key,
                "symbol": spec.symbol,
                "weight": spec.default_weight,
            }
            for idx, spec in enumerate(LOSS_SPECS, start=1)
        ],
        "total_loss_formula": TOTAL_LOSS_FORMULA,
        "dataset": manifest.summary(),
        "backend": {
            "status": report["status"],
            "training_status": report["training_status"],
            "reasons": list(report["reasons"]),
            "torch": dict(report["torch"]),
            "required_torch": report["required_torch"],
            "required_cuda": report["required_cuda"],
        },
        "execution": {
            "training_executed": False,
            "checkpoint_written": False,
            "weights_written": False,
            "metrics_recorded": False,
            "note": (
                "Research scaffold: không chạy huấn luyện, không ghi trọng "
                "số/checkpoint/metric."
            ),
        },
    }


def _validate_plan_output_path(
    output_path: Path, *, protected_paths: Iterable[Path] = ()
) -> Path:
    """Chặn ghi đè file nhạy cảm (.env, khóa, manifest, ảnh đầu vào...)."""
    if not str(output_path).strip():
        raise PlanOutputError("đường dẫn --output rỗng")
    try:
        resolved = output_path.resolve()
    except (OSError, ValueError) as exc:
        raise PlanOutputError(f"đường dẫn --output không hợp lệ: {exc}") from exc
    for part in resolved.parts:
        lowered = part.lower()
        if (
            lowered.startswith(".env")
            or lowered in PROTECTED_PATH_PARTS
            or lowered in {"id_rsa", "id_ed25519", ".htpasswd"}
            or lowered.endswith((".pem", ".key"))
        ):
            raise PlanOutputError(
                f"từ chối ghi --output vào đường dẫn nhạy cảm: {output_path}"
            )
    if resolved.exists() and resolved.is_dir():
        raise PlanOutputError(f"--output là thư mục, cần đường dẫn file JSON: {output_path}")
    for protected in protected_paths:
        try:
            protected_resolved = Path(protected).resolve()
        except (OSError, ValueError):
            continue
        if resolved == protected_resolved:
            raise PlanOutputError(
                f"--output không được trùng file đầu vào/manifest: {output_path}"
            )
    return resolved


def write_plan_json(
    plan: dict[str, Any],
    output_path: Path,
    *,
    protected_paths: Iterable[Path] = (),
) -> Path:
    """Ghi plan JSON nguyên tử (temp cùng thư mục + os.replace)."""
    target = _validate_plan_output_path(output_path, protected_paths=protected_paths)
    payload = json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PlanOutputError(
            f"không thể tạo thư mục cha cho --output: {exc}"
        ) from exc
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
        raise PlanOutputError(f"không thể ghi --output: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def _print_losses() -> None:
    print(f"Total loss: {TOTAL_LOSS_FORMULA}")
    for idx, spec in enumerate(LOSS_SPECS, start=1):
        print(
            f"[LOSS {idx}/{len(LOSS_SPECS)}] {spec.symbol} (weight={spec.default_weight:g}) "
            f"= {spec.formula}"
        )
        print(f"    supervision: {spec.supervision}")
        print(f"    gate: {spec.notes}")


def _print_report(report: dict[str, Any]) -> None:
    torch_info = report["torch"]
    print("ImageGuard — Fine-tune 3D-Aware Swapper (research scaffold)")
    print("=" * 64)
    _print_losses()
    print("-" * 64)
    state = "BLOCKED" if report["status"] == "BLOCKED" else "READY"
    if torch_info["torch_available"]:
        print(f"[ENV] torch={torch_info['torch_version']} cuda={torch_info['cuda_available']} "
              f"devices={torch_info['cuda_device_count']} name={torch_info['cuda_device_name']}")
    else:
        print(f"[ENV] torch=BLOCKED ({torch_info['torch_error']}) cuda=BLOCKED")
    print(f"[ENV] data_dir={report['data_dir']['path']} exists={report['data_dir']['exists']}")
    print(f"[STATUS] environment: {state} reasons={report['reasons']}")
    print(f"[STATUS] training: {report['training_status']} — không có bước huấn luyện nào được chạy")
    if report["training_status"] == "NOT_RUN":
        print(
            "[NOTE] Scaffold chỉ đặc tả 6 hàm loss; chưa triển khai vòng lặp trainer/"
            "LoRA và không tạo checkpoint hay metric giả."
        )


def _print_dataset_summary(manifest: DatasetManifest) -> None:
    summary = manifest.summary()
    print(
        "[DATASET] manifest="
        f"{summary['manifest_path']} rows={summary['total_rows']} "
        f"identities={summary['total_identities']} "
        f"train_rows={summary['train_rows']} val_rows={summary['val_rows']} "
        f"train_identities={summary['train_identities']} "
        f"val_identities={summary['val_identities']} "
        f"val_fraction={summary['val_fraction']} sha256={summary['manifest_sha256']}"
    )
    print(
        "[DATASET] split=identity-level SHA-256 threshold; "
        f"explicit_identities={summary['explicit_split_identities']} "
        f"hashed_identities={summary['hashed_split_identities']}"
    )


def _print_plan_summary(plan: dict[str, Any]) -> None:
    weights = " ".join(
        f"{spec.key}={spec.default_weight:g}" for spec in LOSS_SPECS
    )
    backend = plan["backend"]
    execution = plan["execution"]
    print(
        "[PLAN] config: "
        f"steps={plan['steps']} epochs={plan['epochs']} "
        f"steps_per_epoch={plan['steps_per_epoch']} batch_size={plan['batch_size']} "
        f"lr={plan['lr']} lora_rank={plan['lora_rank']} seed={plan['seed']} "
        f"chunk_d={plan['chunk_d']} val_fraction={plan['val_fraction']}"
    )
    print(f"[PLAN] loss_weights: {weights}")
    print(
        "[PLAN] backend: "
        f"status={backend['status']} training_status={backend['training_status']} "
        f"reasons={backend['reasons']}"
    )
    print(
        "[PLAN] execution: "
        f"training_executed={execution['training_executed']} "
        f"checkpoint_written={execution['checkpoint_written']} "
        f"weights_written={execution['weights_written']}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Chỉ kiểm tra môi trường và 6 loss.")
    parser.add_argument("--dry-run", action="store_true", help="Như --check, không huấn luyện.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--chunk-d", type=int, default=4)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Manifest JSONL (identity_id, source_image, target_image; tùy chọn id, "
            "split, target_landmarks, expression, pose)."
        ),
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Tỷ lệ identity chia vào val theo băm SHA-256, trong [0.0, 1.0).",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="In kế hoạch huấn luyện deterministic dạng JSON ra stdout (cần --manifest).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Ghi kế hoạch JSON nguyên tử (temp + os.replace), cần --manifest và "
            "--plan/--dry-run."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps < 1 or args.lora_rank < 1 or args.batch_size < 1:
        parser.error("--steps/--lora-rank/--batch-size phải >= 1")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr phải > 0")
    if args.chunk_d < 1:
        parser.error("--chunk-d phải >= 1")
    if not math.isfinite(args.val_fraction) or not (0.0 <= args.val_fraction < 1.0):
        parser.error("--val-fraction phải nằm trong [0.0, 1.0)")

    manifest: DatasetManifest | None = None
    if args.manifest is not None:
        try:
            manifest = load_dataset_manifest(args.manifest, val_fraction=args.val_fraction)
        except (ManifestError, OSError) as exc:
            print(f"[ERROR] manifest: {exc}", file=sys.stderr)
            return 2

    report_modes = args.check or args.dry_run or args.plan
    if args.output is not None and not (args.plan or args.dry_run):
        print("[ERROR] --output chỉ dùng cùng --plan hoặc --dry-run.", file=sys.stderr)
        return 2
    if args.plan and manifest is None:
        print("[ERROR] --plan yêu cầu --manifest PATH.", file=sys.stderr)
        return 2
    if args.output is not None and manifest is None:
        print(
            "[ERROR] --output yêu cầu --manifest PATH để lập kế hoạch.",
            file=sys.stderr,
        )
        return 2

    protected_paths: list[Path] = []
    if manifest is not None:
        protected_paths.append(manifest.manifest_path)
        for sample in manifest.samples:
            protected_paths.extend((sample.source_image, sample.target_image))
    if args.output is not None:
        try:
            _validate_plan_output_path(args.output, protected_paths=protected_paths)
        except PlanOutputError as exc:
            print(f"[ERROR] output: {exc}", file=sys.stderr)
            return 2

    report = environment_report(data_dir=args.data_dir, output_dir=args.output_dir)

    plan: dict[str, Any] | None = None
    if (args.plan or args.dry_run) and manifest is not None:
        plan = build_training_plan(
            manifest,
            steps=args.steps,
            lr=args.lr,
            lora_rank=args.lora_rank,
            batch_size=args.batch_size,
            seed=args.seed,
            chunk_d=args.chunk_d,
            report=report,
        )

    if report_modes:
        if args.plan and not (args.check or args.dry_run):
            # Chế độ --plan thuần: stdout là JSON deterministic, dễ parse/diff.
            assert plan is not None
            if args.output is not None:
                try:
                    write_plan_json(plan, args.output, protected_paths=protected_paths)
                except PlanOutputError as exc:
                    print(f"[ERROR] output: {exc}", file=sys.stderr)
                    return 2
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        if args.check or args.dry_run:
            _print_report(report)
            if manifest is not None:
                _print_dataset_summary(manifest)
        if args.dry_run:
            print(
                "[DRY-RUN] config: "
                f"steps={args.steps} lr={args.lr} lora_rank={args.lora_rank} "
                f"batch_size={args.batch_size} seed={args.seed} chunk_d={args.chunk_d} "
                "— KHÔNG chạy huấn luyện."
            )
            if plan is not None:
                _print_plan_summary(plan)
        if args.plan and plan is not None:
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        if args.output is not None and plan is not None:
            try:
                write_plan_json(plan, args.output, protected_paths=protected_paths)
            except PlanOutputError as exc:
                print(f"[ERROR] output: {exc}", file=sys.stderr)
                return 2
            print(f"[OUTPUT] wrote plan JSON: {args.output}")
        return 0

    if report["status"] == "BLOCKED":
        print("[BLOCKED] Không thể bắt đầu fine-tune 3D-Aware:")
        if not report["torch"]["torch_available"]:
            print(f"  - torch: {report['torch']['torch_error']}")
        elif not report["torch"]["cuda_available"]:
            print("  - CUDA không khả dụng (yêu cầu GPU CUDA để huấn luyện).")
        if manifest is not None:
            print(
                "[DATASET] manifest hợp lệ: "
                f"rows={len(manifest.samples)} "
                f"identities={len(manifest.train_identity_ids) + len(manifest.val_identity_ids)} "
                f"train_rows={len(manifest.train_samples)} "
                f"val_rows={len(manifest.val_samples)}"
            )
        print("[NOT_RUN] Chưa chạy bất kỳ bước huấn luyện nào; dùng --check để xem đặc tả 6 loss.")
        return 2

    print(
        "[NOT_RUN] Môi trường torch/CUDA đã sẵn sàng nhưng script này là research "
        "scaffold: triển khai trainer/LoRA + vòng lặp dữ liệu chưa nằm trong phạm vi. "
        "Không có trọng số/checkpoint nào được ghi."
    )
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
