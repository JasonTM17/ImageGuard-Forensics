"""Synthetic tests cho scripts/finetune_3d_aware_swapper.py.

Không cần torch/CUDA/weights thật; mọi file vào/ra đều nằm trong ``tmp_path``.
Kiểm tra contract manifest JSONL, split tất định theo identity, training plan
JSON nguyên tử, exit code 2 cho input lỗi, và trạng thái BLOCKED/NOT_RUN trung thực.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "finetune_3d_aware_swapper.py"

EXPECTED_LOSS_WEIGHTS = {
    "identity": 1.0,
    "shape_3dmm": 1.5,
    "blink_eye": 1.2,
    "gaze": 0.8,
    "lip": 1.0,
    "temporal": 0.6,
}


def _load_script_module(module_name: str):
    """Load script qua importlib mà không ghi .pyc vào repo."""
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    previous_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        sys.dont_write_bytecode = previous_dont_write
    return module


@pytest.fixture(scope="module")
def ft():
    module_name = "finetune_3d_aware_swapper_under_test"
    module = _load_script_module(module_name)
    try:
        yield module
    finally:
        sys.modules.pop(module_name, None)


def _run_script(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd=str(cwd) if cwd is not None else str(REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
        check=False,
    )


def _touch(path: Path, data: bytes = b"synthetic-image-placeholder") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _write_manifest(path: Path, rows: list[dict[str, object]] | list[str]) -> Path:
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _build_demo_dataset(tmp_path: Path) -> Path:
    """5 identity, 7 dòng; val_fraction=0.25 -> train 4 dòng/3 id, val 3 dòng/2 id."""
    root = tmp_path / "dataset"
    image_names = (
        "id-1_src.jpg",
        "id-1_t1.png",
        "id-1_t2.png",
        "alice-1_src.jpg",
        "alice-1_t1.png",
        "subject-2_src.jpg",
        "subject-2_t1.png",
        "subject-2_t2.png",
        "subject-6_src.jpg",
        "subject-6_t1.png",
        "bob-7_src.jpg",
        "bob-7_t1.png",
    )
    for name in image_names:
        _touch(root / "images" / name)
    rows: list[dict[str, object]] = [
        {
            "id": "s-id-1-a",
            "identity_id": "id-1",
            "source_image": "images/id-1_src.jpg",
            "target_image": "images/id-1_t1.png",
        },
        {
            "id": "s-id-1-b",
            "identity_id": "id-1",
            "source_image": "images/id-1_src.jpg",
            "target_image": "images/id-1_t2.png",
        },
        {
            "id": "s-alice",
            "identity_id": "alice-1",
            "source_image": "images/alice-1_src.jpg",
            "target_image": "images/alice-1_t1.png",
        },
        {
            "id": "s-sub2-a",
            "identity_id": "subject-2",
            "source_image": "images/subject-2_src.jpg",
            "target_image": "images/subject-2_t1.png",
        },
        {
            "id": "s-sub2-b",
            "identity_id": "subject-2",
            "source_image": "images/subject-2_src.jpg",
            "target_image": "images/subject-2_t2.png",
        },
        {
            "id": "s-sub6",
            "identity_id": "subject-6",
            "source_image": "images/subject-6_src.jpg",
            "target_image": "images/subject-6_t1.png",
            "target_landmarks": [[1, 2], [3, 4]],
            "expression": "blink_left",
            "pose": {"yaw": -12.5, "pitch": 3.0, "roll": 0.5},
        },
        {
            "id": "s-bob7",
            "identity_id": "bob-7",
            "source_image": "images/bob-7_src.jpg",
            "target_image": "images/bob-7_t1.png",
        },
    ]
    return _write_manifest(root / "manifest.jsonl", rows)


def _all_files(root: Path) -> set[Path]:
    return {path.relative_to(root) for path in root.rglob("*") if path.is_file()}


def _hash_bucket(identity_id: str) -> float:
    digest = hashlib.sha256(identity_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def test_check_and_dry_run_without_manifest_preserve_contract(tmp_path: Path) -> None:
    proc_check = _run_script("--check", cwd=tmp_path)
    assert proc_check.returncode == 0, proc_check.stderr
    for symbol in ("L_id", "L_3dmm", "L_blink", "L_gaze", "L_lip", "L_temporal"):
        assert symbol in proc_check.stdout
    assert "[LOSS 6/6]" in proc_check.stdout
    assert "Total loss:" in proc_check.stdout
    assert "[STATUS] training: NOT_RUN" in proc_check.stdout
    assert "BLOCKED" in proc_check.stdout or "READY" in proc_check.stdout

    proc_dry = _run_script("--dry-run", cwd=tmp_path)
    assert proc_dry.returncode == 0, proc_dry.stderr
    assert "[DRY-RUN]" in proc_dry.stdout
    assert "KHÔNG chạy huấn luyện" in proc_dry.stdout
    assert "NOT_RUN" in proc_dry.stdout
    assert list(tmp_path.rglob("*")) == []  # không ghi file nào khi không có --output


def test_dry_run_with_manifest_writes_deterministic_atomic_plan(tmp_path: Path) -> None:
    manifest = _build_demo_dataset(tmp_path)
    dataset_files_before = _all_files(tmp_path)
    out1 = tmp_path / "out" / "nested" / "plan1.json"
    out2 = tmp_path / "out2" / "plan2.json"
    common_args = (
        "--dry-run",
        "--manifest",
        str(manifest),
        "--val-fraction",
        "0.25",
        "--steps",
        "8",
        "--batch-size",
        "2",
        "--lr",
        "0.0005",
        "--lora-rank",
        "8",
        "--seed",
        "7",
        "--chunk-d",
        "4",
    )
    proc1 = _run_script(*common_args, "--output", str(out1), cwd=tmp_path)
    assert proc1.returncode == 0, (proc1.stdout, proc1.stderr)
    assert "[DRY-RUN]" in proc1.stdout
    assert "KHÔNG chạy huấn luyện" in proc1.stdout
    assert "[DATASET]" in proc1.stdout
    assert "rows=7 identities=5 train_rows=4 val_rows=3" in proc1.stdout
    assert "train_identities=3 val_identities=2" in proc1.stdout
    assert "[PLAN] config:" in proc1.stdout
    assert "steps=8 epochs=4 steps_per_epoch=2 batch_size=2" in proc1.stdout
    assert "lr=0.0005 lora_rank=8 seed=7 chunk_d=4 val_fraction=0.25" in proc1.stdout
    assert (
        "loss_weights: identity=1 shape_3dmm=1.5 blink_eye=1.2 "
        "gaze=0.8 lip=1 temporal=0.6"
    ) in proc1.stdout
    assert "training_status=NOT_RUN" in proc1.stdout
    assert "training_executed=False" in proc1.stdout
    assert f"[OUTPUT] wrote plan JSON: {out1}" in proc1.stdout

    assert out1.is_file()
    plan1 = json.loads(out1.read_text(encoding="utf-8"))
    assert plan1["schema_version"] == "finetune-3d-aware-plan/v1"
    assert plan1["steps"] == 8
    assert plan1["epochs"] == 4
    assert plan1["steps_per_epoch"] == 2
    assert plan1["batch_size"] == 2
    assert plan1["lr"] == 0.0005
    assert plan1["lora_rank"] == 8
    assert plan1["seed"] == 7
    assert plan1["chunk_d"] == 4
    assert plan1["val_fraction"] == 0.25
    assert plan1["loss_weights"] == EXPECTED_LOSS_WEIGHTS
    assert [loss["symbol"] for loss in plan1["losses"]] == [
        "L_id",
        "L_3dmm",
        "L_blink",
        "L_gaze",
        "L_lip",
        "L_temporal",
    ]
    assert "total_loss_formula" in plan1
    assert "Total loss:" not in out1.read_text(encoding="utf-8")
    assert plan1["total_loss_formula"].startswith("1 * L_id + 1.5 * L_3dmm")
    dataset = plan1["dataset"]
    assert dataset["manifest_path"] == str(manifest.resolve())
    assert dataset["total_rows"] == 7
    assert dataset["total_identities"] == 5
    assert dataset["train_rows"] == 4
    assert dataset["val_rows"] == 3
    assert dataset["train_identities"] == 3
    assert dataset["val_identities"] == 2
    assert dataset["split_identity_ids"]["train"] == ["alice-1", "bob-7", "id-1"]
    assert dataset["split_identity_ids"]["val"] == ["subject-2", "subject-6"]
    assert dataset["hashed_split_identities"] == 5
    assert dataset["explicit_split_identities"] == 0
    backend = plan1["backend"]
    assert backend["status"] in {"BLOCKED", "READY_FOR_IMPLEMENTATION"}
    assert backend["training_status"] == "NOT_RUN"
    assert isinstance(backend["reasons"], list) and backend["reasons"]
    assert backend["torch"]["torch_available"] in {True, False}
    assert backend["required_torch"] == ">=2.2"
    execution = plan1["execution"]
    assert execution["training_executed"] is False
    assert execution["checkpoint_written"] is False
    assert execution["weights_written"] is False
    assert execution["metrics_recorded"] is False
    assert "không chạy huấn luyện" in execution["note"]

    proc2 = _run_script(*common_args, "--output", str(out2), cwd=tmp_path)
    assert proc2.returncode == 0, (proc2.stdout, proc2.stderr)
    assert out1.read_bytes() == out2.read_bytes()  # deterministic
    assert not [path for path in out1.parent.iterdir() if path.name.endswith(".tmp")]
    assert list(out1.parent.iterdir()) == [out1]

    new_files = _all_files(tmp_path) - dataset_files_before
    assert new_files == {
        out1.relative_to(tmp_path),
        out2.relative_to(tmp_path),
    }


def test_split_is_identity_level_hash_based_and_deterministic(tmp_path: Path, ft) -> None:
    manifest_path = _build_demo_dataset(tmp_path)
    manifest = ft.load_dataset_manifest(manifest_path, val_fraction=0.25)
    assert len(manifest.samples) == 7
    assert len(manifest.train_samples) == 4
    assert len(manifest.val_samples) == 3
    assert set(manifest.train_identity_ids) == {"alice-1", "bob-7", "id-1"}
    assert set(manifest.val_identity_ids) == {"subject-2", "subject-6"}
    assert set(manifest.train_identity_ids).isdisjoint(manifest.val_identity_ids)
    assert set(manifest.train_identity_ids) | set(manifest.val_identity_ids) == {
        sample.identity_id for sample in manifest.samples
    }
    for identity_id in manifest.hashed_split_identity_ids:
        expected_val = _hash_bucket(identity_id) < 0.25
        assert (identity_id in manifest.val_identity_ids) is expected_val
    for sample in manifest.samples:
        assert sample.source_image.is_absolute() and sample.source_image.is_file()
        assert sample.target_image.is_absolute() and sample.target_image.is_file()
        if sample.identity_id in manifest.val_identity_ids:
            assert sample.split == "val"
        else:
            assert sample.split == "train"
    sub6 = next(sample for sample in manifest.samples if sample.sample_id == "s-sub6")
    assert sub6.metadata["expression"] == "blink_left"
    assert sub6.metadata["pose"]["yaw"] == -12.5
    assert "target_landmarks" in sub6.metadata

    again = ft.load_dataset_manifest(manifest_path, val_fraction=0.25)
    assert again.summary() == manifest.summary()
    assert [sample.sample_id for sample in again.samples] == [
        sample.sample_id for sample in manifest.samples
    ]

    no_val = ft.load_dataset_manifest(manifest_path, val_fraction=0.0)
    assert len(no_val.train_samples) == 7
    assert no_val.val_samples == ()
    assert no_val.val_identity_ids == ()


def test_explicit_split_rules_and_conflict_errors(tmp_path: Path, ft) -> None:
    root = tmp_path / "explicit"
    src = _touch(root / "src.png")
    t1 = _touch(root / "t1.png")
    t2 = _touch(root / "t2.png")
    t3 = _touch(root / "t3.png")
    manifest_path = _write_manifest(
        root / "manifest.jsonl",
        [
            {
                "identity_id": "exp-train",
                "source_image": src.name,
                "target_image": t1.name,
                "split": "train",
            },
            {
                "identity_id": "exp-train",
                "source_image": src.name,
                "target_image": t2.name,
            },
            {
                "identity_id": "exp-val",
                "source_image": src.name,
                "target_image": t3.name,
                "split": "VAL",
            },
        ],
    )
    manifest = ft.load_dataset_manifest(manifest_path, val_fraction=0.0)
    by_identity: dict[str, set[str]] = {}
    for sample in manifest.samples:
        by_identity.setdefault(sample.identity_id, set()).add(sample.split)
    assert by_identity == {"exp-train": {"train"}, "exp-val": {"val"}}
    assert manifest.explicit_split_identity_ids == ("exp-train", "exp-val")
    assert manifest.hashed_split_identity_ids == ()

    conflict_path = _write_manifest(
        root / "conflict.jsonl",
        [
            {
                "identity_id": "same",
                "source_image": src.name,
                "target_image": t1.name,
                "split": "train",
            },
            {
                "identity_id": "same",
                "source_image": src.name,
                "target_image": t2.name,
                "split": "val",
            },
        ],
    )
    with pytest.raises(ft.ManifestError, match="xung đột"):
        ft.load_dataset_manifest(conflict_path, val_fraction=0.25)
    proc = _run_script("--dry-run", "--manifest", str(conflict_path), cwd=tmp_path)
    assert proc.returncode == 2
    assert "[ERROR] manifest:" in proc.stderr
    assert "xung đột" in proc.stderr


def test_invalid_manifests_return_exit_2_without_output(tmp_path: Path) -> None:
    root = tmp_path / "invalid"
    root.mkdir()
    _touch(root / "src.png")
    _touch(root / "tgt.png")
    _touch(root / "tgt2.png")
    _touch(root / "note.txt")
    (root / "folder.png").mkdir()

    def row(**overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "identity_id": "a",
            "source_image": "src.png",
            "target_image": "tgt.png",
        }
        base.update(overrides)
        return base

    cases: list[tuple[str, Path, str]] = []

    missing_manifest = root / "does-not-exist.jsonl"
    cases.append(("missing-manifest", missing_manifest, "không tìm thấy manifest"))
    cases.append(("empty", _write_manifest(root / "empty.jsonl", []), "manifest rỗng"))
    cases.append(
        ("blank", _write_manifest(root / "blank.jsonl", ["", "   "]), "manifest rỗng")
    )
    cases.append(
        ("bad-json", _write_manifest(root / "bad.jsonl", ["{not json"]), "JSON không hợp lệ")
    )
    cases.append(
        ("not-object", _write_manifest(root / "array.jsonl", ["[1, 2]"]), "JSON object")
    )
    cases.append(
        (
            "missing-identity",
            _write_manifest(
                root / "no-id.jsonl",
                [{"source_image": "src.png", "target_image": "tgt.png"}],
            ),
            "identity_id",
        )
    )
    cases.append(
        (
            "empty-source",
            _write_manifest(root / "empty-src.jsonl", [row(source_image="  ")]),
            "source_image",
        )
    )
    cases.append(
        (
            "missing-file",
            _write_manifest(root / "missing-img.jsonl", [row(target_image="nope.png")]),
            "không tồn tại",
        )
    )
    cases.append(
        (
            "bad-suffix",
            _write_manifest(root / "bad-suffix.jsonl", [row(target_image="note.txt")]),
            "đuôi ảnh",
        )
    )
    cases.append(
        (
            "dir-as-image",
            _write_manifest(root / "dir-img.jsonl", [row(target_image="folder.png")]),
            "không tồn tại",
        )
    )
    cases.append(
        (
            "duplicate-id",
            _write_manifest(
                root / "dup-id.jsonl",
                [row(id="same"), row(id="same", target_image="tgt2.png")],
            ),
            "trùng id",
        )
    )
    cases.append(
        (
            "duplicate-triple",
            _write_manifest(
                root / "dup-triple.jsonl",
                [row(id="one"), row(id="two")],
            ),
            "trùng cặp",
        )
    )
    cases.append(
        (
            "bad-split",
            _write_manifest(root / "bad-split.jsonl", [row(split="test")]),
            "split",
        )
    )

    for name, manifest_path, expected in cases:
        output_path = root / f"{name}-out.json"
        proc = _run_script(
            "--dry-run",
            "--manifest",
            str(manifest_path),
            "--output",
            str(output_path),
            cwd=tmp_path,
        )
        assert proc.returncode == 2, (name, proc.stdout, proc.stderr)
        assert "[ERROR] manifest:" in proc.stderr, (name, proc.stderr)
        assert expected in proc.stderr, (name, proc.stderr)
        assert not output_path.exists(), name


def test_invalid_arguments_and_output_guards(tmp_path: Path) -> None:
    manifest = _build_demo_dataset(tmp_path)
    bad_arg_cases = [
        ("--dry-run", "--manifest", str(manifest), "--val-fraction", "1.0"),
        ("--dry-run", "--manifest", str(manifest), "--val-fraction", "-0.01"),
        ("--dry-run", "--manifest", str(manifest), "--steps", "0"),
        ("--dry-run", "--manifest", str(manifest), "--batch-size", "0"),
        ("--dry-run", "--manifest", str(manifest), "--lora-rank", "0"),
        ("--dry-run", "--manifest", str(manifest), "--lr", "0"),
        ("--dry-run", "--manifest", str(manifest), "--chunk-d", "0"),
        ("--plan",),
    ]
    for args in bad_arg_cases:
        proc = _run_script(*args, cwd=tmp_path)
        assert proc.returncode == 2, (args, proc.stdout, proc.stderr)
        assert proc.stderr.strip(), args

    out_without_mode = tmp_path / "should-not-exist.json"
    proc = _run_script(
        "--manifest",
        str(manifest),
        "--output",
        str(out_without_mode),
        cwd=tmp_path,
    )
    assert proc.returncode == 2
    assert "--output chỉ dùng cùng --plan hoặc --dry-run" in proc.stderr
    assert not out_without_mode.exists()

    out_without_manifest = tmp_path / "no-manifest.json"
    proc = _run_script("--dry-run", "--output", str(out_without_manifest), cwd=tmp_path)
    assert proc.returncode == 2
    assert "--output yêu cầu --manifest" in proc.stderr
    assert not out_without_manifest.exists()

    # Các đường dẫn nhạy cảm/nguy hiểm hoặc trùng input bị từ chối trước khi ghi.
    existing_dir = tmp_path / "existing-dir"
    existing_dir.mkdir()
    image_file = manifest.parent / "images" / "id-1_src.jpg"
    bad_outputs = [
        tmp_path / ".env",
        tmp_path / "sub" / ".env.local",
        tmp_path / ".ssh" / "plan.json",
        tmp_path / "id_rsa",
        tmp_path / "cert.pem",
        existing_dir,
        manifest,
        image_file,
    ]
    for bad_output in bad_outputs:
        proc = _run_script(
            "--dry-run",
            "--manifest",
            str(manifest),
            "--output",
            str(bad_output),
            cwd=tmp_path,
        )
        assert proc.returncode == 2, (bad_output, proc.stdout, proc.stderr)
        assert "[ERROR] output:" in proc.stderr, (bad_output, proc.stderr)
        if bad_output not in {existing_dir, manifest, image_file}:
            assert not bad_output.exists(), bad_output

    blocker = tmp_path / "blocker-file"
    blocker.write_text("not a directory", encoding="utf-8")
    inside_blocker = blocker / "plan.json"
    proc = _run_script(
        "--dry-run",
        "--manifest",
        str(manifest),
        "--output",
        str(inside_blocker),
        cwd=tmp_path,
    )
    assert proc.returncode == 2
    assert "[ERROR] output:" in proc.stderr
    assert not inside_blocker.exists()


def test_plan_mode_prints_pure_deterministic_json_and_honest_backend(
    tmp_path: Path,
) -> None:
    manifest = _build_demo_dataset(tmp_path)
    proc = _run_script(
        "--plan",
        "--manifest",
        str(manifest),
        "--val-fraction",
        "0.25",
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)  # stdout thuần JSON, không lẫn header human
    assert "ImageGuard" not in proc.stdout
    assert plan["schema_version"] == "finetune-3d-aware-plan/v1"
    assert plan["loss_weights"] == EXPECTED_LOSS_WEIGHTS
    assert plan["dataset"]["train_rows"] == 4
    assert plan["dataset"]["val_rows"] == 3
    assert plan["backend"]["training_status"] == "NOT_RUN"
    assert plan["backend"]["status"] in {"BLOCKED", "READY_FOR_IMPLEMENTATION"}
    if plan["backend"]["torch"]["torch_available"] is False:
        assert plan["backend"]["status"] == "BLOCKED"
        assert "torch_unavailable" in plan["backend"]["reasons"]
        assert "BLOCKED" in proc.stdout and "NOT_RUN" in proc.stdout
    assert plan["execution"]["training_executed"] is False
    assert plan["execution"]["weights_written"] is False

    out = tmp_path / "plan-out" / "plan.json"
    proc2 = _run_script(
        "--plan",
        "--manifest",
        str(manifest),
        "--val-fraction",
        "0.25",
        "--output",
        str(out),
        cwd=tmp_path,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert json.loads(proc2.stdout) == plan
    assert json.loads(out.read_text(encoding="utf-8")) == plan
    assert not [path for path in out.parent.iterdir() if path.suffix == ".tmp"]


def test_training_mode_reports_blocked_or_not_run_and_writes_nothing(
    tmp_path: Path,
) -> None:
    manifest = _build_demo_dataset(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    files_before = _all_files(tmp_path)
    proc = _run_script("--manifest", str(manifest), cwd=run_dir)
    assert list(run_dir.iterdir()) == []
    assert _all_files(tmp_path) == files_before
    torch_present = importlib.util.find_spec("torch") is not None
    assert "[NOT_RUN]" in proc.stdout
    assert "[DATASET] manifest hợp lệ" in proc.stdout
    if not torch_present:
        assert proc.returncode == 2
        assert "[BLOCKED]" in proc.stdout
        assert "torch" in proc.stdout
    else:
        assert proc.returncode in {2, 3}
        if proc.returncode == 2:
            assert "[BLOCKED]" in proc.stdout
        else:
            assert "Không có trọng số/checkpoint nào được ghi" in proc.stdout


def test_write_plan_json_atomic_and_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ft
) -> None:
    target = tmp_path / "nested" / "plan.json"
    plan = {"steps": 4, "execution": {"training_executed": False}, "schema": "v1"}
    written = ft.write_plan_json(plan, target)
    assert written == target.resolve()
    expected_text = json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    assert target.read_text(encoding="utf-8") == expected_text
    assert list(target.parent.iterdir()) == [target]

    # Nếu os.replace lỗi: file cũ được giữ nguyên và temp bị dọn.
    target.write_text("old-content", encoding="utf-8")

    def fail_replace(src: object, dst: object) -> None:
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(ft.os, "replace", fail_replace)
        with pytest.raises(ft.PlanOutputError, match="không thể ghi --output"):
            ft.write_plan_json(plan, target)
    assert target.read_text(encoding="utf-8") == "old-content"
    assert list(target.parent.iterdir()) == [target]


def test_public_api_and_no_top_level_torch_import(ft) -> None:
    for name in (
        "LOSS_SPECS",
        "TOTAL_LOSS_FORMULA",
        "REQUIRED_TORCH",
        "REQUIRED_CUDA",
        "loss_registry",
        "_probe_torch",
        "environment_report",
        "build_parser",
        "main",
        "load_dataset_manifest",
        "build_training_plan",
        "write_plan_json",
    ):
        assert hasattr(ft, name), name
    assert len(ft.LOSS_SPECS) == 6
    assert {spec.key: spec.default_weight for spec in ft.LOSS_SPECS} == EXPECTED_LOSS_WEIGHTS
    report = ft.environment_report()
    assert report["training_status"] == "NOT_RUN"
    assert report["loss_count"] == 6

    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "torch" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module not in {"torch", "torchvision"}

    # Load lại module trong sys.modules sạch để chắc chắn import không kéo torch.
    had_torch_before = "torch" in sys.modules
    module_name = "finetune_3d_aware_swapper_no_torch_probe"
    _load_script_module(module_name)
    try:
        assert ("torch" in sys.modules) == had_torch_before
    finally:
        sys.modules.pop(module_name, None)
