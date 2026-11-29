"""Đánh giá ensemble deepfake trên bộ ảnh có nhãn (real/fake).

Chạy từng detector riêng lẻ (cues cổ điển, GenConViT-ED, CoC Xception, DIP đã
học nếu có) VÀ ``deepfake_ensemble`` trên một split cố định, rồi báo cáo cho mỗi
detector: coverage, quyết định thực tế (kể cả từ chối kết luận) và phép
đo riêng bằng điểm/ngưỡng cố định. Không học, không chỉnh ngưỡng.
"""

from __future__ import annotations

import platform
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from imageguard.core import limits
from imageguard.core.config import ThresholdSet, load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.errors import ErrorResult
from imageguard.core.io import safe_open
from imageguard.core.models import AlgorithmResult
from imageguard.evaluation.deepfake_study import (
    _assert_model_holdout,
    _content_hashes,
    _digest,
    _image_path,
    score_roc_auc,
    validate_manifest,
)
from imageguard.forensics.auxiliary.deepfake_cues import DeepfakeCues
from imageguard.forensics.auxiliary.deepfake_model import (
    config_digest,
    validate_model,
)
from imageguard.forensics.auxiliary.learned_deepfake import LearnedDeepfakeCues
from imageguard.forensics.base import Method
from imageguard.forensics.fusion import combine
from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble, member_score
from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
from imageguard.forensics.ml.deepfake_screen_coc import DeepfakeScreenCoC

# key báo cáo → (factory nhận model DIP hoặc None, section ngưỡng, key ngưỡng)
DETECTOR_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("deepfake_cues", "cues", "deepfake", "score_thresh"),
    ("deepfake_ml", "ml", "deepfake_ml", "fake_thresh"),
    ("deepfake_screen", "screen", "deepfake_screen_coc", "fake_thresh"),
)
LEARNED_KEY = "learned_dip"
ENSEMBLE_KEY = "deepfake_ensemble"
LEARNED_THRESHOLD = 0.5  # LearnedDeepfakeCues: sigmoid(margin) >= 0.5 <=> margin >= 0
SCREENING_METHODS = {
    "deepfake_ml": MethodName.DEEPFAKE_ML,
    "deepfake_screen": MethodName.DEEPFAKE_SCREEN_COC,
    ENSEMBLE_KEY: MethodName.DEEPFAKE_ENSEMBLE,
}


def _build_detectors(model: dict | None) -> dict[str, Method]:
    return {
        "cues": LearnedDeepfakeCues(model) if model is not None else DeepfakeCues(),
        "ml": DeepfakeGenConViT(),
        "screen": DeepfakeScreenCoC(),
    }


def classification_metrics(
    scores: list[float], labels: list[bool], *, threshold: float
) -> dict:
    """Accuracy/precision/recall/F1 tại một ngưỡng cố định; None khi mẫu rỗng."""
    if len(scores) != len(labels):
        raise ValueError("score and label lengths differ")
    tp = sum(1 for s, y in zip(scores, labels, strict=True) if s >= threshold and y)
    fp = sum(1 for s, y in zip(scores, labels, strict=True) if s >= threshold and not y)
    tn = sum(1 for s, y in zip(scores, labels, strict=True) if s < threshold and not y)
    fn = sum(1 for s, y in zip(scores, labels, strict=True) if s < threshold and y)
    return {"threshold": threshold, **_binary_metrics(tp, fp, tn, fn)}


def _binary_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    n = tp + fp + tn + fn
    f1_denominator = 2 * tp + fp + fn
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / n if n else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / f1_denominator if f1_denominator else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
    }


def _runtime_decision(key: str, result: AlgorithmResult, score: float | None) -> str:
    if result.verdict in {Verdict.ERROR, Verdict.NOT_APPLICABLE}:
        return "unavailable"
    if key in {"deepfake_cues", LEARNED_KEY}:
        flag = result.evidence.get("cue_flag")
        if result.evidence.get("cue_unavailable") or not isinstance(flag, bool):
            return "unavailable"
        return "flagged" if flag else "not_flagged"
    if result.verdict is Verdict.SUSPICIOUS_INDICATION:
        return "flagged"
    if result.verdict is Verdict.NO_INDICATION:
        return "not_flagged"
    return "abstained" if score is not None else "unavailable"


def _result_entry(key: str, result: AlgorithmResult) -> dict:
    score = member_score(result)
    reason = None
    if result.verdict in {Verdict.ERROR, Verdict.NOT_APPLICABLE}:
        reason = result.verdict.value
    elif score is None:
        reason = result.evidence.get("unavailable_reason") or "invalid_score"
    return {
        "score": score,
        "verdict": result.verdict.value,
        "exclusion_reason": reason,
        "runtime_decision": _runtime_decision(key, result, score),
    }


def _summarize_runtime(
    entries: list[tuple[str, str, str]], decision_field: str
) -> dict:
    by_class: dict[str, dict] = {}
    for label in ("real", "fake"):
        groups: dict[str, Counter[str]] = defaultdict(Counter)
        decisions: Counter[str] = Counter()
        for name, group, decision in entries:
            if name == label:
                groups[group][decision] += 1
                decisions[decision] += 1
        total = decisions.total()
        by_class[label] = {
            "n_total": total,
            "flagged": decisions["flagged"],
            "not_flagged": decisions["not_flagged"],
            "abstained": decisions["abstained"],
            "unavailable": decisions["unavailable"],
            "flag_yield": decisions["flagged"] / total if total else None,
            "n_source_groups": len(groups),
            "macro_source_flag_yield": (
                sum(group["flagged"] / group.total() for group in groups.values())
                / len(groups)
                if groups
                else None
            ),
        }
    fake, real = by_class["fake"], by_class["real"]
    decided = _binary_metrics(
        fake["flagged"], real["flagged"], real["not_flagged"], fake["not_flagged"]
    )
    return {
        "decision_field": decision_field,
        "n_decided": decided["n"],
        "n_abstained": fake["abstained"] + real["abstained"],
        "n_unavailable": fake["unavailable"] + real["unavailable"],
        "decision_coverage": decided["n"] / len(entries) if entries else None,
        "by_class": by_class,
        "classification_decided": decided,
    }


def _usable_screening_method_count(row: dict) -> int:
    unavailable = {None, Verdict.ERROR.value, Verdict.NOT_APPLICABLE.value}
    return sum(
        row["detectors"][key]["verdict"] not in unavailable for key in SCREENING_METHODS
    )


def summarize_screening_stack(rows: list[dict]) -> dict:
    """Replay application fusion for the three Deepfake screening methods only."""
    runtime = []
    for row in rows:
        methods = [
            AlgorithmResult(
                method=method,
                verdict=Verdict(
                    row["detectors"][key]["verdict"] or Verdict.NOT_APPLICABLE
                ),
            )
            for key, method in SCREENING_METHODS.items()
        ]
        verdict, _, _ = combine(methods)
        if all(m.verdict in {Verdict.NOT_APPLICABLE, Verdict.ERROR} for m in methods):
            decision = "unavailable"
        elif verdict is Verdict.INCONCLUSIVE:
            decision = "abstained"
        else:
            decision = (
                "flagged" if verdict is Verdict.SUSPICIOUS_INDICATION else "not_flagged"
            )
        runtime.append((row["label"], row["source_group"], decision))

    summary = {
        "methods": list(SCREENING_METHODS),
        **_summarize_runtime(runtime, "fused_verdict"),
    }
    usable_counts: Counter[str] = Counter()
    clear_counts: Counter[str] = Counter()
    flagged_counts: Counter[str] = Counter()
    class_clear_counts = {"real": Counter(), "fake": Counter()}
    class_flagged_counts = {"real": Counter(), "fake": Counter()}
    for row, (label, _group, decision) in zip(rows, runtime, strict=True):
        usable = str(_usable_screening_method_count(row))
        usable_counts[usable] += 1
        if decision == "not_flagged":
            clear_counts[usable] += 1
            class_clear_counts[label][usable] += 1
        elif decision == "flagged":
            flagged_counts[usable] += 1
            class_flagged_counts[label][usable] += 1
    for label in ("real", "fake"):
        class_clear = summary["by_class"][label]["not_flagged"]
        partial_clear = class_clear_counts[label]["1"] + class_clear_counts[label]["2"]
        summary["by_class"][label]["clear_by_usable_method_count"] = {
            str(n): class_clear_counts[label][str(n)] for n in (1, 2, 3)
        }
        summary["by_class"][label]["flagged_by_usable_method_count"] = {
            str(n): class_flagged_counts[label][str(n)] for n in (1, 2, 3)
        }
        summary["by_class"][label]["clear_partial_coverage_share"] = (
            partial_clear / class_clear if class_clear else None
        )
    n_clear = clear_counts.total()
    n_partial_clear = clear_counts["1"] + clear_counts["2"]
    summary.update(
        {
            "fusion_semantics": (
                "application fusion flags when any usable method is suspicious and clears only "
                "when every usable method is NO_INDICATION; unavailable/error methods are "
                "excluded, so one NO_INDICATION plus two unavailable methods is a clear that "
                "rests on fewer than three methods; zero usable methods is reported unavailable"
            ),
            "usable_method_counts": {str(n): usable_counts[str(n)] for n in range(4)},
            "clear_by_usable_method_count": {
                str(n): clear_counts[str(n)] for n in (1, 2, 3)
            },
            "flagged_by_usable_method_count": {
                str(n): flagged_counts[str(n)] for n in (1, 2, 3)
            },
            "n_clear_with_partial_coverage": n_partial_clear,
            "clear_partial_coverage_share": (
                n_partial_clear / n_clear if n_clear else None
            ),
        }
    )
    return summary


def summarize_paired_scores(rows: list[dict]) -> dict:
    """Compare score rankings only on frames scored by all three methods."""
    paired = [
        row
        for row in rows
        if all(
            row["detectors"][key]["exclusion_reason"] is None
            for key in SCREENING_METHODS
        )
    ]
    labels = [row["label"] == "fake" for row in paired]
    input_labels = [row["label"] == "fake" for row in rows]
    return {
        "n_input_by_class": {
            "real": input_labels.count(False),
            "fake": input_labels.count(True),
        },
        "n_eligible_by_class": {
            "real": labels.count(False),
            "fake": labels.count(True),
        },
        "n_ineligible_by_method": {
            key: sum(
                row["detectors"][key]["exclusion_reason"] is not None for row in rows
            )
            for key in SCREENING_METHODS
        },
        "roc_auc": {
            key: score_roc_auc(
                [row["detectors"][key]["score"] for row in paired], labels
            )
            for key in SCREENING_METHODS
        },
    }


def _summarize_detector(rows: list[dict], key: str, threshold: float) -> dict:
    """Use the complete selected split as denominator for both coverage measures."""
    entries = [(row["label"], row["detectors"][key]) for row in rows]
    eligible = [
        (label, entry) for label, entry in entries if entry["exclusion_reason"] is None
    ]
    scores = [entry["score"] for _, entry in eligible]
    labels = [label == "fake" for label, _ in eligible]
    by_class = {}
    for label in ("real", "fake"):
        class_entries = [entry for name, entry in entries if name == label]
        total = len(class_entries)
        scored = sum(entry["exclusion_reason"] is None for entry in class_entries)
        by_class[label] = {
            "n_total": total,
            "n_eligible": scored,
            "n_excluded": total - scored,
            "coverage": scored / total if total else None,
        }
    runtime = [
        (row["label"], row["source_group"], row["detectors"][key]["runtime_decision"])
        for row in rows
    ]
    decision_field = "cue_flag" if key in {"deepfake_cues", LEARNED_KEY} else "verdict"
    exclusions = Counter(
        entry["exclusion_reason"] for _, entry in entries if entry["exclusion_reason"]
    )
    return {
        "decision_threshold": threshold,
        "n_total": len(rows),
        "n_eligible": len(eligible),
        "n_excluded": len(rows) - len(eligible),
        "coverage": len(eligible) / len(rows) if rows else None,
        "exclusions": dict(sorted(exclusions.items())),
        "by_class": by_class,
        "score_roc_auc_eligible": score_roc_auc(scores, labels) if scores else None,
        "classification_at_threshold": classification_metrics(
            scores, labels, threshold=threshold
        )
        if scores
        else None,
        "runtime_decisions": _summarize_runtime(runtime, decision_field),
    }


def _evaluate_sample(
    sample: dict,
    *,
    root: Path,
    cfg: ThresholdSet,
    hashes: dict[str, str],
    detectors: dict[str, Method],
    ensemble: DeepfakeEnsemble,
    cues_key: str,
    report_keys: list[str],
) -> dict:
    row = {key: sample[key] for key in ("id", "label", "source_group", "split")}
    row.update(
        condition=sample.get("condition", "original"),
        sha256=hashes.get(sample["id"]),
        input_exclusion=None,
        detectors={},
    )
    doc = safe_open(_image_path(root, sample["path"]), cfg)
    if isinstance(doc, ErrorResult):
        row["input_exclusion"] = f"input:{doc.code.value}"
    elif doc.sha256 != hashes.get(sample["id"]):
        raise ValueError(f"image changed during evaluation: {sample['id']!r}")
    elif doc.capture_layout != "single":
        row["input_exclusion"] = "unsupported_capture_layout"
    else:
        results: dict[str, AlgorithmResult | Exception] = {}
        for key, factory_key, _, _ in DETECTOR_SPECS:
            report_key = cues_key if key == "deepfake_cues" else key
            try:
                result = detectors[factory_key].analyze(doc, cfg)
            except Exception as error:  # noqa: BLE001 - giữ đủ mẫu trong mẫu số đánh giá
                results[report_key] = error
                entry = _excluded_entry(f"analyzer:{type(error).__name__}")
            else:
                results[report_key] = result
                entry = _result_entry(report_key, result)
            row["detectors"][report_key] = entry

        def run_member(key: str, _method: Method, outcomes=results) -> AlgorithmResult:
            outcome = outcomes[key]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        try:
            # Same image/config/raw member output as the standalone row.
            result = ensemble.analyze(doc, cfg, run_member=run_member)
        except Exception as error:  # noqa: BLE001
            entry = _excluded_entry(f"analyzer:{type(error).__name__}")
        else:
            entry = _result_entry(ENSEMBLE_KEY, result)
            entry["members_available"] = result.evidence.get("members_available")
            entry["agreement_fake_frac"] = result.evidence.get("agreement_fake_frac")
            entry["promoted_from_member"] = result.evidence.get("promoted_from_member")
        row["detectors"][ENSEMBLE_KEY] = entry
    if row["input_exclusion"] is not None:
        row["detectors"] = {
            key: _excluded_entry(row["input_exclusion"]) for key in report_keys
        }
    return row


def run_deepfake_ensemble_study(
    manifest: dict,
    root: Path,
    *,
    split: str = "test",
    cfg: ThresholdSet | None = None,
    model: dict | None = None,
    workers: int = 1,
) -> dict:
    """Chạy mọi detector deepfake + ensemble trên một split có nhãn, trả báo cáo JSON-able."""
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    samples = validate_manifest(manifest, root)
    selected = [sample for sample in samples if sample["split"] == split]
    if not selected:
        raise ValueError(f"manifest has no {split} samples")
    cfg = cfg or load_thresholds()
    hashes, unhashed = _content_hashes(
        samples, root, cfg.limit("max_file_bytes", limits.MAX_FILE_BYTES)
    )
    if model is not None:
        if split != "test":
            raise ValueError(
                "a learned model may only be evaluated on test; use grouped OOF for dev"
            )
        model = validate_model(model, expected_config_sha256=config_digest(cfg.raw))
        _assert_model_holdout(model, selected, hashes)

    detectors = _build_detectors(model)
    ensemble = DeepfakeEnsemble(model)
    cues_key = LEARNED_KEY if model is not None else "deepfake_cues"
    report_keys = [cues_key, "deepfake_ml", "deepfake_screen", ENSEMBLE_KEY]

    def evaluate(sample: dict) -> dict:
        return _evaluate_sample(
            sample,
            root=root,
            cfg=cfg,
            hashes=hashes,
            detectors=detectors,
            ensemble=ensemble,
            cues_key=cues_key,
            report_keys=report_keys,
        )

    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1 or len(selected) < 2:
        rows = [evaluate(sample) for sample in selected]
    else:
        # The first sample initializes lazy ONNX sessions serially. Remaining
        # rows are independent; executor.map preserves manifest order.
        first = evaluate(selected[0])
        with ThreadPoolExecutor(max_workers=workers) as executor:
            rows = [first, *executor.map(evaluate, selected[1:])]

    thresholds = {
        key: float(cfg.value(section, config_key))
        for key, _, section, config_key in DETECTOR_SPECS
    }
    thresholds.update(
        {
            LEARNED_KEY: LEARNED_THRESHOLD,
            ENSEMBLE_KEY: float(cfg.value("deepfake_ensemble", "fake_thresh")),
        }
    )
    detector_summaries = {
        key: _summarize_detector(rows, key, thresholds[key]) for key in report_keys
    }
    return {
        "protocol": "deepfake-ensemble-study-v2",
        "scope": (
            "frame-level detector comparison on a labelled split; scores are heuristic indices, "
            "not probabilities; ensemble combines member scores by explicit weighted mean; "
            "no authenticity verdict"
        ),
        "split": split,
        "evaluation_workers": workers,
        "manifest_sha256": _digest(manifest),
        "config_sha256": config_digest(cfg.raw),
        "model_sha256": None if model is None else model["model_sha256"],
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "integrity": {
            "n_manifest_samples": len(samples),
            "n_hashed": len(hashes),
            "unhashed_ids": unhashed,
        },
        "detectors": detector_summaries,
        "screening_stack": summarize_screening_stack(rows),
        "paired_scores": summarize_paired_scores(rows),
        "by_condition": {
            condition: _summarize_detector(
                [row for row in rows if row["condition"] == condition],
                ENSEMBLE_KEY,
                thresholds[ENSEMBLE_KEY],
            )
            for condition in sorted({row["condition"] for row in rows})
        },
        "samples": rows,
    }


def _excluded_entry(reason: str) -> dict:
    return {
        "score": None,
        "verdict": None,
        "exclusion_reason": reason,
        "runtime_decision": "unavailable",
    }
