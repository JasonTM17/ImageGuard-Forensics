"""Deepfake coverage detail reflects enabled ensemble member outcomes."""

from __future__ import annotations

import sys
import threading
from types import ModuleType

import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.forensics.fusion import deepfake_screening_detail
from imageguard.forensics.ml import deepfake_genconvit, deepfake_screen_coc


@pytest.mark.parametrize(
    ("members", "minimum", "expected"),
    [
        (
            {
                "deepfake_cues": {"available": True},
                "deepfake_ml": {"available": True},
                "deepfake_screen": {"available": False, "reason": "not_applicable"},
            },
            2,
            "có kết quả một phần",
        ),
        (
            {
                "deepfake_cues": {"available": True},
                "deepfake_ml": {"available": True},
                "deepfake_screen": {"available": False, "reason": "not_applicable"},
            },
            3,
            "có kết quả một phần",
        ),
        (
            {
                "deepfake_cues": {"available": True},
                "deepfake_ml": {"available": True},
                "deepfake_screen": {"available": False, "reason": "disabled_by_weight"},
            },
            2,
            "đã sàng lọc vùng mặt.",
        ),
        (
            {
                "deepfake_cues": {"available": True},
                "deepfake_ml": {"available": False, "reason": "disabled_by_weight"},
            },
            1,
            "chỉ có dấu hiệu khám phá vùng mặt.",
        ),
        (
            {"deepfake_ml": {"available": False, "reason": "error:ValueError"}},
            1,
            "không hoàn tất",
        ),
        (
            {
                "deepfake_ml": {
                    "available": False,
                    "reason": "error",
                    "verdict": "error",
                }
            },
            1,
            "không hoàn tất",
        ),
    ],
)
def test_deepfake_screening_detail_member_coverage(members, minimum, expected) -> None:
    count = sum(member["available"] for member in members.values())
    result = AlgorithmResult(
        method=MethodName.DEEPFAKE_ENSEMBLE,
        verdict=Verdict.INCONCLUSIVE if count else Verdict.NOT_APPLICABLE,
        score=0.4 if count else None,
        score_definition="Ensemble heuristic",
        evidence={
            "members": members,
            "members_available": count,
            "min_members": minimum,
        },
    )

    assert deepfake_screening_detail([result]).startswith(expected)


@pytest.mark.parametrize(
    ("method", "verdict", "evidence"),
    [
        (MethodName.DEEPFAKE_ML, Verdict.ERROR, {"error": "cancelled"}),
        (
            MethodName.DEEPFAKE_SCREEN_COC,
            Verdict.INCONCLUSIVE,
            {"unavailable_reason": "cancelled"},
        ),
        (
            MethodName.DEEPFAKE_ENSEMBLE,
            Verdict.NOT_APPLICABLE,
            {"members": {"deepfake_ml": {"available": False, "reason": "cancelled"}}},
        ),
    ],
)
def test_deepfake_coverage_recognizes_cancelled_without_scores(method, verdict, evidence) -> None:
    result = AlgorithmResult(
        method=method,
        verdict=verdict,
        score=None,
        score_definition="Ensemble heuristic",
        evidence=evidence,
    )

    assert deepfake_screening_detail([result]) == "đã hủy trước khi có kết quả sàng lọc."


def test_deepfake_coverage_keeps_real_errors_visible_when_another_method_is_cancelled() -> None:
    cancelled_ml = AlgorithmResult(
        method=MethodName.DEEPFAKE_ML,
        verdict=Verdict.ERROR,
        evidence={"error": "cancelled"},
    )
    real_error = AlgorithmResult(
        method=MethodName.DEEPFAKE_SCREEN_COC,
        verdict=Verdict.ERROR,
        evidence={"error_stage": "inference"},
    )

    assert deepfake_screening_detail([cancelled_ml, real_error]) == (
        "không hoàn tất; xem lỗi ở từng phương pháp."
    )


@pytest.mark.parametrize(
    ("module", "detector_type", "locate"),
    [
        (deepfake_genconvit, deepfake_genconvit.DeepfakeGenConViT, "detect_primary_face"),
        (
            deepfake_screen_coc,
            deepfake_screen_coc.DeepfakeScreenCoC,
            "detect_primary_face_details",
        ),
    ],
)
@pytest.mark.parametrize("cancel_stage", ["before_method", "integrity", "locate"])
def test_onnx_cancellation_is_not_no_face_or_model_failure(
    monkeypatch, module, detector_type, locate, cancel_stage
) -> None:
    doc = ImageDocument(
        array=np.zeros((96, 96, 3), dtype=np.uint8),
        width=96,
        height=96,
        channels=3,
        image_format="png",
        sha256="0" * 64,
        file_bytes=1,
        file_name="input.png",
    )
    cancel = threading.Event()
    if cancel_stage == "before_method":
        cancel.set()
    calls = []

    def integrity():
        calls.append("integrity")
        if cancel_stage == "integrity":
            cancel.set()

    def no_face(*_args):
        calls.append("locate")
        cancel.set()

    monkeypatch.setattr(module, "model_integrity_error", integrity)
    monkeypatch.setattr(module, "yunet_integrity_error", lambda: None)
    monkeypatch.setitem(sys.modules, "onnxruntime", ModuleType("onnxruntime"))
    monkeypatch.setattr(module, locate, no_face)

    result = detector_type().analyze(doc, load_thresholds(), cancel)

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.score is None
    assert result.evidence["unavailable_reason"] == "cancelled"
    assert result.evidence.get("face_detected") is not False
    assert calls == {
        "before_method": [],
        "integrity": ["integrity"],
        "locate": ["integrity", "locate"],
    }[cancel_stage]
