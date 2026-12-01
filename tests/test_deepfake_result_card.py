"""The analysis card keeps independent cue meaning visible beyond truncated metrics."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel

from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult
from imageguard.ui import strings
from imageguard.ui.widgets.verdict_panel import MethodCard


def test_card_explains_spatial_score_and_independent_burst(qtbot) -> None:
    evidence = {f"metric_{i}": i for i in range(8)}
    evidence.update({
        "cue_flag": False,
        "ref_status": "difference",
        "reference_cue_flag": True,
        "temporal_reason": "Vùng mặt đứng yên; độ tĩnh không cộng vào điểm.",
    })
    result = AlgorithmResult(
        method=MethodName.DEEPFAKE_CUES,
        verdict=Verdict.INCONCLUSIVE,
        score=0.2,
        score_definition="Điểm kết hợp các dấu hiệu xử lí ảnh",
        evidence=evidence,
    )
    card = MethodCard(result)
    qtbot.addWidget(card)
    text = "\n".join(label.text() for label in card.findChildren(QLabel))

    assert "0.200/1" in text
    assert "không phải xác suất thật/giả" in text
    assert strings.DEEPFAKE_CUE_FLAG_OFF in text
    assert strings.DEEPFAKE_REFERENCE_STATUS["difference"] in text
    assert evidence["temporal_reason"] in text


def test_unavailable_card_does_not_describe_clearance(qtbot) -> None:
    result = AlgorithmResult(
        method=MethodName.DEEPFAKE_CUES,
        verdict=Verdict.INCONCLUSIVE,
        evidence={"cue_unavailable": True, "cue_flag": False},
    )
    card = MethodCard(result)
    qtbot.addWidget(card)
    text = "\n".join(label.text() for label in card.findChildren(QLabel))

    assert strings.DEEPFAKE_CUE_UNAVAILABLE in text
    assert strings.DEEPFAKE_CUE_FLAG_OFF not in text
    assert "Điểm dấu hiệu:" not in text


def test_evidence_summary_prioritizes_forensic_keys_over_metadata(qtbot) -> None:
    from imageguard.ui.widgets.verdict_panel import _format_evidence_summary

    summary = _format_evidence_summary(
        {
            "model_available": True,
            "face_detected": True,
            "roi_rect": [10, 20, 100, 100],
            "detector": "yunet_2023mar",
            "detector_confidence": 0.99,
            "alignment": "coc_5point_similarity_scale_1_3",
            "fake_prob": 0.9986,
            "faces_evaluated": 2,
            "faces_suspicious": 1,
        }
    )
    assert "fake_prob=0.9986" in summary
    assert "faces_evaluated=2" in summary
    assert "faces_suspicious=1" in summary

    dual_summary = _format_evidence_summary(
        {
            "n_keypoints": 1200,
            "n_pairs_raw": 45,
            "n_pairs_filtered": 22,
            "n_verified": 18,
            "n_clusters": 2,
            "backend": "sift",
            "dual_roi_side": "right",
        }
    )
    assert "dual_roi_side=right" in dual_summary
    assert "n_verified=18" in dual_summary


def test_ensemble_card_shows_member_breakdown_and_veto_reason(qtbot) -> None:
    promoted_res = AlgorithmResult(
        method=MethodName.DEEPFAKE_ENSEMBLE,
        verdict=Verdict.SUSPICIOUS_INDICATION,
        score=0.61,
        score_definition="trọng số ensemble",
        evidence={
            "members": {
                "deepfake_ml": {"available": True, "score": 0.85, "verdict": "suspicious_indication"},
                "deepfake_screen": {"available": True, "score": 0.98, "verdict": "suspicious_indication"},
                "deepfake_cues": {"available": True, "score": 0.22, "verdict": "no_indication"},
            },
            "promoted_from_member": "deepfake_screen",
        },
    )
    card_promoted = MethodCard(promoted_res)
    qtbot.addWidget(card_promoted)
    txt_promoted = "\n".join(lbl.text() for lbl in card_promoted.findChildren(QLabel))
    assert "GenConViT-ED: 0.85" in txt_promoted
    assert "CoC Xception: 0.98" in txt_promoted
    assert "Mức nghi vấn theo detector ưu tiên: CoC Xception." in txt_promoted

    vetoed_res = AlgorithmResult(
        method=MethodName.DEEPFAKE_ENSEMBLE,
        verdict=Verdict.INCONCLUSIVE,
        score=0.49,
        score_definition="trọng số ensemble",
        evidence={
            "members": {
                "deepfake_ml": {"available": True, "score": 0.96, "verdict": "suspicious_indication"},
                "deepfake_screen": {"available": True, "score": 0.04, "verdict": "no_indication"},
                "deepfake_cues": {"available": False, "reason": "no_face"},
            },
            "promoted_from_member": None,
            "promotion_blocked_by_screen_veto": True,
            "promotion_blocked_reason": "screen_clear_veto",
        },
    )
    card_vetoed = MethodCard(vetoed_res)
    qtbot.addWidget(card_vetoed)
    txt_vetoed = "\n".join(lbl.text() for lbl in card_vetoed.findChildren(QLabel))
    assert "6 trụ cột DIP: không khả dụng" in txt_vetoed
    assert "screen_clear_veto" in txt_vetoed


def test_ensemble_card_handles_no_face_and_below_promo_thresh(qtbot) -> None:
    res = AlgorithmResult(
        method=MethodName.DEEPFAKE_ENSEMBLE,
        verdict=Verdict.INCONCLUSIVE,
        score=0.52,
        score_definition="trọng số ensemble",
        evidence={
            "face_detected": False,
            "members": {
                "deepfake_ml": {"available": True, "score": 0.78, "verdict": "suspicious_indication"},
            },
            "promotion_blocked_reason": "below_promotion_ml_thresh",
        },
    )
    card = MethodCard(res)
    qtbot.addWidget(card)
    txt = "\n".join(lbl.text() for lbl in card.findChildren(QLabel))
    assert "Không phát hiện được khuôn mặt" in txt
    assert "dưới ngưỡng promote độc lập" in txt
