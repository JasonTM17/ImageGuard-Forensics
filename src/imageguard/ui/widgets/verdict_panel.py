"""Verdict banner + per-method evidence cards."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QVBoxLayout,
)

from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y


def _hex_to_rgba(color: str, alpha: int = 34) -> str:
    """Convert `#RRGGBB` to Qt QSS `rgba(r, g, b, alpha)` (Qt treats `#XXXXXXXX` as AARRGGBB)."""
    hex_str = color.strip().lstrip("#")
    if len(hex_str) == 6:
        try:
            r = int(hex_str[0:2], 16)
            g = int(hex_str[2:4], 16)
            b = int(hex_str[4:6], 16)
            return f"rgba({r}, {g}, {b}, {alpha})"
        except ValueError:
            pass
    return "transparent"


class VerdictBanner(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("verdict_banner")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(self)
        self._label = QLabel("—")
        self._label.setStyleSheet(
            "font-size:20px; font-weight:bold; background:transparent; border:none;"
        )
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._label)
        self._sub = QLabel("")
        self._sub.setStyleSheet("background:transparent; border:none;")
        self._sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sub.setWordWrap(True)
        lay.addWidget(self._sub)
        apply_a11y(self, strings.A11Y_VERDICT_BANNER)

    def set_verdict(self, verdict: Verdict, signals: list[str], *, detail: str = "") -> None:
        v = verdict.value
        self._label.setText(strings.VERDICT_LABEL.get(v, v))
        color = strings.VERDICT_COLOR.get(v, "#444")
        bg_rgba = _hex_to_rgba(color, 34)
        self.setStyleSheet(
            f"QFrame#verdict_banner {{ background:{bg_rgba}; border:2px solid {color}; "
            "border-radius:6px; }}"
        )
        self._label.setStyleSheet(
            f"font-size:20px; font-weight:bold; color:{color}; "
            "background:transparent; border:none;"
        )
        self._sub.setStyleSheet("background:transparent; border:none;")
        signal_text = strings.VERDICT_SIGNALS_PREFIX + ", ".join(signals) if signals else ""
        self._sub.setText("\n".join(text for text in (signal_text, detail) if text))


class MethodCard(QFrame):
    """Evidence card cho một AlgorithmResult: verdict + score + definition +
    duration + chỉ số evidence + limitations — score luôn đi kèm định nghĩa."""

    def __init__(self, result: AlgorithmResult, parent=None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        title = strings.METHOD_LABEL.get(result.method.value, result.method.value)
        verdict_txt = strings.VERDICT_LABEL.get(result.verdict.value,
                                                result.verdict.value)
        elapsed = (
            strings.ANALYZE_REUSED_INFERENCE if result.evidence.get("reused_inference")
            else f"{result.duration_ms} ms"
        )
        head = QLabel(f"<b>{title}</b> — {verdict_txt} · {elapsed}")
        head.setWordWrap(True)
        lay.addWidget(head)
        apply_a11y(self, strings.FMT_A11Y_METHOD_CARD.format(title=title))
        if result.score is not None:
            score_text = (
                strings.DEEPFAKE_PREVIEW_SCORE.format(score=result.score)
                if result.method is MethodName.DEEPFAKE_CUES
                else f"score = {result.score:.4g}"
            )
            score_lbl = QLabel(f"{score_text}\n({result.score_definition})")
            score_lbl.setWordWrap(True)
            lay.addWidget(score_lbl)
        if result.method is MethodName.DEEPFAKE_CUES:
            for text in _deepfake_context_lines(result.evidence):
                context_lbl = QLabel(text)
                context_lbl.setTextFormat(Qt.TextFormat.PlainText)
                context_lbl.setWordWrap(True)
                lay.addWidget(context_lbl)
        ev_items = _format_evidence_summary(result.evidence)
        if ev_items:
            ev_lbl = QLabel(f"Chỉ số: {ev_items}")
            ev_lbl.setWordWrap(True)
            ev_lbl.setStyleSheet("color:#1f2937; font-size:12px;")
            lay.addWidget(ev_lbl)
        for lim in result.limitations[:4]:
            lim_lbl = QLabel(f"• {lim}")
            lim_lbl.setWordWrap(True)
            lim_lbl.setStyleSheet("color:#555;")
            lay.addWidget(lim_lbl)


def _deepfake_context_lines(evidence: dict) -> list[str]:
    """Keep applicability and independent acquisition cues visible beyond first-N fields."""
    lines = []
    if evidence.get("decision_source") == "learned_dip":
        lines.append(strings.DEEPFAKE_MODEL_APPLIED if evidence.get("model_status") == "applied"
                     else strings.DEEPFAKE_MODEL_UNAVAILABLE)
        if evidence.get("model_in_training_data"):
            lines.append(strings.DEEPFAKE_MODEL_TRAINING_OVERLAP)
    if evidence.get("cue_unavailable"):
        lines.append(strings.DEEPFAKE_CUE_UNAVAILABLE)
    elif "cue_flag" in evidence:
        lines.append(
            strings.DEEPFAKE_CUE_FLAG_ON if evidence["cue_flag"] else strings.DEEPFAKE_CUE_FLAG_OFF
        )
    ref_text = strings.DEEPFAKE_REFERENCE_STATUS.get(evidence.get("ref_status"))
    if ref_text:
        lines.append(ref_text)
    temporal_reason = evidence.get("temporal_reason")
    if isinstance(temporal_reason, str) and temporal_reason:
        lines.append(temporal_reason)
    return lines


def _format_evidence_summary(evidence: dict | None) -> str:
    """Tóm tắt tối đa 6 trường scalar từ ``evidence`` (bỏ ảnh/khóa nội bộ)."""
    if not evidence:
        return ""
    skip_keys = {"variant", "pairs_image", "block", "scale"}
    parts: list[str] = []
    for k, v in evidence.items():
        if k in skip_keys:
            continue
        if isinstance(v, (bool, int, str)):
            parts.append(f"{k}={v}")
        elif isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        elif isinstance(v, (list, tuple)) and len(v) <= 4 and all(
            isinstance(x, (int, float)) for x in v
        ):
            parts.append(f"{k}={list(v)}")
        if len(parts) >= 6:
            break
    return " · ".join(parts)
