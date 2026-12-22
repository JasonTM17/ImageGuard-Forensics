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
from imageguard.forensics.ml.multi_camera_forensics import (
    IDENTITY_STATUS_VI,
    format_suspect_camera_vi,
)
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y


def _hex_to_rgba(color: str, alpha: int = 34) -> str:
    """Chuyển `#RRGGBB` sang Qt QSS `rgba(r, g, b, alpha)`."""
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

    def set_verdict(
        self, verdict: Verdict, signals: list[str], *, detail: str = ""
    ) -> None:
        v = verdict.value
        self._label.setText(strings.VERDICT_LABEL.get(v, v))
        color = strings.VERDICT_COLOR.get(v, "#444")
        bg_rgba = _hex_to_rgba(color, 34)
        self.setStyleSheet(
            f"QFrame#verdict_banner {{ background:{bg_rgba}; border:2px solid {color}; "
            "border-radius:6px; }"
        )
        self._label.setStyleSheet(
            f"font-size:20px; font-weight:bold; color:{color}; "
            "background:transparent; border:none;"
        )
        self._sub.setStyleSheet("background:transparent; border:none;")
        signal_text = (
            strings.VERDICT_SIGNALS_PREFIX + ", ".join(signals) if signals else ""
        )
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
        verdict_txt = strings.VERDICT_LABEL.get(
            result.verdict.value, result.verdict.value
        )
        elapsed = (
            strings.ANALYZE_REUSED_INFERENCE
            if result.evidence.get("reused_inference")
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
            if (
                result.method is MethodName.DEEPFAKE_ENSEMBLE
                and result.evidence.get("promoted_from_member") == "deepfake_physics"
            ):
                phys_ev = result.evidence.get("physics_corroborator")
                phys_sc = phys_ev.get("score") if isinstance(phys_ev, dict) else None
                if isinstance(phys_sc, (int, float)):
                    score_text = (
                        f"{score_text} (tổng hợp ML; đẩy nghi vấn bởi "
                        f"Vật lý CFA/SRM = {float(phys_sc):.2f})"
                    )
            score_lbl = QLabel(score_text)
            score_lbl.setToolTip(result.score_definition)
            score_lbl.setAccessibleDescription(result.score_definition)
            score_lbl.setWordWrap(True)
            lay.addWidget(score_lbl)
        for text in _method_context_lines(result):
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
    """Giữ các dòng bối cảnh áp dụng và cờ độc lập hiển thị rõ trên card."""
    lines = []
    if evidence.get("decision_source") == "learned_dip":
        lines.append(
            strings.DEEPFAKE_MODEL_APPLIED
            if evidence.get("model_status") == "applied"
            else strings.DEEPFAKE_MODEL_UNAVAILABLE
        )
        if evidence.get("model_in_training_data"):
            lines.append(strings.DEEPFAKE_MODEL_TRAINING_OVERLAP)
    if evidence.get("cue_unavailable"):
        lines.append(strings.DEEPFAKE_CUE_UNAVAILABLE)
    elif "cue_flag" in evidence:
        lines.append(
            strings.DEEPFAKE_CUE_FLAG_ON
            if evidence["cue_flag"]
            else strings.DEEPFAKE_CUE_FLAG_OFF
        )
    ref_text = strings.DEEPFAKE_REFERENCE_STATUS.get(evidence.get("ref_status"))
    if ref_text:
        lines.append(ref_text)
    temporal_reason = evidence.get("temporal_reason")
    if isinstance(temporal_reason, str) and temporal_reason:
        lines.append(temporal_reason)
    return lines


_ENSEMBLE_MEMBER_LABELS = {
    "deepfake_ml": "GenConViT-ED",
    "deepfake_screen": "CoC Xception",
    "deepfake_cues": "6 trụ cột DIP",
    "learned_dip": "DIP học",
    "deepfake_physics": "Vật lý cảm biến (CFA/SRM)",
    "deepfake_ml+physics_clean": "GenConViT-ED (xác nhận vật lý)",
}

_PRIORITY_EVIDENCE_KEYS = (
    "dual_roi_side",
    "n_verified",
    "n_clusters",
    "n_keypoints",
    "n_shifts_kept",
    "n_blocks",
    "cfa_kv_gap",
    "cd_srm_ratio",
    "chroma_grid_gap",
    "xray_seam_gap",
    "bag8_gap",
    "fft_slope_delta",
    "dwt_hh_deficit",
    "chroma_420_detected",
    "sensor_intact",
    "cos_id",
    "identity_status",
    "suspect_camera",
    "fake_frac",
    "mean_sig_fake",
    "fake_prob",
    "faces_evaluated",
    "faces_suspicious",
    "suspicious_face_count",
    "per_face_scores",
    "roi_rect",
    "members_available",
    "agreement_fake_frac",
    "promoted_from_member",
    "promotion_blocked_reason",
    "promotion_blocked_by_screen_veto",
    "roi_source",
    "face_detector_backend",
    "mask_from",
    "p99",
    "max_heat",
    "outlier_frac",
    "overlap_frac",
)


def _deepfake_physics_context_lines(evidence: dict | None) -> list[str]:
    """Diễn giải 8 chỉ số vật lý cảm biến Bayer CFA / SRM / X-ray / FFT / 4:2:0."""
    if not evidence or evidence.get("face_detected") is False:
        return []
    lines: list[str] = []
    comps = evidence.get("components")
    comp_d = comps if isinstance(comps, dict) else {}

    if "cfa_kv_gap" in evidence and "cd_srm_ratio" in evidence:
        s_cfa = comp_d.get("s_cfa")
        s_cd = comp_d.get("s_cd")
        cfa_tag = f" (s={float(s_cfa):.2f})" if isinstance(s_cfa, (int, float)) else ""
        cd_tag = f" (s={float(s_cd):.2f})" if isinstance(s_cd, (int, float)) else ""
        lines.append(
            f"Bayer CFA KV gap = {float(evidence['cfa_kv_gap']):+.3f}{cfa_tag} · "
            f"Color-Diff SRM = {float(evidence['cd_srm_ratio']):.2f}×{cd_tag}"
        )
    sub_parts: list[str] = []
    if "chroma_grid_gap" in evidence:
        sub_parts.append(f"Lưới sắc độ = {float(evidence['chroma_grid_gap']):+.3f}")
    if "xray_seam_gap" in evidence:
        sub_parts.append(f"Biên X-ray = {float(evidence['xray_seam_gap']):+.3f}")
    if "bag8_gap" in evidence:
        sub_parts.append(f"Khối 8×8 BAG = {float(evidence['bag8_gap']):+.3f}")
    if "fft_slope_delta" in evidence:
        sub_parts.append(f"Dốc 2D-FFT = {float(evidence['fft_slope_delta']):+.2f}")
    if sub_parts:
        lines.append(" · ".join(sub_parts))

    seg_txt = (
        "Mặt nạ giải phẫu BiSeNet 19 lớp"
        if evidence.get("bisenet_used")
        else "Mặt nạ oval YuNet (fallback)"
    )
    if evidence.get("chroma_420_detected"):
        dwt = evidence.get("dwt_hh_deficit")
        dct = evidence.get("dct8_zero_deficit")
        dwt_s = f"Haar HH={float(dwt):+.3f}" if isinstance(dwt, (int, float)) else ""
        dct_s = f"DCT-8={float(dct):+.3f}" if isinstance(dct, (int, float)) else ""
        extra = ", ".join(p for p in (dwt_s, dct_s) if p)
        lines.append(
            f"{seg_txt} · Phát hiện nén sắc độ 4:2:0"
            + (f" (nhánh luma: {extra})" if extra else "")
        )
    elif evidence.get("sensor_intact"):
        lines.append(f"{seg_txt} · Lưới cảm biến nguyên bản không thấy đứt gãy CFA.")
    else:
        lines.append(f"{seg_txt} · Đo trực tiếp trên lưới pixel gốc chưa warp.")
    return lines


def _deepfake_multicam_context_lines(evidence: dict | None) -> list[str]:
    """Tóm tắt đối chiếu đa camera: ArcFace cosine, quy kết luồng & đồng bộ biểu cảm."""
    if not evidence:
        return []
    lines: list[str] = []
    left = evidence.get("left")
    right = evidence.get("right")
    left_lbl = left.get("label") if isinstance(left, dict) else None
    right_lbl = right.get("label") if isinstance(right, dict) else None
    cos_id = evidence.get("cos_id")
    has_status = bool(evidence.get("identity_status") or evidence.get("suspect_camera"))
    if isinstance(cos_id, (int, float)) or has_status:
        st_key = str(evidence.get("identity_status", ""))
        st_txt = IDENTITY_STATUS_VI.get(st_key, st_key or "—")
        suspect_vi = format_suspect_camera_vi(
            evidence.get("suspect_camera"),
            left_label=str(left_lbl) if left_lbl else None,
            right_label=str(right_lbl) if right_lbl else None,
        )
        cos_txt = f"{float(cos_id):.3f}" if isinstance(cos_id, (int, float)) else "—"
        lines.append(
            f"ArcFace đa camera: cos = {cos_txt} ({st_txt}) · "
            f"Luồng nghi vấn: {suspect_vi}"
        )
    if isinstance(left, dict) and isinstance(right, dict):

        def _side(info: dict) -> str:
            ps = info.get("physics_score")
            ms = info.get("ml_score")
            p_s = "—" if ps is None else f"{float(ps):.2f}"
            m_s = "—" if ms is None else f"{float(ms):.2f}"
            return f"{info.get('label', '?')} [CFA={p_s}, ML={m_s}]"

        lines.append(f"Hai cảm biến: {_side(left)}  |  {_side(right)}")
    pose = evidence.get("pose_sync")
    if isinstance(pose, dict):
        lines.append(
            f"Đồng bộ 68 điểm (2DFAN-4): ΔEAR={float(pose.get('ear_diff', 0.0)):.3f} · "
            f"ΔMAR={float(pose.get('mar_diff', 0.0)):.3f}"
        )
    return lines


def _format_ensemble_members_line(members: object) -> str | None:
    if not isinstance(members, dict):
        return None
    ordered_keys = list(_ENSEMBLE_MEMBER_LABELS) + [
        k for k in members if k not in _ENSEMBLE_MEMBER_LABELS
    ]
    parts: list[str] = []
    for k in ordered_keys:
        entry = members.get(k)
        if not isinstance(entry, dict):
            continue
        label = _ENSEMBLE_MEMBER_LABELS.get(k, k)
        if entry.get("available") and entry.get("score") is not None:
            verdict_key = str(entry.get("verdict", ""))
            verdict_txt = strings.VERDICT_LABEL.get(verdict_key, verdict_key)
            parts.append(f"{label}: {float(entry['score']):.2f} ({verdict_txt})")
        elif entry.get("reason") != "disabled_by_weight":
            parts.append(f"{label}: không khả dụng")
    return ("Thành phần ensemble: " + " | ".join(parts)) if parts else None


def _format_physics_corroborator_line(phys: object) -> str | None:
    if not isinstance(phys, dict) or not phys.get("available"):
        return None
    p_verdict = str(phys.get("verdict", ""))
    p_vtxt = strings.VERDICT_LABEL.get(p_verdict, p_verdict)
    p_sc = phys.get("score")
    p_sc_txt = "—" if p_sc is None else f"{float(p_sc):.2f}"
    al = phys.get("aligned_fake_frac")
    extra_al = (
        f" · GenConViT aligned={float(al):.2f}" if isinstance(al, (int, float)) else ""
    )
    return f"Xác nhận vật lý CFA/SRM: {p_sc_txt} ({p_vtxt}){extra_al}"


def _deepfake_ensemble_context_lines(evidence: dict | None) -> list[str]:
    """Tóm tắt member ensemble và trạng thái promote/veto bằng ngôn ngữ thận trọng."""
    if not evidence:
        return []
    lines: list[str] = []
    if evidence.get("face_detected") is False:
        lines.append("Không phát hiện được khuôn mặt — ensemble chưa áp dụng được.")
    members_line = _format_ensemble_members_line(evidence.get("members"))
    if members_line:
        lines.append(members_line)
    phys_line = _format_physics_corroborator_line(evidence.get("physics_corroborator"))
    if phys_line:
        lines.append(phys_line)
    promoted = evidence.get("promoted_from_member")
    if promoted:
        p_label = _ENSEMBLE_MEMBER_LABELS.get(str(promoted), str(promoted))
        lines.append(f"Mức nghi vấn theo detector ưu tiên: {p_label}.")
    elif evidence.get("promotion_blocked_by_screen_veto"):
        lines.append(
            "Chặn promote tự động từ GenConViT-ED do CoC Xception không ghi nhận "
            "quay màn hình (screen_clear_veto); xem thêm thẻ GenConViT nếu ảnh "
            "không quay lại màn hình."
        )
    elif evidence.get("promotion_blocked_reason") == "below_promotion_ml_thresh":
        lines.append(
            "GenConViT-ED có dấu hiệu nhưng dưới ngưỡng promote độc lập "
            "— giữ tổng hợp thận trọng."
        )
    return lines


def _deepfake_sbi_context_lines(evidence: dict | None) -> list[str]:
    """Diễn giải detector SBI: điểm và ngưỡng vận hành."""
    if not evidence or evidence.get("face_detected") is False:
        return []
    prob = evidence.get("fake_prob")
    if not isinstance(prob, (int, float)):
        return []
    thr = evidence.get("fake_thresh")
    thr_txt = f" ≥ {float(thr):.2f}" if isinstance(thr, (int, float)) else ""
    return [f"SBI fake_prob = {float(prob):.3f}{thr_txt} · crop 68 mốc, nề 1/8"]


def _format_per_face_scores(per_face: object) -> list[str]:
    if not isinstance(per_face, list) or not per_face:
        return []
    parts: list[str] = []
    for pos, item in enumerate(per_face):
        if not isinstance(item, dict):
            continue
        idx = item.get("face_index", pos)
        prob = item.get("fake_prob")
        if not isinstance(prob, (int, float)):
            prob = item.get("fake_frac")
        if not isinstance(prob, (int, float)):
            prob = item.get("score")
        prob_txt = f"{float(prob):.3f}" if isinstance(prob, (int, float)) else "—"
        verdict_key = str(item.get("verdict", ""))
        verdict_txt = strings.VERDICT_LABEL.get(verdict_key, verdict_key)
        roi = item.get("roi_rect")
        roi_txt = (
            f" ROI={list(roi)}"
            if isinstance(roi, (list, tuple)) and len(roi) == 4
            else ""
        )
        v_part = f" ({verdict_txt})" if verdict_txt else ""
        parts.append(f"Mặt #{idx}: {prob_txt}{v_part}{roi_txt}")
    return parts


def _deepfake_effort_context_lines(evidence: dict | None) -> list[str]:
    """Diễn giải detector Effort CLIP ViT-L/14 (ICML 2025): điểm, số mặt và ngưỡng."""
    if not evidence or evidence.get("face_detected") is False:
        return []
    prob = evidence.get("fake_prob")
    if not isinstance(prob, (int, float)):
        return []
    thr = evidence.get("fake_thresh")
    thr_txt = f" ≥ {float(thr):.2f}" if isinstance(thr, (int, float)) else ""
    faces = evidence.get("faces_evaluated")
    susp = evidence.get("suspicious_face_count")
    face_txt = (
        f" · {int(susp)}/{int(faces)} mặt nghi vấn"
        if isinstance(faces, int) and faces > 1 and isinstance(susp, int)
        else ""
    )
    lines = [
        f"Effort CLIP ViT-L/14 fake_prob = {float(prob):.3f}{thr_txt}{face_txt} · 4:2:0/swap SVD"
    ]
    face_parts = _format_per_face_scores(evidence.get("per_face_scores"))
    if face_parts:
        lines.append("Từng khuôn mặt: " + " | ".join(face_parts))
    return lines


def _splicing_trufor_context_lines(evidence: dict | None) -> list[str]:
    """Diễn giải TruFor (CVPR 2023): det_score, đỉnh xác suất pixel và tỷ lệ vùng nghi vấn."""
    if not evidence or not evidence.get("model_available"):
        return []
    det = evidence.get("det_score")
    if not isinstance(det, (int, float)):
        return []
    thr = evidence.get("fake_thresh")
    thr_txt = f" ≥ {float(thr):.2f}" if isinstance(thr, (int, float)) else ""
    area = evidence.get("tampered_area_frac")
    area_txt = f" · vùng nghi vấn {float(area) * 100:.1f}%" if isinstance(area, (int, float)) and area > 0 else ""
    return [f"TruFor (RGB + Noiseprint++) det_score = {float(det):.3f}{thr_txt}{area_txt}"]


def _method_context_lines(result: AlgorithmResult) -> list[str]:
    builders = {
        MethodName.DEEPFAKE_CUES: _deepfake_context_lines,
        MethodName.DEEPFAKE_ENSEMBLE: _deepfake_ensemble_context_lines,
        MethodName.DEEPFAKE_PHYSICS: _deepfake_physics_context_lines,
        MethodName.DEEPFAKE_MULTICAM: _deepfake_multicam_context_lines,
        MethodName.DEEPFAKE_SBI: _deepfake_sbi_context_lines,
        MethodName.DEEPFAKE_EFFORT: _deepfake_effort_context_lines,
        MethodName.SPLICING_TRUFOR: _splicing_trufor_context_lines,
    }
    fn = builders.get(result.method)
    return fn(result.evidence) if fn is not None else []


def _format_scalar_evidence(key: str, val: object) -> str | None:
    if isinstance(val, (bool, int, str)):
        return f"{key}={val}"
    if isinstance(val, float):
        return f"{key}={val:.4g}"
    if (
        isinstance(val, (list, tuple))
        and len(val) <= 4
        and all(isinstance(x, (int, float)) for x in val)
    ):
        return f"{key}={list(val)}"
    return None


def _format_evidence_summary(evidence: dict | None) -> str:
    """Tóm tắt tối đa 6 trường scalar ưu tiên từ ``evidence`` (bỏ ảnh/khóa nội bộ)."""
    if not evidence:
        return ""
    skip_keys = {"variant", "pairs_image", "block", "scale"}
    ordered_keys = [k for k in _PRIORITY_EVIDENCE_KEYS if k in evidence] + [
        k for k in evidence if k not in _PRIORITY_EVIDENCE_KEYS
    ]
    parts: list[str] = []
    for k in ordered_keys:
        if k in skip_keys:
            continue
        if k == "per_face_scores":
            face_parts = _format_per_face_scores(evidence[k])
            if face_parts:
                parts.append(f"per_face_scores=[{'; '.join(face_parts)}]")
            if len(parts) >= 6:
                break
            continue
        formatted = _format_scalar_evidence(k, evidence[k])
        if formatted is not None:
            parts.append(formatted)
        if len(parts) >= 6:
            break
    return " · ".join(parts)
