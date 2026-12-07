"""Fusion v2 — luật kết hợp verdict minh bạch, KHÔNG weighted-score hộp đen.

Bảng luật (docs/evaluation-methodology.md là bản chính thức):
  1. NOT_APPLICABLE → loại khỏi xét (method không áp dụng cho ảnh này).
  2. ERROR → warning riêng, không tính vào quyết định.
  3. ≥1 SUSPICIOUS_INDICATION trong methods còn lại → SUSPICIOUS + liệt kê.
  4. Tất cả methods chạy được = NO_INDICATION (≥1) → NO_INDICATION.
  5. Mọi trường hợp còn lại → INCONCLUSIVE; nếu ≥2 AUX signals cùng
     INCONCLUSIVE → ghi nhãn "corroboration" trong signals để reviewer chú ý.

Nguyên tắc: detector conclusive (copy-move keypoint/block, deepfake_ml,
deepfake_screen, deepfake_ensemble) mới đẩy được lên SUSPICIOUS. AUX signals
(ELA/EXIF/noise/noise_local/freq/splicing/deepfake_cues) theo contract không
bao giờ trả SUSPICIOUS nên không thể tự kết tội ảnh — thiết kế có chủ đích.
Fusion KHÔNG sinh xác suất — verdict là enum + danh sách signal đóng góp.
"""

from __future__ import annotations

from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult

# Aux signals: khám phá, theo contract không bao giờ trả SUSPICIOUS.
AUX_METHODS = {
    MethodName.ELA,
    MethodName.EXIF_AUDIT,
    MethodName.NOISE_INCONSISTENCY,
    MethodName.NOISE_LOCAL,
    MethodName.FREQUENCY_ANALYSIS,
    MethodName.SPLICING_CUES,
    MethodName.DEEPFAKE_CUES,
    MethodName.AIGEN_CUES,
}

DEEPFAKE_METHODS = {
    MethodName.DEEPFAKE_CUES,
    MethodName.DEEPFAKE_ML,
    MethodName.DEEPFAKE_SCREEN_COC,
    MethodName.DEEPFAKE_PHYSICS,
    MethodName.DEEPFAKE_MULTICAM,
    MethodName.DEEPFAKE_ENSEMBLE,
    MethodName.DEEPFAKE_SBI,
    MethodName.DEEPFAKE_EFFORT,
}


def deepfake_screening_detail(results: list[AlgorithmResult]) -> str:
    """Explain Deepfake coverage independently of the overall forensics verdict."""
    screening = [r for r in results if r.method in DEEPFAKE_METHODS]
    if not screening:
        return "chưa phân tích."

    scored = [
        r
        for r in screening
        if r.score is not None
        and r.verdict not in {Verdict.ERROR, Verdict.NOT_APPLICABLE}
        and not r.evidence.get("cue_unavailable")
    ]
    ensembles = [r for r in screening if r.method is MethodName.DEEPFAKE_ENSEMBLE]
    enabled_members = [
        (name, member)
        for r in ensembles
        for name, member in r.evidence.get("members", {}).items()
        if member.get("reason") != "disabled_by_weight"
    ]
    if scored:
        if (
            len(scored) < len(screening)
            or any(not member.get("available") for _, member in enabled_members)
            or any(
                r.evidence.get("members_available", 0)
                < r.evidence.get("min_members", 0)
                for r in ensembles
            )
        ):
            return "có kết quả một phần; xem từng phương pháp."
        ml_methods = {
            MethodName.DEEPFAKE_ML,
            MethodName.DEEPFAKE_SCREEN_COC,
            MethodName.DEEPFAKE_PHYSICS,
            MethodName.DEEPFAKE_MULTICAM,
            MethodName.DEEPFAKE_SBI,
            MethodName.DEEPFAKE_EFFORT,
        }
        ml_members = {"deepfake_ml", "deepfake_screen"}
        if not any(r.method in ml_methods for r in scored) and not any(
            name in ml_members and member.get("available")
            for name, member in enabled_members
        ):
            return "chỉ có dấu hiệu khám phá vùng mặt."
        return "đã sàng lọc vùng mặt."

    if any(
        r.verdict is Verdict.ERROR and r.evidence.get("error") != "cancelled"
        for r in screening
    ) or any(
        member.get("verdict") == Verdict.ERROR.value
        or str(member.get("reason", "")).startswith("error:")
        for _, member in enabled_members
    ):
        return "không hoàn tất; xem lỗi ở từng phương pháp."
    if any(
        r.evidence.get("error") == "cancelled"
        or r.evidence.get("unavailable_reason") == "cancelled"
        for r in screening
    ) or any(
        member.get("reason") == "cancelled"
        or member.get("unavailable_reason") == "cancelled"
        for _, member in enabled_members
    ):
        return "đã hủy trước khi có kết quả sàng lọc."
    if all(r.evidence.get("face_detected") is False for r in screening):
        return "không định vị được khuôn mặt đủ điều kiện."
    return "không đủ điều kiện sàng lọc; xem từng phương pháp."


def combine(
    results: list[AlgorithmResult],
) -> tuple[Verdict, list[str], list[str]]:
    """Kết hợp verdict nhiều method — không gộp điểm số.

    Bỏ NOT_APPLICABLE; ERROR → warning, không fusion. **Chỉ cần một**
    SUSPICIOUS_INDICATION trong ``usable`` → overall SUSPICIOUS (copy-move
    hoặc ML deepfake có thể đẩy overall). Nếu mọi method usable đều
    NO_INDICATION → NO_INDICATION.
    Còn lại INCONCLUSIVE; ≥2 aux INCONCLUSIVE → ghi ``aux_corroboration``.

    Trả ``(verdict, signals, warnings)`` — ``signals`` liệt kê method đóng góp.
    """
    signals: list[str] = []
    warnings: list[str] = []
    active = [r for r in results if r.verdict != Verdict.NOT_APPLICABLE]
    usable = []
    for r in active:
        if r.verdict == Verdict.ERROR:
            warnings.append(f"{r.method.value}: method trả ERROR — loại khỏi fusion")
        else:
            usable.append(r)

    suspicious = [
        r.method.value for r in usable if r.verdict == Verdict.SUSPICIOUS_INDICATION
    ]
    if suspicious:
        signals.extend(suspicious)
        return Verdict.SUSPICIOUS_INDICATION, signals, warnings

    if usable and all(r.verdict == Verdict.NO_INDICATION for r in usable):
        return Verdict.NO_INDICATION, signals, warnings

    # Rule 5: INCONCLUSIVE — đếm aux corroboration (≥2 aux cùng lên tiếng
    # thì reviewer nên xem, dù verdict không đổi).
    aux_hit = [
        r.method.value
        for r in usable
        if r.method in AUX_METHODS
        and r.verdict == Verdict.INCONCLUSIVE
        and not r.evidence.get("cue_unavailable")
    ]
    if len(aux_hit) >= 2:
        signals.append("aux_corroboration: " + ", ".join(aux_hit))
    if not usable:
        warnings.append("không method nào chạy được — toàn NOT_APPLICABLE/ERROR")
    return Verdict.INCONCLUSIVE, signals, warnings
