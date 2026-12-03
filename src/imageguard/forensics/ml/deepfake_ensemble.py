"""Deepfake ensemble — một bộ nhận diện tổng hợp nhiều detector.

``deepfake_ensemble`` chạy đồng thời các detector deepfake đã có trong dự án
và gộp điểm theo **trung bình có trọng số minh bạch** (không phải hộp đen):

- ``deepfake_cues``  — bộ 6 trụ cột xử lí ảnh cổ điển (index 0–1), hoặc
  ``LearnedDeepfakeCues`` khi người dùng nạp mô hình DIP đã học có nhãn;
- ``deepfake_ml``    — GenConViT-ED ONNX, ``fake_frac`` 0–1 trên crop mặt;
- ``deepfake_screen``— CoC Xception ONNX, ``fake_prob`` 0–1 (domain screen-recapture).

Mọi điểm đều đã là hướng "fake" trong [0,1]. Detector bị tắt (trọng số 0)
hoặc không khả dụng cho ảnh bị loại khỏi quyết định và được
ghi rõ trong ``evidence.members``. Điểm tổng hợp vẫn là **chỉ số heuristic**,
không phải xác suất đã hiệu chuẩn; verdict theo ``fake_thresh``/``real_thresh``
của section ``deepfake_ensemble``. Cần tối thiểu ``min_members`` detector khả
dụng, nếu không verdict là INCONCLUSIVE (không đủ cơ sở); không có detector
nào chạy được thì NOT_APPLICABLE.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.forensics.auxiliary.deepfake_cues import DeepfakeCues
from imageguard.forensics.auxiliary.learned_deepfake import LearnedDeepfakeCues
from imageguard.forensics.base import Method, cancelled
from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
from imageguard.forensics.ml.deepfake_screen_coc import DeepfakeScreenCoC

SCORE_DEF = (
    "trung bình có trọng số các điểm fake [0,1] của các detector deepfake khả dụng "
    "(cues/DIP học, GenConViT-ED, CoC Xception) — chỉ số heuristic tổng hợp, "
    "không phải xác suất đã hiệu chuẩn"
)

# key evidence → (weight key trong thresholds, factory member)
MEMBER_SPECS: tuple[tuple[str, str, str], ...] = (
    ("deepfake_cues", "weight_deepfake_cues", "cues"),
    ("deepfake_ml", "weight_deepfake_ml", "ml"),
    ("deepfake_screen", "weight_deepfake_screen", "screen"),
)


def member_score(result: AlgorithmResult) -> float | None:
    """Điểm fake [0,1] của một member; None nếu member không dùng được cho ảnh này."""
    if result.verdict in {Verdict.ERROR, Verdict.NOT_APPLICABLE}:
        return None
    score = result.score
    if score is None or not isinstance(score, (int, float)) or isinstance(score, bool):
        return None
    score = float(score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        return None
    return score


def combine_members(
    members: dict[str, float],
    weights: dict[str, float],
    *,
    min_members: int,
    fake_thresh: float,
    real_thresh: float,
) -> dict[str, Any]:
    """Gộp điểm các member khả dụng — trung bình có trọng số, mọi trọng số đều ghi rõ trong evidence.

    Trả dict với ``combined`` (None nếu không có member), ``verdict``,
    ``agreement_fake_frac`` (tỉ lệ member có điểm ≥ 0.5) và ``weights_used``.
    """
    used = {
        key: float(weights[key])
        for key in members
        if float(weights.get(key, 0.0)) > 0.0
    }
    total_w = sum(used.values())
    combined = (
        sum(members[key] * used[key] for key in used) / total_w if total_w > 0 else None
    )
    agreement = sum(members[key] >= 0.5 for key in used) / len(used) if used else None
    if combined is None:
        verdict = Verdict.NOT_APPLICABLE
    elif len(used) < min_members:
        verdict = Verdict.INCONCLUSIVE
    elif combined >= fake_thresh:
        verdict = Verdict.SUSPICIOUS_INDICATION
    elif combined <= real_thresh:
        verdict = Verdict.NO_INDICATION
    else:
        verdict = Verdict.INCONCLUSIVE
    return {
        "combined": combined,
        "verdict": verdict,
        "agreement_fake_frac": agreement,
        "members_available": len(used),
        "weights_used": used,
    }


def _ml_score(members_detail: dict[str, Any]) -> float | None:
    """Điểm GenConViT nếu member khả dụng, ngược lại None."""
    ml = members_detail.get("deepfake_ml")
    if (
        isinstance(ml, dict)
        and ml.get("available")
        and ml.get("verdict") == Verdict.SUSPICIOUS_INDICATION.value
        and ml.get("score") is not None
    ):
        return float(ml["score"])
    return None


def _corroborated_ml_hit(
    physics_detail: dict[str, Any],
    members_detail: dict[str, Any],
    thresh: float,
) -> bool:
    """GenConViT đạt ``thresh`` ở tight HOẶC crop aligned (lượt xem thứ hai)."""
    tight = _ml_score(members_detail)
    if tight is not None and tight >= thresh:
        return True
    aligned = physics_detail.get("aligned_fake_frac")
    return isinstance(aligned, float) and aligned >= thresh


def ml_member_suspicious(
    members_detail: dict[str, Any],
    *,
    promotion_ml_thresh: float = 0.7,
    screen_clear_veto: float = -1.0,
) -> str | None:
    """First available ML member eligible to promote SUSPICIOUS_INDICATION, else None.

    Checks ``deepfake_screen`` first (higher specificity on screen recapture),
    then ``deepfake_ml`` subject to ``score >= promotion_ml_thresh`` and not
    vetoed by an available ``deepfake_screen`` score <= ``screen_clear_veto``.
    """
    screen = members_detail.get("deepfake_screen")
    if (
        isinstance(screen, dict)
        and screen.get("available")
        and screen.get("verdict") == Verdict.SUSPICIOUS_INDICATION.value
    ):
        return "deepfake_screen"

    ml = members_detail.get("deepfake_ml")
    if (
        isinstance(ml, dict)
        and ml.get("available")
        and ml.get("verdict") == Verdict.SUSPICIOUS_INDICATION.value
    ):
        ml_score = ml.get("score")
        if ml_score is None or float(ml_score) < promotion_ml_thresh:
            return None
        if (
            isinstance(screen, dict)
            and screen.get("available")
            and screen.get("score") is not None
            and float(screen["score"]) <= screen_clear_veto
        ):
            return None
        return "deepfake_ml"
    return None


class DeepfakeEnsemble:
    """Method registry entry — spec ``deepfake_ensemble``.

    ``model`` là DIP model JSON đã load/validate sẵn (opt-in); khi có, member
    ``deepfake_cues`` được thay bằng ``LearnedDeepfakeCues`` và dùng trọng số
    ``weight_learned_dip`` thay vì ``weight_deepfake_cues``.
    """

    name = "deepfake_ensemble"

    def __init__(self, model: dict | None = None) -> None:
        self.model = model

    def _build_members(self) -> list[tuple[str, str, Method]]:
        cues = (
            LearnedDeepfakeCues(self.model)
            if self.model is not None
            else DeepfakeCues()
        )
        factories: dict[str, Method] = {
            "cues": cues,
            "ml": DeepfakeGenConViT(),
            "screen": DeepfakeScreenCoC(),
        }
        if self.model is not None:
            return [
                ("learned_dip", "weight_learned_dip", factories["cues"]),
                ("deepfake_ml", "weight_deepfake_ml", factories["ml"]),
                ("deepfake_screen", "weight_deepfake_screen", factories["screen"]),
            ]
        return [(key, wkey, factories[factory]) for key, wkey, factory in MEMBER_SPECS]

    def _physics_corroborator(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None,
    ) -> dict[str, Any] | None:
        """Chạy ``deepfake_physics`` chỉ để XÁC NHẬN, không trộn điểm.

        Trả dict rút gọn hoặc None khi không khả dụng (thiếu YuNet/lỗi/cancel).
        Không bao giờ làm ensemble ERROR: lỗi physics bị nuốt và ghi reason.
        """
        try:
            from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics
            from imageguard.forensics.ml.face_detect import yunet_integrity_error
        except Exception as exc:  # noqa: BLE001 - physics là tuỳ chọn
            return {"available": False, "reason": f"error:{type(exc).__name__}"}
        if yunet_integrity_error() is not None:
            return {"available": False, "reason": "yunet_unavailable"}
        if cancelled(cancel):
            return None
        try:
            r = DeepfakePhysics().analyze(doc, cfg, cancel)
        except Exception as exc:  # noqa: BLE001 - một detector lỗi không giết ensemble
            return {"available": False, "reason": f"error:{type(exc).__name__}"}
        if r.verdict in {Verdict.ERROR, Verdict.NOT_APPLICABLE}:
            return {
                "available": False,
                "reason": r.evidence.get("unavailable_reason", r.verdict.value),
            }
        detail: dict[str, Any] = {
            "available": True,
            "verdict": r.verdict.value,
            "score": None if r.score is None else round(float(r.score), 4),
            "chroma_420_detected": bool(r.evidence.get("chroma_420_detected")),
        }
        # Crop ALIGNED của GenConViT (5 landmark, không phải tight bbox): đo
        # 03/12 cho worst fake_frac trên ảnh thật 0,40 (tight: 0,85) nên là
        # chế độ xem thứ hai an toàn hơn khi tight miss. Chỉ tính khi cần —
        # physics im (ảnh nén) — để không tốn thêm suy luận trên ảnh lossless.
        if (
            r.verdict is Verdict.NO_INDICATION
            and r.score is not None
            and float(r.score) < 0.30
        ):
            try:
                from imageguard.forensics.ml.deepfake_genconvit import fake_frac_aligned
                from imageguard.forensics.ml.face_detect import (
                    detect_primary_face_details,
                )

                det = detect_primary_face_details(doc.array)
                if det is not None:
                    detail["aligned_fake_frac"] = fake_frac_aligned(doc.array, det[2])
            except Exception as exc:  # noqa: BLE001 - crop aligned là tuỳ chọn
                detail["aligned_error"] = type(exc).__name__
        return detail

    def analyze(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None = None,
        *,
        run_member: Callable[[str, Method], AlgorithmResult] | None = None,
    ) -> AlgorithmResult:
        t0 = time.perf_counter()
        lim = [
            "điểm tổng hợp là trung bình có trọng số các chỉ số heuristic — không phải xác suất đã hiệu chuẩn",
            "mỗi detector có domain riêng (GenConViT đa miền, CoC chỉ screen-recapture); ensemble không cover generator mới",
            "SUSPICIOUS_INDICATION là dấu hiệu nghi vấn cần đối chiếu — không phải bằng chứng giả mạo",
        ]
        evidence: dict[str, Any] = {
            "variant": "deepfake_ensemble_v1",
            "learned_model": self.model is not None,
        }

        weights = {
            wkey: float(cfg.value("deepfake_ensemble", wkey))
            for _, wkey, _ in MEMBER_SPECS
        }
        weights["weight_learned_dip"] = float(
            cfg.value("deepfake_ensemble", "weight_learned_dip")
        )
        min_members = int(cfg.value("deepfake_ensemble", "min_members"))
        fake_thresh = float(cfg.value("deepfake_ensemble", "fake_thresh"))
        real_thresh = float(cfg.value("deepfake_ensemble", "real_thresh"))
        ens_raw = cfg.raw.get("deepfake_ensemble", {})
        promotion_ml_thresh = (
            float(cfg.value("deepfake_ensemble", "promotion_ml_thresh"))
            if "promotion_ml_thresh" in ens_raw
            else 0.90
        )
        screen_clear_veto = (
            float(cfg.value("deepfake_ensemble", "screen_clear_veto"))
            if "screen_clear_veto" in ens_raw
            else 0.50
        )
        # Ngưỡng GenConViT cho nhánh "physics sạch + GenConViT cao" (ảnh nén):
        # 0,70 = ngưỡng fake của chính deepfake_ml; chỉ kích hoạt khi physics
        # khả dụng và không thấy vết gì. Mặc định tắt (= 1.01) nếu cấu hình
        # không khai báo, để giữ đúng hành vi C6 đã hiệu chuẩn.
        physics_corroborated_ml_thresh = (
            float(cfg.value("deepfake_ensemble", "physics_corroborated_ml_thresh"))
            if "physics_corroborated_ml_thresh" in ens_raw
            else 1.01
        )

        members_detail: dict[str, Any] = {}
        scores: dict[str, float] = {}
        masks: dict[str, np.ndarray] = {}
        built = self._build_members()
        weight_by_member = {key: weights[wkey] for key, wkey, _ in built}
        for key, wkey, instance in built:
            if weights[wkey] <= 0:
                members_detail[key] = {
                    "available": False,
                    "reason": "disabled_by_weight",
                    "weight": 0.0,
                }
                continue
            if cancelled(cancel):
                members_detail[key] = {"available": False, "reason": "cancelled"}
                continue
            try:
                r = (
                    instance.analyze(doc, cfg, cancel)
                    if run_member is None
                    else run_member(key, instance)
                )
            except Exception as exc:  # noqa: BLE001 - một member crash không được huỷ cả ensemble
                members_detail[key] = {
                    "available": False,
                    "reason": f"error:{type(exc).__name__}",
                }
                continue
            score = member_score(r)
            entry: dict[str, Any] = {
                "available": score is not None,
                "verdict": r.verdict.value,
                "score": score,
                "weight": weights[wkey],
            }
            if score is None:
                entry["reason"] = (
                    r.verdict.value
                    if r.verdict in {Verdict.ERROR, Verdict.NOT_APPLICABLE}
                    else "invalid_score"
                )
                if r.evidence.get("unavailable_reason"):
                    entry["unavailable_reason"] = r.evidence["unavailable_reason"]
                elif r.evidence.get("face_detected") is False:
                    entry["unavailable_reason"] = "no_face"
            else:
                scores[key] = score
                if r.mask is not None:
                    masks[key] = r.mask
            members_detail[key] = entry

        combined = combine_members(
            scores,
            weight_by_member,
            min_members=min_members,
            fake_thresh=fake_thresh,
            real_thresh=real_thresh,
        )
        verdict = combined["verdict"]
        score = combined["combined"]
        promoted_from = None
        promotion_blocked = False
        promotion_blocked_reason: str | None = None
        ml_val: float | None = None
        screen_val: float | None = None

        # Physics corroborator — đọc RIÊNG, không vào trung bình có trọng số
        # (giữ nguyên contract 3 member đã hiệu chuẩn C6 trên dev/test). Mục
        # đích: `deepfake_physics` đo vết cảm biến trên pixel gốc nên không bị
        # gate domain CoC (CoC ~0 trên ảnh số) chặn như GenConViT. Khi physics
        # SUSPICIOUS, nó XÁC NHẬN một GenConViT SUSPICIOUS bị gate, hoặc tự
        # đứng ra khi GenConViT trượt (đo 03/12: swap lossless dev1 gen 0,38 /
        # physics 0,975). Physics chỉ có thể NÂNG verdict, không bao giờ hạ.
        physics_detail: dict[str, Any] | None = None
        if (
            score is not None
            and verdict is not Verdict.SUSPICIOUS_INDICATION
            and combined["members_available"] >= min_members
        ):
            # Chạy bất kể run_member (service truyền run_member để cache 3
            # member); physics là detector RIÊNG, không nằm trong cache đó.
            physics_detail = self._physics_corroborator(doc, cfg, cancel)

        if (
            score is not None
            and verdict is not Verdict.SUSPICIOUS_INDICATION
            and combined["members_available"] >= min_members
        ):
            promoted_from = ml_member_suspicious(
                members_detail,
                promotion_ml_thresh=promotion_ml_thresh,
                screen_clear_veto=screen_clear_veto,
            )
            if promoted_from is not None:
                verdict = Verdict.SUSPICIOUS_INDICATION
            elif (
                physics_detail is not None
                and physics_detail.get("verdict") == Verdict.SUSPICIOUS_INDICATION.value
            ):
                # Physics bắt được vết ghép trên pixel gốc → promote bất kể
                # gate CoC (CoC ~0 là hành vi đúng trên ảnh số, không phải "sạch").
                verdict = Verdict.SUSPICIOUS_INDICATION
                promoted_from = "deepfake_physics"
            elif (
                physics_detail is not None
                and physics_detail.get("available")
                and physics_detail.get("verdict") == Verdict.NO_INDICATION.value
                and _corroborated_ml_hit(
                    physics_detail, members_detail, physics_corroborated_ml_thresh
                )
            ):
                # Ảnh nén (mọi JPEG đều 4:2:0) làm cue CFA tắt → physics im,
                # nhưng GenConViT (đọc nội dung, không đọc nhiễu) vẫn cao. Vì
                # physics không thấy vết gì trên ảnh THẬT (score ~0) trong khi
                # GenConViT thật đo tối đa 0,52, ngưỡng 0,70 của nhánh này giữ
                # biên an toàn. Điều kiện 4:2:0 KHÔNG dùng vì JPEG luôn 4:2:0.
                # Có 2 lượt xem: tight (member deepfake_ml) rồi crop ALIGNED
                # (worst thật 0,40) — bắt swap nén q60 mà tight bỏ (0,19).
                verdict = Verdict.SUSPICIOUS_INDICATION
                promoted_from = "deepfake_ml+physics_clean"
            else:
                ml_entry = members_detail.get("deepfake_ml")
                screen_entry = members_detail.get("deepfake_screen")
                ml_susp = (
                    isinstance(ml_entry, dict)
                    and ml_entry.get("available")
                    and ml_entry.get("verdict") == Verdict.SUSPICIOUS_INDICATION.value
                )
                if ml_susp and ml_entry.get("score") is not None:
                    ml_val = float(ml_entry["score"])
                    if (
                        isinstance(screen_entry, dict)
                        and screen_entry.get("available")
                        and screen_entry.get("score") is not None
                    ):
                        screen_val = float(screen_entry["score"])
                    if ml_val < promotion_ml_thresh:
                        promotion_blocked_reason = "below_promotion_ml_thresh"
                    elif screen_val is not None and screen_val <= screen_clear_veto:
                        promotion_blocked = True
                        promotion_blocked_reason = "screen_clear_veto"

        # An overriding detector owns the overlay; otherwise prefer ML face masks
        # over coarse texture-cue masks so UI overlays highlight the face box.
        if promoted_from is not None:
            mask_from = promoted_from
        else:
            mask_from = next(
                (k for k in ("deepfake_ml", "deepfake_screen") if k in masks),
                next(iter(masks), None),
            )
        mask = masks.get(mask_from) if mask_from is not None else None
        evidence.update(
            members=members_detail,
            weights=weights,
            weights_used=combined["weights_used"],
            min_members=min_members,
            fake_thresh=fake_thresh,
            real_thresh=real_thresh,
            members_available=combined["members_available"],
            agreement_fake_frac=(
                round(combined["agreement_fake_frac"], 4)
                if combined["agreement_fake_frac"] is not None
                else None
            ),
            mask_from=mask_from if mask is not None else None,
            promoted_from_member=promoted_from,
            promotion_blocked_by_screen_veto=promotion_blocked,
            promotion_blocked_reason=promotion_blocked_reason,
            promotion_ml_thresh=promotion_ml_thresh,
            screen_clear_veto=screen_clear_veto,
            physics_corroborator=physics_detail,
        )
        enabled = [
            entry
            for entry in members_detail.values()
            if entry.get("reason") != "disabled_by_weight"
        ]
        if enabled and all(
            entry.get("unavailable_reason") == "no_face" for entry in enabled
        ):
            evidence["face_detected"] = False
        if self.model is not None:
            evidence["model_sha256"] = self.model.get("model_sha256")

        if verdict is Verdict.NOT_APPLICABLE:
            lim.insert(
                0,
                "không detector deepfake nào chạy được trên ảnh này — ensemble không áp dụng",
            )
        elif (
            verdict is Verdict.INCONCLUSIVE
            and combined["members_available"] < min_members
        ):
            lim.insert(
                0,
                f"chỉ {combined['members_available']}/{min_members} detector khả dụng — "
                "không đủ cơ sở kết luận",
            )
        elif verdict is Verdict.SUSPICIOUS_INDICATION:
            if promoted_from == "deepfake_physics":
                ph = physics_detail or {}
                lim.insert(
                    0,
                    "deepfake_physics xác nhận vết ghép trên pixel cảm biến gốc "
                    f"(score={ph.get('score')}) — dấu hiệu nghi vấn cần đối chiếu chuyên gia; "
                    "physics chỉ bổ sung bằng chứng, không thay thế đối chiếu",
                )
            elif promoted_from is not None:
                lim.insert(
                    0,
                    f"ensemble theo {promoted_from} (verdict suspicious_indication; "
                    f"combined={score:.2f}) — cần đối chiếu chuyên gia",
                )
            else:
                lim.insert(
                    0,
                    f"ensemble ghi nhận dấu hiệu deepfake tổng hợp mạnh "
                    f"(combined={score:.2f} ≥ {fake_thresh:.2f}, agreement={combined['agreement_fake_frac']:.2f}) "
                    "— cần đối chiếu chuyên gia",
                )
        elif promotion_blocked and ml_val is not None and screen_val is not None:
            lim.insert(
                0,
                f"GenConViT-ED nghi vấn cao ({ml_val:.2f} ≥ {promotion_ml_thresh:.2f}) nhưng "
                f"CoC Xception thấp ({screen_val:.2f} ≤ {screen_clear_veto:.2f}) nên chặn promote tự động "
                "(giảm báo nhầm quay màn hình); nếu ảnh không phải quay lại màn hình, xem kết quả deepfake_ml",
            )
        elif verdict is Verdict.INCONCLUSIVE:
            lim.insert(
                0,
                f"điểm tổng hợp vùng xám (combined={score:.2f} trong "
                f"({real_thresh:.2f}, {fake_thresh:.2f})) — không đủ cơ sở kết luận",
            )

        return AlgorithmResult(
            method=MethodName.DEEPFAKE_ENSEMBLE,
            verdict=verdict,
            score=score,
            score_definition=SCORE_DEF,
            mask=mask,
            evidence=evidence,
            limitations=lim,
            params_hash=cfg.snapshot_hash(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
