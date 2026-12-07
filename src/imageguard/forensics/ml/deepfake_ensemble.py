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
from imageguard.forensics.ml.deepfake_effort import DeepfakeEffort
from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
from imageguard.forensics.ml.deepfake_screen_coc import DeepfakeScreenCoC

SCORE_DEF = (
    "trung bình có trọng số các điểm fake [0,1] của các detector deepfake khả dụng "
    "(cues/DIP học, GenConViT-ED, CoC Xception, Effort CLIP ViT-L/14) — "
    "chỉ số heuristic tổng hợp, không phải xác suất đã hiệu chuẩn"
)

# key evidence → (weight key trong thresholds, factory member)
MEMBER_SPECS: tuple[tuple[str, str, str], ...] = (
    ("deepfake_cues", "weight_deepfake_cues", "cues"),
    ("deepfake_ml", "weight_deepfake_ml", "ml"),
    ("deepfake_screen", "weight_deepfake_screen", "screen"),
    ("deepfake_effort", "weight_deepfake_effort", "effort"),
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
    """Gộp điểm các member khả dụng — trung bình có trọng số, ghi rõ trong evidence.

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
            "effort": DeepfakeEffort(),
        }
        if self.model is not None:
            return [
                ("learned_dip", "weight_learned_dip", factories["cues"]),
                ("deepfake_ml", "weight_deepfake_ml", factories["ml"]),
                ("deepfake_screen", "weight_deepfake_screen", factories["screen"]),
                ("deepfake_effort", "weight_deepfake_effort", factories["effort"]),
            ]
        return [(key, wkey, factories[factory]) for key, wkey, factory in MEMBER_SPECS]

    def _physics_corroborator(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None,
        *,
        run_member: Callable[[str, Method], AlgorithmResult] | None = None,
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
            phys = DeepfakePhysics()
            r = (
                phys.analyze(doc, cfg, cancel)
                if run_member is None
                else run_member("deepfake_physics", phys)
            )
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
            "_mask": r.mask,
            "_heatmap": r.heatmap,
        }
        # Crop ALIGNED của GenConViT (5 landmark, không phải tight bbox): đo
        # 03/12 cho worst fake_frac trên ảnh thật 0,40 (tight: 0,85) nên là
        # chế độ xem thứ hai an toàn hơn khi tight miss. Chỉ tính khi nhánh
        # physics_corroborated_ml_thresh được bật (<= 1.0) và physics im (ảnh nén)
        # để không tốn thêm suy luận phụ khi mặc định > 1.0 = TẮT.
        corr_ml_thresh = self._read_physics_corroborated_ml_thresh(cfg)
        if (
            corr_ml_thresh <= 1.0
            and r.verdict is Verdict.NO_INDICATION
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

    @staticmethod
    def _read_physics_corroborated_ml_thresh(cfg: ThresholdSet) -> float:
        ens_raw = cfg.raw.get("deepfake_ensemble", {})
        return (
            float(cfg.value("deepfake_ensemble", "physics_corroborated_ml_thresh"))
            if "physics_corroborated_ml_thresh" in ens_raw
            else 1.01
        )

    @staticmethod
    def _load_config(cfg: ThresholdSet) -> dict[str, Any]:
        ens_raw = cfg.raw.get("deepfake_ensemble", {})
        weights = {
            wkey: (
                2.0
                if wkey == "weight_deepfake_effort" and wkey not in ens_raw
                else float(cfg.value("deepfake_ensemble", wkey))
            )
            for _, wkey, _ in MEMBER_SPECS
        }
        weights["weight_learned_dip"] = float(
            cfg.value("deepfake_ensemble", "weight_learned_dip")
        )
        return {
            "weights": weights,
            "min_members": int(cfg.value("deepfake_ensemble", "min_members")),
            "fake_thresh": float(cfg.value("deepfake_ensemble", "fake_thresh")),
            "real_thresh": float(cfg.value("deepfake_ensemble", "real_thresh")),
            "promotion_ml_thresh": (
                float(cfg.value("deepfake_ensemble", "promotion_ml_thresh"))
                if "promotion_ml_thresh" in ens_raw
                else 0.90
            ),
            "screen_clear_veto": (
                float(cfg.value("deepfake_ensemble", "screen_clear_veto"))
                if "screen_clear_veto" in ens_raw
                else 0.50
            ),
            # Ngưỡng GenConViT cho nhánh "physics sạch + GenConViT cao" (ảnh nén):
            # mặc định tắt (= 1.01) để giữ đúng hành vi C6 đã hiệu chuẩn.
            "physics_corroborated_ml_thresh": (
                DeepfakeEnsemble._read_physics_corroborated_ml_thresh(cfg)
            ),
        }

    @staticmethod
    def _build_member_entry(
        r: AlgorithmResult, weight: float
    ) -> tuple[dict[str, Any], float | None, np.ndarray | None]:
        score = member_score(r)
        entry: dict[str, Any] = {
            "available": score is not None,
            "verdict": r.verdict.value,
            "score": score,
            "weight": weight,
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
            return entry, None, None
        return entry, score, r.mask

    def _evaluate_members(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None,
        weights: dict[str, float],
        run_member: Callable[[str, Method], AlgorithmResult] | None,
    ) -> tuple[
        dict[str, Any], dict[str, float], dict[str, np.ndarray], dict[str, float]
    ]:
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
            except Exception as exc:  # noqa: BLE001 - một member lỗi không huỷ cả ensemble
                members_detail[key] = {
                    "available": False,
                    "reason": f"error:{type(exc).__name__}",
                }
                continue
            entry, sc, msk = self._build_member_entry(r, weights[wkey])
            members_detail[key] = entry
            if sc is not None:
                scores[key] = sc
                if msk is not None:
                    masks[key] = msk
        return members_detail, scores, masks, weight_by_member

    @staticmethod
    def _inspect_blocked_promotion(
        members_detail: dict[str, Any],
        *,
        promotion_ml_thresh: float,
        screen_clear_veto: float,
    ) -> tuple[bool, str | None, float | None, float | None]:
        ml_entry = members_detail.get("deepfake_ml")
        screen_entry = members_detail.get("deepfake_screen")
        ml_susp = (
            isinstance(ml_entry, dict)
            and ml_entry.get("available")
            and ml_entry.get("verdict") == Verdict.SUSPICIOUS_INDICATION.value
        )
        if not ml_susp or ml_entry.get("score") is None:
            return False, None, None, None
        ml_val = float(ml_entry["score"])
        screen_val = (
            float(screen_entry["score"])
            if isinstance(screen_entry, dict)
            and screen_entry.get("available")
            and screen_entry.get("score") is not None
            else None
        )
        if ml_val < promotion_ml_thresh:
            return False, "below_promotion_ml_thresh", ml_val, screen_val
        if screen_val is not None and screen_val <= screen_clear_veto:
            return True, "screen_clear_veto", ml_val, screen_val
        return False, None, ml_val, screen_val

    @classmethod
    def _resolve_promotion(
        cls,
        verdict: Verdict,
        members_detail: dict[str, Any],
        physics_detail: dict[str, Any] | None,
        cfg_vals: dict[str, Any],
    ) -> tuple[Verdict, str | None, bool, str | None, float | None, float | None]:
        promoted_from = ml_member_suspicious(
            members_detail,
            promotion_ml_thresh=cfg_vals["promotion_ml_thresh"],
            screen_clear_veto=cfg_vals["screen_clear_veto"],
        )
        if promoted_from is not None:
            return Verdict.SUSPICIOUS_INDICATION, promoted_from, False, None, None, None
        if (
            physics_detail is not None
            and physics_detail.get("verdict") == Verdict.SUSPICIOUS_INDICATION.value
        ):
            # Physics bắt được vết ghép trên pixel gốc → promote bất kể gate CoC.
            return (
                Verdict.SUSPICIOUS_INDICATION,
                "deepfake_physics",
                False,
                None,
                None,
                None,
            )
        if (
            physics_detail is not None
            and physics_detail.get("available")
            and physics_detail.get("verdict") == Verdict.NO_INDICATION.value
            and _corroborated_ml_hit(
                physics_detail,
                members_detail,
                cfg_vals["physics_corroborated_ml_thresh"],
            )
        ):
            return (
                Verdict.SUSPICIOUS_INDICATION,
                "deepfake_ml+physics_clean",
                False,
                None,
                None,
                None,
            )
        blocked, reason, ml_val, screen_val = cls._inspect_blocked_promotion(
            members_detail,
            promotion_ml_thresh=cfg_vals["promotion_ml_thresh"],
            screen_clear_veto=cfg_vals["screen_clear_veto"],
        )
        return verdict, None, blocked, reason, ml_val, screen_val

    @staticmethod
    def _promoted_score(
        base_score: float,
        promoted_from: str,
        members_detail: dict[str, Any],
        physics_detail: dict[str, Any] | None,
    ) -> float:
        """Cập nhật score nhất quán với nhánh promote (giữ nguyên deepfake_screen)."""
        if promoted_from == "deepfake_physics":
            phys_sc = physics_detail.get("score") if physics_detail else None
            if isinstance(phys_sc, (int, float)) and not isinstance(phys_sc, bool):
                return max(base_score, float(phys_sc))
            return base_score
        if promoted_from == "deepfake_ml+physics_clean":
            candidates = [base_score]
            ml_sc = _ml_score(members_detail)
            if ml_sc is not None:
                candidates.append(ml_sc)
            aligned = physics_detail.get("aligned_fake_frac") if physics_detail else None
            if isinstance(aligned, (int, float)) and not isinstance(aligned, bool):
                candidates.append(float(aligned))
            return max(candidates)
        if promoted_from == "deepfake_ml":
            ml_sc = _ml_score(members_detail)
            if ml_sc is not None:
                return max(base_score, ml_sc)
            return base_score
        return base_score

    @staticmethod
    def _select_overlay(
        verdict: Verdict,
        promoted_from: str | None,
        masks: dict[str, np.ndarray],
        phys_heatmap: np.ndarray | None,
    ) -> tuple[str | None, np.ndarray | None, np.ndarray | None]:
        if verdict is Verdict.NO_INDICATION:
            return None, None, None
        ml_mask_order = ("deepfake_ml", "deepfake_screen", "deepfake_effort")
        if promoted_from == "deepfake_physics":
            mask_from = (
                "deepfake_physics"
                if "deepfake_physics" in masks
                else next((k for k in ml_mask_order if k in masks), None)
            )
            return mask_from, masks.get(mask_from) if mask_from else None, phys_heatmap
        if promoted_from == "deepfake_ml+physics_clean":
            mask_from = "deepfake_ml" if "deepfake_ml" in masks else None
            return mask_from, masks.get(mask_from) if mask_from else None, None
        if promoted_from is not None:
            return promoted_from, masks.get(promoted_from), None
        mask_from = next(
            (k for k in ml_mask_order if k in masks),
            next(iter(masks), None),
        )
        return mask_from, masks.get(mask_from) if mask_from else None, None

    @staticmethod
    def _prepend_verdict_limitation(
        lim: list[str],
        verdict: Verdict,
        score: float | None,
        combined: dict[str, Any],
        *,
        promoted_from: str | None,
        physics_detail: dict[str, Any] | None,
        promotion_blocked: bool,
        ml_val: float | None,
        screen_val: float | None,
        cfg_vals: dict[str, Any],
    ) -> None:
        min_members = cfg_vals["min_members"]
        if verdict is Verdict.NOT_APPLICABLE:
            lim.insert(
                0,
                "không detector deepfake nào chạy được trên ảnh này — "
                "ensemble không áp dụng",
            )
            return
        if (
            verdict is Verdict.INCONCLUSIVE
            and combined["members_available"] < min_members
        ):
            lim.insert(
                0,
                f"chỉ {combined['members_available']}/{min_members} detector "
                "khả dụng — không đủ cơ sở kết luận",
            )
            return
        if verdict is Verdict.SUSPICIOUS_INDICATION:
            if promoted_from == "deepfake_physics":
                ph = physics_detail or {}
                lim.insert(
                    0,
                    "deepfake_physics xác nhận vết ghép trên pixel cảm biến gốc "
                    f"(score={ph.get('score')}) — dấu hiệu nghi vấn cần đối chiếu "
                    "chuyên gia; physics chỉ bổ sung bằng chứng, không thay đối chiếu",
                )
            elif promoted_from is not None:
                lim.insert(
                    0,
                    f"ensemble theo {promoted_from} (verdict suspicious_indication; "
                    f"combined={score:.2f}) — cần đối chiếu chuyên gia",
                )
            else:
                agr = combined["agreement_fake_frac"]
                lim.insert(
                    0,
                    "ensemble ghi nhận dấu hiệu deepfake tổng hợp mạnh "
                    f"(combined={score:.2f} ≥ {cfg_vals['fake_thresh']:.2f}, "
                    f"agreement={agr:.2f}) — cần đối chiếu chuyên gia",
                )
            return
        if promotion_blocked and ml_val is not None and screen_val is not None:
            lim.insert(
                0,
                f"GenConViT-ED nghi vấn cao "
                f"({ml_val:.2f} ≥ {cfg_vals['promotion_ml_thresh']:.2f}) nhưng "
                f"CoC Xception thấp "
                f"({screen_val:.2f} ≤ {cfg_vals['screen_clear_veto']:.2f}) nên chặn "
                "promote tự động (giảm báo nhầm quay màn hình); nếu ảnh không phải "
                "quay lại màn hình, xem kết quả deepfake_ml",
            )
        elif verdict is Verdict.INCONCLUSIVE:
            lim.insert(
                0,
                f"điểm tổng hợp vùng xám (combined={score:.2f} trong "
                f"({cfg_vals['real_thresh']:.2f}, {cfg_vals['fake_thresh']:.2f})) "
                "— không đủ cơ sở kết luận",
            )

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
            (
                "điểm tổng hợp là trung bình có trọng số các chỉ số heuristic — "
                "không phải xác suất đã hiệu chuẩn"
            ),
            (
                "mỗi detector có domain riêng (GenConViT đa miền, CoC chỉ "
                "screen-recapture); ensemble không cover generator mới"
            ),
            (
                "SUSPICIOUS_INDICATION là dấu hiệu nghi vấn cần đối chiếu — "
                "không phải bằng chứng giả mạo"
            ),
        ]
        evidence: dict[str, Any] = {
            "variant": "deepfake_ensemble_v1",
            "learned_model": self.model is not None,
        }
        cfg_vals = self._load_config(cfg)
        members_detail, scores, masks, weight_by_member = self._evaluate_members(
            doc, cfg, cancel, cfg_vals["weights"], run_member
        )
        combined = combine_members(
            scores,
            weight_by_member,
            min_members=cfg_vals["min_members"],
            fake_thresh=cfg_vals["fake_thresh"],
            real_thresh=cfg_vals["real_thresh"],
        )
        raw_combined = combined["combined"]
        verdict = combined["verdict"]
        score = raw_combined
        promoted_from: str | None = None
        promotion_blocked = False
        promotion_blocked_reason: str | None = None
        ml_val: float | None = None
        screen_val: float | None = None
        physics_detail: dict[str, Any] | None = None
        phys_heatmap: np.ndarray | None = None

        can_promote = (
            score is not None
            and verdict is not Verdict.SUSPICIOUS_INDICATION
            and combined["members_available"] >= cfg_vals["min_members"]
        )
        if can_promote:
            raw_phys = self._physics_corroborator(
                doc, cfg, cancel, run_member=run_member
            )
            if isinstance(raw_phys, dict):
                physics_detail = dict(raw_phys)
                phys_mask = physics_detail.pop("_mask", None)
                phys_heatmap = physics_detail.pop("_heatmap", None)
                if phys_mask is not None:
                    masks["deepfake_physics"] = phys_mask
            (
                verdict,
                promoted_from,
                promotion_blocked,
                promotion_blocked_reason,
                ml_val,
                screen_val,
            ) = self._resolve_promotion(
                verdict, members_detail, physics_detail, cfg_vals
            )
            if promoted_from is not None and raw_combined is not None:
                evidence["raw_combined_score"] = round(float(raw_combined), 6)
                score = self._promoted_score(
                    float(raw_combined), promoted_from, members_detail, physics_detail
                )

        mask_from, mask, heatmap = self._select_overlay(
            verdict, promoted_from, masks, phys_heatmap
        )
        evidence.update(
            members=members_detail,
            weights=cfg_vals["weights"],
            weights_used=combined["weights_used"],
            min_members=cfg_vals["min_members"],
            fake_thresh=cfg_vals["fake_thresh"],
            real_thresh=cfg_vals["real_thresh"],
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
            promotion_ml_thresh=cfg_vals["promotion_ml_thresh"],
            screen_clear_veto=cfg_vals["screen_clear_veto"],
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

        self._prepend_verdict_limitation(
            lim,
            verdict,
            score,
            combined,
            promoted_from=promoted_from,
            physics_detail=physics_detail,
            promotion_blocked=promotion_blocked,
            ml_val=ml_val,
            screen_val=screen_val,
            cfg_vals=cfg_vals,
        )
        return AlgorithmResult(
            method=MethodName.DEEPFAKE_ENSEMBLE,
            verdict=verdict,
            score=score,
            score_definition=SCORE_DEF,
            mask=mask,
            heatmap=heatmap,
            evidence=evidence,
            limitations=lim,
            params_hash=cfg.snapshot_hash(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
