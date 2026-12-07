"""AnalysisService — orchestrate toàn pipeline cho một ảnh.

safe_open → methods (có progress callbacks) → fusion → persist (dedup
image theo sha256) → artifacts → ForensicReport. Entry point UI gọi qua
worker thread; hàm này Qt-free, chạy được headless.
"""

from __future__ import annotations

import hashlib
import json
import platform
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from imageguard import __version__
from imageguard.core.config import ThresholdSet, load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.errors import ErrorCode, ErrorResult, redact_paths_in_message
from imageguard.core.io import safe_open
from imageguard.core.models import AlgorithmResult, ForensicReport, ImageDocument
from imageguard.forensics.auxiliary.face_roi_cross_compare import (
    apply_reference_cue,
)
from imageguard.forensics.auxiliary.meta_report import audit_exif
from imageguard.forensics.base import Method
from imageguard.forensics.fusion import combine, deepfake_screening_detail
from imageguard.forensics.registry import load_method
from imageguard.storage.artifacts import ArtifactStore
from imageguard.storage.repository import AnalysisRepository, ImageRepository

DEFAULT_METHODS = ["keypoint", "block", "ela"]
ProgressCB = Callable[[float, str], None] | None
_ONNX_DEEPFAKE_SPECS = {
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_physics",
    "deepfake_effort",
    "deepfake_sbi",
    "splicing_trufor",
}
_CUES_CACHE_SPECS = {"deepfake", "deepfake_cues", "learned_dip"}


def _member_cache_key(spec: str) -> str | None:
    if spec in _ONNX_DEEPFAKE_SPECS:
        return spec
    if spec in _CUES_CACHE_SPECS:
        return "deepfake_cues"
    return None


@dataclass(slots=True)
class AnalysisRequest:
    path: Path
    methods: list[str] = field(default_factory=lambda: list(DEFAULT_METHODS))
    cancel: threading.Event | None = None
    progress_cb: ProgressCB = None
    include_exif: bool = True
    reference_path: Path | None = None  # ảnh tham chiếu phiên cho deepfake cue
    deepfake_model_path: Path | None = None  # opt-in model JSON trained on labelled dev
    deepfake_model_sha256: str | None = None  # pin the model selected by the caller
    expected_image_sha256: str | None = None
    fusion_policy: str = "any"


class _ReferenceOpenError(Exception):
    """safe_open(reference_path) trả ErrorResult — chỉ mang ErrorCode, không path."""


class _PersistRecoveryError(Exception):
    """Persist fail VÀ cleanup không hoàn tất — KHÔNG phải save bình thường.

    Chỉ mang report UUID + stage lỗi + loại exception — không đường dẫn
    tuyệt đối, không raw filesystem/DB message (nằm trong ``__cause__``).
    """

    def __init__(self, report_id: str, failed_stages: list[str]) -> None:
        self.report_id = report_id
        self.failed_stages = tuple(failed_stages)
        super().__init__(
            f"cleanup persist không hoàn tất — report {report_id} cần "
            f"recovery thủ công (stages lỗi: {', '.join(failed_stages)})"
        )


def _corroborate_deepfake_ml(results: list[AlgorithmResult]) -> list[AlgorithmResult]:
    """Hậu kiểm GenConViT-ED (< 0,90) trên ảnh đơn bằng ``deepfake_physics``."""
    phys_r = next((r for r in results if r.method is MethodName.DEEPFAKE_PHYSICS), None)
    if (
        phys_r is None
        or phys_r.verdict not in {Verdict.NO_INDICATION, Verdict.INCONCLUSIVE}
        or bool(phys_r.evidence.get("chroma_420_detected"))
    ):
        return results
    other_conclusive_susp = any(
        r.method
        in {
            MethodName.DEEPFAKE_SCREEN_COC,
            MethodName.DEEPFAKE_ENSEMBLE,
            MethodName.DEEPFAKE_MULTICAM,
            MethodName.DEEPFAKE_EFFORT,
            MethodName.DEEPFAKE_SBI,
            MethodName.SPLICING_TRUFOR,
            MethodName.COPY_MOVE_KEYPOINT,
            MethodName.COPY_MOVE_BLOCK,
        }
        and r.verdict is Verdict.SUSPICIOUS_INDICATION
        for r in results
    )
    if other_conclusive_susp:
        return results

    updated: list[AlgorithmResult] = []
    for r in results:
        if (
            r.method is MethodName.DEEPFAKE_ML
            and r.verdict is Verdict.SUSPICIOUS_INDICATION
            and (r.score is None or float(r.score) < 0.90)
        ):
            r = replace(
                r,
                verdict=Verdict.INCONCLUSIVE,
                evidence={**r.evidence, "corroboration_demoted": True},
                limitations=[
                    (
                        "cảnh báo đơn lẻ của GenConViT-ED (< 0,90) chưa được "
                        "deepfake_physics xác nhận — hạ xuống inconclusive để giảm "
                        "báo nhầm ngoài phân phối"
                    ),
                    *r.limitations,
                ],
            )
        updated.append(r)
    return updated


class AnalysisService:
    def __init__(
        self,
        cfg: ThresholdSet | None = None,
        images: ImageRepository | None = None,
        analyses: AnalysisRepository | None = None,
        store: ArtifactStore | None = None,
    ) -> None:
        self.cfg = cfg or load_thresholds()
        self.images = images
        self.analyses = analyses
        self.store = store or ArtifactStore()

    def _load_configured_method(self, spec: str, req: AnalysisRequest) -> Method:
        method = load_method(spec)
        if (
            spec not in {"deepfake", "deepfake_cues", "deepfake_ensemble"}
            or req.deepfake_model_path is None
        ):
            return method

        from imageguard.forensics.auxiliary.deepfake_model import (
            config_digest,
            load_model,
        )

        model = load_model(
            req.deepfake_model_path,
            expected_config_sha256=config_digest(self.cfg.raw),
        )
        if (
            req.deepfake_model_sha256 is not None
            and model["model_sha256"] != req.deepfake_model_sha256
        ):
            raise ValueError("deepfake model changed since selection; select it again")
        if spec == "deepfake_ensemble":
            from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble

            return DeepfakeEnsemble(model)

        from imageguard.forensics.auxiliary.learned_deepfake import LearnedDeepfakeCues

        return LearnedDeepfakeCues(model)

    def _persist_report_safe(
        self,
        report: ForensicReport,
        doc: ImageDocument,
        results: list[AlgorithmResult],
        wall_ms: int,
    ) -> None:
        if self.images is None or self.analyses is None:
            return
        try:
            self._persist(report, doc, results, wall_ms)
        except _PersistRecoveryError as e:
            # str() của recovery error chỉ chứa UUID + stage + loại exception.
            report.limitations.append(
                "lưu lịch sử/artifact thất bại — kết quả phân tích vẫn "
                f"hợp lệ ({type(e).__name__}: {e})"
            )
        except Exception as e:  # noqa: BLE001 - không làm mất kết quả nếu DB/artifact lỗi
            # Không ghi str(e) để tránh rò rỉ đường dẫn tuyệt đối trên host.
            report.limitations.append(
                "lưu lịch sử/artifact thất bại — kết quả phân tích vẫn "
                f"hợp lệ ({type(e).__name__})"
            )

    def _run_spec_on_doc(
        self,
        spec: str,
        req: AnalysisRequest,
        doc: ImageDocument,
        member_cache: dict[str, AlgorithmResult],
        run_member: Callable[[str, Method], AlgorithmResult],
    ) -> AlgorithmResult:
        ck = _member_cache_key(spec)
        if ck is not None and ck in member_cache:
            previous = member_cache[ck]
            return replace(
                previous,
                duration_ms=0,
                evidence={**previous.evidence, "reused_inference": True},
            )
        try:
            method = self._load_configured_method(spec, req)
            if spec == "deepfake_ensemble":
                from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble

                if isinstance(method, DeepfakeEnsemble):
                    return method.analyze(
                        replace(doc), self.cfg, req.cancel, run_member=run_member
                    )
            return run_member(spec, method)
        except Exception as e:  # noqa: BLE001 - method isolation
            return _error_result(spec, e)

    @staticmethod
    def _enrich_cues_result(
        res: AlgorithmResult,
        req: AnalysisRequest,
        doc: ImageDocument,
        cfg: ThresholdSet,
    ) -> AlgorithmResult:
        if res.method is not MethodName.DEEPFAKE_CUES or res.verdict is Verdict.ERROR:
            return res
        if req.reference_path is not None:
            res = _with_reference_cue(res, doc, req.reference_path, cfg)
        manifest = req.path.with_name(f"{req.path.stem}.burst.json")
        if manifest.is_file():
            res = _with_temporal_cue(res, manifest, doc.sha256)
        return res

    def _build_member_runner(
        self,
        doc: ImageDocument,
        req: AnalysisRequest,
        member_cache: dict[str, AlgorithmResult],
    ) -> Callable[[str, Method], AlgorithmResult]:
        def run_member(spec: str, method: Method) -> AlgorithmResult:
            ck = _member_cache_key(spec)
            if ck is None:
                return method.analyze(replace(doc), self.cfg, req.cancel)
            if ck not in member_cache:
                try:
                    res = method.analyze(replace(doc), self.cfg, req.cancel)
                except Exception as exc:  # noqa: BLE001 - cache cả lỗi trong request
                    res = _error_result(spec, exc)
                else:
                    res = self._enrich_cues_result(res, req, doc, self.cfg)
                member_cache[ck] = res
            return member_cache[ck]

        return run_member

    def analyze(self, req: AnalysisRequest) -> ForensicReport | ErrorResult:
        t0 = time.perf_counter()
        _progress(req.progress_cb, 0.05, "safe_open")
        doc = safe_open(req.path, self.cfg)
        if isinstance(doc, ErrorResult):
            return doc
        if (
            req.expected_image_sha256 is not None
            and doc.sha256 != req.expected_image_sha256
        ):
            return ErrorResult(
                ErrorCode.FILE_UNREADABLE,
                "Image contents changed before analysis",
                {"reason": "source_changed"},
            )

        report_id = str(uuid.uuid4())
        results: list[AlgorithmResult] = []
        member_cache: dict[str, AlgorithmResult] = {}
        run_member = self._build_member_runner(doc, req, member_cache)

        specs = list(req.methods)
        for i, spec in enumerate(specs):
            if req.cancel is not None and req.cancel.is_set():
                results.extend(_cancelled_result(skipped) for skipped in specs[i:])
                break
            _progress(req.progress_cb, 0.1 + 0.7 * i / len(specs), spec)
            results.append(
                self._run_spec_on_doc(spec, req, doc, member_cache, run_member)
            )
        if req.include_exif:
            results.append(audit_exif(doc, self.cfg))

        results = _corroborate_deepfake_ml(results)
        _progress(req.progress_cb, 0.85, "fusion")
        overall, _signals, warnings = combine(results, policy=req.fusion_policy)
        wall_ms = int((time.perf_counter() - t0) * 1000)
        report = _build_report(report_id, doc, results, overall, warnings, self.cfg)

        _progress(req.progress_cb, 0.9, "persist")
        self._persist_report_safe(report, doc, results, wall_ms)
        _progress(req.progress_cb, 1.0, "done")
        return report

    def _persist(
        self,
        report: ForensicReport,
        doc: ImageDocument,
        results: list[AlgorithmResult],
        wall_ms: int,
    ) -> None:
        rid = report.report_id
        self._claim_report_id(rid)
        try:
            asset = self.images.get_or_create(
                doc.sha256, doc.file_name, doc.width, doc.height, doc.image_format
            )
            rd = _report_dict(report)
            # duration wall-clock (toàn pipeline) — không phải tổng method duration.
            self.analyses.save_report(
                rid, asset.id, rd, self.cfg.snapshot_hash(), wall_ms
            )
            for r in results:
                if r.mask is not None:
                    rel = self.store.put_image(
                        rid, f"{r.method.value}_mask.png", r.mask
                    )
                    self.analyses.add_artifact(rid, "mask", r.method.value, rel)
                if r.heatmap is not None:
                    clean_hm = np.nan_to_num(
                        np.asarray(r.heatmap, dtype=np.float32),
                        nan=0.0,
                        posinf=1.0,
                        neginf=0.0,
                    )
                    hm = (np.clip(clean_hm, 0.0, 1.0) * 255).astype(np.uint8)
                    rel = self.store.put_image(rid, f"{r.method.value}_heat.png", hm)
                    self.analyses.add_artifact(rid, "heatmap", r.method.value, rel)
                if r.evidence.get("pairs_image") is not None:
                    rel = self.store.put_image(
                        rid, f"{r.method.value}_pairs.png", r.evidence["pairs_image"]
                    )
                    self.analyses.add_artifact(rid, "pairs", r.method.value, rel)
            rel = self.store.put_bytes(
                rid,
                "report.json",
                json.dumps(rd, ensure_ascii=False, default=str, indent=1).encode(),
            )
            self.analyses.add_artifact(rid, "report", "", rel)
        except Exception as exc:  # noqa: BLE001 - compensation boundary: mọi persist fail thường đều phải dọn custody dở dang
            self._compensate_owned(rid, exc)

    def _claim_report_id(self, rid: str) -> None:
        """Giành ownership độc quyền cho report UUID MỚI trước khi persist.

        Reject khi đã có analysis row hoặc artifact dir — raise trước mọi ghi
        nên compensation không bao giờ xoá dữ liệu có sẵn.
        """
        if self.analyses.get(rid) is not None:
            raise ValueError(f"report id đã tồn tại trong lịch sử: {rid}")
        self.store._reserve_dir(rid)

    def _compensate_owned(self, rid: str, exc: Exception) -> None:
        """Thu hồi persist dở dang của UUID đã claim — mỗi nhánh độc lập.

        Cleanup sạch → re-raise lỗi gốc (analyze báo limitation như cũ).
        Cleanup fail → _PersistRecoveryError nêu rõ recovery, không giả save
        thường. Không đụng ImageAsset/source bytes/report khác.
        """
        failed: list[str] = []
        try:
            self.analyses.delete(rid)
        except Exception as e:  # noqa: BLE001 - vẫn phải thử cleanup artifacts
            failed.append(f"database:{type(e).__name__}")
        try:
            self.store.delete_analysis(rid)
        except Exception as e:  # noqa: BLE001
            failed.append(f"artifacts:{type(e).__name__}")
        if failed:
            raise _PersistRecoveryError(rid, failed) from exc
        raise exc


def _with_reference_cue(
    result: AlgorithmResult, doc: ImageDocument, ref_path: Path, cfg: ThresholdSet
) -> AlgorithmResult:
    """safe_open ảnh tham chiếu rồi áp cue cross-compare lên kết quả deepfake.

    Mọi lỗi mở/so sánh → giữ nguyên result gốc + limitation chỉ mang tên loại
    exception (không đường dẫn, không raw message — cùng floor với persist).
    """
    try:
        ref_doc = safe_open(ref_path, cfg)
        if isinstance(ref_doc, ErrorResult):
            raise _ReferenceOpenError(ref_doc.code.value)
        return apply_reference_cue(result, ref_doc, doc, cfg=cfg)
    except Exception as exc:  # noqa: BLE001 - reference chỉ là cue phụ: lỗi không được huỷ kết quả gốc
        result.limitations.append(
            "bỏ qua so sánh ảnh tham chiếu phiên — không mở/dùng được "
            f"({type(exc).__name__})"
        )
        return result


def _with_temporal_cue(
    result: AlgorithmResult, manifest: Path, primary_sha256: str
) -> AlgorithmResult:
    """Nạp burst cạnh ảnh và áp cue đứng yên. Lỗi chỉ thêm tên loại exception."""
    try:
        from imageguard.forensics.auxiliary.temporal_face_roi import apply_temporal_cue
        from imageguard.ingest.camera_burst import load_burst_frames

        frames = load_burst_frames(manifest, expected_primary_sha256=primary_sha256)
        cued = apply_temporal_cue(result, frames)
        if len(frames) >= 2:
            cued.evidence["temporal_manifest_sha256"] = hashlib.sha256(
                manifest.read_bytes()
            ).hexdigest()
        return cued
    except Exception as exc:  # noqa: BLE001 - burst là cue phụ, không hủy kết quả gốc
        result.limitations.append(
            f"bỏ qua so sánh các khung burst — không đọc được ({type(exc).__name__})"
        )
        return result


def _progress(cb: ProgressCB, frac: float, stage: str) -> None:
    if cb:
        cb(frac, stage)


def _env() -> dict[str, str]:
    import numpy

    return {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": numpy.__version__,
    }


# Registry spec → MethodName (registry dùng alias ngắn, MethodName dùng value đầy đủ).
# Trước đây các spec không phải MethodName value (keypoint, block, noise, freq,
# splicing) đều rơi về COPY_MOVE_KEYPOINT khi method crash/cancel — sai nhãn.
_SPEC_TO_METHOD: dict[str, MethodName] = {
    "keypoint": MethodName.COPY_MOVE_KEYPOINT,
    "block": MethodName.COPY_MOVE_BLOCK,
    "ela": MethodName.ELA,
    "noise": MethodName.NOISE_INCONSISTENCY,
    "noise_local": MethodName.NOISE_LOCAL,
    "freq": MethodName.FREQUENCY_ANALYSIS,
    "splicing": MethodName.SPLICING_CUES,
    "splicing_trufor": MethodName.SPLICING_TRUFOR,
    "deepfake": MethodName.DEEPFAKE_CUES,
    "deepfake_ml": MethodName.DEEPFAKE_ML,
    "deepfake_screen": MethodName.DEEPFAKE_SCREEN_COC,
    "deepfake_physics": MethodName.DEEPFAKE_PHYSICS,
    "deepfake_multicam": MethodName.DEEPFAKE_MULTICAM,
    "deepfake_ensemble": MethodName.DEEPFAKE_ENSEMBLE,
    "deepfake_sbi": MethodName.DEEPFAKE_SBI,
    "deepfake_effort": MethodName.DEEPFAKE_EFFORT,
    "exif": MethodName.EXIF_AUDIT,
}


def _try_method_value(spec: str) -> MethodName:
    try:
        return MethodName(spec)
    except ValueError:
        return MethodName.COPY_MOVE_KEYPOINT


def _error_result(spec: str, e: Exception) -> AlgorithmResult:
    return AlgorithmResult(
        method=_SPEC_TO_METHOD.get(spec, _try_method_value(spec)),
        verdict=Verdict.ERROR,
        evidence={"spec": spec, "error": redact_paths_in_message(str(e))},
        limitations=["method crashed — xem evidence.error"],
    )


def _cancelled_result(spec: str) -> AlgorithmResult:
    return AlgorithmResult(
        method=_SPEC_TO_METHOD.get(spec, _try_method_value(spec)),
        verdict=Verdict.ERROR,
        evidence={"spec": spec, "error": "cancelled"},
        limitations=["analysis bị huỷ trước khi method chạy"],
    )


def _build_report(
    rid: str,
    doc: ImageDocument,
    results: list[AlgorithmResult],
    overall: Verdict,
    warnings: list[str],
    cfg: ThresholdSet,
) -> ForensicReport:
    limitations = list(dict.fromkeys(lim for r in results for lim in r.limitations))
    limitations.extend(warnings)
    limitations.append(f"Phân tích vùng mặt: {deepfake_screening_detail(results)}")
    return ForensicReport(
        report_id=rid,
        image_sha256=doc.sha256,
        image_name=doc.file_name,
        image_width=doc.width,
        image_height=doc.height,
        created_at=datetime.now(UTC).isoformat(),
        tool_version=__version__,
        env=_env(),
        thresholds_hash=cfg.snapshot_hash(),
        methods=results,
        overall_verdict=overall,
        limitations=limitations,
    )


def report_dur_ms(report: ForensicReport) -> int:
    return sum(m.duration_ms for m in report.methods)


def report_to_dict(report: ForensicReport) -> dict:
    return {
        "report_id": report.report_id,
        "image_sha256": report.image_sha256,
        "image_name": report.image_name,
        "image_width": report.image_width,
        "image_height": report.image_height,
        "created_at": report.created_at,
        "tool_version": report.tool_version,
        "env": report.env,
        "thresholds_hash": report.thresholds_hash,
        "overall_verdict": report.overall_verdict.value,
        "limitations": report.limitations,
        "disclaimer": report.disclaimer,
        "methods": [
            {
                "method": m.method.value,
                "verdict": m.verdict.value,
                "score": m.score,
                "score_definition": m.score_definition,
                "evidence": {
                    k: v for k, v in m.evidence.items() if not isinstance(v, np.ndarray)
                },
                "limitations": m.limitations,
                "params_hash": m.params_hash,
                "duration_ms": m.duration_ms,
                "has_mask": m.mask is not None,
            }
            for m in report.methods
        ],
    }


def reclaim_orphan_artifacts(
    store: ArtifactStore | None, analyses: AnalysisRepository | None
) -> tuple[list[str], list[str]]:
    """Startup sweep dir artifact mồ côi (dir có, row Analysis không có).

    Fail-closed theo hai tầng: đọc danh sách id lỗi → trả rỗng và KHÔNG xóa
    gì; dir nào không xóa được (file bị khóa) được bỏ qua cho lần sau. Caller:
    app boot, CLI analyze persist, ingest setup.
    """
    if store is None or analyses is None:
        return [], []
    try:
        known = analyses.all_ids()
    except Exception:  # noqa: BLE001 - sweep phải fail-closed: DB lỗi = không xóa
        return [], []
    return store.sweep_orphan_report_dirs(known)


_report_dict = report_to_dict
