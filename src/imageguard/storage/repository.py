"""Repositories — parameterized queries only (SQLAlchemy ORM)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import PurePosixPath, PureWindowsPath

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from imageguard.storage.db import filename_search_key
from imageguard.storage.models import (
    Analysis,
    Artifact,
    Experiment,
    ExperimentResult,
    ImageAsset,
    MethodResult,
)


class ImageRepository:
    def __init__(self, sf: sessionmaker[Session]) -> None:
        self._sf = sf

    def get_or_create(self, sha256: str, file_name: str, w: int, h: int,
                      fmt: str) -> ImageAsset:
        with self._sf() as s:
            row = s.scalar(select(ImageAsset).where(ImageAsset.sha256 == sha256))
            if row:
                return row
            row = ImageAsset(sha256=sha256, file_name=file_name, width=w,
                             height=h, format=fmt)
            s.add(row)
            try:
                s.commit()
            except IntegrityError:
                # check-then-insert không nguyên tử: hai session (app + CLI
                # /ingest chạy song song) chèn cùng sha256 — bên thua nhặt
                # lại row người thắng thay vì làm hỏng cả lần persist.
                s.rollback()
                winner = s.scalar(
                    select(ImageAsset).where(ImageAsset.sha256 == sha256))
                if winner is None:
                    raise
                return winner
            return row


class AnalysisRepository:
    def __init__(self, sf: sessionmaker[Session]) -> None:
        self._sf = sf

    def save_report(self, analysis_id: str, image_id: int, report_dict: dict,
                    config_hash: str, duration_ms: int) -> None:
        with self._sf() as s:
            a = Analysis(
                id=analysis_id, image_id=image_id,
                tool_version=report_dict["tool_version"],
                overall_verdict=report_dict["overall_verdict"],
                config_hash=config_hash, duration_ms=duration_ms,
                limitations_json=json.dumps(report_dict["limitations"],
                                            ensure_ascii=False),
            )
            s.add(a)
            for m in report_dict["methods"]:
                s.add(MethodResult(
                    analysis_id=analysis_id, method=m["method"],
                    verdict=m["verdict"], score=m["score"],
                    score_definition=m["score_definition"],
                    evidence_json=json.dumps(m["evidence"], ensure_ascii=False,
                                             default=str),
                    limitations_json=json.dumps(m["limitations"],
                                                ensure_ascii=False),
                    duration_ms=m["duration_ms"]))
            s.commit()

    def add_artifact(self, analysis_id: str, kind: str, method: str,
                     rel_path: str) -> None:
        _assert_relative(rel_path)
        with self._sf() as s:
            s.add(Artifact(analysis_id=analysis_id, kind=kind, method=method,
                           rel_path=rel_path))
            s.commit()

    def list(
        self,
        limit: int = 100,
        *,
        offset: int = 0,
        image_name: str = "",
        verdict: str | None = None,
        since: datetime | None = None,
    ) -> list[Analysis]:
        # Eager load — trả object detached ra ngoài session, lazy load sẽ crash.
        stmt = select(Analysis).options(
            selectinload(Analysis.image), selectinload(Analysis.method_results),
        )
        if image_name:
            stmt = stmt.join(Analysis.image).where(
                func.instr(func.filename_search_key(ImageAsset.file_name), filename_search_key(image_name)) > 0,
            )
        if verdict is not None:
            stmt = stmt.where(Analysis.overall_verdict == verdict)
        if since is not None:
            stmt = stmt.where(Analysis.created_at >= since)
        stmt = stmt.order_by(Analysis.created_at.desc(), Analysis.id.desc()).offset(offset).limit(limit)
        with self._sf() as s:
            return list(s.scalars(stmt))

    def get(self, analysis_id: str) -> Analysis | None:
        with self._sf() as s:
            return s.scalar(
                select(Analysis)
                .options(selectinload(Analysis.image),
                         selectinload(Analysis.method_results),
                         selectinload(Analysis.artifacts))
                .where(Analysis.id == analysis_id))

    def delete(self, analysis_id: str) -> list[str]:
        """Xóa row; trả rel_paths artifact để caller dọn file."""
        with self._sf() as s:
            a = s.get(Analysis, analysis_id)
            if a is None:
                return []
            rels = [art.rel_path for art in a.artifacts]
            s.delete(a)  # cascade xóa method_results + artifacts rows
            s.commit()
            return rels

    def all_ids(self) -> set[str]:
        """Toàn bộ analyses id — dữ kiện cho startup sweep artifact mồ côi."""
        with self._sf() as s:
            return set(s.scalars(select(Analysis.id)))

    def stats(self, *, since: datetime | None = None) -> dict:
        stmt = select(Analysis.overall_verdict, func.count(), func.sum(Analysis.duration_ms))
        if since is not None:
            stmt = stmt.where(Analysis.created_at >= since)
        with self._sf() as s:
            rows = s.execute(stmt.group_by(Analysis.overall_verdict)).all()
        total = sum(count for _, count, _ in rows)
        duration = sum(ms or 0 for _, _, ms in rows)
        return {
            "n_analyses": total,
            "by_verdict": {verdict: count for verdict, count, _ in rows},
            "avg_duration_ms": duration / total if total and duration else None,
            "label": "thống kê phiên — không phải benchmark",
        }


class ExperimentRepository:
    def __init__(self, sf: sessionmaker[Session]) -> None:
        self._sf = sf

    def save(self, report_dict: dict) -> None:
        with self._sf() as s:
            e = Experiment(
                experiment_id=report_dict["experiment_id"],
                dataset=report_dict["dataset"], split=report_dict["split"],
                provenance_json=json.dumps(report_dict["provenance"],
                                           default=str))
            s.add(e)
            s.flush()
            for method, metrics in report_dict["per_method"].items():
                s.add(ExperimentResult(
                    experiment_id=e.id, method=method,
                    metrics_json=json.dumps(metrics, default=str)))
            s.commit()


def _assert_relative(rel: str) -> None:
    # DB files can be copied between hosts. Check both path syntaxes without
    # relying on os.path, whose rules change with the current platform.
    posix = PurePosixPath(rel)
    windows = PureWindowsPath(rel)
    unsafe = (
        not posix.parts
        or not windows.parts
        or ".." in posix.parts
        or ".." in windows.parts
        or posix.anchor
        or windows.anchor
    )
    if unsafe:
        raise ValueError(f"DB chỉ lưu relative path an toàn: {rel!r}")
