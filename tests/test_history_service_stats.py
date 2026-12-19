"""HistoryService stats aggregation and delete of an unknown id."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unicodedata import normalize

from sqlalchemy import update

from imageguard.services.history_service import HistoryService
from imageguard.storage.artifacts import ArtifactStore
from imageguard.storage.db import make_session_factory
from imageguard.storage.models import Analysis
from imageguard.storage.repository import AnalysisRepository, ImageRepository


def _report_dict(verdict: str) -> dict:
    return {
        "tool_version": "0.1.0",
        "overall_verdict": verdict,
        "limitations": [],
        "methods": [{
            "method": "copy_move_keypoint",
            "verdict": verdict,
            "score": 0.0,
            "score_definition": "d",
            "evidence": {},
            "limitations": [],
            "duration_ms": 5,
        }],
    }


def test_stats_aggregates_verdicts_and_duration(tmp_path: Path) -> None:
    sf = make_session_factory(tmp_path / "h.db")
    images = ImageRepository(sf)
    analyses = AnalysisRepository(sf)

    a = images.get_or_create("ab" * 32, "a.png", 8, 8, "png")
    b = images.get_or_create("cd" * 32, "b.png", 8, 8, "png")
    analyses.save_report("r1", a.id, _report_dict("suspicious_indication"), "h", 10)
    analyses.save_report("r2", b.id, _report_dict("no_indication"), "h", 20)
    analyses.save_report("r3", b.id, _report_dict("no_indication"), "h", 30)

    hist = HistoryService(analyses, ArtifactStore(tmp_path / "art"))
    stats = hist.stats()

    assert stats["n_analyses"] == 3
    assert stats["by_verdict"] == {"suspicious_indication": 1, "no_indication": 2}
    assert stats["avg_duration_ms"] == 20.0
    assert stats["label"] == "thống kê phiên — không phải benchmark"


def test_delete_unknown_id_returns_true_and_is_noop(tmp_path: Path) -> None:
    sf = make_session_factory(tmp_path / "h.db")
    analyses = AnalysisRepository(sf)
    store = ArtifactStore(tmp_path / "art")
    hist = HistoryService(analyses, store)

    # Hợp đồng hiện tại: delete luôn trả True (idempotent), không crash với id lạ.
    assert hist.delete("does-not-exist") is True
    assert hist.get("does-not-exist") is None
    assert not (tmp_path / "art" / "does-not-exist").exists()


def test_history_filters_cover_all_records_and_match_period_stats(tmp_path: Path) -> None:
    sf = make_session_factory(tmp_path / "h.db")
    images = ImageRepository(sf)
    analyses = AnalysisRepository(sf)
    literal = images.get_or_create("ab" * 32, "ẢNH_BIÊN%1.png", 8, 8, "png")
    similar = images.get_or_create("cd" * 32, "ẢnhXBiênY1.png", 8, 8, "png")
    flagged = _report_dict("suspicious_indication")
    analyses.save_report("old", literal.id, flagged, "h", 8)
    analyses.save_report("newest", similar.id, flagged, "h", 20)
    analyses.save_report("target", literal.id, flagged, "h", 10)
    analyses.save_report("clean", literal.id, _report_dict("no_indication"), "h", 12)
    now = datetime.now(UTC).replace(tzinfo=None)
    since = now - timedelta(days=7)
    with sf.begin() as session:
        session.execute(update(Analysis).where(Analysis.id == "old").values(
            created_at=since - timedelta(seconds=1),
        ))
        session.execute(update(Analysis).where(Analysis.id == "newest").values(
            created_at=now,
        ))

    history = HistoryService(analyses, ArtifactStore(tmp_path / "art"))
    assert [r["id"] for r in history.list(1)] == ["newest"]
    search = normalize("NFD", "ảnh_biên%")
    filtered = history.list(
        1, image_name=search, verdict="suspicious_indication", since=since,
    )
    assert [r["id"] for r in filtered] == ["target"]
    assert history.list(
        1, offset=1, image_name=search, verdict="suspicious_indication", since=since,
    ) == []
    stats = history.stats(since=since)
    assert stats["by_verdict"] == {"suspicious_indication": 2, "no_indication": 1}
    assert stats["n_analyses"] == 3
    assert stats["avg_duration_ms"] == 14.0
