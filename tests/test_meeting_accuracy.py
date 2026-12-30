"""Region-level Meeting evidence and cross-method checks on synthetic frames."""

from __future__ import annotations

import numpy as np

from imageguard.core.config import load_thresholds
from imageguard.core.enums import Verdict
from imageguard.forensics.ml import deepfake_effort
from imageguard.forensics.video import FrameScanResult, MethodOutcome
from imageguard.forensics.video.meeting import verify_meeting_frame
from imageguard.ui.widgets.video_deepfake_dialog import _select_suspicious_boxes

HIT = Verdict.SUSPICIOUS_INDICATION
GRAY = Verdict.INCONCLUSIVE
OK = Verdict.NO_INDICATION
LEFT = (60, 40, 60, 70)
LEFT_SHIFTED = (64, 42, 60, 70)
RIGHT = (200, 40, 60, 70)
BORDER = (10, 40, 80, 90)


def _result(verdict=HIT, boxes=(LEFT,), face_count=None) -> FrameScanResult:
    return FrameScanResult(
        frame_index=1,
        timestamp_s=1.0,
        frame_sha256="a" * 64,
        width=320,
        height=180,
        face_count=len(boxes) if face_count is None else face_count,
        face_boxes=list(boxes),
        verdict=verdict,
    )


def _face(rect, prob, verdict, **extra):
    return {"face_index": 0, "roi_rect": list(rect), "fake_prob": prob,
            "verdict": verdict.value, **extra}


def _outcome(spec, verdict, faces=None, **extra):
    evidence = {"per_face_scores": faces} if faces is not None else {}
    return MethodOutcome(spec, verdict, evidence_summary={**evidence, **extra})


def _no_views(monkeypatch, *scores):
    monkeypatch.setattr(
        deepfake_effort, "preprocess",
        lambda _frame, _rect, *, scale: np.zeros((1, 3, 224, 224), np.float32),
    )
    iterator = iter(scores)
    monkeypatch.setattr(deepfake_effort, "infer_fake_prob", lambda _tensor: next(iterator))


def _probe_peer(monkeypatch, box, scores, peers, *, physics=None, cancel=None):
    from imageguard.forensics.ml import face_detect
    from imageguard.forensics.video import meeting

    _no_views(monkeypatch, *scores[1:])
    monkeypatch.setattr(face_detect, "detect_faces_details", lambda *a, **k: [(box, 0.95, None)])
    monkeypatch.setattr(meeting, "_peer_scores", lambda *a: peers)
    raw = HIT if scores[0] >= 0.78 else GRAY
    r = _result(raw, boxes=(box,))
    r.width, r.height = 640, 360
    face = _face(box, scores[0], raw, detector_confidence=0.95)
    r.outcomes = [_outcome("deepfake_effort", raw, [face])]
    if physics is not None:
        r.outcomes.append(_outcome("deepfake_physics", GRAY, [_face(physics, 0.54, GRAY)]))
    return verify_meeting_frame(r, np.zeros((360, 640, 3), np.uint8), load_thresholds(),
                                cancel, peer_review=True)


def test_consistent_visible_face_after_recompression_can_resolve_disagreement(monkeypatch):
    box = (180, 90, 152, 180)
    views = [0.89, 0.86, 0.84, 0.84, 0.83, 0.88, 0.81, 0.82, 0.79]
    result = _probe_peer(monkeypatch, box, views, (0.05, 0.15))
    assert _select_suspicious_boxes(result) == [box]
    assert result.outcomes[0].verdict is GRAY
    item = result.outcomes[-1].evidence_summary["per_face_scores"][0]
    assert item["basis"] == "stable_views"
    assert item["genconvit"] == 0.05 and len(item["check_scores"]) == 6
    assert _probe_peer(monkeypatch, box, views[:-1] + [0.35], (0.05, 0.15)).verdict is GRAY
    assert _probe_peer(monkeypatch, box, views[:-1], (0.05, 0.15)).verdict is GRAY


def test_large_edge_face_can_use_second_scale_only_with_matching_geometry(monkeypatch):
    from imageguard.forensics.ml import face_detect
    from imageguard.forensics.video import meeting

    frame = np.zeros((720, 1280, 3), np.uint8)
    box = (232, 169, 389, 548)
    face = _face(box, 0.81, GRAY, detector_confidence=0.87,
                 padded=True, view_scores=[0.81, 0.88, 0.88])
    other = (805, 260, 280, 360)

    def check(det):
        _no_views(monkeypatch, 0.88, 0.95, 0.87, 0.89, 0.89, 0.95)
        monkeypatch.setattr(face_detect, "detect_faces_details", lambda *a, **k: det)
        return meeting._stable_face_views(frame, face, None, 0.16, load_thresholds(), None)

    assert check([(other, 0.99, None)]) is None
    assert check([(box, 0.85, None)]) is None
    assert check([(box, 0.93, None), (box, 0.95, None)]) is None
    assert check([((239, 174, 370, 515), 0.94, None)])["basis"] == "stable_views"
    face["detector_confidence"] = 0.81
    assert check([(box, 0.99, None)]) is None


def test_tight_crop_collapse_needs_more_evidence(monkeypatch):
    box = (180, 90, 152, 180)
    views = [0.85, 0.80, 0.37]
    assert _probe_peer(monkeypatch, box, views, (0.06, 0.58)).verdict is GRAY
    assert _probe_peer(monkeypatch, box, views, (0.98, 0.99)).verdict is HIT


def test_border_recheck_needs_consistent_real_pixels_and_no_joint_veto(monkeypatch):
    box = (30, 160, 158, 200)
    scores = [0.94, 0.93, 0.96, 0.95, 0.96, 0.93, 0.94]
    hit = _probe_peer(monkeypatch, box, scores, (0.48, 0.51))
    assert _select_suspicious_boxes(hit) == [box]
    assert hit.outcomes[0].verdict is GRAY
    assert _probe_peer(monkeypatch, box, scores, (0.08, 0.07)).verdict is GRAY
    scores[4] = 0.6
    assert _probe_peer(monkeypatch, box, scores, (0.48, 0.51)).verdict is GRAY


def test_tiny_physics_only_region_needs_more_pixels_without_hiding_another_face():
    big = (130, 20, 120, 140)
    frame = np.zeros((180, 320, 3), np.uint8)
    for other in (OK, HIT):
        r = _result(boxes=(LEFT, big))
        tiny = _face(LEFT, 0.89, HIT)
        r.outcomes = [_outcome("deepfake_physics", HIT, [tiny, _face(big, 0.9, other)])]
        verify_meeting_frame(r, frame, load_thresholds(), peer_review=True)
        assert tiny["verdict"] == GRAY.value and tiny["raw_verdict"] == HIT.value
        assert r.verdict is (HIT if other is HIT else GRAY)
        assert _select_suspicious_boxes(r) == ([big] if other is HIT else None)


def test_clamped_edge_cannot_count_one_square_as_two_scales(monkeypatch):
    result = _probe_peer(monkeypatch, (160, 0, 250, 360), [0.95] * 7, (0.48, 0.51))
    assert result.verdict is GRAY
    assert not _select_suspicious_boxes(result)


def test_border_context_needs_peers_and_two_visible_views(monkeypatch):
    box = (100, 0, 180, 210)
    views = [0.65, 0.87, 0.65, 0.76, 0.88]
    assert _probe_peer(monkeypatch, box, views, (0.6, 0.8)).verdict is HIT
    assert _probe_peer(monkeypatch, box, views, (0.2, 0.8)).verdict is GRAY
    assert _probe_peer(monkeypatch, box, views[:-1], (0.6, 0.8)).verdict is GRAY


def test_recompression_requires_matching_physics_and_prior_evidence(monkeypatch):
    box = (180, 90, 152, 180)
    views = [0.66, 0.85, 0.63, 0.84, 0.83]
    assert _probe_peer(monkeypatch, box, views, (0.4, 0.8), physics=box).verdict is HIT
    assert _probe_peer(monkeypatch, box, views, (0.4, 0.8), physics=LEFT).verdict is GRAY
    assert _probe_peer(monkeypatch, box, views, (0.4, 0.5), physics=box).verdict is GRAY
    views[-1] = 0.5
    assert _probe_peer(monkeypatch, box, views, (0.4, 0.8), physics=box).verdict is GRAY


def test_small_face_requires_peer_confirmation_even_with_physics(monkeypatch):
    views = [0.9, 0.93, 0.95]
    result = _probe_peer(monkeypatch, LEFT, views, (0.6, 0.99), physics=LEFT)
    assert result.verdict is GRAY and not _select_suspicious_boxes(result)
    assert _probe_peer(monkeypatch, LEFT, views, (0.96, 0.99), physics=LEFT).verdict is HIT


def test_peer_review_recovers_one_face_and_removes_a_conflicting_alert(monkeypatch):
    from imageguard.forensics.ml import face_detect
    from imageguard.forensics.video import meeting

    _no_views(monkeypatch, 0.95, 0.98)
    monkeypatch.setattr(
        face_detect, "detect_faces_details",
        lambda *a, **k: [(RIGHT, 0.9, None), (LEFT, 0.9, None)],
    )
    scores = {LEFT: (0.05, 0.07), RIGHT: (0.98, 0.79)}
    monkeypatch.setattr(meeting, "_peer_scores", lambda _, box, *a: scores[box])
    result = _result(boxes=(LEFT, RIGHT))
    faces = [_face(LEFT, 0.95, HIT), _face(RIGHT, 0.15, OK)]
    result.outcomes = [_outcome("deepfake_effort", HIT, faces)]
    verify_meeting_frame(result, np.zeros((180, 320, 3), np.uint8), load_thresholds(),
                         peer_review=True)
    assert _select_suspicious_boxes(result) == [RIGHT]
    assert faces[0]["raw_verdict"] == HIT.value and faces[0]["verdict"] == GRAY.value
    assert result.outcomes[0].verdict is GRAY
    assert result.outcomes[1].evidence_summary["per_face_scores"][1]["genconvit"] == 0.98


def test_disputed_effort_retracts_only_dependent_coc_region(monkeypatch):
    from imageguard.forensics.ml import face_detect
    from imageguard.forensics.video import meeting
    from imageguard.ui.widgets.meeting_guard_dialog import _scores_from_record

    _no_views(monkeypatch, 0.9, 0.9, 0.9, 0.9)
    monkeypatch.setattr(
        face_detect, "detect_faces_details",
        lambda *a, **k: [(LEFT, 0.9, None), (RIGHT, 0.9, None)],
    )
    monkeypatch.setattr(
        meeting, "_peer_scores", lambda _, box, *a: (0.1, 0.08) if box == RIGHT else None
    )
    result = _result(boxes=(LEFT, RIGHT))
    faces = [_face(LEFT, 0.9, HIT), _face(RIGHT, 0.9, HIT, face_index=1)]
    screen = [_face(LEFT_SHIFTED, 0.8, HIT), _face(RIGHT, 0.88, HIT)]
    result.outcomes = [
        _outcome("deepfake_effort", HIT, faces),
        _outcome("deepfake_screen", HIT, screen, faces_suspicious=2),
    ]
    verify_meeting_frame(result, np.zeros((180, 320, 3), np.uint8), load_thresholds(),
                         peer_review=True)
    assert _select_suspicious_boxes(result) == [LEFT]
    assert not screen[1].get("corroborated_by_effort")
    assert screen[0]["corroborated_by_effort"] and screen[1]["verdict"] == GRAY.value
    assert result.outcomes[1].evidence_summary["faces_suspicious"] == 1
    entry = {"spec": "meeting_consensus", **result.outcomes[-1].evidence_summary}
    assert "Mặt 2" in _scores_from_record({"methods": [entry]})


def test_peer_review_cannot_combine_high_scores_across_people(monkeypatch):
    from imageguard.forensics.ml import face_detect
    from imageguard.forensics.video import meeting

    monkeypatch.setattr(
        face_detect, "detect_faces_details",
        lambda *a, **k: [(RIGHT, 0.9, None), (LEFT, 0.9, None)],
    )
    scores = {LEFT: (0.99, 0.04), RIGHT: (0.05, 0.99)}
    monkeypatch.setattr(meeting, "_peer_scores", lambda _, box, *a: scores[box])
    result = _result(OK, boxes=(LEFT, RIGHT))
    faces = [_face(LEFT, 0.1, OK), _face(RIGHT, 0.12, OK)]
    result.outcomes = [_outcome("deepfake_effort", OK, faces)]
    verify_meeting_frame(result, np.zeros((180, 320, 3), np.uint8), load_thresholds(),
                         peer_review=True)
    assert result.verdict is not HIT
    assert not _select_suspicious_boxes(result)


def test_no_face_stays_not_applicable_in_denominator():
    r = _result(boxes=(), face_count=0)
    r.outcomes = [_outcome("deepfake_effort", HIT, [_face(LEFT, 0.9, HIT)])]
    assert verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds()).verdict is Verdict.NOT_APPLICABLE
    r2 = _result(boxes=(), face_count=0)
    assert verify_meeting_frame(r2, np.zeros((180, 320, 3), np.uint8), load_thresholds()).verdict is Verdict.NOT_APPLICABLE


def test_region_matching_uses_overlap_not_face_index():
    r = _result()
    r.outcomes = [
        _outcome("deepfake_effort", OK, [_face(LEFT, 0.1, OK)]),
        _outcome("deepfake_screen", HIT, [_face(LEFT_SHIFTED, 0.9, HIT)], faces_suspicious=1),
    ]
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    assert r.verdict is GRAY
    screen = r.outcomes[1]
    assert screen.verdict is GRAY
    assert screen.evidence_summary["per_face_scores"][0]["verdict"] == GRAY.value
    assert screen.evidence_summary["per_face_scores"][0]["raw_verdict"] == HIT.value
    assert screen.evidence_summary["faces_suspicious"] == 0
    assert any("chưa đồng thuận" in w for w in r.warnings)


def test_clean_effort_face_never_downgrades_a_different_face():
    r = _result(boxes=(LEFT, RIGHT))
    r.outcomes = [
        _outcome("deepfake_effort", OK, [_face(LEFT, 0.1, OK)]),
        _outcome("deepfake_screen", HIT, [_face(RIGHT, 0.9, HIT)]),
    ]
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    assert r.verdict is HIT
    screen = r.outcomes[1]
    assert screen.verdict is HIT
    assert screen.evidence_summary["per_face_scores"][0]["verdict"] == HIT.value
    assert _select_suspicious_boxes(r) == [RIGHT]
    assert any("không có đối chiếu" in w for w in r.warnings)


def test_coc_needs_same_region_effort_and_corroboration_sets_flag(monkeypatch):
    r = _result(boxes=(LEFT, RIGHT))
    r.outcomes = [
        _outcome("deepfake_effort", HIT, [_face(LEFT, 0.92, HIT)], suspicious_face_count=1),
        _outcome("deepfake_screen", HIT, [
            _face(LEFT_SHIFTED, 0.95, HIT, face_index=0),
            {**_face(RIGHT, 0.9, HIT), "face_index": 1},
        ], faces_suspicious=2),
    ]
    _no_views(monkeypatch, 0.9, 0.9)
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    assert r.verdict is HIT
    screen_faces = r.outcomes[1].evidence_summary["per_face_scores"]
    assert screen_faces[0]["verdict"] == HIT.value
    assert screen_faces[0]["corroborated_by_effort"] is True
    assert screen_faces[1]["verdict"] == HIT.value
    assert r.outcomes[1].evidence_summary["faces_suspicious"] == 2


def test_border_padded_effort_alone_cannot_corroborate_coc(monkeypatch):
    r = _result(boxes=(BORDER,))
    r.outcomes = [
        _outcome("deepfake_effort", GRAY, [_face(BORDER, 0.77, GRAY)]),
        _outcome("deepfake_screen", HIT, [_face(BORDER, 0.98, HIT)]),
    ]
    _no_views(monkeypatch, 0.80, 0.80)
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    effort, screen = r.outcomes
    face = effort.evidence_summary["per_face_scores"][0]
    assert face["padded"] is True and face["raw_verdict"] == GRAY.value
    assert face["verdict"] == GRAY.value
    assert screen.verdict is GRAY
    assert r.verdict is GRAY
    assert any("vùng sát mép" in w for w in r.warnings)


def test_border_padded_effort_raw_suspicion_keeps_coc_support(monkeypatch):
    r = _result(boxes=(BORDER,))
    r.outcomes = [
        _outcome("deepfake_effort", HIT, [_face(BORDER, 0.91, HIT)]),
        _outcome("deepfake_screen", HIT, [_face(BORDER, 0.82, HIT)]),
    ]
    _no_views(monkeypatch, 0.90, 0.90)
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    effort, screen = r.outcomes
    face = effort.evidence_summary["per_face_scores"][0]
    assert face["padded"] is True
    assert face["raw_verdict"] == HIT.value
    assert face["verdict"] == GRAY.value
    assert screen.verdict is HIT
    assert r.verdict is HIT


def test_effort_view_check_preserves_raw_verdict_and_views(monkeypatch):
    r = _result()
    r.outcomes = [_outcome("deepfake_effort", HIT, [_face(LEFT, 0.90, HIT)],
                           suspicious_face_count=1)]
    _no_views(monkeypatch, 0.60, 0.65)
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    effort = r.outcomes[0]
    face = effort.evidence_summary["per_face_scores"][0]
    assert face["raw_verdict"] == HIT.value
    assert face["verdict"] == GRAY.value
    assert face["padded"] is False
    assert face["view_scores"] == [0.90, 0.60, 0.65]
    assert effort.evidence_summary["suspicious_face_count"] == 0
    assert effort.verdict is GRAY and r.verdict is GRAY


def test_effort_view_check_cancellation_leaves_result_untouched(monkeypatch):
    import threading

    calls = []
    cancel = threading.Event()
    r = _result()
    r.outcomes = [_outcome("deepfake_effort", HIT, [_face(LEFT, 0.90, HIT)],
                           suspicious_face_count=1)]
    r.warnings = ["deepfake_effort: raw warning"]
    monkeypatch.setattr(
        deepfake_effort, "preprocess",
        lambda *_a, **_k: calls.append(1) or np.zeros((1, 3, 224, 224), np.float32),
    )

    def infer(_tensor):
        cancel.set()
        return 0.90

    monkeypatch.setattr(deepfake_effort, "infer_fake_prob", infer)
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds(), cancel)
    face = r.outcomes[0].evidence_summary["per_face_scores"][0]
    assert calls == [1]
    assert face["verdict"] == HIT.value
    assert "raw_verdict" not in face and "view_scores" not in face
    assert r.outcomes[0].verdict is HIT
    assert r.outcomes[0].duration_ms == 0
    assert r.verdict is HIT
    assert r.warnings == ["deepfake_effort: raw warning"]

    cancel.clear()
    cancel.set()
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds(), cancel)
    assert calls == [1]


def test_missing_coverage_and_unusable_methods_warn():
    frame = np.zeros((180, 320, 3), np.uint8)
    cfg = load_thresholds()
    r = _result(verdict=OK)
    r.outcomes = [
        _outcome("deepfake_effort", OK, [_face(LEFT, 0.1, OK)], faces_evaluated=1),
        _outcome("deepfake_physics", Verdict.ERROR),
    ]
    assert verify_meeting_frame(r, frame, cfg).verdict is GRAY
    assert any("Thiếu bằng chứng từ bộ dò: deepfake_physics" in w for w in r.warnings)
    assert not any("khuôn mặt" in w for w in r.warnings)

    r2 = _result(boxes=(LEFT, RIGHT))
    r2.outcomes = [
        _outcome("deepfake_effort", OK, [_face(LEFT, 0.1, OK)], faces_evaluated=1),
    ]
    verify_meeting_frame(r2, frame, cfg)
    assert any("Thiếu bằng chứng vùng mặt từ deepfake_effort cho 1 khuôn mặt" in w
               for w in r2.warnings)


def test_crop_scale_one_uses_distinct_tight_view(monkeypatch):
    from imageguard.core.config import clone_with_overrides

    cfg = clone_with_overrides(load_thresholds(), {"deepfake_effort": {"crop_scale": 1.0}})
    scales = []
    monkeypatch.setattr(
        deepfake_effort, "preprocess",
        lambda _frame, _rect, *, scale: scales.append(scale) or np.zeros((1, 3, 224, 224), np.float32),
    )
    scores = iter([0.5, 0.5])
    monkeypatch.setattr(deepfake_effort, "infer_fake_prob", lambda _t: next(scores))
    r = _result()
    r.outcomes = [_outcome("deepfake_effort", HIT, [_face(LEFT, 0.90, HIT)])]
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), cfg)
    face = r.outcomes[0].evidence_summary["per_face_scores"][0]
    assert scales == [1.0, 0.9]
    assert face["view_scores"] == [0.90, 0.5, 0.5]
    assert face["verdict"] == GRAY.value


def test_overlay_empty_regions_on_suspicious_frame_does_not_mark_faces_clean():
    from imageguard.ui.widgets.video_deepfake_dialog import _draw_frame_overlay

    frame = np.zeros((160, 240, 3), np.uint8)
    out = _draw_frame_overlay(frame, [LEFT], suspicious=True, suspicious_boxes=[])
    assert np.array_equal(out, frame)
    tinted = _draw_frame_overlay(frame, [LEFT], suspicious=True)
    assert not np.array_equal(tinted, frame)


def test_missing_region_evidence_warns_and_stays_conservative():
    frame = np.zeros((180, 320, 3), np.uint8)
    cfg = load_thresholds()

    effort_only = _result()
    effort_only.outcomes = [_outcome("deepfake_effort", HIT)]
    verify_meeting_frame(effort_only, frame, cfg)
    assert effort_only.outcomes[0].verdict is GRAY
    assert effort_only.verdict is GRAY
    assert any("thiếu bằng chứng vùng mặt" in w for w in effort_only.warnings)

    screen_empty = _result()
    screen_empty.outcomes = [
        _outcome("deepfake_effort", OK, [_face(LEFT, 0.1, OK)]),
        _outcome("deepfake_screen", HIT),
    ]
    verify_meeting_frame(screen_empty, frame, cfg)
    assert screen_empty.outcomes[1].verdict is GRAY
    assert screen_empty.verdict is GRAY
    assert any("thiếu vùng mặt" in w for w in screen_empty.warnings)

    screen_alone = _result()
    screen_alone.outcomes = [_outcome("deepfake_screen", HIT, [_face(LEFT, 0.9, HIT)])]
    verify_meeting_frame(screen_alone, frame, cfg)
    assert screen_alone.outcomes[0].verdict is GRAY
    assert screen_alone.verdict is GRAY
    assert any("Thiếu bằng chứng vùng mặt từ Effort" in w for w in screen_alone.warnings)

    invalid_face = _result()
    invalid_face.outcomes = [
        _outcome("deepfake_effort", GRAY, [{"face_index": 0, "roi_rect": [1, 2], "verdict": GRAY.value}]),
    ]
    verify_meeting_frame(invalid_face, frame, cfg)
    face = invalid_face.outcomes[0].evidence_summary["per_face_scores"][0]
    assert face["verdict"] == GRAY.value
    assert invalid_face.outcomes[0].verdict is GRAY
    assert any("Thiếu bằng chứng vùng mặt" in w for w in invalid_face.warnings)


def test_coc_with_unagreed_non_border_effort_keeps_suspicion_with_warning(monkeypatch):
    r = _result()
    r.outcomes = [
        _outcome("deepfake_effort", GRAY, [_face(LEFT, 0.70, GRAY)]),
        _outcome(
            "deepfake_screen", HIT, [_face(LEFT, 0.95, HIT)], faces_suspicious=1
        ),
    ]
    _no_views(monkeypatch, 0.50, 0.50)
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    effort, screen = r.outcomes
    assert effort.evidence_summary["per_face_scores"][0]["verdict"] == GRAY.value
    assert screen.verdict is HIT
    assert screen.evidence_summary["per_face_scores"][0]["verdict"] == HIT.value
    assert r.verdict is HIT
    assert any("chưa đồng thuận" in w for w in r.warnings)


def test_invalid_coc_face_is_downgraded_and_not_counted():
    r = _result(boxes=(LEFT, RIGHT))
    r.outcomes = [
        _outcome("deepfake_effort", OK, [_face(LEFT, 0.1, OK)]),
        _outcome(
            "deepfake_screen",
            HIT,
            [
                _face(LEFT, 0.9, HIT, face_index=0),
                {"face_index": 1, "roi_rect": [1, 2], "verdict": HIT.value},
            ],
            faces_suspicious=2,
        ),
    ]
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    screen = r.outcomes[1]
    faces = screen.evidence_summary["per_face_scores"]
    assert faces[0]["verdict"] == GRAY.value
    assert faces[1]["verdict"] == GRAY.value
    assert faces[1]["raw_verdict"] == HIT.value
    assert screen.evidence_summary["faces_suspicious"] == 0
    assert screen.verdict is GRAY and r.verdict is GRAY
    assert any("không hợp lệ" in w for w in r.warnings)


def test_effort_crop_failure_counts_as_missing_region_evidence(monkeypatch):
    monkeypatch.setattr(deepfake_effort, "preprocess", lambda *_a, **_k: None)
    r = _result()
    r.outcomes = [
        _outcome(
            "deepfake_effort", HIT, [_face(LEFT, 0.9, HIT)], suspicious_face_count=1
        )
    ]
    verify_meeting_frame(r, np.zeros((180, 320, 3), np.uint8), load_thresholds())
    face = r.outcomes[0].evidence_summary["per_face_scores"][0]
    assert face["verdict"] == GRAY.value
    assert "view_scores" not in face
    assert r.outcomes[0].verdict is GRAY and r.verdict is GRAY
    assert any("Thiếu bằng chứng vùng mặt cho một phần" in w for w in r.warnings)


def test_suspicious_boxes_dedup_same_face_but_keep_distinct_regions():
    r = _result(boxes=(LEFT, RIGHT))
    r.outcomes = [
        _outcome("deepfake_effort", HIT, [_face(LEFT, 0.92, HIT)]),
        _outcome("deepfake_screen", HIT, [
            _face(LEFT_SHIFTED, 0.95, HIT),
            {**_face(RIGHT, 0.90, HIT), "face_index": 1},
        ]),
    ]
    boxes = _select_suspicious_boxes(r)
    assert boxes == [LEFT, RIGHT]
    assert len(boxes) == 2

    missing = _result(boxes=(LEFT, RIGHT))
    missing.outcomes = [
        _outcome("deepfake_effort", HIT, [_face(LEFT, 0.92, HIT)]),
        _outcome("deepfake_screen", HIT),
    ]
    assert _select_suspicious_boxes(missing) is None


def test_per_face_scores_display_supports_physics_and_ml_keys():
    from imageguard.ui.widgets.verdict_panel import _format_per_face_scores

    lines = _format_per_face_scores([
        {"face_index": 0, "roi_rect": [1, 2, 3, 4], "score": 0.55, "verdict": GRAY.value},
        {"face_index": 1, "roi_rect": [5, 6, 7, 8], "fake_frac": 0.95, "verdict": HIT.value},
    ])
    assert "0.550" in lines[0] and "0.950" in lines[1]


def test_outcome_from_result_carries_face_counts():
    from imageguard.core.enums import MethodName
    from imageguard.core.models import AlgorithmResult
    from imageguard.forensics.video.scan import _outcome_from_result

    res = AlgorithmResult(
        method=MethodName.DEEPFAKE_SCREEN_COC,
        verdict=HIT,
        score=0.9,
        score_definition="coc",
        evidence={
            "faces_evaluated": 2,
            "faces_suspicious": 1,
            "face_detected": True,
            "ignored": "x",
        },
    )
    out = _outcome_from_result("deepfake_screen", res)
    assert out.evidence_summary == {
        "faces_evaluated": 2,
        "faces_suspicious": 1,
        "face_detected": True,
    }


def test_physics_per_face_keeps_original_detection_indices(monkeypatch):
    from imageguard.core.enums import MethodName
    from imageguard.core.models import ImageDocument
    from imageguard.forensics.ml import deepfake_physics as phys

    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    doc = ImageDocument(
        array=frame,
        width=320,
        height=240,
        channels=3,
        image_format="png",
        sha256="a" * 64,
        file_bytes=int(frame.nbytes),
        file_name="multi.png",
        exif={},
        capture_layout="single",
        capture_split_x=None,
    )
    faces = [
        ((10, 10, 80, 80), 0.99, np.zeros((5, 2))),
        ((110, 10, 10, 10), 0.99, np.zeros((5, 2))),
        ((220, 10, 80, 80), 0.99, np.zeros((5, 2))),
    ]
    monkeypatch.setattr(phys, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(phys, "detect_faces_details", lambda *_a, **_k: faces)
    monkeypatch.setattr(phys, "_merge_face_overlays", lambda *_a, **_k: (None, None))

    def face_result(_bgr, bbox, _pts5, _cfg):
        if bbox[2] < 20:
            return None
        return {
            "score": 0.05,
            "verdict": OK,
            "face_bbox": bbox,
            "roi_bounds": (0, 0, 320, 240),
            "bisenet_used": False,
            "cfa_kv_in": 0.5,
            "cfa_kv_out": 0.6,
            "cfa_kv_gap": 0.1,
            "cd_in": 1.2,
            "cd_out": 1.0,
            "cd_srm_ratio": 1.2,
            "bag8_gap": 0.01,
            "xray_seam_gap": 0.01,
            "dwt_hh_deficit": 0.01,
            "dct8_zero_deficit": 0.01,
            "fft_slope_delta": 0.5,
            "chroma_grid_gap": 0.01,
            "chroma_420_detected": False,
            "chroma_420_ratio": 1.0,
            "cfa_untrusted": False,
            "sensor_intact": True,
            "s_cfa": 0.0,
            "s_cd": 0.0,
            "s_fft": 0.0,
            "s_grid": 0.0,
            "s_bag": 0.0,
            "s_xray": 0.0,
            "s_dwt": 0.0,
            "s_dct": 0.0,
        }

    monkeypatch.setattr(phys, "analyze_face_physics_native", face_result)
    result = phys.DeepfakePhysics().analyze(doc, load_thresholds())
    entries = result.evidence["per_face_scores"]
    assert result.method is MethodName.DEEPFAKE_PHYSICS
    assert result.evidence["faces_evaluated"] == 2
    assert [entry["face_index"] for entry in entries] == [0, 2]
    assert [entry["roi_rect"] for entry in entries] == [[10, 10, 80, 80], [220, 10, 80, 80]]
