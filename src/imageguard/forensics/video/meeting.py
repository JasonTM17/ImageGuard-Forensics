"""Meeting-specific checks on digital frames. Preserve original detector scores."""

from __future__ import annotations

import time
from statistics import median

import numpy as np

from imageguard.core.enums import Verdict
from imageguard.forensics.ml.face_regions import box_iou as _box_iou
from imageguard.forensics.ml.face_regions import parse_rect as _rect
from imageguard.forensics.video.scan import FrameScanResult, MethodOutcome

SUSPECT = Verdict.SUSPICIOUS_INDICATION
UNCERTAIN = Verdict.INCONCLUSIVE
_REGION_IOU = 0.5


class _VerificationCancelled(Exception):
    pass


def _raw_faces(outcome) -> list[dict]:
    summary = getattr(outcome, "evidence_summary", None)
    raw = summary.get("per_face_scores") if isinstance(summary, dict) else None
    if not isinstance(raw, list):
        return []
    return [face for face in raw if isinstance(face, dict)]


def _valid_faces(faces: list[dict]) -> list[dict]:
    return [face for face in faces if _rect(face.get("roi_rect")) is not None]


def _face_score(face: dict) -> float | None:
    value = face.get("fake_prob")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    score = float(value)
    return score if np.isfinite(score) else None


def _match_region(rect, faces: list[dict]) -> dict | None:
    """Best overlapping face in the other method; unrelated faces never match."""
    best: dict | None = None
    best_iou = 0.0
    for face in faces:
        other = _rect(face.get("roi_rect"))
        if other is None:
            continue
        iou = _box_iou(rect, other)
        if iou > best_iou:
            best, best_iou = face, iou
    return best if best_iou >= _REGION_IOU else None


def _warn(result: FrameScanResult, message: str) -> None:
    if message not in result.warnings:
        result.warnings.append(message)


def _sync_face_counts(outcome) -> None:
    faces = _raw_faces(outcome)
    count = sum(1 for face in faces if face.get("verdict") == SUSPECT.value)
    summary = getattr(outcome, "evidence_summary", None)
    if not isinstance(summary, dict):
        return
    if "suspicious_face_count" in summary:
        summary["suspicious_face_count"] = count
    if "faces_suspicious" in summary:
        summary["faces_suspicious"] = count


def _crop_padded(box, frame_shape, scale: float) -> bool:
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * scale
    return side / 2 > min(
        cx, cy, frame_shape[1] - cx, frame_shape[0] - cy
    )


def _check_views(frame, face, cfg, cancel) -> bool | None:
    """Check agreement under mirroring and a tighter square, without re-detection."""
    from imageguard.forensics.ml import deepfake_effort as effort

    scale = float(cfg.value("deepfake_effort", "crop_scale"))
    threshold = float(cfg.value("deepfake_effort", "fake_thresh"))
    box = _rect(face.get("roi_rect"))
    prob = _face_score(face)
    if box is None or prob is None:
        return None
    tight = 0.9 if abs(scale - 1.0) < 1e-6 else 1.0
    views = ((scale, True), (tight, False))
    padded = any(_crop_padded(box, frame.shape, size) for size, _flip in views)
    scores = [prob]
    for size, flip in views:
        if cancel is not None and cancel.is_set():
            raise _VerificationCancelled
        tensor = effort.preprocess(
            frame, tuple(round(v) for v in box), scale=size
        )
        if tensor is None:
            return None
        if flip:
            tensor = np.ascontiguousarray(tensor[:, :, :, ::-1])
        scores.append(round(effort.infer_fake_prob(tensor), 6))
    face["view_scores"] = scores
    face["padded"] = padded
    # Reflected pixels outside the meeting image are synthetic context.
    return not padded and median(scores) >= threshold


def _snapshot(result: FrameScanResult):
    outcomes = []
    for outcome in result.outcomes:
        summary = getattr(outcome, "evidence_summary", None)
        copied = dict(summary) if isinstance(summary, dict) else None
        if isinstance(copied, dict) and isinstance(copied.get("per_face_scores"), list):
            copied["per_face_scores"] = [
                dict(face) if isinstance(face, dict) else face
                for face in copied["per_face_scores"]
            ]
        outcomes.append((outcome, outcome.verdict, outcome.duration_ms, copied))
    return result.verdict, list(result.warnings), outcomes


def _restore(result: FrameScanResult, snapshot) -> None:
    verdict, warnings, outcomes = snapshot
    result.verdict = verdict
    result.warnings[:] = warnings
    for outcome, old_verdict, old_duration, summary in outcomes:
        outcome.verdict = old_verdict
        outcome.duration_ms = old_duration
        if isinstance(summary, dict):
            outcome.evidence_summary.clear()
            outcome.evidence_summary.update(summary)


def _verify_in_place(result, frame, cfg, cancel) -> None:
    effort = next((m for m in result.outcomes if m.spec == "deepfake_effort"), None)
    screen = next((m for m in result.outcomes if m.spec == "deepfake_screen"), None)

    if effort is not None and effort.verdict in (SUSPECT, UNCERTAIN):
        raw_faces = _raw_faces(effort)
        start = time.monotonic()
        missing_region = False
        if not raw_faces:
            if effort.verdict is SUSPECT:
                effort.verdict = UNCERTAIN
            _sync_face_counts(effort)
            _warn(result, "Effort thiếu bằng chứng vùng mặt để kiểm tra chéo.")
        else:
            for face in raw_faces:
                if cancel is not None and cancel.is_set():
                    raise _VerificationCancelled
                verdict = face.get("verdict")
                if verdict not in (UNCERTAIN.value, SUSPECT.value):
                    continue
                face.setdefault("raw_verdict", verdict)
                if _rect(face.get("roi_rect")) is None or _face_score(face) is None:
                    face["verdict"] = UNCERTAIN.value
                    missing_region = True
                    continue
                try:
                    verified = _check_views(frame, face, cfg, cancel)
                except _VerificationCancelled:
                    raise
                except Exception:  # noqa: BLE001 - keep inference failures inconclusive
                    verified = False
                    _warn(result, "Không hoàn tất kiểm tra chéo vùng mặt.")
                if verified is None:
                    face["verdict"] = UNCERTAIN.value
                    missing_region = True
                    continue
                face["verdict"] = (SUSPECT if verified else UNCERTAIN).value
            effort.duration_ms += int((time.monotonic() - start) * 1000)
            _sync_face_counts(effort)
            count = sum(1 for f in raw_faces if f.get("verdict") == SUSPECT.value)
            effort.verdict = SUSPECT if count else UNCERTAIN
            result.warnings = [
                w for w in result.warnings if not w.startswith("deepfake_effort:")
            ]
            if missing_region:
                _warn(result, "Thiếu bằng chứng vùng mặt cho một phần kết quả Effort.")
            if count:
                result.verdict = SUSPECT
                _warn(result, f"Effort nghi vấn ở {count} vùng mặt sau kiểm tra chéo.")
            elif any(f.get("raw_verdict") == SUSPECT.value for f in raw_faces):
                _warn(
                    result,
                    "Vùng mặt sát mép hoặc điểm không ổn định khi đổi cách cắt.",
                )
                if not any(
                    o is not effort and o.verdict is SUSPECT for o in result.outcomes
                ):
                    result.verdict = UNCERTAIN

    # CoC targets re-filmed screens. A native tab is a digital signal and its
    # suspicious faces need Effort agreement on the same overlapping region.
    if screen is not None and screen.verdict is SUSPECT:
        raw_screen = _raw_faces(screen)
        screen_faces: list[dict] = []
        invalid_suspect = 0
        for face in raw_screen:
            if _rect(face.get("roi_rect")) is None:
                if face.get("verdict") == SUSPECT.value:
                    face.setdefault("raw_verdict", SUSPECT.value)
                    face["verdict"] = UNCERTAIN.value
                    invalid_suspect += 1
                continue
            screen_faces.append(face)
        effort_faces = _valid_faces(_raw_faces(effort)) if effort is not None else []
        downgraded = invalid_suspect > 0
        if invalid_suspect:
            _warn(result, "Một phần bằng chứng vùng mặt của CoC không hợp lệ.")
        if not screen_faces:
            screen.verdict = UNCERTAIN
            downgraded = True
            _warn(result, "CoC nghi vấn nhưng thiếu vùng mặt để đối chiếu.")
        else:
            for face in screen_faces:
                if cancel is not None and cancel.is_set():
                    raise _VerificationCancelled
                if face.get("verdict") != SUSPECT.value:
                    continue
                rect = _rect(face.get("roi_rect"))
                face.setdefault("raw_verdict", SUSPECT.value)
                matched = _match_region(rect, effort_faces)
                if effort is None or not effort_faces:
                    face["verdict"] = UNCERTAIN.value
                    downgraded = True
                    _warn(result, "Thiếu bằng chứng vùng mặt từ Effort để đối chiếu CoC.")
                    continue
                if matched is None:
                    _warn(result, "CoC nghi vấn ở vùng không có đối chiếu tương ứng từ Effort.")
                    continue
                ev = matched.get("verdict")
                raw_ev = matched.get("raw_verdict", ev)
                padded = bool(matched.get("padded"))
                if ev == Verdict.NO_INDICATION.value:
                    face["verdict"] = UNCERTAIN.value
                    downgraded = True
                elif ev == SUSPECT.value:
                    face["corroborated_by_effort"] = True
                elif padded and raw_ev != SUSPECT.value:
                    face["verdict"] = UNCERTAIN.value
                    downgraded = True
                    _warn(
                        result,
                        "CoC nghi vấn nhưng thiếu bằng chứng ổn định từ Effort ở vùng sát mép.",
                    )
                else:
                    _warn(result, "CoC nghi vấn nhưng Effort chưa đồng thuận tại cùng vùng mặt.")
            if not any(f.get("verdict") == SUSPECT.value for f in screen_faces):
                screen.verdict = UNCERTAIN
                downgraded = True
        _sync_face_counts(screen)
        if screen.verdict is not SUSPECT:
            if (
                not any(o is not screen and o.verdict is SUSPECT for o in result.outcomes)
                and result.verdict is SUSPECT
            ):
                result.verdict = UNCERTAIN
            result.warnings = [
                w for w in result.warnings if not w.startswith("deepfake_screen:")
            ]
            if downgraded:
                _warn(result, "CoC và Effort chưa đồng thuận về vùng mặt trên ảnh số.")

    for outcome in result.outcomes:
        summary = getattr(outcome, "evidence_summary", None)
        if not isinstance(summary, dict):
            continue
        evaluated = summary.get("faces_evaluated")
        if isinstance(evaluated, int) and evaluated < result.face_count:
            missing = result.face_count - evaluated
            _warn(
                result,
                f"Thiếu bằng chứng vùng mặt từ {outcome.spec} cho {missing} khuôn mặt.",
            )
    unusable = sorted({
        o.spec for o in result.outcomes
        if o.verdict in (Verdict.ERROR, Verdict.NOT_APPLICABLE)
    })
    if unusable:
        _warn(result, "Thiếu bằng chứng từ bộ dò: " + ", ".join(unusable) + ".")
        if result.verdict is Verdict.NO_INDICATION:
            result.verdict = UNCERTAIN

    if not any(
        o.verdict not in (Verdict.ERROR, Verdict.NOT_APPLICABLE) for o in result.outcomes
    ):
        result.verdict = UNCERTAIN
        _warn(result, "Không có bộ dò trả về điểm khả dụng.")
    elif result.verdict is SUSPECT and not any(
        o.verdict is SUSPECT for o in result.outcomes
    ):
        result.verdict = UNCERTAIN


def _check_physics_size(result, cfg):
    """Avoid drawing texture conclusions on tiny meeting tiles."""
    physics = next((o for o in result.outcomes if o.spec == "deepfake_physics"), None)
    if physics is None or physics.verdict is not SUSPECT:
        return
    minimum = cfg.value("deepfake", "min_face_side")
    faces = _raw_faces(physics)
    changed = False
    for region in faces:
        rect = _rect(region.get("roi_rect"))
        if rect and min(rect[2:]) < minimum and region.get("verdict") == SUSPECT.value:
            region.setdefault("raw_verdict", SUSPECT.value)
            region["verdict"] = UNCERTAIN.value
            changed = True
    if not changed:
        return
    _sync_face_counts(physics)
    if not any(f.get("verdict") == SUSPECT.value for f in faces):
        physics.verdict = UNCERTAIN
        result.warnings = [w for w in result.warnings if not w.startswith("deepfake_physics:")]
        if not any(o.verdict is SUSPECT for o in result.outcomes):
            result.verdict = UNCERTAIN
    _warn(result, "Mặt quá nhỏ để đánh giá dấu vết vật lý. Hãy phóng to ô video.")


def verify_meeting_frame(
    result: FrameScanResult, frame: np.ndarray, cfg, cancel=None, *, peer_review=False
) -> FrameScanResult:
    """Recheck Effort in its gray zone and cross-check CoC on the same face region."""
    if not result.face_count:
        result.verdict = Verdict.NOT_APPLICABLE
        return result
    if not result.outcomes:
        return result
    if cancel is not None and cancel.is_set():
        return result
    snapshot = _snapshot(result)
    try:
        _verify_in_place(result, frame, cfg, cancel)
        if peer_review:
            _check_physics_size(result, cfg)
            if cancel is not None and cancel.is_set():
                raise _VerificationCancelled
            _review_faces(result, frame, cfg, cancel)
    except _VerificationCancelled:
        _restore(result, snapshot)
    return result


def _peer_scores(frame, box, points, cancel):
    """Both classifiers see the same detection, including in a meeting grid."""
    from imageguard.evaluation import neural_swap
    from imageguard.forensics.ml import deepfake_genconvit as gen
    from imageguard.forensics.ml import deepfake_sbi as sbi
    from imageguard.forensics.ml.multi_camera_forensics import analysis_session

    if gen.model_integrity_error() or sbi.model_integrity_error() or not neural_swap.fan68_available():
        return None
    _, landmarks = neural_swap.refine_landmarks_68(
        frame, box, points, session=analysis_session(neural_swap.FAN68_PATH)
    )
    if landmarks is None:
        return None
    tensor = sbi.preprocess(frame, sbi.face_box_from_landmarks68(landmarks))
    if tensor is None:
        return None
    blend = float(sbi.infer_fake_prob(tensor))
    if cancel is not None and cancel.is_set():
        raise _VerificationCancelled
    crop = gen.crop_face(frame, box, gen.INPUT_SIZE)
    fraction, _, _ = gen.aggregate_fake_frac(gen.infer_sigmoids(gen.preprocess_crop(crop)))
    if not (0 <= fraction <= 1 and 0 <= blend <= 1):
        return None
    return float(fraction), blend


def _visible_pair(frame, box, scale, cancel):
    """Shift a square onto real pixels. Never synthesize missing facial detail."""
    from imageguard.forensics.ml import deepfake_effort as effort

    x, y, w, h = box
    height, width = frame.shape[:2]
    side = min(round(max(w, h) * scale), height, width)
    if side < max(w, h) or min(x, y) < 0 or x + w > width or y + h > height:
        raise ValueError("Invalid face bounds")
    left = max(0, min(width - side, round(x + (w - side) / 2)))
    top = max(0, min(height - side, round(y + (h - side) / 2)))
    tensor = effort.preprocess(frame, (left, top, side, side), scale=1.0)
    if tensor is None:
        raise ValueError("Empty face")
    scores = []
    for view in (tensor, np.ascontiguousarray(tensor[:, :, :, ::-1])):
        if cancel is not None and cancel.is_set():
            raise _VerificationCancelled
        score = effort.infer_fake_prob(view)
        if not 0 <= score <= 1:
            raise ValueError("Invalid score")
        scores.append(round(float(score), 6))
    return scores


def _review_uncertain(frame, face, gen, sbi, phys, cfg, cancel):
    """Request a second look only for a disputed, localized Effort signal."""
    views = face.get("view_scores", [])
    threshold = cfg.value("deepfake_effort", "fake_thresh")
    if len(views) != 3 or max(views) < threshold:
        return False
    box = face["roi_rect"]
    scale = cfg.value("deepfake_effort", "crop_scale")
    if face.get("padded"):
        if min(views) >= threshold:
            # A consistent high score must survive both scales without padding.
            side = max(box[2:])
            if min(round(side * scale), *frame.shape[:2]) <= side:
                return False  # Both views would use the same square.
            tight = _visible_pair(frame, box, 1.0, cancel)
            wide = _visible_pair(frame, box, scale, cancel)
            face["visible_scores"] = tight + wide
            return min(tight) >= max(0.90, threshold) and min(wide) >= threshold
        if gen >= 0.5 and sbi >= 0.7 and face.get("detector_confidence", 0) >= 0.9:
            context = _visible_pair(frame, box, 1.35, cancel)
            face["visible_scores"] = context
            return min(context) >= 0.7 and median(context) >= threshold
    elif (
        phys is not None and phys.get("verdict") in (UNCERTAIN.value, SUSPECT.value)
        and sbi >= 0.7 and min(views) > cfg.value("deepfake_effort", "real_thresh")
    ):
        # Re-encode only a block-aligned neighborhood. Compression alone
        # cannot promote a face without physical and blending evidence.
        import cv2

        x, y, w, h = box
        margin = round(max(w, h) * scale)
        x0, y0 = max(0, (x - margin) // 16 * 16), max(0, (y - margin) // 16 * 16)
        patch = frame[y0:y+h+margin, x0:x+w+margin]
        ok, jpg = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            pair = _visible_pair(cv2.imdecode(jpg, 1), (x - x0, y - y0, w, h), scale, cancel)
            face["jpeg_scores"] = pair
            return min(pair) >= threshold
    return False


def _stable_face_views(frame, face, points, gen, cfg, cancel):
    """Challenge a disputed high score on real pixels, including after compression."""
    import cv2

    from imageguard.forensics.ml import deepfake_genconvit as model

    views = face.get("view_scores", [])
    threshold = max(0.78, cfg.value("deepfake_effort", "fake_thresh"))
    if len(views) != 3 or max(views) < threshold or min(views) < 0.70:
        return None
    box = face["roi_rect"]
    x, y, w, h = box
    side = max(w, h)
    if min(frame.shape[:2]) <= side:
        return None
    confidence = face.get("detector_confidence", 0)
    # Re-detect only borderline boxes. A confident second box does not
    # validate scores from an unreliable first crop.
    if not 0.85 <= confidence <= 1:
        return None
    rechecked = confidence < 0.90
    if rechecked:
        # A large face clipped by a tile can be located more reliably at
        # reduced resolution. Demand one unambiguous, confident match.
        from imageguard.forensics.ml.face_detect import detect_faces_details

        if (not face.get("padded") or min(w, h) < 256 or max(frame.shape[:2]) <= 640
                or cfg.value("deepfake_effort", "detect_max_side") <= 640):
            return None
        detections = detect_faces_details(frame, 640, max_faces=4)
        matched = [score for rect, score, _ in detections if _box_iou(rect, box) >= 0.80]
        if len(matched) != 1 or not 0.90 <= matched[0] <= 1:
            return None
    tight = _visible_pair(frame, box, 1.0, cancel)
    if min(tight) < 0.70:
        return None
    context = _visible_pair(frame, box, 1.25, cancel)
    if min(context) < 0.70 or median(context) < threshold:
        return None
    # Use a local JPEG block grid anchored to the original image.
    x0, y0 = max(0, (x - side) // 16 * 16), max(0, (y - side) // 16 * 16)
    patch = frame[y0:y+h+side, x0:x+w+side]
    ok, jpg = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    compressed = _visible_pair(cv2.imdecode(jpg, 1), (x - x0, y - y0, w, h), 1.0, cancel)
    scores = tight + context + compressed
    if min(compressed) < 0.70 or median(scores) < threshold:
        return None
    if rechecked:
        if min(tight + compressed) < threshold or median(views) < threshold:
            return None
        return {"basis": "stable_views", "check_scores": scores,
                "second_detection": round(float(matched[0]), 6)}
    if median(tight) >= threshold and median(views) >= threshold:
        return {"basis": "stable_views", "check_scores": scores}
    # A borderline tight view needs an independent classifier, on both
    # the detected rectangle and the same face normalized by landmarks.
    if gen >= cfg.value("deepfake_ml", "fake_thresh") and points is not None:
        aligned = model.fake_frac_aligned(frame, points)
        if aligned is not None and max(0.9, cfg.value("deepfake_ml", "fake_thresh")) <= aligned <= 1:
            return {"basis": "aligned_ml", "aligned": aligned, "check_scores": scores}
    return None


def _review_faces(result, frame, cfg, cancel):
    from imageguard.forensics.ml.face_detect import detect_faces_details

    methods = {m.spec: m for m in result.outcomes}
    effort = methods.get("deepfake_effort")
    faces = _valid_faces(_raw_faces(effort))
    if not faces or effort.verdict in (Verdict.ERROR, Verdict.NOT_APPLICABLE):
        return
    started = time.monotonic()
    try:
        detected = detect_faces_details(
            frame, int(cfg.value("deepfake_effort", "detect_max_side")),
            max_faces=int(cfg.value("deepfake_effort", "max_faces")), upscale_retry=True,
        )
    except Exception:  # noqa: BLE001 - optional cross-check
        _warn(result, "Không dò lại được vùng mặt để đối chiếu.")
        return
    points = {box: pts for box, _, pts in detected}
    physics = _valid_faces(_raw_faces(methods.get("deepfake_physics")))
    reviews = []
    for face in faces:
        if cancel is not None and cancel.is_set():
            raise _VerificationCancelled
        box = tuple(face["roi_rect"])
        if box not in points or _face_score(face) is None:
            continue
        try:
            landmarks = points.pop(box)
            scores = _peer_scores(frame, box, landmarks, cancel)
        except _VerificationCancelled:
            raise
        except Exception:  # noqa: BLE001 - preserve the main scan on optional model failure
            scores = None
        if scores is None:
            continue
        gen, sbi = scores
        phys = _match_region(box, physics)
        # A lone high score is insufficient. Require a second positive cue or
        # a strong blend score with two independent non-clean observations.
        strong_gen = gen >= max(0.90, cfg.value("deepfake_ml", "fake_thresh"))
        strong_sbi = sbi >= cfg.value("deepfake_sbi", "fake_thresh")
        support = (
            strong_gen and sbi >= 0.70
            or strong_sbi and (
                gen >= cfg.value("deepfake_ml", "fake_thresh")
                or (gen > cfg.value("deepfake_ml", "real_thresh") and phys is not None
                    and phys.get("verdict") in (UNCERTAIN.value, SUSPECT.value))
            )
        )
        joint_veto = (
            gen <= cfg.value("deepfake_ml", "real_thresh")
            and sbi <= cfg.value("deepfake_sbi", "real_thresh")
        )
        # Small meeting tiles are upscaled before inference. Require a
        # positive GenConViT vote instead of a gray physics tie-break.
        small = min(box[2:]) < 128
        if small:
            support = support and gen >= cfg.value("deepfake_ml", "fake_thresh")
        if not (small or support or joint_veto) and face["verdict"] == UNCERTAIN.value:
            try:
                support = _review_uncertain(frame, face, gen, sbi, phys, cfg, cancel)
            except _VerificationCancelled:
                raise
            except Exception:  # noqa: BLE001 - keep uncertain on optional inference failure
                _warn(result, "Không hoàn tất kiểm tra bổ sung trên vùng mặt.")
        views = face.get("view_scores", [])
        collapsed = (
            len(views) == 3 and views[2] <= cfg.value("deepfake_effort", "real_thresh")
            and gen < cfg.value("deepfake_ml", "fake_thresh")
            and sbi < cfg.value("deepfake_sbi", "fake_thresh")
        )
        conflict = face["verdict"] == SUSPECT.value and (joint_veto or ((small or collapsed) and not support))
        check = None
        if not (small or support) and (conflict or face["verdict"] == UNCERTAIN.value):
            try:
                check = _stable_face_views(frame, face, landmarks, gen, cfg, cancel)
            except _VerificationCancelled:
                raise
            except Exception:  # noqa: BLE001 - missing views cannot count as agreement
                _warn(result, "Không đủ góc cắt để kiểm tra lại vùng mặt.")
            support = check is not None
        if conflict and not joint_veto:
            _warn(result, "Mặt nhỏ hoặc điểm thay đổi mạnh khi cắt sát. Hãy phóng to ô video.")
        elif conflict and not support:
            _warn(result, "Effort mâu thuẫn với cả GenConViT và SBI. Cần kiểm tra thêm.")
        reviews.append((face, gen, sbi, support, check, conflict))
    if cancel is not None and cancel.is_set():
        raise _VerificationCancelled
    if len(reviews) < len(faces):
        _warn(result, "Chưa đủ điểm GenConViT và SBI cho tất cả vùng mặt.")
    if not reviews:
        return
    entries = []
    for face, gen, sbi, support, check, conflict in reviews:
        if conflict:
            face["verdict"] = UNCERTAIN.value
            screen = methods.get("deepfake_screen")
            if screen is not None:
                for region in _valid_faces(_raw_faces(screen)):
                    if (region.get("corroborated_by_effort")
                            and _match_region(region["roi_rect"], faces) is face):
                        region.pop("corroborated_by_effort")
                        region["verdict"] = UNCERTAIN.value
                        _sync_face_counts(screen)
                        if not any(f.get("verdict") == SUSPECT.value for f in _raw_faces(screen)):
                            screen.verdict = UNCERTAIN
                            result.warnings = [
                                w for w in result.warnings if not w.startswith("deepfake_screen:")
                            ]
        entries.append({
            "roi_rect": list(face["roi_rect"]), "face_index": face.get("face_index"),
            "genconvit": round(gen, 6), "sbi": round(sbi, 6),
            **(check or {}),
            "verdict": (SUSPECT if support else UNCERTAIN).value,
        })
    hit = any(item["verdict"] == SUSPECT.value for item in entries)
    result.outcomes.append(MethodOutcome(
        "meeting_consensus", SUSPECT if hit else UNCERTAIN,
        evidence_summary={"per_face_scores": entries},
        duration_ms=int((time.monotonic() - started) * 1000),
    ))
    if any(item[-1] for item in reviews):
        _sync_face_counts(effort)
        result.warnings = [w for w in result.warnings if not w.startswith("Effort nghi vấn ở")]
        if not any(f.get("verdict") == SUSPECT.value for f in faces):
            effort.verdict = UNCERTAIN
        if not any(m.verdict is SUSPECT for m in result.outcomes):
            result.verdict = UNCERTAIN
    if hit:
        result.verdict = SUSPECT
        if any(item.get("basis") == "stable_views" for item in entries):
            _warn(result, "Điểm Effort vẫn cao sau đổi vùng cắt và nén lại. Cần xác minh thêm.")
        else:
            _warn(result, "Có dấu hiệu sau khi đối chiếu các bộ dò trên cùng vùng mặt.")
