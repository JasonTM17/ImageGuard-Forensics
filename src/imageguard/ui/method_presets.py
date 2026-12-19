"""Analyze method presets shared by the GUI, demo samples, and tests.

Camera/AI screening must include at least one detector that is allowed to
return ``SUSPICIOUS_INDICATION`` (copy-move ``keypoint``/``block``, or
``deepfake_ml`` / ``deepfake_screen`` / ``deepfake_ensemble``). Heuristic
``deepfake`` cues and other AUX methods stay exploratory-only.

Demo deepfake PNGs use a periodic FFT grid that Block-DCT treats as
copy-move; keep that sample off ``block``.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_ANALYZE_METHODS: tuple[str, ...] = (
    "keypoint",
    "block",
    "ela",
)

CAMERA_AI_METHODS: tuple[str, ...] = (
    "keypoint",
    "block",
    "ela",
    "noise_local",
    "freq",
    "splicing",
    "splicing_trufor",
    "deepfake",
    "deepfake_physics",
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_multicam",
    "deepfake_ensemble",
    "deepfake_sbi",
    "deepfake_effort",
    "aigen_cues",
)

DEEPFAKE_SCREENING_METHODS: tuple[str, ...] = (
    "deepfake_physics",
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_effort",
    "deepfake_ensemble",
)

DEMO_DEEPFAKE_METHODS: tuple[str, ...] = (
    "ela",
    "noise_local",
    "freq",
    "deepfake",
    "deepfake_physics",
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_sbi",
    "deepfake_effort",
    "deepfake_ensemble",
)

DEMO_SPLICING_METHODS: tuple[str, ...] = (
    "keypoint",
    "block",
    "ela",
    "noise",
    "noise_local",
    "splicing",
    "splicing_trufor",
)

DEMO_COPYMOVE_METHODS: tuple[str, ...] = (
    "keypoint",
    "block",
    "ela",
)

ANALYZE_METHOD_SPECS = {
    "copy_move_keypoint": "keypoint",
    "copy_move_block": "block",
    "ela": "ela",
    "noise_inconsistency": "noise",
    "noise_local": "noise_local",
    "frequency_analysis": "freq",
    "splicing_cues": "splicing",
    "splicing_trufor": "splicing_trufor",
    "deepfake_cues": "deepfake",
    "deepfake_physics": "deepfake_physics",
    "deepfake_ml": "deepfake_ml",
    "deepfake_screen_coc": "deepfake_screen",
    "deepfake_multicam": "deepfake_multicam",
    "deepfake_ensemble": "deepfake_ensemble",
    "deepfake_sbi": "deepfake_sbi",
    "deepfake_effort": "deepfake_effort",
    "aigen_cues": "aigen_cues",
}

ALL_ANALYZE_METHODS = tuple(ANALYZE_METHOD_SPECS.values())


@dataclass(frozen=True, slots=True)
class AnalyzeDefaults:
    methods: tuple[str, ...] = DEFAULT_ANALYZE_METHODS
    corroborated: bool = False
    auto_face_methods: bool = True
