"""Method registry — spec string → Method instance. Dùng chung CLI + service.

``METHOD_SPECS`` map tên ngắn (vd. ``keypoint``) sang ``module:Class`` để
lazy-import — tránh load toàn bộ forensics khi chỉ chạy một method.
"""

from __future__ import annotations

import importlib

from imageguard.forensics.base import Method

METHOD_SPECS = {
    "keypoint": "imageguard.forensics.keypoint.pipeline:KeypointCopyMove",
    "block": "imageguard.forensics.block.pipeline:BlockCopyMove",
    "ela": "imageguard.forensics.auxiliary.ela:ELA",
    "noise": "imageguard.forensics.auxiliary.noise_map:NoiseMap",
    "noise_local": "imageguard.forensics.auxiliary.noise_local:NoiseLocal",
    "freq": "imageguard.forensics.auxiliary.freq_view:FreqView",
    "splicing": "imageguard.forensics.auxiliary.splicing:SplicingCues",
    "splicing_trufor": "imageguard.forensics.ml.splicing_trufor:SplicingTruFor",
    "deepfake": "imageguard.forensics.auxiliary.deepfake_cues:DeepfakeCues",
    "deepfake_ml": "imageguard.forensics.ml.deepfake_genconvit:DeepfakeGenConViT",
    "deepfake_screen": "imageguard.forensics.ml.deepfake_screen_coc:DeepfakeScreenCoC",
    "deepfake_physics": "imageguard.forensics.ml.deepfake_physics:DeepfakePhysics",
    "deepfake_multicam": "imageguard.forensics.ml.multi_camera_forensics:DeepfakeMultiCam",
    "deepfake_ensemble": "imageguard.forensics.ml.deepfake_ensemble:DeepfakeEnsemble",
    "deepfake_sbi": "imageguard.forensics.ml.deepfake_sbi:DeepfakeSBI",
    "deepfake_effort": "imageguard.forensics.ml.deepfake_effort:DeepfakeEffort",
    "aigen_cues": "imageguard.forensics.auxiliary.aigen_cues:AigenCues",
}


def load_method(spec: str) -> Method:
    """Trả instance ``Method`` theo ``spec``; ``KeyError`` nếu tên không đăng ký."""
    path = METHOD_SPECS.get(spec)
    if path is None:
        raise KeyError(f"method '{spec}' không có trong registry: {list(METHOD_SPECS)}")
    mod, cls = path.split(":")
    return getattr(importlib.import_module(mod), cls)()
