"""LivePortrait W+G engine trên PyTorch CUDA.

Vì sao torch mà không ONNX: ORT CUDA GridSample chỉ hỗ trợ 4-D, trong khi dense
motion của LivePortrait sample feature volume 5-D (1x32x16x64x64); bản
warping_spade.onnx chạy CPU mất ~11,9 s/khung (đo 04/12). torch F.grid_sample
hỗ trợ 5-D trên CUDA. Tham số đúng models.yaml chính thức (KlingAIResearch/
LivePortrait @main): W block_expansion=64 max_features=512 num_down_blocks=2
reshape_channel=32 estimate_occlusion_map=True, dense_motion block_expansion=32
max_features=1024 num_blocks=5 reshape_depth=16 compress=4; G upscale=2.
fp16 autocast như bản gốc (flag_use_half_precision=True).
"""

from pathlib import Path

import numpy as np
import torch

from .dense_motion import DenseMotionNetwork  # noqa: F401  (re-export qua __init__)
from .spade_generator import SPADEDecoder
from .warping_network import WarpingNetwork

WEIGHTS = {
    "warping": "warping_module.pth",
    "decoder": "spade_generator.pth",
}


def _load_state(path: Path) -> dict:
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    return obj


class WarpDecodeEngine:
    """WarpingNetwork + SPADEDecoder, eval, CUDA, fp16 autocast."""

    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        missing = [f for f in WEIGHTS.values() if not (Path(model_dir) / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"thiếu weights LivePortrait: {missing} trong {model_dir}"
            )
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.warping = WarpingNetwork(
            num_kp=21,
            block_expansion=64,
            max_features=512,
            num_down_blocks=2,
            reshape_channel=32,
            estimate_occlusion_map=True,
            dense_motion_params={
                "block_expansion": 32,
                "max_features": 1024,
                "num_blocks": 5,
                "reshape_depth": 16,
                "compress": 4,
            },
        )
        self.decoder = SPADEDecoder(
            upscale=2, block_expansion=64, max_features=512, num_down_blocks=2
        )
        self.warping.load_state_dict(_load_state(Path(model_dir) / WEIGHTS["warping"]))
        self.decoder.load_state_dict(_load_state(Path(model_dir) / WEIGHTS["decoder"]))
        self.warping.eval().to(self.device)
        self.decoder.eval().to(self.device)
        self._fp16 = self.device.type == "cuda"

    @torch.no_grad()
    def decode(
        self, f_s: np.ndarray, kp_source: np.ndarray, kp_driving: np.ndarray
    ) -> np.ndarray:
        """f_s (1,32,16,64,64), kp_* (1,21,3) float32 -> ảnh 512x512x3 RGB 0-255."""
        dev = self.device
        ft = torch.from_numpy(np.ascontiguousarray(f_s)).to(dev)
        ks = torch.from_numpy(np.ascontiguousarray(kp_source)).to(dev)
        kd = torch.from_numpy(np.ascontiguousarray(kp_driving)).to(dev)
        with torch.autocast(
            device_type=dev.type, dtype=torch.float16, enabled=self._fp16
        ):
            ret = self.warping(ft, kp_driving=kd, kp_source=ks)
            out = self.decoder(ret["out"])
        img = out.float().cpu().numpy()[0]  # 3x512x512, 0..1
        return np.clip(np.transpose(img, (1, 2, 0)), 0.0, 1.0) * 255.0
