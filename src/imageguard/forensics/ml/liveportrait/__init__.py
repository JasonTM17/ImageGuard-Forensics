"""LivePortrait torch modules — vendored from KlingAIResearch/LivePortrait (MIT),
src/modules/{util,dense_motion,warping_network,spade_generator}.py at main
(commit fetched 2026-12-04). Only classes needed by warping_module +
spade_generator are kept, verbatim. Reason for vendoring: ONNX Runtime CUDA
GridSample supports 4-D only; LivePortrait's dense motion warps a 5-D feature
volume (1x32x16x64x64), so the fused warping_spade.onnx falls back to CPU
(~11.9 s/frame measured). PyTorch F.grid_sample handles 5-D on CUDA natively.
"""

from .dense_motion import DenseMotionNetwork
from .spade_generator import SPADEDecoder
from .warping_network import WarpingNetwork

__all__ = ["DenseMotionNetwork", "SPADEDecoder", "WarpingNetwork"]
