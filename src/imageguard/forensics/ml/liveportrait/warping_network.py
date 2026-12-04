"""Vendored from KlingAIResearch/LivePortrait src/modules/warping_network.py (MIT)."""

import torch.nn.functional as F
from torch import nn

from .dense_motion import DenseMotionNetwork
from .lp_util import SameBlock2d


class WarpingNetwork(nn.Module):
    """Warping field estimator (W): generates a flow field from implicit
    keypoints x_s / x_d and warps the source feature volume f_s."""

    def __init__(
        self,
        num_kp,
        block_expansion,
        max_features,
        num_down_blocks,
        reshape_channel,
        estimate_occlusion_map=False,
        dense_motion_params=None,
        **kwargs,
    ):
        super().__init__()
        self.upscale = kwargs.get("upscale", 1)
        self.flag_use_occlusion_map = kwargs.get("flag_use_occlusion_map", True)
        if dense_motion_params is not None:
            self.dense_motion_network = DenseMotionNetwork(
                num_kp=num_kp,
                feature_channel=reshape_channel,
                estimate_occlusion_map=estimate_occlusion_map,
                **dense_motion_params,
            )
        else:
            self.dense_motion_network = None
        self.third = SameBlock2d(
            max_features,
            block_expansion * (2**num_down_blocks),
            kernel_size=(3, 3),
            padding=(1, 1),
            lrelu=True,
        )
        self.fourth = nn.Conv2d(
            block_expansion * (2**num_down_blocks),
            block_expansion * (2**num_down_blocks),
            kernel_size=1,
            stride=1,
        )
        self.estimate_occlusion_map = estimate_occlusion_map

    def deform_input(self, inp, deformation):
        return F.grid_sample(inp, deformation, align_corners=False)

    def forward(self, feature_3d, kp_driving, kp_source):
        if self.dense_motion_network is not None:
            dense_motion = self.dense_motion_network(
                feature=feature_3d, kp_driving=kp_driving, kp_source=kp_source
            )
            occlusion_map = dense_motion.get("occlusion_map")
            deformation = dense_motion["deformation"]
            out = self.deform_input(feature_3d, deformation)
            bs, c, d, h, w = out.shape
            out = out.view(bs, c * d, h, w)
            out = self.fourth(self.third(out))
            if self.flag_use_occlusion_map and occlusion_map is not None:
                out = out * occlusion_map
        return {"occlusion_map": occlusion_map, "deformation": deformation, "out": out}
