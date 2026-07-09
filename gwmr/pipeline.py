"""End-to-end inference: network outputs -> world-grounded motion.

Preprocessing (person detection, 2D keypoints, image features, camera
rotation) is *pluggable* so you can keep the whole stack license-clear:
  - detector: e.g. RT-DETR or YOLOX (Apache-2.0)
  - 2D pose:  e.g. a ViTPose-style model trained on permissive data
  - features: any Apache/MIT visual backbone
  - camera:   identity for a fixed camera (golf simulator), or gyro/VO

License: Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .geometry import rot6d_to_matrix, matrix_to_rot6d
from .gv_coords import (
    gravity_from_orientations,
    recover_world_orientation,
    rollout_world_translation,
)
from .model import MotionRecoveryNet
from .postprocess import refine_trajectory
from .skeleton import ForwardKinematics, Skeleton, STATIONARY_JOINTS


@dataclass
class WorldMotion:
    orient_world: torch.Tensor   # (B, T, 3, 3)
    transl_world: torch.Tensor   # (B, T, 3)
    body_pose_6d: torch.Tensor   # (B, T, J-1, 6)
    joints_world: torch.Tensor   # (B, T, J, 3)
    stationary: torch.Tensor     # (B, T, S)


class MotionRecoveryPipeline(torch.nn.Module):
    def __init__(
        self,
        net: MotionRecoveryNet | None = None,
        skeleton: Skeleton | None = None,
    ):
        super().__init__()
        self.net = net or MotionRecoveryNet()
        self.fk = ForwardKinematics(skeleton)
        sk = self.fk.skeleton
        self.stationary_idx = [sk.index(n) for n in STATIONARY_JOINTS]

    @torch.no_grad()
    def forward(
        self,
        kp2d: torch.Tensor,           # (B, T, K, 3)
        bbox: torch.Tensor,           # (B, T, 3)
        img_feat: torch.Tensor,       # (B, T, F)
        rel_cam_rot: torch.Tensor | None = None,  # (B, T, 3, 3) cam0->camt
        static_camera: bool = True,
        postprocess: bool = True,
    ) -> WorldMotion:
        B, T = kp2d.shape[:2]
        dev = kp2d.device

        if rel_cam_rot is None:
            rel_cam_rot = torch.eye(3, device=dev).expand(B, T, 3, 3).contiguous()
        rel6d = matrix_to_rot6d(rel_cam_rot)

        out = self.net(kp2d, bbox, img_feat, rel6d, use_window_mask=True)

        orient_gv = rot6d_to_matrix(out["orient_gv_6d"])
        orient_cam = rot6d_to_matrix(out["orient_cam_6d"])

        gravity_cam = gravity_from_orientations(orient_gv, orient_cam)
        orient_w = recover_world_orientation(
            orient_gv, gravity_cam, None if static_camera else rel_cam_rot
        )
        transl_w = rollout_world_translation(out["root_vel"], orient_w)

        joints_w = self.fk(orient_w, out["body_pose_6d"], transl_w)
        stationary = torch.sigmoid(out["stationary_logits"])

        if postprocess:
            transl_w = refine_trajectory(
                transl_w, joints_w, stationary, self.stationary_idx
            )
            joints_w = self.fk(orient_w, out["body_pose_6d"], transl_w)

        return WorldMotion(
            orient_world=orient_w,
            transl_world=transl_w,
            body_pose_6d=out["body_pose_6d"],
            joints_world=joints_w,
            stationary=stationary,
        )
