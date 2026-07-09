"""Multitask training losses.

The paper trains with supervision on every network output. The exact loss
weights are hyperparameters to be tuned on your own data (documenting our
own choices keeps the implementation independent).

License: Apache-2.0.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import rot6d_to_matrix


def rotation_geodesic_loss(pred_6d: torch.Tensor, gt_rotmat: torch.Tensor) -> torch.Tensor:
    """Geodesic distance between predicted (6D) and GT rotation matrices."""
    R = rot6d_to_matrix(pred_6d)
    rel = R @ gt_rotmat.transpose(-1, -2)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos).mean()


def compute_losses(
    pred: dict[str, torch.Tensor],
    gt: dict[str, torch.Tensor],
    weights: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Expected gt keys (shapes match pred): orient_gv, orient_cam (rotmats),
    root_vel, body_pose (rotmats), shape, cam_transl, stationary, and
    optionally joints_world for an FK position loss added by the caller."""
    w = {
        "orient_gv": 1.0,
        "orient_cam": 1.0,
        "body_pose": 1.0,
        "root_vel": 1.0,
        "shape": 0.5,
        "cam_transl": 1.0,
        "stationary": 0.1,
    }
    if weights:
        w.update(weights)

    losses = {
        "orient_gv": rotation_geodesic_loss(pred["orient_gv_6d"], gt["orient_gv"]),
        "orient_cam": rotation_geodesic_loss(pred["orient_cam_6d"], gt["orient_cam"]),
        "body_pose": rotation_geodesic_loss(pred["body_pose_6d"], gt["body_pose"]),
        "root_vel": F.l1_loss(pred["root_vel"], gt["root_vel"]),
        "shape": F.l1_loss(pred["shape"], gt["shape"]),
        "cam_transl": F.l1_loss(pred["cam_transl"], gt["cam_transl"]),
        "stationary": F.binary_cross_entropy_with_logits(
            pred["stationary_logits"], gt["stationary"]
        ),
    }
    losses["total"] = sum(w[k] * v for k, v in losses.items())
    return losses
