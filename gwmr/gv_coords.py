"""Gravity-View (GV) coordinate system and global trajectory recovery.

Implemented from the method description in:
  Shen et al., "World-Grounded Human Motion Recovery via Gravity-View
  Coordinates", SIGGRAPH Asia 2024 (arXiv:2409.06662), Sec. 3.1.

Definitions used (all vectors expressed in the *camera* frame of frame t):
  y_gv = g                      (gravity direction)
  x_gv = normalize(y_gv x view),  view = [0, 0, 1]^T
  z_gv = x_gv x y_gv            (right-hand rule)
  R_c2gv = [x_gv, y_gv, z_gv]^T   (rows are the GV basis)
  Gamma_gv = R_c2gv @ Gamma_c

The world frame W is fixed to GV_0 (the GV frame of the first video frame).
Because every GV_t shares the gravity axis, the relative rotation between
GV_0 and GV_t is a pure yaw about gravity; we extract exactly that component.

License: Apache-2.0. Independent implementation; no original authors' code
was consulted.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import yaw_about_axis


def build_gv_rotation(gravity_cam: torch.Tensor) -> torch.Tensor:
    """Build R_c2gv from the gravity direction expressed in the camera frame.

    Args:
        gravity_cam: (..., 3) unit gravity direction in camera coordinates
            (pointing "down", i.e. the direction masses accelerate).
    Returns:
        (..., 3, 3) rotation that maps camera-frame vectors into GV frame.
    """
    y = F.normalize(gravity_cam, dim=-1)
    view = torch.zeros_like(y)
    view[..., 2] = 1.0
    x = F.normalize(torch.cross(y, view, dim=-1), dim=-1)
    z = torch.cross(x, y, dim=-1)
    # rows = basis vectors -> maps camera coords to GV coords
    return torch.stack([x, y, z], dim=-2)


def propagate_gravity(
    gravity_cam0: torch.Tensor, rel_cam_rot: torch.Tensor
) -> torch.Tensor:
    """Propagate the frame-0 gravity direction through camera rotations.

    Args:
        gravity_cam0: (B, 3) gravity in the first camera frame.
        rel_cam_rot: (B, T, 3, 3) rotation of camera frame t relative to
            frame 0 (i.e. maps frame-0 camera coords to frame-t camera
            coords). Identity for a static camera. Comes from a gyroscope or
            visual odometry.
    Returns:
        (B, T, 3) gravity direction in every camera frame.
    """
    return torch.einsum("btij,bj->bti", rel_cam_rot, gravity_cam0)


def gravity_from_orientations(
    orient_gv: torch.Tensor, orient_cam: torch.Tensor
) -> torch.Tensor:
    """Recover per-frame gravity (camera coords) from the two predicted
    orientations of the same person.

    R_c2gv = Gamma_gv @ Gamma_c^T ; its second row is the gravity direction.

    Args:
        orient_gv: (B, T, 3, 3) root orientation in GV coords (network output).
        orient_cam: (B, T, 3, 3) root orientation in camera coords.
    Returns:
        (B, T, 3) unit gravity direction per frame.
    """
    r_c2gv = orient_gv @ orient_cam.transpose(-1, -2)
    return F.normalize(r_c2gv[..., 1, :], dim=-1)


def recover_world_orientation(
    orient_gv: torch.Tensor,
    gravity_cam: torch.Tensor,
    rel_cam_rot: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compose per-frame GV orientations into one gravity-aware world frame.

    World frame := GV_0. For each t we compute the rotation taking GV_t to
    GV_0 and constrain it to a pure yaw about gravity (the two frames share
    the gravity axis by construction, so any off-axis component is noise).

    Args:
        orient_gv: (B, T, 3, 3) per-frame root orientation in its own GV_t.
        gravity_cam: (B, T, 3) gravity direction in each camera frame.
        rel_cam_rot: (B, T, 3, 3) camera-0 -> camera-t rotation, or None for
            a static camera (identity).
    Returns:
        (B, T, 3, 3) root orientation in the world frame W = GV_0.
    """
    B, T = orient_gv.shape[:2]
    r_c2gv = build_gv_rotation(gravity_cam)  # (B, T, 3, 3)

    if rel_cam_rot is None:
        # Static camera: every GV_t is identical to GV_0.
        return orient_gv

    # camera-t -> camera-0
    r_t2c0 = rel_cam_rot.transpose(-1, -2)
    # GV_t -> GV_0 : gv_t --inv--> cam_t --r_t2c0--> cam_0 --r_c2gv0--> gv_0
    r_c2gv0 = r_c2gv[:, 0:1].expand(B, T, 3, 3)
    r_gvt_to_gv0 = r_c2gv0 @ r_t2c0 @ r_c2gv[..., :, :].transpose(-1, -2)

    # Constrain to yaw about gravity. In GV coords gravity is the +y axis.
    y_axis = torch.zeros(B, T, 3, device=orient_gv.device, dtype=orient_gv.dtype)
    y_axis[..., 1] = 1.0
    r_yaw = yaw_about_axis(r_gvt_to_gv0, y_axis)
    return r_yaw @ orient_gv


def rollout_world_translation(
    root_velocity: torch.Tensor,
    orient_world: torch.Tensor,
    init_translation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate per-frame local root velocities into a world trajectory.

    The network predicts the root displacement from t to t+1 expressed in the
    root's local (body) frame; rotating by the world orientation and summing
    yields world translation.

    Args:
        root_velocity: (B, T, 3) local root displacement per step.
        orient_world: (B, T, 3, 3) world root orientation per frame.
        init_translation: (B, 3) starting world position (default zeros).
    Returns:
        (B, T, 3) world translation per frame.
    """
    B, T, _ = root_velocity.shape
    step_world = torch.einsum("btij,btj->bti", orient_world, root_velocity)
    disp = torch.cumsum(step_world, dim=1)
    tau = torch.zeros_like(disp)
    tau[:, 1:] = disp[:, :-1]
    if init_translation is not None:
        tau = tau + init_translation[:, None, :]
    return tau
