"""Rotation / geometry utilities.

Independent implementation written from standard published math:
- 6D continuous rotation representation (Zhou et al., CVPR 2019)
- axis-angle <-> rotation matrix (Rodrigues' formula)

No third-party research code was referenced.
License: Apache-2.0
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """Convert a 6D rotation representation to a 3x3 rotation matrix.

    The 6D vector is interpreted as the first two columns (a1, a2) of a
    rotation matrix; Gram-Schmidt orthonormalization recovers the full basis.

    Args:
        x: (..., 6)
    Returns:
        (..., 3, 3)
    """
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`rot6d_to_matrix` (keeps first two columns)."""
    return R[..., :, :2].transpose(-1, -2).flatten(-2)


def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """Rodrigues' rotation formula. aa: (..., 3) -> (..., 3, 3)."""
    angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis = aa / angle
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack(
        [zero, -z, y, z, zero, -x, -y, x, zero], dim=-1
    ).reshape(*aa.shape[:-1], 3, 3)
    angle = angle.unsqueeze(-1)
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K)
    return eye + torch.sin(angle) * K + (1.0 - torch.cos(angle)) * (K @ K)


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix -> axis-angle, numerically safe near 0 / pi."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    angle = torch.acos(cos)
    w = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    axis = F.normalize(w, dim=-1)
    return axis * angle.unsqueeze(-1)


def yaw_about_axis(R: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Project rotation R onto a pure rotation about `axis`.

    Used when composing two gravity-aligned frames: their relative rotation is
    (up to noise) a 1-DoF rotation around gravity, so we extract only that
    component for robustness.

    Args:
        R: (..., 3, 3) rotation.
        axis: (..., 3) unit vector (gravity direction).
    Returns:
        (..., 3, 3) rotation purely about `axis`.
    """
    # Take a reference vector orthogonal to axis, rotate it, project back onto
    # the plane orthogonal to axis, and measure the signed angle.
    ref = torch.zeros_like(axis)
    ref[..., 0] = 1.0
    # if axis is (anti)parallel to ref, pick another reference
    parallel = (axis * ref).sum(-1, keepdim=True).abs() > 0.99
    alt = torch.zeros_like(axis)
    alt[..., 2] = 1.0
    ref = torch.where(parallel, alt, ref)
    u = F.normalize(ref - (ref * axis).sum(-1, keepdim=True) * axis, dim=-1)

    v = torch.einsum("...ij,...j->...i", R, u)
    v = F.normalize(v - (v * axis).sum(-1, keepdim=True) * axis, dim=-1)

    cos = (u * v).sum(-1).clamp(-1.0, 1.0)
    sin = (torch.cross(u, v, dim=-1) * axis).sum(-1)
    angle = torch.atan2(sin, cos)
    return axis_angle_to_matrix(axis * angle.unsqueeze(-1))
