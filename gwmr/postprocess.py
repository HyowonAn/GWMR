"""Post-processing: stationary-label based trajectory refinement.

From the paper's description: the network predicts stationary probabilities
for predefined joints (hands/feet); these labels are used to refine foot
sliding and the global trajectory. The exact numerical recipe is not spelled
out in the paper, so the algorithm below was designed independently from the
stated goal ("use stationary labels to remove foot skating and correct the
trajectory") - which also keeps this file clean-room.

Idea: whenever a contact joint is confidently stationary, its world position
should not move between frames. Any observed motion of that joint is drift of
the *root* trajectory; we subtract the horizontal component of that drift
from the root translation and lightly smooth the result.

License: Apache-2.0.
"""

from __future__ import annotations

import torch


def refine_trajectory(
    root_transl: torch.Tensor,      # (B, T, 3) world root translation
    joints_world: torch.Tensor,     # (B, T, J, 3) world joint positions
    stationary_prob: torch.Tensor,  # (B, T, S) probabilities in [0, 1]
    stationary_idx: list[int],      # joint indices for the S labels
    threshold: float = 0.5,
    smooth_kernel: int = 5,
) -> torch.Tensor:
    """Return drift-corrected root translation (B, T, 3)."""
    B, T, _ = root_transl.shape
    corrected = root_transl.clone()

    contact = stationary_prob > threshold  # (B, T, S)
    stat_joints = joints_world[:, :, stationary_idx]  # (B, T, S, 3)

    # Per-step drift = weighted mean motion of joints that are stationary in
    # both consecutive frames (their true motion should be zero).
    both = (contact[:, 1:] & contact[:, :-1]).float()  # (B, T-1, S)
    step = stat_joints[:, 1:] - stat_joints[:, :-1]    # (B, T-1, S, 3)
    w = both / both.sum(dim=-1, keepdim=True).clamp(min=1.0)
    drift = (step * w.unsqueeze(-1)).sum(dim=2)        # (B, T-1, 3)
    has_contact = both.sum(dim=-1) > 0                 # (B, T-1)
    drift = drift * has_contact.unsqueeze(-1)

    # Only correct in the ground plane (x/z); vertical is anchored by gravity.
    drift[..., 1] = 0.0
    corrected[:, 1:] -= torch.cumsum(drift, dim=1)

    if smooth_kernel > 1:
        corrected = _moving_average(corrected, smooth_kernel)
    return corrected


def _moving_average(x: torch.Tensor, k: int) -> torch.Tensor:
    """Centered moving average over time, edge-replicated. x: (B, T, C)."""
    pad = k // 2
    xp = torch.nn.functional.pad(
        x.transpose(1, 2), (pad, pad), mode="replicate"
    )
    kernel = torch.ones(x.shape[-1], 1, k, device=x.device, dtype=x.dtype) / k
    out = torch.nn.functional.conv1d(xp, kernel, groups=x.shape[-1])
    return out.transpose(1, 2)
