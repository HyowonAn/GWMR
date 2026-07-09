"""License-free articulated skeleton + forward kinematics.

Deliberately replaces restrictively-licensed statistical body models
(SMPL / SMPL-X). The network predicts joint *rotations*; this module turns
them into 3D joint positions with a plain kinematic tree whose bone offsets
you define yourself (e.g. measured from your own mocap, or fit to your own
data). Shape coefficients simply scale bone groups.

For applications like swing analysis, joint positions/rotations are the
useful output anyway - no mesh, no body-model license.

License: Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .geometry import rot6d_to_matrix

# A generic 24-joint humanoid tree (index 0 = root/pelvis). Bone offsets are
# in meters for a ~1.75 m neutral body; tune or re-measure freely - these are
# ordinary anthropometric values, not derived from any licensed model.
DEFAULT_JOINT_NAMES = [
    "pelvis", "spine1", "spine2", "spine3", "neck", "head",
    "l_hip", "l_knee", "l_ankle", "l_foot",
    "r_hip", "r_knee", "r_ankle", "r_foot",
    "l_shoulder", "l_elbow", "l_wrist", "l_hand",
    "r_shoulder", "r_elbow", "r_wrist", "r_hand",
    "l_collar", "r_collar",
]

DEFAULT_PARENTS = [
    -1, 0, 1, 2, 3, 4,
    0, 6, 7, 8,
    0, 10, 11, 12,
    22, 14, 15, 16,
    23, 18, 19, 20,
    3, 3,
]

DEFAULT_OFFSETS = [
    [0.000, 0.000, 0.000],   # pelvis
    [0.000, 0.110, 0.010],   # spine1
    [0.000, 0.130, 0.005],   # spine2
    [0.000, 0.130, 0.000],   # spine3
    [0.000, 0.100, 0.000],   # neck
    [0.000, 0.110, 0.010],   # head
    [0.090, -0.070, 0.000],  # l_hip
    [0.000, -0.420, 0.000],  # l_knee
    [0.000, -0.420, 0.000],  # l_ankle
    [0.000, -0.060, 0.130],  # l_foot
    [-0.090, -0.070, 0.000], # r_hip
    [0.000, -0.420, 0.000],  # r_knee
    [0.000, -0.420, 0.000],  # r_ankle
    [0.000, -0.060, 0.130],  # r_foot
    [0.100, 0.000, 0.000],   # l_shoulder (from l_collar)
    [0.270, 0.000, 0.000],   # l_elbow
    [0.260, 0.000, 0.000],   # l_wrist
    [0.080, 0.000, 0.000],   # l_hand
    [-0.100, 0.000, 0.000],  # r_shoulder (from r_collar)
    [-0.270, 0.000, 0.000],  # r_elbow
    [-0.260, 0.000, 0.000],  # r_wrist
    [-0.080, 0.000, 0.000],  # r_hand
    [0.070, 0.080, 0.000],   # l_collar (from spine3)
    [-0.070, 0.080, 0.000],  # r_collar (from spine3)
]

STATIONARY_JOINTS = ["l_foot", "r_foot", "l_hand", "r_hand"]


@dataclass
class Skeleton:
    joint_names: list[str] = field(default_factory=lambda: list(DEFAULT_JOINT_NAMES))
    parents: list[int] = field(default_factory=lambda: list(DEFAULT_PARENTS))
    offsets: list[list[float]] = field(default_factory=lambda: [list(o) for o in DEFAULT_OFFSETS])

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def index(self, name: str) -> int:
        return self.joint_names.index(name)


class ForwardKinematics(torch.nn.Module):
    """Rotations -> world joint positions for a kinematic tree."""

    def __init__(self, skeleton: Skeleton | None = None):
        super().__init__()
        self.skeleton = skeleton or Skeleton()
        self.register_buffer(
            "offsets", torch.tensor(self.skeleton.offsets, dtype=torch.float32)
        )
        self.parents = self.skeleton.parents

    def forward(
        self,
        root_orient: torch.Tensor,   # (B, T, 3, 3)
        body_pose_6d: torch.Tensor,  # (B, T, J-1, 6) local joint rotations
        root_transl: torch.Tensor,   # (B, T, 3)
        bone_scale: torch.Tensor | None = None,  # (B, J) optional per-bone scale
    ) -> torch.Tensor:
        """Returns world joint positions (B, T, J, 3)."""
        B, T = root_orient.shape[:2]
        J = self.skeleton.num_joints
        local_rot = rot6d_to_matrix(body_pose_6d)  # (B, T, J-1, 3, 3)

        offsets = self.offsets[None, None].expand(B, T, J, 3)
        if bone_scale is not None:
            offsets = offsets * bone_scale[:, None, :, None]

        glob_rot: list[torch.Tensor | None] = [None] * J
        glob_pos: list[torch.Tensor | None] = [None] * J
        glob_rot[0] = root_orient
        glob_pos[0] = root_transl
        for j in self._topological_order():
            p = self.parents[j]
            glob_rot[j] = glob_rot[p] @ local_rot[:, :, j - 1]
            glob_pos[j] = glob_pos[p] + torch.einsum(
                "btij,btj->bti", glob_rot[p], offsets[:, :, j]
            )
        return torch.stack(glob_pos, dim=2)

    def _topological_order(self) -> list[int]:
        """Non-root joints ordered so every parent precedes its children."""
        order, visited = [], {0}
        pending = [j for j in range(1, self.skeleton.num_joints)]
        while pending:
            progressed = False
            for j in list(pending):
                if self.parents[j] in visited:
                    order.append(j)
                    visited.add(j)
                    pending.remove(j)
                    progressed = True
            if not progressed:
                raise ValueError("Kinematic tree contains a cycle")
        return order
