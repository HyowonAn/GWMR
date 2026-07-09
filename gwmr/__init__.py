"""gwmr: Gravity-World Motion Recovery.

Clean-room implementation of the world-grounded human motion recovery
method described in arXiv:2409.06662 (Gravity-View coordinates), written
independently from the paper only, with a license-free skeleton in place of
SMPL/SMPL-X. License: Apache-2.0.
"""
from .model import MotionRecoveryNet, ModelConfig
from .pipeline import MotionRecoveryPipeline, WorldMotion
from .skeleton import Skeleton, ForwardKinematics

__all__ = [
    "MotionRecoveryNet", "ModelConfig",
    "MotionRecoveryPipeline", "WorldMotion",
    "Skeleton", "ForwardKinematics",
]
