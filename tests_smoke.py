"""Smoke test: random inputs through the full pipeline + math sanity checks."""
import torch
from gwmr import MotionRecoveryPipeline, ModelConfig, MotionRecoveryNet
from gwmr.geometry import axis_angle_to_matrix, rot6d_to_matrix, matrix_to_rot6d, yaw_about_axis
from gwmr.gv_coords import build_gv_rotation, recover_world_orientation

torch.manual_seed(0)

# 1. rotation round-trip
R = axis_angle_to_matrix(torch.randn(8, 3))
assert torch.allclose(rot6d_to_matrix(matrix_to_rot6d(R)), R, atol=1e-5), "6D roundtrip"

# 2. GV frame is orthonormal & gravity-aligned
g = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
Rgv = build_gv_rotation(g)
I = torch.eye(3).expand(8, 3, 3)
assert torch.allclose(Rgv @ Rgv.transpose(-1, -2), I, atol=1e-5), "orthonormal"
# gravity maps to +y in GV coords
gy = torch.einsum("bij,bj->bi", Rgv, g)
assert torch.allclose(gy, torch.tensor([0., 1., 0.]).expand(8, 3), atol=1e-5), "gravity->+y"

# 3. yaw projection is a rotation about the given axis
axis = torch.nn.functional.normalize(torch.randn(8, 3), dim=-1)
Ry = yaw_about_axis(axis_angle_to_matrix(torch.randn(8, 3)), axis)
assert torch.allclose(torch.einsum("bij,bj->bi", Ry, axis), axis, atol=1e-4), "axis fixed"

# 4. static camera: world orientation == GV orientation
og = axis_angle_to_matrix(torch.randn(2, 5, 3))
gc = torch.nn.functional.normalize(torch.randn(2, 5, 3), dim=-1)
assert torch.equal(recover_world_orientation(og, gc, None), og)

# 5. full pipeline forward
cfg = ModelConfig(dim=128, depth=2, num_heads=4, img_feat_dim=64)
pipe = MotionRecoveryPipeline(MotionRecoveryNet(cfg)).eval()
B, T = 2, 30
motion = pipe(
    kp2d=torch.rand(B, T, cfg.num_kp2d, 3),
    bbox=torch.rand(B, T, 3),
    img_feat=torch.randn(B, T, cfg.img_feat_dim),
    static_camera=True,
)
assert motion.joints_world.shape == (B, T, 24, 3)
assert motion.orient_world.shape == (B, T, 3, 3)
assert motion.stationary.shape == (B, T, 4)

# 6. losses backprop
from gwmr.losses import compute_losses
net = MotionRecoveryNet(cfg).train()
out = net(torch.rand(B, T, cfg.num_kp2d, 3), torch.rand(B, T, 3),
          torch.randn(B, T, cfg.img_feat_dim), torch.rand(B, T, 6))
gt = {
    "orient_gv": axis_angle_to_matrix(torch.randn(B, T, 3)),
    "orient_cam": axis_angle_to_matrix(torch.randn(B, T, 3)),
    "body_pose": axis_angle_to_matrix(torch.randn(B, T, cfg.num_joints, 3)),
    "root_vel": torch.randn(B, T, 3),
    "shape": torch.randn(B, cfg.num_shape),
    "cam_transl": torch.randn(B, T, 3),
    "stationary": torch.rand(B, T, cfg.num_stationary),
}
losses = compute_losses(out, gt)
losses["total"].backward()
print("ALL SMOKE TESTS PASSED")
print({k: round(float(v), 4) for k, v in losses.items()})
