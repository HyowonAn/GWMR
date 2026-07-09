"""Motion recovery network: RoPE relative transformer + multitask heads.

Implemented from the network design described in Sec. 3.2 of
arXiv:2409.06662 and the RoPE formulation of Su et al. (RoFormer).

Per-frame inputs (all from license-clear preprocessing of your choice):
  - 2D keypoints (normalized to the bbox), from any Apache/MIT pose model
  - bbox parameters (center + scale, normalized by focal length)
  - an image feature vector from any permissively-licensed backbone
  - relative camera rotation (identity for a static camera)

Outputs per frame:
  - root orientation in GV coords            (6D rotation)
  - root orientation in camera coords        (6D rotation)
  - root velocity in the body/local frame    (3D)
  - local joint rotations                    (J x 6D)
  - shape / skeleton scale coefficients      (num_shape)
  - camera-frame weak-perspective translation(3D)
  - stationary probability for hands & feet  (num_stationary logits)

This module is body-model agnostic: joint rotations drive any skeleton via
`gwmr.skeleton.ForwardKinematics`, avoiding restrictively-licensed body
models such as SMPL/SMPL-X.

License: Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# Rotary positional embedding (RoPE)
# --------------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    """Standard RoPE over the temporal axis."""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, t: int, device, dtype):
        pos = torch.arange(t, device=device, dtype=torch.float32)
        freqs = torch.einsum("t,d->td", pos, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    cos = cos[None, None]  # (1, 1, T, D)
    sin = sin[None, None]
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


# --------------------------------------------------------------------------
# Relative transformer
# --------------------------------------------------------------------------
class RelativeAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rope = RotaryEmbedding(self.head_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # (B, H, T, D) each
        cos, sin = self.rope(T, x.device, x.dtype)
        q, k = apply_rope(q, k, cos, sin)
        out = nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RelativeAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, dim),
        )

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.norm1(x), attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


def local_window_mask(t: int, window: int, device) -> torch.Tensor:
    """Boolean mask limiting each frame's receptive field to +-window.

    Enables parallel inference over arbitrarily long sequences without
    sliding windows: attention is simply band-limited in time.
    """
    idx = torch.arange(t, device=device)
    return (idx[None, :] - idx[:, None]).abs() <= window


# --------------------------------------------------------------------------
# Full model
# --------------------------------------------------------------------------
@dataclass
class ModelConfig:
    num_kp2d: int = 17          # e.g. COCO-17 from an Apache-licensed detector
    img_feat_dim: int = 1024    # any permissive backbone feature
    num_joints: int = 23        # local joints of your skeleton (excl. root)
    num_shape: int = 10         # skeleton scale coefficients
    num_stationary: int = 4     # L/R foot, L/R hand
    dim: int = 512
    depth: int = 12
    num_heads: int = 8
    dropout: float = 0.1
    inference_window: int = 60  # frames of receptive field at test time


class MotionRecoveryNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()

        in_dim = cfg.num_kp2d * 3 + 3 + cfg.img_feat_dim + 6
        #        kp(x, y, conf)    bbox  image feature      rel-cam-rot (6D)
        self.tokenizer = nn.Sequential(
            nn.Linear(in_dim, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim),
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.dim, cfg.num_heads, dropout=cfg.dropout)
            for _ in range(cfg.depth)
        )
        self.norm = nn.LayerNorm(cfg.dim)

        def head(out_dim: int) -> nn.Module:
            return nn.Sequential(
                nn.Linear(cfg.dim, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, out_dim)
            )

        self.head_orient_gv = head(6)
        self.head_orient_cam = head(6)
        self.head_root_vel = head(3)
        self.head_body_pose = head(cfg.num_joints * 6)
        self.head_shape = head(cfg.num_shape)
        self.head_cam_transl = head(3)
        self.head_stationary = head(cfg.num_stationary)

    def forward(
        self,
        kp2d: torch.Tensor,        # (B, T, K, 3)
        bbox: torch.Tensor,        # (B, T, 3)
        img_feat: torch.Tensor,    # (B, T, F)
        rel_cam_rot6d: torch.Tensor,  # (B, T, 6)
        use_window_mask: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, T = kp2d.shape[:2]
        x = torch.cat(
            [kp2d.flatten(2), bbox, img_feat, rel_cam_rot6d], dim=-1
        )
        x = self.tokenizer(x)

        mask = None
        if use_window_mask:
            mask = local_window_mask(T, self.cfg.inference_window, x.device)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm(x)

        return {
            "orient_gv_6d": self.head_orient_gv(x),
            "orient_cam_6d": self.head_orient_cam(x),
            "root_vel": self.head_root_vel(x),
            "body_pose_6d": self.head_body_pose(x).reshape(
                B, T, self.cfg.num_joints, 6
            ),
            "shape": self.head_shape(x).mean(dim=1),  # one shape per sequence
            "cam_transl": self.head_cam_transl(x),
            "stationary_logits": self.head_stationary(x),
        }
