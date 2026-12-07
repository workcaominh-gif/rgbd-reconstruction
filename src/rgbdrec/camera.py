"""Depth image -> vertex and normal maps, and the depth pyramid used for coarse-to-fine tracking
(KinectFusion, Newcombe et al. 2011, section 3.2)."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .dataset import Intrinsics


def bilateral(depth: np.ndarray, sigma_space: float = 4.5, sigma_depth: float = 0.03) -> np.ndarray:
    """Edge-preserving smoothing of the raw depth (metres). Missing pixels (0) stay missing."""
    out = cv2.bilateralFilter(depth, d=5, sigmaColor=sigma_depth, sigmaSpace=sigma_space)
    out[depth <= 0] = 0
    return out


def downsample(depth: torch.Tensor, max_gap: float = 0.1) -> torch.Tensor:
    """Halve the resolution: average the valid depths of each 2x2 block that are within `max_gap`
    of the block's nearest depth, so foreground and background are never blended."""
    H, W = depth.shape
    b = depth[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2).permute(0, 2, 1, 3).reshape(H // 2, W // 2, 4)
    valid = b > 0
    near = torch.where(valid, b, torch.full_like(b, 1e9)).min(-1, keepdim=True).values
    use = valid & (b - near < max_gap)
    n = use.sum(-1)
    return torch.where(n > 0, (b * use).sum(-1) / n.clamp(min=1), torch.zeros_like(n, dtype=depth.dtype))


def vertex_map(depth: torch.Tensor, K: Intrinsics) -> torch.Tensor:
    """[H,W] depth -> [H,W,3] points in the camera frame (0 where depth is missing)."""
    H, W = depth.shape
    v, u = torch.meshgrid(torch.arange(H, device=depth.device, dtype=depth.dtype),
                          torch.arange(W, device=depth.device, dtype=depth.dtype), indexing="ij")
    return torch.stack([(u - K.cx) / K.fx * depth, (v - K.cy) / K.fy * depth, depth], -1)


def normal_map(vertex: torch.Tensor, max_gap: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Normals from neighbouring vertices, pointing towards the camera. Returns (normals, valid)."""
    z = vertex[..., 2]
    dx = torch.zeros_like(vertex)
    dy = torch.zeros_like(vertex)
    dx[:, 1:-1] = vertex[:, 2:] - vertex[:, :-2]
    dy[1:-1, :] = vertex[2:, :] - vertex[:-2, :]
    n = torch.cross(dx, dy, dim=-1)
    norm = n.norm(dim=-1, keepdim=True)
    ok = torch.zeros_like(z, dtype=torch.bool)
    ok[1:-1, 1:-1] = ((z[1:-1, 1:-1] > 0) & (z[1:-1, 2:] > 0) & (z[1:-1, :-2] > 0) & (z[2:, 1:-1] > 0) & (z[:-2, 1:-1] > 0)
                      & ((z[1:-1, 2:] - z[1:-1, :-2]).abs() < max_gap) & ((z[2:, 1:-1] - z[:-2, 1:-1]).abs() < max_gap))
    ok &= norm[..., 0] > 1e-12
    n = n / norm.clamp(min=1e-12)
    n = torch.where((n * vertex).sum(-1, keepdim=True) > 0, -n, n)   # face the camera
    return n * ok.unsqueeze(-1), ok


def frame_pyramid(depth: np.ndarray, K: Intrinsics, levels: int, device: torch.device, max_depth: float,
                  smooth: bool = True) -> list[dict]:
    """Per level: depth, vertex map, normal map, validity mask and intrinsics (level 0 = full resolution)."""
    d = bilateral(depth) if smooth else depth
    d = torch.from_numpy(np.ascontiguousarray(d)).to(device)
    d = torch.where(d > max_depth, torch.zeros_like(d), d)
    out = []
    for lvl in range(levels):
        k = K.scaled(lvl)
        v = vertex_map(d, k)
        n, ok = normal_map(v, max_gap=0.1 * 2 ** lvl)     # neighbours are 2^lvl times further apart
        out.append({"depth": d, "vertex": v, "normal": n, "valid": ok, "K": k})
        d = downsample(d)
    return out
