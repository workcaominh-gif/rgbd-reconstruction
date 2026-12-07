"""Tracking + fusion loop.

mode = "f2f"   frame-to-frame: each depth frame is aligned to the previous depth frame (odometry only)
mode = "f2m"   frame-to-model: each depth frame is aligned to the surface raycast from the fused volume
               at the previous pose (KinectFusion)
`w_rgb > 0` adds a photometric term against the previous colour frame to either mode.

Poses are camera-to-world; the world frame is the first camera frame.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import se3
from .camera import frame_pyramid
from .dataset import Sequence
from .icp import ICPConfig, track
from .tsdf import BLOCK, TSDFVolume


@dataclass
class Config:
    mode: str = "f2m"
    voxel: float = 0.02
    trunc: float = 0.06
    size: tuple = (7.68, 5.12, 7.68)          # metres along the first camera's x, y, z
    centre: tuple = (0.0, 0.0, 1.5)           # volume centre in the first camera frame
    levels: int = 3
    max_depth: float = 4.0
    fuse_color: bool = True
    smooth: bool = True
    init: str = "prev"                        # initial ICP guess: "prev" = previous pose, "velocity" = constant velocity
    max_step_trans: float = 0.15              # a tracked motion larger than this (m) or ...
    max_step_rot_deg: float = 15.0            # ... this (deg) between consecutive frames counts as a tracking failure
    icp: ICPConfig = field(default_factory=ICPConfig)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_volume(cfg: Config, device: torch.device) -> TSDFVolume:
    dims = [int(np.ceil(s / cfg.voxel / BLOCK)) * BLOCK for s in cfg.size]
    origin = [c - d * cfg.voxel / 2 for c, d in zip(cfg.centre, dims)]
    return TSDFVolume(origin, dims, cfg.voxel, cfg.trunc, device, with_color=cfg.fuse_color)


def _gray_pyramid(color: np.ndarray, levels: int, device: torch.device) -> list[dict]:
    g = torch.from_numpy(color.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32) / 255.0).to(device)
    out = []
    for _ in range(levels):
        gx, gy = torch.zeros_like(g), torch.zeros_like(g)
        gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2
        gy[1:-1, :] = (g[2:, :] - g[:-2, :]) / 2
        out.append({"gray": g, "gx": gx, "gy": gy})
        H, W = g.shape
        g = g[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    return out


def _to_world(pyr: list[dict], T: np.ndarray) -> list[dict]:
    Tt = torch.from_numpy(T).float().to(pyr[0]["vertex"].device)
    out = []
    for p in pyr:
        v = p["vertex"] @ Tt[:3, :3].T + Tt[:3, 3]
        out.append({**p, "vertex": v * p["valid"].unsqueeze(-1), "normal": p["normal"] @ Tt[:3, :3].T})
    return out


def _halve(vertex: torch.Tensor, normal: torch.Tensor, valid: torch.Tensor):
    """2x2 block average of the valid entries (same pixel convention as the depth pyramid)."""
    H, W = valid.shape
    def blocks(x):
        return x[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2, -1).permute(0, 2, 1, 3, 4).reshape(H // 2, W // 2, 4, -1)
    m = blocks(valid.unsqueeze(-1).float())
    n = m.sum(2)
    v = (blocks(vertex) * m).sum(2) / n.clamp(min=1)
    nn = (blocks(normal) * m).sum(2)
    nn = nn / nn.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ok = n[..., 0] >= 3
    return v * ok.unsqueeze(-1), nn * ok.unsqueeze(-1), ok


def _model_pyramid(volume: TSDFVolume, K, T: np.ndarray, levels: int, far: float) -> list[dict]:
    v, n, ok = volume.raycast(K, torch.from_numpy(T).float(), far=far)
    out = [{"vertex": v, "normal": n, "valid": ok, "K": K}]
    for lvl in range(1, levels):
        v, n, ok = _halve(v, n, ok)
        out.append({"vertex": v, "normal": n, "valid": ok, "K": K.scaled(lvl)})
    return out


def _sane_step(T_prev: np.ndarray, T_new: np.ndarray, cfg: Config) -> bool:
    d = se3.inv(T_prev) @ T_new
    if not np.all(np.isfinite(d)):
        return False
    ang = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
    return bool(np.linalg.norm(d[:3, 3]) <= cfg.max_step_trans and ang <= cfg.max_step_rot_deg)


def run(seq: Sequence, cfg: Config, device: torch.device, log_every: int = 50, on_frame=None):
    """Returns (timestamps [N], poses [N,4,4], volume, stats)."""
    volume = make_volume(cfg, device)
    K = seq.K
    T = np.eye(4)
    poses, times = [], []
    velocity = np.eye(4)                      # last relative motion, used as the initial guess
    prev_world = prev_gray = None
    lost = 0
    t0 = time.time()
    use_rgb = cfg.icp.w_rgb > 0
    for i in range(len(seq)):
        fuse = True
        depth = seq.depth(i)
        color = seq.color(i) if (cfg.fuse_color or use_rgb) else None
        cur = frame_pyramid(depth, K, cfg.levels, device, cfg.max_depth, cfg.smooth)
        gray = _gray_pyramid(color, cfg.levels, device) if use_rgb else None
        if use_rgb:
            cur = [{**c, **g} for c, g in zip(cur, gray)]
        if i > 0:
            T_prev = poses[-1]
            if cfg.mode == "f2m":
                ref = _model_pyramid(volume, K, T_prev, cfg.levels, cfg.max_depth + 0.5)
            else:
                ref = prev_world
            if use_rgb:
                ref = [{**r, **g} for r, g in zip(ref, prev_gray)]
            guess = velocity @ T_prev if cfg.init == "velocity" else T_prev
            T_new, info = track(cur, ref, T_prev, guess, cfg.icp)
            if not info["ok"] and cfg.init == "velocity":      # retry from the previous pose
                T_new, info = track(cur, ref, T_prev, T_prev, cfg.icp)
            if info["ok"] and not _sane_step(T_prev, T_new, cfg):
                info["ok"] = False
            if info["ok"]:
                velocity = T_new @ se3.inv(T_prev)
                T = T_new
            else:                              # keep the previous pose, never extrapolate, do not fuse this frame
                lost += 1
                velocity = np.eye(4)
                T = T_prev.copy()
                fuse = False
        poses.append(T.copy())
        times.append(seq.timestamp(i))
        d_t = torch.from_numpy(depth).to(device)
        c_t = torch.from_numpy(color.astype(np.float32)).to(device) if (cfg.fuse_color and color is not None) else None
        if fuse:
            volume.integrate(d_t, K, torch.from_numpy(T).float(), c_t, far=cfg.max_depth)
            prev_world = _to_world(cur, T) if cfg.mode == "f2f" else None
            prev_gray = gray
        if device.type == "mps":              # the MPS allocator caches per-frame tensors; release them each frame
            torch.mps.empty_cache()
        if on_frame is not None:
            on_frame(i, T, volume)
        if log_every and (i + 1) % log_every == 0:
            print(f"  frame {i + 1}/{len(seq)}  {(i + 1) / (time.time() - t0):.1f} fps  lost {lost}", flush=True)
    stats = {"frames": len(seq), "lost": lost, "seconds": time.time() - t0, "fps": len(seq) / (time.time() - t0)}
    return np.asarray(times), np.stack(poses), volume, stats
