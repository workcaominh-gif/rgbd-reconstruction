"""Projective point-to-plane ICP, coarse to fine (KinectFusion, Newcombe et al. 2011, section 3.5;
linearisation as in Low 2004).

The reference is a pair of vertex / normal maps in the WORLD frame as seen from a reference camera
`T_ref` (either the model raycast from the previous pose, or the previous depth frame). Each point
of the current frame is moved to the world with the current pose estimate, projected into the
reference camera, and matched with the reference point at that pixel. Matches whose distance or
normal angle is too large are rejected. Each iteration solves the 6x6 normal equations of

    sum_i ( (v_ref_i - (p_i + w x p_i + t)) . n_ref_i )^2        p_i = T p_cam_i ,  twist = (w, t)

and updates T <- exp(twist) T.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import se3
from .dataset import Intrinsics


@dataclass
class ICPConfig:
    iterations: tuple = (10, 5, 4)      # coarsest level first
    dist_thresh: float = 0.10           # metres
    angle_thresh_deg: float = 20.0
    min_inliers: int = 500
    huber: float = 0.0                  # metres; 0 = plain least squares
    w_rgb: float = 0.0                  # weight of the photometric term (0 = geometry only)


def _project(p_world: torch.Tensor, T_ref_inv: torch.Tensor, K: Intrinsics):
    q = p_world @ T_ref_inv[:3, :3].T + T_ref_inv[:3, 3]
    z = q[:, 2]
    zc = z.clamp(min=1e-3)
    uf, vf = K.fx * q[:, 0] / zc + K.cx, K.fy * q[:, 1] / zc + K.cy
    u, v = torch.round(uf).long(), torch.round(vf).long()
    ok = (z > 1e-3) & (u >= 0) & (u < K.width) & (v >= 0) & (v < K.height)
    return q, uf, vf, u.clamp(0, K.width - 1), v.clamp(0, K.height - 1), ok


def _bilinear(img: torch.Tensor, uf: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
    H, W = img.shape
    u0, v0 = torch.floor(uf).long().clamp(0, W - 2), torch.floor(vf).long().clamp(0, H - 2)
    a, b = (uf - u0).clamp(0, 1), (vf - v0).clamp(0, 1)
    return (img[v0, u0] * (1 - a) * (1 - b) + img[v0, u0 + 1] * a * (1 - b) + img[v0 + 1, u0] * (1 - a) * b + img[v0 + 1, u0 + 1] * a * b)


def track(cur: list[dict], ref: list[dict], T_ref: np.ndarray, T_init: np.ndarray, cfg: ICPConfig) -> tuple[np.ndarray, dict]:
    """cur[l]: {'vertex' (camera frame), 'normal', 'valid', 'K', optional 'gray'}; ref[l]: {'vertex' (world), 'normal'
    (world), 'valid', 'K', optional 'gray', 'gx', 'gy'}; level 0 is the finest. Returns (T_wc, info)."""
    dev = cur[0]["vertex"].device
    T = T_init.copy()
    T_ref_inv = torch.from_numpy(se3.inv(T_ref)).float().to(dev)
    cos_thr = float(np.cos(np.radians(cfg.angle_thresh_deg)))
    info = {"inliers": 0, "rmse": float("nan"), "ok": True}
    levels = len(cur)
    for lvl, iters in zip(range(levels - 1, -1, -1), cfg.iterations[-levels:]):
        c, r = cur[lvl], ref[lvl]
        K = c["K"]
        mask = c["valid"].reshape(-1)
        pc = c["vertex"].reshape(-1, 3)[mask]
        nc = c["normal"].reshape(-1, 3)[mask]
        rv, rn, rok = r["vertex"].reshape(-1, 3), r["normal"].reshape(-1, 3), r["valid"].reshape(-1)
        use_rgb = cfg.w_rgb > 0 and "gray" in c and "gray" in r
        if use_rgb:
            gc = c["gray"].reshape(-1)[mask]
        for _ in range(iters):
            Tt = torch.from_numpy(T).float().to(dev)
            p = pc @ Tt[:3, :3].T + Tt[:3, 3]
            n = nc @ Tt[:3, :3].T
            q, uf, vf, u, v, ok = _project(p, T_ref_inv, K)
            idx = v * K.width + u
            vm, nm = rv[idx], rn[idx]
            diff = vm - p
            ok = ok & rok[idx] & (diff.norm(dim=-1) < cfg.dist_thresh) & ((n * nm).sum(-1) > cos_thr)
            n_in = int(ok.sum())
            if n_in < cfg.min_inliers:
                info["ok"] = False
                break
            res = (diff * nm).sum(-1)[ok]
            J = torch.cat([torch.cross(p[ok], nm[ok], dim=-1), nm[ok]], -1)               # [n,6]
            w = torch.ones_like(res)
            if cfg.huber > 0:
                w = torch.where(res.abs() > cfg.huber, cfg.huber / res.abs().clamp(min=1e-9), w)
            A = (J * w.unsqueeze(-1)).T @ J
            b = (J * w.unsqueeze(-1)).T @ res
            scale = float(n_in)
            if use_rgb:
                # photometric residual against the reference image: I_ref(pi(T_ref^-1 p)) - I_cur
                inb = ok & (uf > 1) & (uf < K.width - 2) & (vf > 1) & (vf < K.height - 2)
                qi, ui, vi = q[inb], uf[inb], vf[inb]
                r_i = _bilinear(r["gray"], ui, vi) - gc[inb]
                gx, gy = _bilinear(r["gx"], ui, vi), _bilinear(r["gy"], ui, vi)
                zi = qi[:, 2]
                # d I / d q (reference camera frame), then q = R_ref^T (p + w x p + t - t_ref)
                dq = torch.stack([gx * K.fx / zi, gy * K.fy / zi, -(gx * K.fx * qi[:, 0] + gy * K.fy * qi[:, 1]) / zi ** 2], -1)
                dp = dq @ T_ref_inv[:3, :3]                                                 # row vectors: dI/dp in world
                Ji = torch.cat([torch.cross(p[inb], dp, dim=-1), dp], -1)
                wi = torch.where(r_i.abs() > 0.1, 0.1 / r_i.abs().clamp(min=1e-9), torch.ones_like(r_i)) * cfg.w_rgb ** 2
                A = A + (Ji * wi.unsqueeze(-1)).T @ Ji
                b = b - (Ji * wi.unsqueeze(-1)).T @ r_i
            A64 = A.cpu().numpy().astype(np.float64) / scale
            b64 = b.cpu().numpy().astype(np.float64) / scale
            try:
                x = np.linalg.solve(A64 + 1e-9 * np.eye(6), b64)
            except np.linalg.LinAlgError:
                info["ok"] = False
                break
            if not np.all(np.isfinite(x)) or np.linalg.norm(x[:3]) > 0.5 or np.linalg.norm(x[3:]) > 0.5:
                info["ok"] = False
                break
            T = se3.exp(x) @ T
            info["inliers"], info["rmse"] = n_in, float(torch.sqrt((res ** 2).mean()))
            if np.linalg.norm(x) < 1e-5:
                break
        if not info["ok"]:
            break
    return T, info
