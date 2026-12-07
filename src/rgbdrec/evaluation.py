"""Trajectory and surface metrics.

ATE (absolute trajectory error), as defined for the TUM RGB-D benchmark (Sturm et al., IROS 2012):
estimated and ground-truth positions are paired by timestamp (within 0.02 s), the estimate is aligned
to the ground truth with the best rigid transform (rotation + translation, no scale; Horn's
closed form), and the RMSE of the remaining position differences is reported.

RPE (relative pose error): drift of the relative motion over a fixed time interval.

Surface error (ICL-NUIM, Handa et al., ICRA 2014): mean distance from each reconstructed point to
the ground-truth surface.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .dataset import associate
from .se3 import inv, pose_from_tum


def rigid_align(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares R, t with dst ~ R @ src + t for [N,3] point sets."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    W = (dst - mu_d).T @ (src - mu_s)
    U, _, Vt = np.linalg.svd(W)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


def ate(est_t: np.ndarray, est_xyz: np.ndarray, gt: np.ndarray, max_diff: float = 0.02) -> dict:
    """est_t [N] timestamps, est_xyz [N,3]; gt rows: timestamp tx ty tz ... -> RMSE and friends in metres."""
    pairs = associate(list(est_t), list(gt[:, 0]), max_diff)
    ei = {float(t): i for i, t in enumerate(est_t)}
    gi = {float(t): i for i, t in enumerate(gt[:, 0])}
    e = np.stack([est_xyz[ei[a]] for a, _ in pairs])
    g = np.stack([gt[gi[b], 1:4] for _, b in pairs])
    R, t = rigid_align(e, g)
    err = np.linalg.norm((e @ R.T + t) - g, axis=1)
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mean": float(err.mean()), "median": float(np.median(err)),
            "max": float(err.max()), "pairs": len(pairs), "R": R, "t": t}


def rpe(est_t: np.ndarray, est_T: np.ndarray, gt: np.ndarray, delta: float = 1.0, max_diff: float = 0.02) -> dict:
    """Translational / rotational drift over `delta` seconds (RMSE in m and degrees)."""
    pairs = associate(list(est_t), list(gt[:, 0]), max_diff)
    ei = {float(t): i for i, t in enumerate(est_t)}
    gi = {float(t): i for i, t in enumerate(gt[:, 0])}
    ts = np.array([a for a, _ in pairs])
    trans, rot = [], []
    for k, (a, b) in enumerate(pairs):
        j = int(np.searchsorted(ts, a + delta))
        if j >= len(pairs) or abs(ts[j] - (a + delta)) > max_diff * 2:
            continue
        a2, b2 = pairs[j]
        d_est = inv(est_T[ei[a]]) @ est_T[ei[a2]]
        d_gt = inv(pose_from_tum(gt[gi[b], 1:8])) @ pose_from_tum(gt[gi[b2], 1:8])
        E = inv(d_gt) @ d_est
        trans.append(np.linalg.norm(E[:3, 3]))
        rot.append(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    trans, rot = np.asarray(trans), np.asarray(rot)
    return {"trans_rmse": float(np.sqrt((trans ** 2).mean())), "rot_rmse_deg": float(np.sqrt((rot ** 2).mean())), "pairs": len(trans)}


def sample_mesh(verts: np.ndarray, faces: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Area-weighted uniform samples on a triangle mesh."""
    rng = np.random.default_rng(seed)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(faces), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])


def surface_error(points: np.ndarray, gt_surface_points: np.ndarray) -> dict:
    """Distance from each reconstructed point to the (densely sampled) ground-truth surface, in metres."""
    d, _ = cKDTree(gt_surface_points).query(points, workers=-1)
    return {"mean": float(d.mean()), "median": float(np.median(d)), "std": float(d.std()), "max": float(d.max()), "points": len(points)}
