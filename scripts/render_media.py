"""Render figures and a video from a finished run (no GPU needed).

    python scripts/render_media.py --root DATA/rgbd_dataset_freiburg1_desk --run results/fr1_desk_f2m --out media

Writes <out>/mesh_view{1..4}.png (z-buffered point-splat renders of the coloured mesh), <out>/trajectory_topdown.png
(estimate after the rigid alignment used by ATE, against ground truth) and <out>/tracking.mp4 (input colour + depth next to the
growing trajectory).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rgbdrec import se3  # noqa: E402
from rgbdrec.dataset import PRESETS, Sequence  # noqa: E402
from rgbdrec.evaluation import ate  # noqa: E402


def read_ply(path):
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            hdr += f.readline()
        words = hdr.decode().split()
        nv = int(words[words.index("vertex") + 1])
        nf = int(words[words.index("face") + 1])
        v = np.frombuffer(f.read(nv * 15), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        fa = np.frombuffer(f.read(nf * 13), dtype=[("n", "u1"), ("i", "<i4", 3)])
    return v["p"].astype(np.float64), v["c"].astype(np.float64), fa["i"].astype(np.int64)


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def splat(V, C, N, eye, target, size=(960, 720), fov_deg=60.0, bg=245):
    """World frame = first camera frame (y down), so 'up' is -y."""
    W, H = size
    f = 0.5 * W / np.tan(np.radians(fov_deg) / 2)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, -1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    q = (V - eye) @ R.T
    shade = 0.35 + 0.65 * np.abs((N * (eye - V)).sum(1) / np.maximum(np.linalg.norm(eye - V, axis=1), 1e-9))
    col = np.clip(C * shade[:, None], 0, 255).astype(np.uint8)
    ok = q[:, 2] > 0.2
    q, col = q[ok], col[ok]
    u = (f * q[:, 0] / q[:, 2] + W / 2).astype(int)
    v = (f * q[:, 1] / q[:, 2] + H / 2).astype(int)
    r = np.clip(np.ceil(f * 0.016 / q[:, 2]).astype(int), 1, 10)          # ~1.6 cm splat radius (voxel 2 cm)
    img = np.full((H, W, 3), bg, np.uint8)
    order = np.argsort(-q[:, 2])                                          # far to near (painter)
    u, v, r, col = u[order], v[order], r[order], col[order]
    for rr in range(1, 11):
        m = r == rr
        for dy in range(-rr, rr + 1):
            for dx in range(-rr, rr + 1):
                uu, vv = u[m] + dx, v[m] + dy
                k = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                img[vv[k], uu[k]] = col[m][k]
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--preset", default="tum")
    ap.add_argument("--out", default="media")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    V, C, F = read_ply(os.path.join(args.run, "mesh.ply"))
    N = vertex_normals(V, F)
    lo, hi = np.percentile(V, 2, axis=0), np.percentile(V, 98, axis=0)
    ctr = (lo + hi) / 2
    print("mesh", len(V), "vertices, centre", ctr, "extent", hi - lo)
    views = [  # (eye, target): the first camera's view, then three oblique views
        (np.zeros(3), ctr),
        (ctr + [2.6, -2.0, -3.2], ctr),
        (ctr + [-3.4, -1.8, -2.4], ctr),
        (ctr + [0.0, -4.5, -0.8], ctr),
    ]
    for i, (eye, tgt) in enumerate(views, 1):
        cv2.imwrite(os.path.join(args.out, f"mesh_view{i}.png"), cv2.cvtColor(splat(V, C, N, eye, tgt), cv2.COLOR_RGB2BGR))

    seq = Sequence(args.root, PRESETS[args.preset])
    tr = np.loadtxt(os.path.join(args.run, "trajectory.txt"))
    times, est = tr[:, 0], tr[:, 1:4]
    a = ate(times, est, seq.gt)
    aligned = est @ a["R"].T + a["t"]
    gt_t = seq.gt[:, 0]
    gt_xyz = seq.gt[:, 1:4]
    # TUM ground truth is in a z-up world frame: top-down = x/y
    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=150)
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], color="0.35", lw=1.6, label="ground truth")
    ax.plot(aligned[:, 0], aligned[:, 1], color="tab:red", lw=1.2, label=f"estimate (ATE RMSE {a['rmse'] * 100:.2f} cm)")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("fr1/desk, top-down, after rigid alignment")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "trajectory_topdown.png")); plt.close(fig)

    # video: colour | depth | growing trajectory
    import imageio
    pts = {float(t): i for i, t in enumerate(times)}
    fh = 360
    w = imageio.get_writer(os.path.join(args.out, "tracking.mp4"), fps=15, codec="libx264", quality=6, macro_block_size=None)
    xy = np.vstack([gt_xyz[:, :2], aligned[:, :2]])
    mn, mx = xy.min(0) - 0.1, xy.max(0) + 0.1
    s = (fh - 20) / max(mx - mn)
    def px(p):
        return (int(10 + (p[0] - mn[0]) * s), int(fh - 10 - (p[1] - mn[1]) * s))
    gt_poly = np.array([px(p) for p in gt_xyz[:, :2]], np.int32)
    est_px = [px(p) for p in aligned[:, :2]]
    for i in range(0, len(seq), 2):
        col = cv2.resize(seq.color(i), (480, fh))
        dep = seq.depth(i)
        dv = cv2.applyColorMap(np.clip(dep / 4.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        dv[dep <= 0] = 0
        dv = cv2.resize(cv2.cvtColor(dv, cv2.COLOR_BGR2RGB), (480, fh))
        pan = np.full((fh, 400, 3), 255, np.uint8)
        cv2.polylines(pan, [gt_poly], False, (120, 120, 120), 2)
        cv2.polylines(pan, [np.array(est_px[:i + 1], np.int32)], False, (220, 40, 40), 2)
        cv2.circle(pan, est_px[i], 5, (220, 40, 40), -1)
        cv2.putText(pan, "grey: ground truth", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
        cv2.putText(pan, "red: estimate", (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 40, 40), 1)
        cv2.putText(col, f"colour  frame {i}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(dv, "depth", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        w.append_data(np.hstack([col, dv, pan]))
    w.close()
    print("ate rmse", a["rmse"])


if __name__ == "__main__":
    main()
