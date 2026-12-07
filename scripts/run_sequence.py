"""Track and reconstruct one RGB-D sequence, then score the trajectory against ground truth.

    python scripts/run_sequence.py --root DATA/rgbd_dataset_freiburg1_desk --preset tum --mode f2m --out results/fr1_desk_f2m

Writes <out>/trajectory.txt (TUM format: timestamp tx ty tz qx qy qz qw), <out>/metrics.json and, with
--mesh, <out>/mesh.ply.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rgbdrec import se3  # noqa: E402
from rgbdrec.dataset import PRESETS, Sequence  # noqa: E402
from rgbdrec.evaluation import ate, rpe  # noqa: E402
from rgbdrec.icp import ICPConfig  # noqa: E402
from rgbdrec.meshio import write_ply  # noqa: E402
from rgbdrec.pipeline import Config, pick_device, run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--preset", default="tum", choices=sorted(PRESETS))
    ap.add_argument("--mode", default="f2m", choices=["f2f", "f2m"])
    ap.add_argument("--w_rgb", type=float, default=0.0)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--trunc", type=float, default=0.06)
    ap.add_argument("--size", type=float, nargs=3, default=[7.68, 5.12, 7.68])
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0, 0.0, 1.5])
    ap.add_argument("--max_depth", type=float, default=4.0)
    ap.add_argument("--huber", type=float, default=0.0)
    ap.add_argument("--dist_thresh", type=float, default=0.10)
    ap.add_argument("--iterations", type=int, nargs=3, default=[10, 5, 4])
    ap.add_argument("--init", default="prev", choices=["prev", "velocity"], help="initial ICP guess: previous pose (default) or constant velocity")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mesh", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seq = Sequence(args.root, PRESETS[args.preset], stride=args.stride, limit=args.limit)
    cfg = Config(mode=args.mode, voxel=args.voxel, trunc=args.trunc, size=tuple(args.size), centre=tuple(args.centre),
                 max_depth=args.max_depth, init=args.init, fuse_color=args.mesh,
                 icp=ICPConfig(iterations=tuple(args.iterations), dist_thresh=args.dist_thresh, huber=args.huber, w_rgb=args.w_rgb))
    device = pick_device(args.device)
    print(f"{len(seq)} frames, mode {args.mode}, w_rgb {args.w_rgb}, voxel {args.voxel} m, device {device}", flush=True)
    times, poses, volume, stats = run(seq, cfg, device)
    os.makedirs(args.out, exist_ok=True)
    np.savetxt(os.path.join(args.out, "trajectory.txt"), np.column_stack([times, [se3.pose_to_tum(T) for T in poses]]), fmt="%.6f")
    res = {"sequence": os.path.basename(os.path.normpath(args.root)), "config": vars(args), **stats}
    if seq.gt is not None:
        a = ate(times, poses[:, :3, 3], seq.gt)
        res["ate"] = {k: v for k, v in a.items() if k not in ("R", "t")}
        res["rpe_1s"] = rpe(times, poses, seq.gt, delta=1.0)
        print(f"ATE RMSE {a['rmse'] * 100:.2f} cm (mean {a['mean'] * 100:.2f}, max {a['max'] * 100:.2f}, {a['pairs']} poses)  "
              f"RPE/1s {res['rpe_1s']['trans_rmse'] * 100:.2f} cm, {res['rpe_1s']['rot_rmse_deg']:.2f} deg  "
              f"lost {stats['lost']}  {stats['fps']:.1f} fps", flush=True)
    if args.mesh:
        verts, faces, colors = volume.mesh()
        write_ply(os.path.join(args.out, "mesh.ply"), verts, faces, colors)
        res["mesh"] = {"vertices": int(len(verts)), "faces": int(len(faces))}
        print(f"mesh: {len(verts)} vertices, {len(faces)} faces")
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
