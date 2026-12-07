"""Pack the fused mesh and the camera paths for the browser viewer in docs/viewer/.

mesh.bin layout (little endian): uint32 n_vertices, uint32 n_faces, float32 bbox_min[3], float32 bbox_max[3],
uint16 positions[n_vertices*3] (quantised to the bounding box), uint8 colours[n_vertices*3], padding to 4 bytes,
uint32 indices[n_faces*3].  paths.json: estimated path and ground-truth path (aligned into the estimate's frame
with the same rigid transform ATE uses), in metres, every 2nd frame.

    python scripts/export_viewer.py --mesh results/fr1_desk_f2m_mesh/mesh.ply \
        --traj results/fr1_desk_f2m_mesh/trajectory.txt --root DATA/rgbd_dataset_freiburg1_desk --out docs/viewer
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rgbdrec.dataset import PRESETS, Sequence  # noqa: E402
from rgbdrec.evaluation import ate  # noqa: E402


def read_ply(path):
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        h = header.decode()
        nv = int(h.split("element vertex ")[1].split()[0])
        nf = int(h.split("element face ")[1].split()[0])
        v = np.frombuffer(f.read(nv * 15), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        fc = np.frombuffer(f.read(nf * 13), dtype=[("n", "u1"), ("i", "<i4", 3)])
    assert (fc["n"] == 3).all()
    return v["p"].astype(np.float64), v["c"].copy(), fc["i"].astype(np.uint32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p, c, idx = read_ply(a.mesh)
    lo, hi = p.min(0), p.max(0)
    q = np.round((p - lo) / (hi - lo) * 65535).astype("<u2")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "mesh.bin"), "wb") as f:
        f.write(np.array([len(p), len(idx)], "<u4").tobytes())
        f.write(np.concatenate([lo, hi]).astype("<f4").tobytes())
        f.write(q.tobytes())
        f.write(c.tobytes())
        f.write(b"\0" * ((-f.tell()) % 4))
        f.write(idx.astype("<u4").tobytes())
    est = np.loadtxt(a.traj)
    seq = Sequence(a.root, PRESETS["tum"])
    r = ate(est[:, 0], est[:, 1:4], seq.gt)
    R, t = r["R"], r["t"]                                  # est -> gt
    gt = seq.gt[(seq.gt[:, 0] >= est[0, 0] - 0.05) & (seq.gt[:, 0] <= est[-1, 0] + 0.05)]
    gt_in_est = (gt[:, 1:4] - t) @ R                       # inverse rigid transform, row vectors
    out = {"estimate": np.round(est[::2, 1:4], 4).tolist(), "truth": np.round(gt_in_est[::8], 4).tolist(),
           "ate_rmse_cm": round(r["rmse"] * 100, 2), "frames": int(len(est)), "vertices": int(len(p)), "faces": int(len(idx))}
    with open(os.path.join(a.out, "paths.json"), "w") as f:
        json.dump(out, f)
    print({k: v for k, v in out.items() if not isinstance(v, list)}, "mesh.bin", os.path.getsize(os.path.join(a.out, "mesh.bin")), "bytes")


if __name__ == "__main__":
    main()
