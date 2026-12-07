"""Minimal binary PLY writer / reader for triangle meshes with vertex colours."""
from __future__ import annotations

import numpy as np


def write_ply(path: str, verts: np.ndarray, faces: np.ndarray, colors: np.ndarray | None = None) -> None:
    v = np.zeros(len(verts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    v["x"], v["y"], v["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    c = np.clip(colors, 0, 255).astype(np.uint8) if colors is not None else np.full((len(verts), 3), 200, np.uint8)
    v["r"], v["g"], v["b"] = c[:, 0], c[:, 1], c[:, 2]
    f = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
    f["n"], f["i"] = 3, faces
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
                  f"property uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(f)}\n"
                  "property list uchar int vertex_indices\nend_header\n").encode())
        fh.write(v.tobytes())
        fh.write(f.tobytes())
