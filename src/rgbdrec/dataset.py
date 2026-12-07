"""Sequences in the TUM RGB-D file format (also used by the ICL-NUIM PNG release).

A sequence folder holds `rgb.txt` and `depth.txt` (timestamp, file name), the images, and optionally
`groundtruth.txt` (timestamp tx ty tz qx qy qz qw). Colour and depth are not captured at the same
instant, so they are paired by timestamp exactly as the benchmark's `associate.py` does: all pairs
closer than `max_diff` seconds, closest first, each timestamp used once.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 480

    def scaled(self, level: int) -> "Intrinsics":
        """Intrinsics of pyramid level `level` (each level halves the image; pixel centres at integers)."""
        s = 2 ** level
        return Intrinsics(self.fx / s, self.fy / s, (self.cx + 0.5) / s - 0.5, (self.cy + 0.5) / s - 0.5,
                          self.width // s, self.height // s)


# TUM: the dataset page recommends the ROS default parameters for the pre-registered depth images.
# ICL-NUIM: the renderer uses fy = -480; the PNG release is stored top-down, so +480 is used here and the
# resulting mirror in y is handled when comparing with the ground-truth model (see evaluation.py).
PRESETS = {
    "tum": Intrinsics(525.0, 525.0, 319.5, 239.5),
    "tum_fr1": Intrinsics(517.3, 516.5, 318.6, 255.3),
    "tum_fr2": Intrinsics(520.9, 521.0, 325.1, 249.7),
    "tum_fr3": Intrinsics(535.4, 539.2, 320.1, 247.6),
    "icl": Intrinsics(481.2, 480.0, 319.5, 239.5),
}


def read_file_list(path: str) -> dict[float, list[str]]:
    out = {}
    with open(path) as f:
        for line in f:
            line = line.replace(",", " ").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            out[float(parts[0])] = parts[1:]
    return out


def associate(first: list[float], second: list[float], max_diff: float = 0.02, offset: float = 0.0) -> list[tuple[float, float]]:
    """Greedy closest-first timestamp matching (same rule as the benchmark's associate.py)."""
    a = np.asarray(sorted(first))
    b = np.asarray(sorted(second))
    cand = []
    lo = np.searchsorted(b + offset, a - max_diff, side="left")
    hi = np.searchsorted(b + offset, a + max_diff, side="right")
    for i, (l, h) in enumerate(zip(lo, hi)):
        for j in range(l, h):
            d = abs(a[i] - (b[j] + offset))
            if d < max_diff:
                cand.append((d, i, j))
    cand.sort()
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in cand:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((float(a[i]), float(b[j])))
    pairs.sort()
    return pairs


class Sequence:
    def __init__(self, root: str, intrinsics: Intrinsics, depth_scale: float = 5000.0, max_diff: float = 0.02,
                 stride: int = 1, limit: int = 0):
        self.root, self.K, self.depth_scale = root, intrinsics, depth_scale
        if os.path.exists(os.path.join(root, "associations.txt")):       # ICL-NUIM: index depth index rgb
            self.frames = []
            with open(os.path.join(root, "associations.txt")) as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 4:
                        self.frames.append((float(p[0]), p[3], p[1]))
        else:
            rgb = read_file_list(os.path.join(root, "rgb.txt"))
            depth = read_file_list(os.path.join(root, "depth.txt"))
            # the depth timestamp is the frame's time: geometry comes from the depth image
            self.frames = [(td, rgb[tr][0], depth[td][0]) for td, tr in associate(list(depth), list(rgb), max_diff)]
        self.frames = self.frames[::stride]
        if limit:
            self.frames = self.frames[:limit]
        gt = os.path.join(root, "groundtruth.txt")
        self.gt = np.loadtxt(gt, comments="#") if os.path.exists(gt) else None

    def __len__(self) -> int:
        return len(self.frames)

    def timestamp(self, i: int) -> float:
        return self.frames[i][0]

    def depth(self, i: int) -> np.ndarray:
        """Depth in metres as float32, 0 where the sensor returned nothing."""
        d = cv2.imread(os.path.join(self.root, self.frames[i][2]), cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32) / self.depth_scale

    def color(self, i: int) -> np.ndarray:
        """RGB uint8 [H, W, 3]."""
        return cv2.cvtColor(cv2.imread(os.path.join(self.root, self.frames[i][1])), cv2.COLOR_BGR2RGB)
