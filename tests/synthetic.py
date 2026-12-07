"""An analytic test scene: the inside of a box-shaped room, rendered to depth images from known poses."""
import numpy as np

from rgbdrec import se3
from rgbdrec.dataset import Intrinsics

ROOM_MIN = np.array([-2.0, -1.4, -1.0])
ROOM_MAX = np.array([2.2, 1.6, 3.0])


BOXES = [  # solid boxes inside the room: (min corner, max corner). They give surfaces in all three directions.
    (np.array([-1.2, 0.6, 1.6]), np.array([-0.3, 1.6, 2.4])),
    (np.array([0.5, 0.2, 1.9]), np.array([1.3, 1.6, 2.6])),
    (np.array([-0.5, 1.1, 0.9]), np.array([0.4, 1.6, 1.5])),
]
START = se3.exp(np.array([0.25, -0.3, 0.0, 0.0, 0.0, 0.0]))   # look down and to the side: walls, floor and boxes in view


def render_depth(T_wc: np.ndarray, K: Intrinsics) -> np.ndarray:
    """z-depth of the room walls and the boxes seen from pose T_wc."""
    v, u = np.meshgrid(np.arange(K.height), np.arange(K.width), indexing="ij")
    d_cam = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, dtype=float)], -1)
    d = d_cam @ T_wc[:3, :3].T
    o = T_wc[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = 1.0 / d
        lo, hi = (ROOM_MIN - o) * inv_d, (ROOM_MAX - o) * inv_d
        t = np.maximum(lo, hi).min(-1)                       # the camera is inside the room: exit distance
        for bmin, bmax in BOXES:                             # outside a box: entry distance (slab test)
            lo, hi = (bmin - o) * inv_d, (bmax - o) * inv_d
            t_in, t_out = np.minimum(lo, hi).max(-1), np.maximum(lo, hi).min(-1)
            hit = (t_in < t_out) & (t_in > 0)
            t = np.where(hit & (t_in < t), t_in, t)
    return t.astype(np.float32)     # d_cam has z = 1, so the ray parameter is the z-depth


def distance_to_scene(points: np.ndarray) -> np.ndarray:
    """Unsigned distance from points [N,3] to the nearest scene surface (walls or box faces)."""
    d = np.minimum(np.abs(points - ROOM_MIN), np.abs(points - ROOM_MAX)).min(1)
    for bmin, bmax in BOXES:
        outside = np.maximum(np.maximum(bmin - points, points - bmax), 0)
        d_out = np.linalg.norm(outside, axis=1)
        d_in = np.minimum(points - bmin, bmax - points).min(1)       # > 0 only inside the box
        d = np.minimum(d, np.where(d_out > 0, d_out, np.abs(d_in)))
    return d


def trajectory(n: int) -> list[np.ndarray]:
    poses = []
    for i in range(n):
        a = i / max(n - 1, 1)
        twist = np.array([0.10 * np.sin(2 * np.pi * a), 0.25 * a, 0.05 * np.sin(np.pi * a),
                          0.30 * a, 0.10 * np.sin(2 * np.pi * a), 0.20 * a])
        poses.append(START @ se3.exp(twist))
    return poses


class SyntheticSequence:
    """Same interface as rgbdrec.dataset.Sequence."""

    def __init__(self, n: int = 30, K: Intrinsics | None = None):
        self.K = K or Intrinsics(262.5, 262.5, 159.5, 119.5, 320, 240)
        self.poses = trajectory(n)
        self.gt = np.array([[i * 0.1, *se3.pose_to_tum(T)] for i, T in enumerate(self.poses)])

    def __len__(self):
        return len(self.poses)

    def timestamp(self, i):
        return i * 0.1

    def depth(self, i):
        return render_depth(self.poses[i], self.K)

    def color(self, i):
        return np.zeros((self.K.height, self.K.width, 3), dtype=np.uint8)
