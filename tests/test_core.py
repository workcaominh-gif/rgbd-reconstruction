import numpy as np
import torch

from rgbdrec import se3
from rgbdrec.camera import frame_pyramid, normal_map, vertex_map
from rgbdrec.dataset import Intrinsics, associate
from rgbdrec.evaluation import ate, rigid_align, rpe, sample_mesh, surface_error
from rgbdrec.icp import ICPConfig
from rgbdrec.pipeline import Config, make_volume, run
from synthetic import SyntheticSequence, distance_to_scene

CPU = torch.device("cpu")


def test_se3_exp_inverse_and_quaternions():
    rng = np.random.default_rng(0)
    for _ in range(20):
        xi = rng.normal(size=6) * 0.7
        T = se3.exp(xi)
        assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(T[:3, :3]), 1)
        assert np.allclose(se3.exp(-xi) @ T, np.eye(4), atol=1e-12)
        assert np.allclose(se3.inv(T) @ T, np.eye(4), atol=1e-12)
        assert np.allclose(se3.pose_from_tum(se3.pose_to_tum(T)), T, atol=1e-12)


def test_associate_matches_closest_first_and_once():
    a, b = [0.00, 0.10, 0.20, 0.30], [0.011, 0.095, 0.26, 0.50]
    assert associate(a, b, 0.02) == [(0.0, 0.011), (0.1, 0.095)]
    assert associate([0.0, 0.01], [0.004], 0.02) == [(0.0, 0.004)]       # one partner only, the closer one


def test_ate_is_zero_under_any_rigid_motion_and_measures_noise():
    rng = np.random.default_rng(1)
    t = np.arange(200) * 0.05
    gt_xyz = np.cumsum(rng.normal(size=(200, 3)) * 0.02, axis=0)
    gt = np.column_stack([t, gt_xyz, np.tile([0, 0, 0, 1.0], (200, 1))])
    T = se3.exp(rng.normal(size=6))
    est = gt_xyz @ T[:3, :3].T + T[:3, 3]
    assert ate(t, est, gt)["rmse"] < 1e-9
    noisy = est + rng.normal(size=est.shape) * 0.03
    r = ate(t + 0.004, noisy, gt)                                           # small clock offset still associates
    assert 0.045 < r["rmse"] < 0.058 and r["pairs"] == 200                  # sigma * sqrt(3) = 0.052
    R, tr = rigid_align(est, gt_xyz)
    assert np.allclose(est @ R.T + tr, gt_xyz, atol=1e-9)


def test_rpe_zero_for_rigidly_moved_trajectory():
    seq = SyntheticSequence(40)
    t = seq.gt[:, 0]
    world = se3.exp(np.array([0.2, -0.1, 0.3, 1.0, 2.0, 3.0]))
    est = np.stack([world @ T for T in seq.poses])
    r = rpe(t, est, seq.gt, delta=1.0)
    assert r["pairs"] > 10 and r["trans_rmse"] < 1e-9 and r["rot_rmse_deg"] < 1e-5


def test_vertex_and_normal_maps_on_a_plane():
    K = Intrinsics(100.0, 100.0, 31.5, 23.5, 64, 48)
    depth = torch.full((48, 64), 2.0)
    v = vertex_map(depth, K)
    assert torch.allclose(v[..., 2], depth) and abs(float(v[24, 32, 0]) - 0.01) < 1e-6
    n, ok = normal_map(v)
    assert ok[1:-1, 1:-1].all() and torch.allclose(n[ok], torch.tensor([0.0, 0.0, -1.0]).expand(int(ok.sum()), 3), atol=1e-5)


def test_fusion_then_raycast_reproduces_the_depth_image():
    seq = SyntheticSequence(1)
    cfg = Config(voxel=0.04, trunc=0.12, size=(6.4, 6.4, 6.4), centre=(0.0, 0.0, 1.0), fuse_color=False)
    vol = make_volume(cfg, CPU)
    T = torch.from_numpy(seq.poses[0]).float()
    depth = torch.from_numpy(seq.depth(0))
    for _ in range(3):
        assert vol.integrate(depth, seq.K, T, far=6.0) > 0
    vert, norm, ok = vol.raycast(seq.K, T, far=6.0)
    assert ok.float().mean() > 0.8
    cam = (vert - T[:3, 3]) @ T[:3, :3]                                     # back to the camera frame
    err = (cam[..., 2] - depth).abs()[ok]
    assert err.mean() < 0.01 and err.quantile(0.95) < 0.03                  # metres, with 4 cm voxels
    assert (norm[ok].norm(dim=-1) - 1).abs().max() < 1e-4
    inward = -(norm[ok] * (vert[ok] - T[:3, 3])).sum(-1)                    # normals face the camera
    assert (inward > 0).float().mean() > 0.99
    verts, faces, _ = vol.mesh(min_weight=1.0)
    assert len(faces) > 100
    assert distance_to_scene(verts).mean() < 0.01                           # the mesh lies on the true surfaces


def _run(mode, n=30):
    seq = SyntheticSequence(n)
    cfg = Config(mode=mode, voxel=0.04, trunc=0.12, size=(6.4, 6.4, 6.4), centre=(0.0, 0.0, 1.0), max_depth=6.0, fuse_color=False,
                 smooth=False, init="velocity", icp=ICPConfig(min_inliers=200))   # smooth synthetic motion: constant velocity is a good guess
    times, poses, vol, stats = run(seq, cfg, CPU, log_every=0)
    return seq, ate(times, poses[:, :3, 3], seq.gt), stats, poses


def test_frame_to_model_tracking_recovers_the_synthetic_trajectory():
    seq, r, stats, poses = _run("f2m")
    assert stats["lost"] == 0
    assert r["rmse"] < 0.005, r["rmse"]                                     # 5 mm on a 4 cm voxel grid, 320x240 images
    gt_last = se3.inv(seq.poses[0]) @ seq.poses[-1]                         # ground truth in the first-camera frame
    drift = np.linalg.norm(poses[-1][:3, 3] - gt_last[:3, 3])               # no alignment involved
    assert drift < 0.01, drift


def test_frame_to_frame_tracking_recovers_the_synthetic_trajectory():
    _, r, stats, _ = _run("f2f")
    assert stats["lost"] == 0 and r["rmse"] < 0.005, r["rmse"]


def test_surface_error_of_sampled_mesh_is_zero_and_grows_with_offset():
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    gt = sample_mesh(verts, faces, 200_000)
    assert np.allclose(gt[:, 2], 0) and gt[:, :2].min() >= 0 and gt[:, :2].max() <= 1
    pts = sample_mesh(verts, faces, 2_000, seed=1)
    assert surface_error(pts, gt)["mean"] < 0.005
    assert abs(surface_error(pts + [0, 0, 0.05], gt)["mean"] - 0.05) < 0.002


class _WithBlankFrame(SyntheticSequence):
    """Frame 5 has no depth at all (sensor dropout)."""
    def depth(self, i):
        d = super().depth(i)
        return np.zeros_like(d) if i == 5 else d


def test_blank_depth_frame_keeps_previous_pose_is_counted_lost_and_not_fused():
    for mode in ("f2m", "f2f"):
        seq = _WithBlankFrame(30)
        cfg = Config(mode=mode, voxel=0.04, trunc=0.12, size=(6.4, 6.4, 6.4), centre=(0.0, 0.0, 1.0), max_depth=6.0,
                     fuse_color=False, smooth=False, init="velocity", icp=ICPConfig(min_inliers=200))
        times, poses, vol, stats = run(seq, cfg, CPU, log_every=0)
        assert stats["lost"] == 1, (mode, stats["lost"])
        assert np.all(np.isfinite(poses))
        assert np.allclose(poses[5], poses[4])                              # held, not extrapolated
        assert ate(times, poses[:, :3, 3], seq.gt)["rmse"] < 0.02           # tracking recovers on frame 6


def test_implausibly_large_step_is_rejected():
    from rgbdrec.pipeline import _sane_step
    cfg = Config()
    assert _sane_step(np.eye(4), se3.exp(np.array([0, 0, 0, 0.05, 0, 0])), cfg)
    assert not _sane_step(np.eye(4), se3.exp(np.array([0, 0, 0, 0.5, 0, 0])), cfg)
    assert not _sane_step(np.eye(4), se3.exp(np.array([0, 0.4, 0, 0, 0, 0])), cfg)
    assert not _sane_step(np.eye(4), np.full((4, 4), np.nan), cfg)
