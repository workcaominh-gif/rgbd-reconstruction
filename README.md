# rgbdrec: RGB-D camera tracking and volumetric reconstruction, no learning

A handheld RGB-D sensor (here a Kinect from the TUM RGB-D benchmark) is moved around a scene. This code
estimates the camera pose of every frame and fuses all depth images into one coloured 3D surface. It is
plain PyTorch (CPU or Apple MPS): there are no learned components and no pretrained weights.

- **Tracking**: projective point-to-plane ICP on a 3-level depth pyramid, either frame-to-frame (`f2f`) or
  frame-to-model (`f2m`, the surface ray-cast from the fused volume, as in KinectFusion). An optional
  photometric (intensity) term can be added (`--w_rgb`).
- **Fusion**: a dense truncated signed distance function (TSDF) volume with running weighted averages of
  distance and colour; the mesh is extracted with marching cubes.
- **Evaluation**: ATE and RPE exactly as defined for the TUM RGB-D benchmark.

## Results (TUM RGB-D `freiburg1_desk`, all 573 associated frames)

**Only one sequence (fr1/desk) was evaluated, so this is not a benchmark-wide comparison.** ICL-NUIM surface
accuracy was not measured (the data was not downloaded). `sample_mesh` / `surface_error` exist in
`evaluation.py` and are unit-tested on synthetic data only.

Protocol shared by every row: intrinsics preset `tum` (525, 525, 319.5, 239.5), voxel 0.02 m, truncation 0.06 m,
volume 7.68 x 5.12 x 7.68 m centred 1.5 m in front of the first camera, max depth 4 m, ICP iterations 10/5/4
(coarse to fine), distance threshold 0.10 m, initial guess = previous pose. ATE: rigid alignment (no scale),
RMSE over 572 associated poses. RPE: over 1 s, RMSE, 534 pairs. "Lost" = frames where tracking failed (see
Tracking failures).

| Config | ATE RMSE (cm) | RPE 1 s (cm, deg) | Lost | fps | Device | Peak memory |
|---|---|---|---|---|---|---|
| f2f | 8.25 | 6.47, 3.75 | 0 | 3.0 | MPS | not measured |
| f2m | 6.10 | 6.43, 4.55 | 0 | 1.4 | MPS | not measured |
| f2m, `--mesh` (rerun, source of the media) | 6.09 | 6.47, 4.60 | 0 | 1.5 | CPU | 3.3 GB |
| f2m + photometric, w_rgb 0.03 | 6.70 | 6.61, 4.51 | 0 | 1.1 | CPU | 2.7 GB |
| f2m + photometric, w_rgb 0.1 | 70.00 | 29.17, 12.25 | 118 | 0.7 | MPS (3 jobs sharing the machine) | not measured |
| f2m + photometric, w_rgb 0.3 | 9.01 | 4.77, 2.29 | 0 | 1.1 | CPU | 2.0 GB |

Notes on the table:
- fps is wall-clock for the whole run (loading, tracking, fusion) on one Apple-silicon laptop; runs shared the
  machine with other work at times, so treat fps as rough. Peak memory is the `MEM` column of `top` for the
  process (`scripts/guarded.sh`); for the first three MPS rows it was not sampled.
- Memory on a 60-frame prefix (`--limit 60 --mesh`): MPS 4.2 GB, MPS with per-frame `torch.mps.empty_cache()`
  3.4 GB, CPU 2.4 GB. Photometric rows and the media mesh run therefore used `--device cpu`. CPU and MPS give
  the same trajectory to within 0.01 cm ATE here (6.09 vs 6.10).
- **The photometric term did not improve ATE and is not part of the headline result.** w_rgb 0.03 and 0.3 lost
  no frames and gave ATE 6.70 and 9.01 cm (worse than 6.10), though 0.3 has the lowest 1 s RPE of all rows
  (4.77 cm, 2.29 deg), i.e. less local but more global error; why was not investigated. w_rgb 0.1 tracked fine
  until frame 316 (ATE of the first 316 frames 8.28 cm, versus 7.51 cm for plain f2m), then lost 118
  consecutive frames (317 to 434), after which the pose is held and nothing is fused. It resumed
  tracking at frame 435 but with an offset (ATE over the whole run 70 cm). The cause was not resolved. What was
  checked: the analytic photometric Jacobian matches finite differences (ratio of predicted to actual
  intensity change 0.8 to 1.04 over all six twist directions, frames 5 to 6, levels 0 and 2), so there is
  no sign or scale bug in it. The weighting is badly scaled: the per-point information of the photometric term
  (intensity per metre) is about 400 times that of the geometric term (traces measured on frame pairs
  5-6 and 150-151), and the weight is squared on top. w_rgb 0.1 is therefore about 4 times and 0.3 about 40
  times the geometric weight. 0.03 was chosen from that ratio, not from ATE. Weights tried: 0.03, 0.1, 0.3
  (all reported). Brightness changes (auto-exposure), RGB-depth misregistration and motion blur are plausible
  further causes (UNVERIFIED).
- Each f2m ATE of about 6 cm is made of a long good stretch and one bad stretch: mean error per 50 poses
  is 2 to 7 cm except frames 150 to 200 (13.6 cm; the estimated rotation there is about 2 deg/frame, the fastest
  stretch), and the error shrinks again afterwards when the camera returns to earlier parts of the model
  (no explicit loop closure exists).

### Published numbers for context (fr1/desk ATE RMSE, cm)

Taken from the papers as stated; the protocols (intrinsics, frames used, whether keyframes or a map are
used) differ from ours, so these are context, not a like-for-like comparison.

| Method | ATE RMSE (cm) | Source |
|---|---|---|
| ORB-SLAM2 | 1.6 | Mur-Artal & Tardos, IEEE T-RO 2017, Table III |
| ElasticFusion | 2.0 | Whelan et al., RSS 2015, Table I (reported in metres there) |
| ElasticFusion, own frame-to-model variant | 2.2 | same table |
| NICE-SLAM | 2.7 | Zhu et al., CVPR 2022, Table 2 |
| SplaTAM | 3.35 | Keetha et al., CVPR 2024, Table 1 |
| Kintinuous | 3.7 | Whelan et al., RSS 2015, Table I |

**Our best honest number (f2m, 6.1 cm) is worse than all of these (1.6 to 3.7 cm).** There is no loop closure,
no pose-graph optimisation and no relocalisation here, and no tuning of the geometry parameters was done
against this sequence.

## Media

`media/` (rendered from the f2m `--mesh` run by `scripts/render_media.py`):

- `mesh_view1.png` to `mesh_view4.png`: coloured mesh (94,650 vertices, 177,563 faces), z-buffered point-splat
  renders from the first camera and three oblique/top views. The renderer is simple, so surfaces look
  hatched and gappy; that is the renderer, and the mesh also has holes where the sensor saw nothing.
- `trajectory_topdown.png`: estimate versus ground truth, top-down, after the rigid alignment used by ATE.
- `tracking.mp4`: colour and depth input next to the growing estimated trajectory (grey = ground truth). It
  shows tracking, not the growing reconstruction.

`mesh.ply` (3.7 MB) is not committed (`.gitignore`); regenerate it with the command below.

![view 2](media/mesh_view2.png)
![trajectory](media/trajectory_topdown.png)

## Method and references

- **KinectFusion**: R. Newcombe et al., "KinectFusion: Real-time dense surface mapping and tracking", ISMAR 2011
  (frame-to-model tracking against the ray-cast volume, projective data association).
- **TSDF fusion**: B. Curless and M. Levoy, "A volumetric method for building complex models from range images",
  SIGGRAPH 1996.
- **Point-to-plane ICP linearisation**: K.-L. Low, "Linear least-squares optimization for point-to-plane ICP
  surface registration", UNC technical report, 2004.
- **Photometric term**: F. Steinbruecker, J. Sturm, D. Cremers, "Real-time visual odometry from dense RGB-D
  images", ICCV Workshops 2011; related colored ICP: J. Park, Q.-Y. Zhou, V. Koltun, "Colored point cloud
  registration revisited", ICCV 2017. (This repo's photometric term is a simple intensity residual added to the
  ICP normal equations, not a faithful reimplementation of either.)
- **Benchmark and metrics**: J. Sturm et al., "A benchmark for the evaluation of RGB-D SLAM systems", IROS 2012.

Implementation notes (`src/rgbdrec/`): `icp.py` (pyramid ICP, optional photometric term), `tsdf.py` (volume, integration,
ray-casting, marching cubes), `pipeline.py` (tracking and fusion loop), `evaluation.py` (ATE, RPE, surface error),
`dataset.py` (TUM format, timestamp association), `tests/` (analytic synthetic room with exact ground truth).

### Tracking failures

The default initial guess is the previous pose. A constant-velocity guess is available (`--init velocity`) but
is off by default: on the jerky handheld motion of fr1/desk it overshoots, ICP loses all inliers and the old
fallback then compounded the bad velocity until the poses overflowed. Now, when ICP fails, or returns a
step larger than 15 cm or 15 deg between consecutive frames, the previous pose is kept, the frame is counted as
lost and it is not fused into the volume. There is no relocalisation, so a long failure leaves the model
frozen until the camera happens to come back into view of it.

## Ablations measured on synthetic data (unit tests, not the real sequence)

On the analytic room (`tests/synthetic.py`, 30 frames, exact ground truth, `--init velocity`, smooth motion) f2f
reached 0.15 mm ATE and f2m 1.29 mm in an earlier session (not re-run in this one); the tests assert below 5 mm. Synthetic numbers are not
real-sensor results. The tests also check the failure path (an all-zero depth frame keeps the pose and is not
fused) and the step-size rejection.

## Reproduce

```bash
pip install -e .[dev]            # torch, numpy, scipy, opencv, scikit-image, matplotlib, imageio, imageio-ffmpeg
python -m pytest -q              # 11 tests
D=/path/to/rgbd_dataset_freiburg1_desk     # TUM RGB-D fr1/desk, with rgb.txt, depth.txt, groundtruth.txt
python scripts/run_sequence.py --root $D --preset tum --mode f2f --out results/fr1_desk_f2f
python scripts/run_sequence.py --root $D --preset tum --mode f2m --out results/fr1_desk_f2m
python scripts/run_sequence.py --root $D --preset tum --mode f2m --device cpu --mesh --out results/fr1_desk_f2m_mesh
python scripts/run_sequence.py --root $D --preset tum --mode f2m --device cpu --w_rgb 0.03 --out results/fr1_desk_f2m_rgb0.03
python scripts/run_sequence.py --root $D --preset tum --mode f2m --w_rgb 0.1  --out results/fr1_desk_f2m_rgb0.1
python scripts/run_sequence.py --root $D --preset tum --mode f2m --device cpu --w_rgb 0.3 --out results/fr1_desk_f2m_rgb0.3
python scripts/render_media.py --root $D --run results/fr1_desk_f2m_mesh --out media
```

Each run writes `trajectory.txt` (TUM format) and `metrics.json`; stdout and logs are in `results/*.log`.
`scripts/guarded.sh <log> <limit_MB> <command...>` runs a command and kills it by its own PID if its memory passes the limit.

## Limitations

- One sequence only; no ICL-NUIM, no other TUM sequences, no surface-accuracy measurement.
- ATE is 6.1 cm, worse than the published fr1/desk results quoted above (1.6 to 3.7 cm).
- No loop closure, no relocalisation, no global optimisation. Drift accumulates; tracking failure is only held, not recovered.
- The photometric term is unresolved (see above) and hurts; it should be treated as experimental.
- Fixed-size dense volume (7.68 x 5.12 x 7.68 m at 2 cm): memory-hungry, scene must fit.
- The first frame defines the world; there is no gravity alignment or scale handling.
- Speed (1 to 3 fps) is far from real-time; PyTorch ops without custom kernels.
- RPE of about 6.4 cm per second is large; it was not investigated further (the ground-truth timestamps were associated within 0.02 s).
- Poor-texture or flat views (as in the synthetic room) can let ICP slide along a plane; this was observed on synthetic data with the previous-pose guess, where a 0.5 m step was caught by the step-size check.
