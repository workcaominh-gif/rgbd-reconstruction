"""Truncated signed distance volume: fusion (Curless & Levoy 1996), raycasting (KinectFusion,
Newcombe et al. 2011, sections 3.3-3.4) and mesh extraction.

The volume is a dense grid stored flat. It is split into blocks of 16^3 voxels and only the blocks
that can be seen by the current camera are touched during fusion, which keeps a room-sized volume
at 1-2 cm resolution fast.
"""
from __future__ import annotations

import numpy as np
import torch

from .dataset import Intrinsics

BLOCK = 16


class TSDFVolume:
    def __init__(self, origin, dims, voxel: float, trunc: float, device: torch.device, with_color: bool = True):
        """origin: world position of voxel (0,0,0)'s centre; dims: voxels per axis (multiples of 16)."""
        self.device = device
        self.voxel, self.trunc = float(voxel), float(trunc)
        self.dims = tuple(int(d) for d in dims)
        assert all(d % BLOCK == 0 for d in self.dims)
        self.origin = torch.tensor(origin, dtype=torch.float32, device=device)
        X, Y, Z = self.dims
        n = X * Y * Z
        self.tsdf = torch.ones(n, dtype=torch.float32, device=device)
        self.weight = torch.zeros(n, dtype=torch.float32, device=device)
        self.color = torch.zeros(n, 3, dtype=torch.float32, device=device) if with_color else None
        bx, by, bz = torch.meshgrid(*[torch.arange(0, d, BLOCK, device=device) for d in self.dims], indexing="ij")
        self.block_ijk = torch.stack([bx, by, bz], -1).reshape(-1, 3)                       # first voxel of each block
        self.block_centre = self.origin + (self.block_ijk.float() + (BLOCK - 1) / 2) * self.voxel
        self.block_radius = BLOCK * self.voxel * 3 ** 0.5 / 2
        ox, oy, oz = torch.meshgrid(*[torch.arange(BLOCK, device=device)] * 3, indexing="ij")
        self.local_ijk = torch.stack([ox, oy, oz], -1).reshape(-1, 3)

    # ------------------------------------------------------------------------------------------
    def _flat(self, ijk: torch.Tensor) -> torch.Tensor:
        return (ijk[..., 0] * self.dims[1] + ijk[..., 1]) * self.dims[2] + ijk[..., 2]

    def visible_blocks(self, K: Intrinsics, T_cw: torch.Tensor, near: float, far: float) -> torch.Tensor:
        c = self.block_centre @ T_cw[:3, :3].T + T_cw[:3, 3]
        r = self.block_radius
        z = c[:, 2]
        zc = z.clamp(min=1e-3)
        mu, mv = r * K.fx / zc, r * K.fy / zc
        u, v = K.fx * c[:, 0] / zc + K.cx, K.fy * c[:, 1] / zc + K.cy
        keep = (z > near - r) & (z < far + r) & (u > -mu) & (u < K.width + mu) & (v > -mv) & (v < K.height + mv)
        return keep.nonzero(as_tuple=True)[0]

    @torch.no_grad()
    def integrate(self, depth: torch.Tensor, K: Intrinsics, T_wc: torch.Tensor, color: torch.Tensor | None = None,
                  near: float = 0.3, far: float = 4.0, max_weight: float = 100.0, chunk_blocks: int = 1500) -> int:
        """Fuse one depth image [H,W] in metres taken from pose T_wc (camera -> world). Returns voxels updated."""
        T_cw = torch.linalg.inv(T_wc.cpu()).to(self.device)
        blocks = self.visible_blocks(K, T_cw, near, far)
        R, t = T_cw[:3, :3], T_cw[:3, 3]
        updated = 0
        for s in range(0, len(blocks), chunk_blocks):
            ijk = (self.block_ijk[blocks[s:s + chunk_blocks]].unsqueeze(1) + self.local_ijk.unsqueeze(0)).reshape(-1, 3)
            p = (self.origin + ijk.float() * self.voxel) @ R.T + t
            z = p[:, 2]
            ok = z > near
            u = torch.round(K.fx * p[:, 0] / z.clamp(min=1e-3) + K.cx).long()
            v = torch.round(K.fy * p[:, 1] / z.clamp(min=1e-3) + K.cy).long()
            ok &= (u >= 0) & (u < K.width) & (v >= 0) & (v < K.height)
            d = depth[v.clamp(0, K.height - 1), u.clamp(0, K.width - 1)]
            sdf = d - z
            ok &= (d > near) & (d < far) & (sdf > -self.trunc)
            idx = self._flat(ijk[ok])
            f = (sdf[ok] / self.trunc).clamp(max=1.0)
            w_old = self.weight[idx]
            w_new = w_old + 1.0
            self.tsdf[idx] = (self.tsdf[idx] * w_old + f) / w_new
            if color is not None and self.color is not None:
                near_surface = f.abs() < 1.0
                c = color[v[ok], u[ok]]
                blend = torch.where(near_surface.unsqueeze(-1), (self.color[idx] * w_old.unsqueeze(-1) + c) / w_new.unsqueeze(-1), self.color[idx])
                self.color[idx] = blend
            self.weight[idx] = w_new.clamp(max=max_weight)
            updated += int(idx.numel())
        return updated

    # ------------------------------------------------------------------------------------------
    def _nearest(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """TSDF value and 'observed' flag of the voxel nearest to world points p [...,3]."""
        g = torch.round((p - self.origin) / self.voxel).long()
        dims = torch.tensor(self.dims, device=self.device)
        inside = ((g >= 0) & (g < dims)).all(-1)
        idx = self._flat(g.clamp(min=torch.zeros_like(dims), max=dims - 1))
        return self.tsdf[idx], inside & (self.weight[idx] > 0)

    def _trilinear(self, p: torch.Tensor):
        """Trilinear TSDF at world points p [N,3] -> (value, valid, gradient per metre).
        Valid only if all 8 corners of the cell are observed; the gradient is that of the interpolant."""
        g = (p - self.origin) / self.voxel
        g0 = torch.floor(g)
        f = g - g0
        g0 = g0.long()
        dims = torch.tensor(self.dims, device=self.device)
        ok = ((g0 >= 0) & (g0 + 1 < dims)).all(-1)
        g0 = g0.clamp(min=torch.zeros_like(dims), max=dims - 2)
        c = {}
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    idx = self._flat(g0 + torch.tensor([dx, dy, dz], device=self.device))
                    c[dx, dy, dz] = self.tsdf[idx]
                    ok = ok & (self.weight[idx] > 0)
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        wx, wy, wz = (1 - fx, fx), (1 - fy, fy), (1 - fz, fz)
        val = sum(wx[i] * wy[j] * wz[k] * c[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1))
        gx = sum(wy[j] * wz[k] * (c[1, j, k] - c[0, j, k]) for j in (0, 1) for k in (0, 1))
        gy = sum(wx[i] * wz[k] * (c[i, 1, k] - c[i, 0, k]) for i in (0, 1) for k in (0, 1))
        gz = sum(wx[i] * wy[j] * (c[i, j, 1] - c[i, j, 0]) for i in (0, 1) for j in (0, 1))
        return val, ok, torch.stack([gx, gy, gz], -1) / self.voxel

    @torch.no_grad()
    def raycast(self, K: Intrinsics, T_wc: torch.Tensor, near: float = 0.3, far: float = 4.5, chunk: int = 80_000):
        """Render the model from pose T_wc. Returns world-frame vertex map [H,W,3], normal map [H,W,3], valid [H,W].

        Rays are marched in steps of 0.6 x truncation with nearest-voxel lookups. The first crossing from
        positive (free space) to negative (behind the surface) is located by linear interpolation and then
        refined with two Newton steps on the trilinear TSDF; the normal is the gradient of that interpolant.
        """
        H, W = K.height, K.width
        dev = self.device
        T = T_wc.to(dev)
        v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
        dirs = torch.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, torch.ones_like(u)], -1).reshape(-1, 3) @ T[:3, :3].T   # per unit depth
        o = T[:3, 3]
        step = 0.6 * self.trunc
        ts = torch.arange(near, far, step, device=dev)
        vert = torch.zeros(H * W, 3, device=dev)
        norm = torch.zeros(H * W, 3, device=dev)
        valid = torch.zeros(H * W, dtype=torch.bool, device=dev)
        for s in range(0, H * W, chunk):
            d = dirs[s:s + chunk]
            val, obs = self._nearest(o + d.unsqueeze(1) * ts.view(1, -1, 1))            # [n, S]
            pos, neg = obs & (val > 0), obs & (val <= 0)
            cross = pos[:, :-1] & neg[:, 1:]                                              # free -> behind surface
            back = neg[:, :-1] & pos[:, 1:]                                               # leaving a surface from behind
            S = cross.shape[1]
            big = torch.full((1,), S, device=dev)
            first_cross = torch.where(cross.any(1), cross.float().argmax(1), big)
            first_back = torch.where(back.any(1), back.float().argmax(1), big)
            hit = (first_cross < S) & (first_cross < first_back)
            rows = hit.nonzero(as_tuple=True)[0]
            i = first_cross[hit]
            dh = d[hit]
            f0, f1 = val[rows, i], val[rows, i + 1]
            t_hit = ts[i] + step * f0 / (f0 - f1).clamp(min=1e-6)
            dn = dh / dh.norm(dim=-1, keepdim=True)
            good = torch.zeros_like(t_hit, dtype=torch.bool)
            for _ in range(2):
                f, okf, g = self._trilinear(o + dh * t_hit.unsqueeze(-1))
                slope = (g * dh).sum(-1)                                                  # d tsdf / d t along the ray (negative)
                t_new = t_hit - f / torch.clamp(slope, max=-0.2 / self.trunc)
                t_hit = torch.where(okf, torch.maximum(torch.minimum(t_new, t_hit + step), t_hit - step), t_hit)
            f, okf, g = self._trilinear(o + dh * t_hit.unsqueeze(-1))
            gn = g.norm(dim=-1, keepdim=True)
            n = g / gn.clamp(min=1e-6)
            good = okf & (f.abs() < 0.25) & (gn[:, 0] > 1e-6) & ((n * dn).sum(-1) < -0.05)   # on the surface, facing the camera
            vert[rows + s] = (o + dh * t_hit.unsqueeze(-1)) * good.unsqueeze(-1)
            norm[rows + s] = n * good.unsqueeze(-1)
            valid[rows + s] = good
        return vert.view(H, W, 3), norm.view(H, W, 3), valid.view(H, W)

    # ------------------------------------------------------------------------------------------
    def mesh(self, min_weight: float = 2.0):
        """Marching cubes on the observed region -> (vertices [N,3] world, faces [M,3], colours [N,3] 0..255).

        Unobserved voxels hold +1 (free), which would create a false back surface behind every real one.
        Every marching-cubes vertex lies on a grid edge; a face is kept only if, for each of its vertices,
        both voxels at the ends of that edge were observed at least `min_weight` times."""
        from skimage import measure

        X, Y, Z = self.dims
        w = self.weight.view(X, Y, Z).cpu().numpy()
        obs = np.argwhere(w >= min_weight)
        empty = (np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 3)))
        if len(obs) == 0:
            return empty
        lo = np.maximum(obs.min(0) - 1, 0)
        hi = np.minimum(obs.max(0) + 2, [X, Y, Z])
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        tsdf, ws = self.tsdf.view(X, Y, Z).cpu().numpy()[sl], w[sl]
        if tsdf.min() >= 0 or tsdf.max() <= 0:
            return empty
        verts, faces, _, _ = measure.marching_cubes(tsdf, level=0.0)
        top = np.array(tsdf.shape) - 1
        a = np.clip(np.floor(verts + 1e-6).astype(int), 0, top)
        b = np.clip(np.ceil(verts - 1e-6).astype(int), 0, top)
        seen = (ws[a[:, 0], a[:, 1], a[:, 2]] >= min_weight) & (ws[b[:, 0], b[:, 1], b[:, 2]] >= min_weight)
        faces = faces[seen[faces].all(1)]
        used = np.unique(faces)
        remap = np.full(len(verts), -1)
        remap[used] = np.arange(len(used))
        verts, faces = verts[used], remap[faces]
        ijk = verts + lo
        colors = np.zeros_like(verts)
        if self.color is not None and len(verts):
            g = np.clip(np.round(ijk).astype(int), 0, np.array([X, Y, Z]) - 1)
            colors = self.color.view(X, Y, Z, 3).cpu().numpy()[g[:, 0], g[:, 1], g[:, 2]]
        return ijk * self.voxel + self.origin.cpu().numpy(), faces, colors
