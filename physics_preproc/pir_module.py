#!/usr/bin/env python3
"""
pir_module.py
Physics-Guided Intensity Rectification (PIR) module aligned strictly with Eqs. (5)-(8):
  - Spherical range-image projection (H=64, W=1024)
  - Central-difference surface normal estimation with adaptive depth-discontinuity
    filtering (Eq. 7): |R_{u+1,v} - R_{u-1,v}| < tau_ratio * R_{u,v} and
    |R_{u,v+1} - R_{u,v-1}| < tau_ratio * R_{u,v}; invalid/boundary points default to cos(theta) = 1.0
  - Valid-masked 3x3 local reflectance contrast residual Delta_rho (Eq. 8)
  - Supports both NumPy (offline preprocessing) and PyTorch (GPU online inference)

Input : (N, 4) raw point cloud [x, y, z, intensity]
Output: (N, 6) enriched point cloud [x, y, z, raw_i, rho_hat, delta_rho]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsIntensityRectifier(nn.Module):
    def __init__(
        self,
        r0: float = 10.0,
        alpha: float = 1.5,
        fov_up: float = 3.0,
        fov_down: float = -25.0,
        proj_h: int = 64,
        proj_w: int = 1024,
        eps: float = 0.1,
        tau_ratio: float = 0.15,
        rho_norm_scale: float = 3.0,
    ):
        super().__init__()
        self.r0 = float(r0)
        self.alpha = float(alpha)
        self.fov_up = fov_up / 180.0 * np.pi
        self.fov_down = fov_down / 180.0 * np.pi
        self.fov = abs(self.fov_down) + abs(self.fov_up)
        self.proj_h = int(proj_h)
        self.proj_w = int(proj_w)
        self.eps = float(eps)
        self.tau_ratio = float(tau_ratio)
        self.rho_norm_scale = float(rho_norm_scale)

    @staticmethod
    def _pad_range_grid_np(arr: np.ndarray):
        """Pad elevation (axis 0) with edge replication and azimuth (axis 1) with circular wrap."""
        if arr.ndim == 2:
            arr = np.pad(arr, ((1, 1), (0, 0)), mode='edge')
            arr = np.pad(arr, ((0, 0), (1, 1)), mode='wrap')
            return arr
        arr = np.pad(arr, ((1, 1), (0, 0), (0, 0)), mode='edge')
        arr = np.pad(arr, ((0, 0), (1, 1), (0, 0)), mode='wrap')
        return arr

    def forward_numpy(self, points: np.ndarray, return_observables: bool = False) -> np.ndarray:
        """
        NumPy/CPU implementation for offline dataset preprocessing.
        Args:
            points: (N, 4) float32 array [x, y, z, intensity]
            return_observables: If True, returns 8 channels
                [x, y, z, raw_i, rho_hat, delta_rho, cos_theta, normal_conf].
                Otherwise returns 6 channels [x, y, z, raw_i, rho_hat, delta_rho].
        """
        out_dim = 8 if return_observables else 6
        if points.shape[0] == 0:
            return np.zeros((0, out_dim), dtype=np.float32)

        pts = np.asarray(points, dtype=np.float32)
        xyz = pts[:, :3]
        raw_i = pts[:, 3]

        # 1. Range compensation
        depth = np.linalg.norm(xyz, axis=1)
        depth_safe = np.maximum(depth, 1.0)
        i_comp = raw_i * np.power(depth_safe / self.r0, self.alpha)

        # 2. Spherical range-image projection (Eq. 5)
        scan_x, scan_y, scan_z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        yaw = -np.arctan2(scan_y, scan_x)
        pitch = np.arcsin(np.clip(scan_z / depth_safe, -1.0, 1.0))

        proj_x = 0.5 * (yaw / np.pi + 1.0)
        proj_y = 1.0 - (pitch + abs(self.fov_down)) / self.fov
        proj_x = np.clip(np.floor(proj_x * self.proj_w), 0, self.proj_w - 1).astype(np.int32)
        proj_y = np.clip(np.floor(proj_y * self.proj_h), 0, self.proj_h - 1).astype(np.int32)

        # Nearest point wins per range-image pixel
        range_xyz = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.float32)
        range_depth = np.zeros((self.proj_h, self.proj_w), dtype=np.float32)
        range_valid = np.zeros((self.proj_h, self.proj_w), dtype=np.bool_)

        order = np.argsort(-depth)
        py_ord, px_ord = proj_y[order], proj_x[order]
        range_xyz[py_ord, px_ord] = xyz[order]
        range_depth[py_ord, px_ord] = depth[order]
        range_valid[py_ord, px_ord] = True

        # 3. Surface normals via central difference (Eq. 6)
        padded_xyz = self._pad_range_grid_np(range_xyz)
        dv = padded_xyz[2:, 1:-1, :] - padded_xyz[:-2, 1:-1, :]
        du = padded_xyz[1:-1, 2:, :] - padded_xyz[1:-1, :-2, :]

        normals = np.cross(du, dv)
        norm_len = np.linalg.norm(normals, axis=2, keepdims=True)
        valid_normal_len = (norm_len[..., 0] > 1e-4)
        normals = np.divide(normals, norm_len + 1e-6, out=np.zeros_like(normals), where=valid_normal_len[..., None])

        # 4. Adaptive depth-discontinuity filter (Eq. 7) to remove flying-pixel normals
        padded_d = self._pad_range_grid_np(range_depth)
        padded_v = self._pad_range_grid_np(range_valid.astype(np.uint8)) > 0

        tau_r = self.tau_ratio * np.maximum(range_depth, 1.0)
        jump_v = np.abs(padded_d[2:, 1:-1] - padded_d[:-2, 1:-1])
        jump_u = np.abs(padded_d[1:-1, 2:] - padded_d[1:-1, :-2])
        cont_v = jump_v < tau_r
        cont_u = jump_u < tau_r
        neighbors_valid = (
            range_valid
            & padded_v[2:, 1:-1]
            & padded_v[:-2, 1:-1]
            & padded_v[1:-1, 2:]
            & padded_v[1:-1, :-2]
        )
        grid_valid_mask = neighbors_valid & cont_v & cont_u & valid_normal_len

        # Smooth local continuity / normal-quality confidence v in [0, 1]
        max_rel_jump = np.maximum(jump_v, jump_u) / np.maximum(tau_r, 1e-4)
        grid_normal_conf = np.where(
            neighbors_valid & valid_normal_len,
            np.exp(-np.clip(max_rel_jump, 0.0, 10.0)),
            0.0,
        ).astype(np.float32)

        # Lookup per-point normal and validity (also guard against occluded points sharing a bin)
        pt_normals = normals[proj_y, proj_x]
        pt_bin_depth = range_depth[proj_y, proj_x]
        pt_depth_consistent = np.abs(depth - pt_bin_depth) < (self.tau_ratio * depth_safe)
        pt_valid = grid_valid_mask[proj_y, proj_x] & pt_depth_consistent
        pt_normal_conf = np.where(pt_depth_consistent, grid_normal_conf[proj_y, proj_x], 0.0).astype(np.float32)

        # Incidence angle cosine; invalid/discontinuity points default to orthogonal (1.0)
        dot_pn = np.abs(np.sum(xyz * pt_normals, axis=1))
        n_len = np.linalg.norm(pt_normals, axis=1)
        cos_theta = np.divide(dot_pn, depth_safe * n_len + 1e-6)
        cos_theta = np.where(pt_valid, cos_theta, 1.0)
        cos_theta = np.clip(cos_theta, self.eps, 1.0)

        # 5. Intrinsic reflectance inversion & normalization
        rho_hat = i_comp / cos_theta
        rho_hat = np.clip(rho_hat / self.rho_norm_scale, 0.0, 1.0)

        # 6. Valid-masked 3x3 local reflectance contrast residual (Eq. 8)
        range_rho = np.zeros((self.proj_h, self.proj_w), dtype=np.float32)
        range_rho[py_ord, px_ord] = rho_hat[order]

        padded_rho = self._pad_range_grid_np(range_rho)
        padded_vf = self._pad_range_grid_np(range_valid.astype(np.float32))

        rho_sum = (
            padded_rho[:-2, :-2] + padded_rho[:-2, 1:-1] + padded_rho[:-2, 2:]
            + padded_rho[1:-1, :-2] + padded_rho[1:-1, 1:-1] + padded_rho[1:-1, 2:]
            + padded_rho[2:, :-2] + padded_rho[2:, 1:-1] + padded_rho[2:, 2:]
        )
        valid_cnt = (
            padded_vf[:-2, :-2] + padded_vf[:-2, 1:-1] + padded_vf[:-2, 2:]
            + padded_vf[1:-1, :-2] + padded_vf[1:-1, 1:-1] + padded_vf[1:-1, 2:]
            + padded_vf[2:, :-2] + padded_vf[2:, 1:-1] + padded_vf[2:, 2:]
        )
        local_mean_map = np.divide(rho_sum, np.maximum(valid_cnt, 1.0))
        local_mean = local_mean_map[proj_y, proj_x]
        delta_rho = np.where(pt_depth_consistent, rho_hat - local_mean, 0.0)

        cols = [
            xyz,
            raw_i.reshape(-1, 1),
            rho_hat.reshape(-1, 1),
            delta_rho.reshape(-1, 1),
        ]
        if return_observables:
            cols.extend([
                cos_theta.reshape(-1, 1),
                pt_normal_conf.reshape(-1, 1),
            ])
        augmented_points = np.column_stack(cols).astype(np.float32)
        return augmented_points

    @staticmethod
    def _pad_range_grid_torch(t: torch.Tensor) -> torch.Tensor:
        """Pad tensor of shape (1, C, H, W): edge-pad H (elevation), circular-pad W (azimuth)."""
        t = F.pad(t, (0, 0, 1, 1), mode='replicate')
        t = F.pad(t, (1, 1, 0, 0), mode='circular')
        return t

    @torch.no_grad()
    def forward_torch(self, points: torch.Tensor, return_observables: bool = False) -> torch.Tensor:
        """
        Vectorized PyTorch (CPU/GPU) implementation for low-latency online inference.
        Matches forward_numpy numerically while eliminating CPU bottleneck on GPU.
        Args:
            points: (N, 4) float tensor [x, y, z, intensity]
            return_observables: If True, returns 8 channels
                [x, y, z, raw_i, rho_hat, delta_rho, cos_theta, normal_conf].
        """
        out_dim = 8 if return_observables else 6
        if points.shape[0] == 0:
            return points.new_zeros((0, out_dim))

        device = points.device
        pts = points.float()
        xyz = pts[:, :3]
        raw_i = pts[:, 3]

        depth = torch.norm(xyz, dim=1)
        depth_safe = torch.clamp(depth, min=1.0)
        i_comp = raw_i * torch.pow(depth_safe / self.r0, self.alpha)

        yaw = -torch.atan2(xyz[:, 1], xyz[:, 0])
        pitch = torch.asin(torch.clamp(xyz[:, 2] / depth_safe, -1.0, 1.0))
        proj_x = torch.clamp(torch.floor(0.5 * (yaw / np.pi + 1.0) * self.proj_w), 0, self.proj_w - 1).long()
        proj_y = torch.clamp(torch.floor((1.0 - (pitch + abs(self.fov_down)) / self.fov) * self.proj_h), 0, self.proj_h - 1).long()

        # Deterministic nearest-point-wins projection (race-free on both CPU and CUDA)
        flat_idx = proj_y * self.proj_w + proj_x
        order_d = torch.argsort(depth, descending=False)
        flat_d = flat_idx[order_d]
        order_f = torch.argsort(flat_d, stable=True)
        sorted_pt_idx = order_d[order_f]
        sorted_flat = flat_d[order_f]

        keep_mask = torch.ones_like(sorted_flat, dtype=torch.bool)
        if sorted_flat.numel() > 1:
            keep_mask[1:] = sorted_flat[1:] != sorted_flat[:-1]
        unique_flat = sorted_flat[keep_mask]
        nearest_pt_idx = sorted_pt_idx[keep_mask]
        hw = self.proj_h * self.proj_w

        range_xyz = torch.zeros((hw, 3), dtype=torch.float32, device=device)
        range_depth = torch.zeros((hw,), dtype=torch.float32, device=device)
        range_valid = torch.zeros((hw,), dtype=torch.float32, device=device)

        range_xyz[unique_flat] = xyz[nearest_pt_idx]
        range_depth[unique_flat] = depth[nearest_pt_idx]
        range_valid[unique_flat] = 1.0

        # Shape to (1, C, H, W)
        grid_xyz = range_xyz.view(self.proj_h, self.proj_w, 3).permute(2, 0, 1).unsqueeze(0)
        grid_d = range_depth.view(1, 1, self.proj_h, self.proj_w)
        grid_v = range_valid.view(1, 1, self.proj_h, self.proj_w)

        p_xyz = self._pad_range_grid_torch(grid_xyz)
        dv = p_xyz[:, :, 2:, 1:-1] - p_xyz[:, :, :-2, 1:-1]
        du = p_xyz[:, :, 1:-1, 2:] - p_xyz[:, :, 1:-1, :-2]

        # Cross product along channel dim (dim=1)
        normals = torch.cross(du, dv, dim=1)  # (1, 3, H, W)
        norm_len = torch.norm(normals, dim=1, keepdim=True)
        valid_nlen = (norm_len > 1e-4)
        normals = torch.where(valid_nlen, normals / (norm_len + 1e-6), torch.zeros_like(normals))

        p_d = self._pad_range_grid_torch(grid_d)
        p_v = self._pad_range_grid_torch(grid_v) > 0.5
        tau_r = self.tau_ratio * torch.clamp(grid_d, min=1.0)
        jump_v = torch.abs(p_d[:, :, 2:, 1:-1] - p_d[:, :, :-2, 1:-1])
        jump_u = torch.abs(p_d[:, :, 1:-1, 2:] - p_d[:, :, 1:-1, :-2])
        cont_v = jump_v < tau_r
        cont_u = jump_u < tau_r
        neigh_valid = (
            (grid_v > 0.5)
            & p_v[:, :, 2:, 1:-1]
            & p_v[:, :, :-2, 1:-1]
            & p_v[:, :, 1:-1, 2:]
            & p_v[:, :, 1:-1, :-2]
        )
        grid_valid = (neigh_valid & cont_v & cont_u & valid_nlen).view(hw)

        max_rel_jump = torch.maximum(jump_v, jump_u) / torch.clamp(tau_r, min=1e-4)
        grid_normal_conf = torch.where(
            neigh_valid & valid_nlen,
            torch.exp(-torch.clamp(max_rel_jump, 0.0, 10.0)),
            torch.zeros_like(max_rel_jump),
        ).view(hw)

        normals_flat = normals.squeeze(0).permute(1, 2, 0).reshape(hw, 3)
        pt_normals = normals_flat[flat_idx]
        pt_bin_depth = range_depth[flat_idx]
        pt_depth_consistent = torch.abs(depth - pt_bin_depth) < (self.tau_ratio * depth_safe)
        pt_valid = grid_valid[flat_idx] & pt_depth_consistent
        pt_normal_conf = torch.where(pt_depth_consistent, grid_normal_conf[flat_idx], torch.zeros_like(depth))

        dot_pn = torch.abs((xyz * pt_normals).sum(dim=1))
        n_len = torch.norm(pt_normals, dim=1)
        cos_theta = dot_pn / (depth_safe * n_len + 1e-6)
        cos_theta = torch.where(pt_valid, cos_theta, torch.ones_like(cos_theta))
        cos_theta = torch.clamp(cos_theta, self.eps, 1.0)

        rho_hat = torch.clamp((i_comp / cos_theta) / self.rho_norm_scale, 0.0, 1.0)

        # Masked 3x3 local contrast via box conv (using identical unique nearest pixels)
        range_rho = torch.zeros((hw,), dtype=torch.float32, device=device)
        range_rho[unique_flat] = rho_hat[nearest_pt_idx]
        grid_rho = range_rho.view(1, 1, self.proj_h, self.proj_w)

        kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device)
        p_rho = self._pad_range_grid_torch(grid_rho)
        p_vf = self._pad_range_grid_torch(grid_v)
        rho_sum = F.conv2d(p_rho, kernel)
        valid_cnt = F.conv2d(p_vf, kernel).clamp(min=1.0)
        local_mean_flat = (rho_sum / valid_cnt).view(hw)
        delta_rho = torch.where(pt_depth_consistent, rho_hat - local_mean_flat[flat_idx], torch.zeros_like(rho_hat))

        out_cols = [xyz, raw_i.unsqueeze(1), rho_hat.unsqueeze(1), delta_rho.unsqueeze(1)]
        if return_observables:
            out_cols.extend([cos_theta.unsqueeze(1), pt_normal_conf.unsqueeze(1)])
        return torch.cat(out_cols, dim=1)

    def forward(self, points: torch.Tensor, return_observables: bool = False) -> torch.Tensor:
        return self.forward_torch(points, return_observables=return_observables)


if __name__ == '__main__':
    import time

    rectifier = PhysicsIntensityRectifier()
    rng = np.random.default_rng(42)
    # Create structured spherical scan test cloud to verify normal & discontinuity filters
    n_pts = 100000
    az = rng.uniform(-np.pi, np.pi, n_pts)
    el = rng.uniform(-24.0, 2.5, n_pts) * np.pi / 180.0
    r = rng.uniform(5.0, 60.0, n_pts)
    pts = np.column_stack([
        r * np.cos(el) * np.cos(az),
        r * np.cos(el) * np.sin(az),
        r * np.sin(el),
        rng.uniform(0.05, 0.95, n_pts),
    ]).astype(np.float32)

    t0 = time.time()
    out_np = rectifier.forward_numpy(pts)
    t1 = time.time()
    out_th = rectifier.forward_torch(torch.from_numpy(pts)).numpy()
    t2 = time.time()

    max_diff = np.max(np.abs(out_np - out_th))
    print(f"NumPy time: {(t1 - t0) * 1000:.2f} ms | Torch CPU time: {(t2 - t1) * 1000:.2f} ms")
    print(f"Max |NumPy - Torch| diff: {max_diff:.6e}")
    print(f"Output shape: {out_np.shape}, rho range: [{out_np[:, 4].min():.3f}, {out_np[:, 4].max():.3f}]")
