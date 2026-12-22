#!/usr/bin/env python3
"""
pir_bounded_module.py
Bounded & Quality-Weighted Physical Intensity Rectification (Model 3 ablation).
Aligned with pir_module.py by incorporating the adaptive depth-discontinuity filter (Eq. 7)
for surface normal validity, plus bounded range gain clamping and quality weighting.

Input : (N, 4) [x, y, z, intensity]
Output: (N, 4) [x, y, z, rho_bounded]
"""

import numpy as np


class BoundedPhysicsIntensityRectifier:
    def __init__(
        self,
        r_ref: float = 15.0,
        alpha: float = 0.8,
        max_gain: float = 2.5,
        min_gain: float = 0.5,
        fov_up: float = 3.0,
        fov_down: float = -25.0,
        proj_h: int = 64,
        proj_w: int = 1024,
        eps: float = 0.25,
        tau_ratio: float = 0.15,
        rho_norm_scale: float = 1.5,
    ):
        self.r_ref = float(r_ref)
        self.alpha = float(alpha)
        self.max_gain = float(max_gain)
        self.min_gain = float(min_gain)
        self.fov_up = fov_up / 180.0 * np.pi
        self.fov_down = fov_down / 180.0 * np.pi
        self.fov = abs(self.fov_down) + abs(self.fov_up)
        self.proj_h = int(proj_h)
        self.proj_w = int(proj_w)
        self.eps = float(eps)
        self.tau_ratio = float(tau_ratio)
        self.rho_norm_scale = float(rho_norm_scale)

    @staticmethod
    def _pad_range_grid(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            arr = np.pad(arr, ((1, 1), (0, 0)), mode='edge')
            arr = np.pad(arr, ((0, 0), (1, 1)), mode='wrap')
            return arr
        arr = np.pad(arr, ((1, 1), (0, 0), (0, 0)), mode='edge')
        arr = np.pad(arr, ((0, 0), (1, 1), (0, 0)), mode='wrap')
        return arr

    def forward_numpy(self, points: np.ndarray) -> np.ndarray:
        if points.shape[0] == 0:
            return np.zeros((0, 4), dtype=np.float32)

        pts = np.asarray(points, dtype=np.float32)
        xyz = pts[:, :3]
        raw_i = pts[:, 3]

        depth = np.linalg.norm(xyz, axis=1)
        depth_safe = np.maximum(depth, 1.0)
        gain = np.clip(np.power(depth_safe / self.r_ref, self.alpha), self.min_gain, self.max_gain)
        i_comp = raw_i * gain

        yaw = -np.arctan2(xyz[:, 1], xyz[:, 0])
        pitch = np.arcsin(np.clip(xyz[:, 2] / depth_safe, -1.0, 1.0))
        proj_x = np.clip(np.floor(0.5 * (yaw / np.pi + 1.0) * self.proj_w), 0, self.proj_w - 1).astype(np.int32)
        proj_y = np.clip(np.floor((1.0 - (pitch + abs(self.fov_down)) / self.fov) * self.proj_h), 0, self.proj_h - 1).astype(np.int32)

        range_xyz = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.float32)
        range_depth = np.zeros((self.proj_h, self.proj_w), dtype=np.float32)
        range_valid = np.zeros((self.proj_h, self.proj_w), dtype=np.bool_)

        order = np.argsort(-depth)
        py_ord, px_ord = proj_y[order], proj_x[order]
        range_xyz[py_ord, px_ord] = xyz[order]
        range_depth[py_ord, px_ord] = depth[order]
        range_valid[py_ord, px_ord] = True

        padded_xyz = self._pad_range_grid(range_xyz)
        dv = padded_xyz[2:, 1:-1, :] - padded_xyz[:-2, 1:-1, :]
        du = padded_xyz[1:-1, 2:, :] - padded_xyz[1:-1, :-2, :]

        normals = np.cross(du, dv)
        norm_len = np.linalg.norm(normals, axis=2, keepdims=True)
        valid_nlen = (norm_len[..., 0] > 1e-4)
        normals = np.divide(normals, norm_len + 1e-6, out=np.zeros_like(normals), where=valid_nlen[..., None])

        padded_d = self._pad_range_grid(range_depth)
        padded_v = self._pad_range_grid(range_valid.astype(np.uint8)) > 0
        tau_r = self.tau_ratio * np.maximum(range_depth, 1.0)
        cont_v = np.abs(padded_d[2:, 1:-1] - padded_d[:-2, 1:-1]) < tau_r
        cont_u = np.abs(padded_d[1:-1, 2:] - padded_d[1:-1, :-2]) < tau_r
        neigh_valid = (
            range_valid
            & padded_v[2:, 1:-1]
            & padded_v[:-2, 1:-1]
            & padded_v[1:-1, 2:]
            & padded_v[1:-1, :-2]
        )
        grid_valid = neigh_valid & cont_v & cont_u & valid_nlen

        pt_normals = normals[proj_y, proj_x]
        pt_depth_consistent = np.abs(depth - range_depth[proj_y, proj_x]) < (self.tau_ratio * depth_safe)
        pt_valid = grid_valid[proj_y, proj_x] & pt_depth_consistent

        dot_pn = np.abs(np.sum(xyz * pt_normals, axis=1))
        n_len = np.linalg.norm(pt_normals, axis=1)
        cos_theta = np.divide(dot_pn, depth_safe * n_len + 1e-6)
        cos_theta = np.where(pt_valid, cos_theta, 1.0)
        cos_theta = np.clip(cos_theta, self.eps, 1.0)

        conf_weight = np.clip(1.0 - (depth - 15.0) / 35.0, 0.0, 1.0)
        rho_decoupled = i_comp / cos_theta
        rho_bounded = conf_weight * rho_decoupled + (1.0 - conf_weight) * i_comp
        rho_bounded = np.clip(rho_bounded / self.rho_norm_scale, 0.0, 1.0)

        return np.column_stack([xyz, rho_bounded.reshape(-1, 1)]).astype(np.float32)


if __name__ == '__main__':
    rec = BoundedPhysicsIntensityRectifier()
    rng = np.random.default_rng(42)
    pts = rng.uniform(-30, 30, (50000, 4)).astype(np.float32)
    pts[:, 3] = rng.uniform(0.05, 0.95, 50000)
    out = rec.forward_numpy(pts)
    print('Output shape:', out.shape, 'Bounded rho range:', out[:, 3].min(), out[:, 3].max())
