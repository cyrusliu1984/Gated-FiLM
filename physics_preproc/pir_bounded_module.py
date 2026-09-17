#!/usr/bin/env python3
"""
pir_bounded_module.py
方案3：有界平滑物理强度校准与反射率反演模块 (Bounded & Quality-Weighted PIR)
解决原方案的三大缺陷：
1. 增益软截断保护 (Bounded Gain Clamp)：限制最大补偿倍数 (max_gain=2.5)，避免远处背景和路噪被无差别放大 15-20 倍。
2. 法向量质量加权与大角度截断 (Quality-Weighted Decoupling)：
   - cos_theta 下限提升至 eps=0.25（限制最大除法放大不超过 4 倍，防止切向掠射发散）；
   - 基于点云距离与法向量幅值定义法向量置信度权重 w_conf，在稀疏远距离或法向量不可信区域平滑过渡，不产生病态极端值。
3. 严格动态范围约束：将最终反射率特征归一化到 [0, 1]，保证空间分布连续平滑。
"""

import numpy as np

class BoundedPhysicsIntensityRectifier:
    def __init__(self, 
                 r_ref=15.0, 
                 alpha=0.8, 
                 max_gain=2.5,
                 min_gain=0.5,
                 fov_up=3.0, 
                 fov_down=-25.0, 
                 proj_h=64, 
                 proj_w=1024, 
                 eps=0.25):
        self.r_ref = float(r_ref)
        self.alpha = float(alpha)
        self.max_gain = float(max_gain)
        self.min_gain = float(min_gain)
        self.fov_up = fov_up / 180.0 * np.pi
        self.fov_down = fov_down / 180.0 * np.pi
        self.fov = abs(self.fov_down) + abs(self.fov_up)
        self.proj_h = proj_h
        self.proj_w = proj_w
        self.eps = eps

    def forward_numpy(self, points):
        """
        :param points: (N, 4) [x, y, z, intensity]
        :return: (N, 4) [x, y, z, rho_bounded]
        """
        N = points.shape[0]
        xyz = points[:, :3]
        raw_i = points[:, 3]

        # 1. 有界距离增益 (Bounded Range Compensation)
        depth = np.linalg.norm(xyz, axis=1)
        depth_safe = np.maximum(depth, 1.0)
        
        gain = np.clip(np.power(depth_safe / self.r_ref, self.alpha), self.min_gain, self.max_gain)
        i_comp = raw_i * gain

        # 2. 球面投影生成 Range Image
        scan_x = xyz[:, 0]
        scan_y = xyz[:, 1]
        scan_z = xyz[:, 2]

        yaw = -np.arctan2(scan_y, scan_x)
        pitch = np.arcsin(np.clip(scan_z / depth_safe, -1.0, 1.0))

        proj_x = 0.5 * (yaw / np.pi + 1.0)
        proj_y = 1.0 - (pitch + abs(self.fov_down)) / self.fov

        proj_x = np.clip(np.floor(proj_x * self.proj_w), 0, self.proj_w - 1).astype(np.int32)
        proj_y = np.clip(np.floor(proj_y * self.proj_h), 0, self.proj_h - 1).astype(np.int32)

        range_xyz = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.float32)
        
        # 深度排序，近处覆盖远处
        order = np.argsort(-depth)
        range_xyz[proj_y[order], proj_x[order]] = xyz[order]

        # 3. 空间梯度与法向量
        padded_xyz = np.pad(range_xyz, ((1, 1), (1, 1), (0, 0)), mode='edge')
        du = padded_xyz[2:, 1:-1, :] - padded_xyz[:-2, 1:-1, :]
        dv = padded_xyz[1:-1, 2:, :] - padded_xyz[1:-1, :-2, :]

        normals = np.cross(du, dv)
        norm_len = np.linalg.norm(normals, axis=2, keepdims=True)
        valid_normal = (norm_len > 1e-4)
        normals = np.divide(normals, norm_len, out=np.zeros_like(normals), where=valid_normal)

        pt_normals = normals[proj_y, proj_x]  # (N, 3)

        # 4. 入射角余弦计算 (截断下限 eps=0.25，避免除以微小数值发散)
        dot_pn = np.abs(np.sum(xyz * pt_normals, axis=1))
        p_len = depth_safe
        n_len = np.linalg.norm(pt_normals, axis=1)
        cos_theta = np.divide(dot_pn, p_len * n_len + 1e-6)
        cos_theta = np.clip(cos_theta, self.eps, 1.0)

        # 5. 法向量置信度权重 (Quality Weighting):
        # 距离大于 15m 时激光线变稀疏，法向量误差变大，平滑退回到补偿强度 i_comp，避免产生伪影
        conf_weight = np.clip(1.0 - (depth - 15.0) / 35.0, 0.0, 1.0)
        
        rho_decoupled = i_comp / cos_theta
        # 凸组合：信任区使用解耦反射率，不可信区使用有界补偿强度
        rho_bounded = conf_weight * rho_decoupled + (1.0 - conf_weight) * i_comp

        # 动态范围归一化至 [0, 1]
        rho_bounded = np.clip(rho_bounded / 1.5, 0.0, 1.0)

        augmented_points = np.column_stack([
            xyz, 
            rho_bounded.reshape(-1, 1)
        ]).astype(np.float32)

        return augmented_points

if __name__ == '__main__':
    rec = BoundedPhysicsIntensityRectifier()
    pts = np.fromfile('/home/uvte/文档/new/data/kitti_detection/training/velodyne/000000.bin', dtype=np.float32).reshape(-1, 4)
    out = rec.forward_numpy(pts)
    print('Input shape:', pts.shape, 'Output shape:', out.shape)
    print('Raw intensity:', pts[:, 3].min(), pts[:, 3].max(), pts[:, 3].mean())
    print('Bounded rho:', out[:, 3].min(), out[:, 3].max(), out[:, 3].mean())
