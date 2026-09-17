#!/usr/bin/env python3
"""
pir_module.py
基于物理反射机制的激光雷达强度校准与反射率反演模块 (Physics-guided Intensity Rectification)
输入: (N, 4) 原始点云 [x, y, z, intensity]
输出: (N, 6) 增强点云 [x, y, z, raw_i, rho_hat, delta_rho]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class PhysicsIntensityRectifier(nn.Module):
    def __init__(self, 
                 r0=10.0, 
                 alpha=1.5, 
                 fov_up=3.0, 
                 fov_down=-25.0, 
                 proj_h=64, 
                 proj_w=1024, 
                 eps=0.1):
        super().__init__()
        self.r0 = float(r0)
        self.alpha = float(alpha)
        self.fov_up = fov_up / 180.0 * np.pi
        self.fov_down = fov_down / 180.0 * np.pi
        self.fov = abs(self.fov_down) + abs(self.fov_up)
        self.proj_h = proj_h
        self.proj_w = proj_w
        self.eps = eps

    def forward_numpy(self, points):
        """
        Numpy/CPU 快速预处理版本 (用于 DataLoader 阶段或离线处理)
        :param points: (N, 4) [x, y, z, intensity]
        :return: (N, 6) [x, y, z, raw_i, rho_hat, delta_rho]
        """
        N = points.shape[0]
        xyz = points[:, :3]
        raw_i = points[:, 3]

        # 1. 距离解耦 (Range-Aware Decoupling)
        depth = np.linalg.norm(xyz, axis=1)
        depth_safe = np.maximum(depth, 1.0)
        # 物理距离补偿
        i_comp = raw_i * np.power(depth_safe / self.r0, self.alpha)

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

        # 构建 Range Image 投影图 (H, W, 3) 存放 xyz 坐标
        range_xyz = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.float32)
        range_depth = np.full((self.proj_h, self.proj_w), 1e5, dtype=np.float32)
        
        # 深度排序，近处覆盖远处
        order = np.argsort(-depth)
        range_xyz[proj_y[order], proj_x[order]] = xyz[order]
        range_depth[proj_y[order], proj_x[order]] = depth[order]

        # 3. 基于 Range Image 空间梯度的法向量与入射角计算
        # 对 x, y 坐标图求关于行(u)和列(v)的中心差分
        # dx_du: 纵向偏导，dx_dv: 横向偏导
        padded_xyz = np.pad(range_xyz, ((1, 1), (1, 1), (0, 0)), mode='edge')
        du = padded_xyz[2:, 1:-1, :] - padded_xyz[:-2, 1:-1, :]
        dv = padded_xyz[1:-1, 2:, :] - padded_xyz[1:-1, :-2, :]

        # 法向量 n = du x dv
        normals = np.cross(du, dv)
        norm_len = np.linalg.norm(normals, axis=2, keepdims=True)
        valid_normal = (norm_len > 1e-4)
        normals = np.divide(normals, norm_len, out=np.zeros_like(normals), where=valid_normal)

        # 查表反查每个原始激光点的法向量
        pt_normals = normals[proj_y, proj_x] # (N, 3)

        # 计算入射角余弦值 cos_theta = |p . n| / (|p| * |n|)
        dot_pn = np.abs(np.sum(xyz * pt_normals, axis=1))
        p_len = depth_safe
        n_len = np.linalg.norm(pt_normals, axis=1)
        cos_theta = np.divide(dot_pn, p_len * n_len + 1e-6)
        cos_theta = np.clip(cos_theta, self.eps, 1.0)

        # 4. 反演材质固有反射率 rho_hat
        rho_hat = i_comp / cos_theta
        # 归一化到合理动态范围 [0, 1] 方便神经网络学习
        rho_hat = np.clip(rho_hat / 3.0, 0.0, 1.0)

        # 5. 局部反射率残差增强 (Local Contrast)
        # 将 rho_hat 投影到 Range Image 上做快速均值滤波
        range_rho = np.zeros((self.proj_h, self.proj_w), dtype=np.float32)
        range_rho[proj_y[order], proj_x[order]] = rho_hat[order]
        
        # 3x3 均匀核平滑得到局部均值
        padded_rho = np.pad(range_rho, ((1, 1), (1, 1)), mode='reflect')
        local_mean_map = (padded_rho[:-2, :-2] + padded_rho[:-2, 1:-1] + padded_rho[:-2, 2:] +
                          padded_rho[1:-1, :-2] + padded_rho[1:-1, 1:-1] + padded_rho[1:-1, 2:] +
                          padded_rho[2:, :-2] + padded_rho[2:, 1:-1] + padded_rho[2:, 2:]) / 9.0
        
        local_mean = local_mean_map[proj_y, proj_x]
        delta_rho = rho_hat - local_mean

        # 拼接返回: [x, y, z, raw_i, rho_hat, delta_rho]
        augmented_points = np.column_stack([
            xyz, 
            raw_i.reshape(-1, 1), 
            rho_hat.reshape(-1, 1), 
            delta_rho.reshape(-1, 1)
        ]).astype(np.float32)
        
        return augmented_points

if __name__ == '__main__':
    # 快速验证模块运行速度与正确性
    rectifier = PhysicsIntensityRectifier()
    test_pts = np.random.uniform(-30, 30, (100000, 4)).astype(np.float32)
    test_pts[:, 3] = np.random.uniform(0, 1, 100000)
    
    import time
    t0 = time.time()
    out = rectifier.forward_numpy(test_pts)
    t1 = time.time()
    print(f"PIR-Module execution time on 100k points: {(t1 - t0)*1000:.2f} ms")
    print(f"Output shape: {out.shape}, features: [x, y, z, raw_i, rho_hat, delta_rho]")
