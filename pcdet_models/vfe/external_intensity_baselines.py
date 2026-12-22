"""
external_intensity_baselines.py
External literature baselines for fair, head-to-head comparison against PURM / Gated-FiLM:
  1. IntensityHistPillarVFE:
     Implements local pillar intensity histogram + summary statistics encoding inspired by
     Naich & Carrion, "LiDAR-Based Intensity-Aware Outdoor 3D Object Detection", Sensors 2024.
  2. SEFusionPillarVFE:
     Applies Squeeze-and-Excitation (Hu et al., CVPR 2018) channel attention over concatenated
     geometric + physical pillar features, isolating the advantage of physics-uncertainty
     monotonic gating + zero-initialized FiLM over generic channel attention.
"""

import torch
import torch.nn as nn

from .vfe_template import VFETemplate
from .pillar_vfe import PFNLayer


class IntensityHistPillarVFE(VFETemplate):
    """External baseline: Pillar geometry + soft differentiable intensity histogram + mean/std/max."""

    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        self.num_bins = int(self.model_cfg.get('INTENSITY_BINS', 8))

        base_features = 4 + (6 if self.use_absolute_xyz else 3)
        if self.with_distance:
            base_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        out_dim = self.num_filters[-1]
        num_filters = [base_features] + list(self.num_filters)
        self.pfn_layers = nn.ModuleList([
            PFNLayer(num_filters[i], num_filters[i + 1], self.use_norm, last_layer=(i >= len(num_filters) - 2))
            for i in range(len(num_filters) - 1)
        ])

        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size[0], voxel_size[1], voxel_size[2]
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        # Fixed bin centers in [0, 1] for soft Gaussian intensity histogram
        centers = torch.linspace(0.0, 1.0, self.num_bins)
        self.register_buffer('bin_centers', centers.view(1, 1, self.num_bins))
        self.bin_sigma = float(1.0 / max(self.num_bins - 1, 1))

        # Fuse base pillar feature (out_dim) + [hist(num_bins), mean, std, max] -> out_dim
        self.hist_proj = nn.Sequential(
            nn.Linear(out_dim + self.num_bins + 3, out_dim),
            nn.BatchNorm1d(out_dim) if self.use_norm else nn.Identity(),
            nn.ReLU(inplace=True),
        )

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    def get_paddings_indicator(self, actual_num, max_num, axis=0):
        actual_num = torch.unsqueeze(actual_num, axis + 1)
        max_num_shape = [1] * len(actual_num.shape)
        max_num_shape[axis + 1] = -1
        max_num = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(max_num_shape)
        return actual_num.int() > max_num

    def forward(self, batch_dict, **kwargs):
        voxel_features = batch_dict['voxels']
        voxel_num_points = batch_dict['voxel_num_points']
        coords = batch_dict['voxel_coords']

        pts_xyz = voxel_features[:, :, :3]
        pts_raw_i = torch.clamp(voxel_features[:, :, 3:4], min=0.0, max=1.0)

        valid_cnt = torch.clamp(voxel_num_points.type_as(voxel_features).view(-1, 1, 1), min=1.0)
        points_mean = pts_xyz.sum(dim=1, keepdim=True) / valid_cnt
        f_cluster = pts_xyz - points_mean

        f_center = torch.zeros_like(pts_xyz)
        f_center[:, :, 0] = pts_xyz[:, :, 0] - (coords[:, 3].to(voxel_features.dtype).unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = pts_xyz[:, :, 1] - (coords[:, 2].to(voxel_features.dtype).unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = pts_xyz[:, :, 2] - (coords[:, 1].to(voxel_features.dtype).unsqueeze(1) * self.voxel_z + self.z_offset)

        features = [pts_xyz, pts_raw_i, f_cluster, f_center]
        if self.with_distance:
            features.append(torch.norm(pts_xyz, p=2, dim=-1, keepdim=True))
        features = torch.cat(features, dim=-1)

        mask = self.get_paddings_indicator(voxel_num_points, features.shape[1], axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)
        features = features * mask
        for pfn in self.pfn_layers:
            features = pfn(features)
        base_pillar = features.squeeze(1)

        # Compute soft histogram + mean/std/max over valid points in each pillar
        weights = torch.exp(-0.5 * ((pts_raw_i - self.bin_centers) / self.bin_sigma) ** 2) * mask
        weights = weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-6)
        hist = (weights * mask).sum(dim=1) / valid_cnt.squeeze(-1)  # (M, B)

        i_mean = (pts_raw_i * mask).sum(dim=1) / valid_cnt.squeeze(-1)  # (M, 1)
        i_var = (((pts_raw_i - i_mean.unsqueeze(1)) ** 2) * mask).sum(dim=1) / valid_cnt.squeeze(-1)
        i_std = torch.sqrt(torch.clamp(i_var, min=1e-6))
        i_max = (pts_raw_i * mask).max(dim=1)[0]

        fused = torch.cat([base_pillar, hist, i_mean, i_std, i_max], dim=-1)
        batch_dict['pillar_features'] = self.hist_proj(fused)
        return batch_dict


class SEFusionPillarVFE(VFETemplate):
    """External baseline: Early 6D/8D geometric+physical concatenation with Squeeze-and-Excitation (CVPR 2018)."""

    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        self.se_reduction = int(self.model_cfg.get('SE_REDUCTION', 4))

        in_feat = num_point_features + (6 if self.use_absolute_xyz else 3)
        if self.with_distance:
            in_feat += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        out_dim = self.num_filters[-1]
        num_filters = [in_feat] + list(self.num_filters)
        self.pfn_layers = nn.ModuleList([
            PFNLayer(num_filters[i], num_filters[i + 1], self.use_norm, last_layer=(i >= len(num_filters) - 2))
            for i in range(len(num_filters) - 1)
        ])

        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size[0], voxel_size[1], voxel_size[2]
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        mid = max(out_dim // self.se_reduction, 8)
        self.se_block = nn.Sequential(
            nn.Linear(out_dim, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, out_dim),
            nn.Sigmoid(),
        )

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    def get_paddings_indicator(self, actual_num, max_num, axis=0):
        actual_num = torch.unsqueeze(actual_num, axis + 1)
        max_num_shape = [1] * len(actual_num.shape)
        max_num_shape[axis + 1] = -1
        max_num = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(max_num_shape)
        return actual_num.int() > max_num

    def forward(self, batch_dict, **kwargs):
        voxel_features = batch_dict['voxels']
        voxel_num_points = batch_dict['voxel_num_points']
        coords = batch_dict['voxel_coords']

        pts_xyz = voxel_features[:, :, :3]
        valid_cnt = torch.clamp(voxel_num_points.type_as(voxel_features).view(-1, 1, 1), min=1.0)
        f_cluster = pts_xyz - pts_xyz.sum(dim=1, keepdim=True) / valid_cnt

        f_center = torch.zeros_like(pts_xyz)
        f_center[:, :, 0] = pts_xyz[:, :, 0] - (coords[:, 3].to(voxel_features.dtype).unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = pts_xyz[:, :, 1] - (coords[:, 2].to(voxel_features.dtype).unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = pts_xyz[:, :, 2] - (coords[:, 1].to(voxel_features.dtype).unsqueeze(1) * self.voxel_z + self.z_offset)

        features = [voxel_features, f_cluster, f_center] if self.use_absolute_xyz else [voxel_features[..., 3:], f_cluster, f_center]
        if self.with_distance:
            features.append(torch.norm(pts_xyz, p=2, dim=-1, keepdim=True))
        features = torch.cat(features, dim=-1)

        mask = self.get_paddings_indicator(voxel_num_points, features.shape[1], axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)
        features = features * mask
        for pfn in self.pfn_layers:
            features = pfn(features)
        pillar_feat = features.squeeze(1)

        se_weights = self.se_block(pillar_feat)
        batch_dict['pillar_features'] = pillar_feat * se_weights
        return batch_dict
