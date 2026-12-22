import torch
import torch.nn as nn
import torch.nn.functional as F

from .vfe_template import VFETemplate
from .pillar_vfe import PFNLayer
from .monotonic_gate import MonotonicDistanceGate


class GatedPillarVFE(VFETemplate):
    """
    点子1：基于距离置信度的物理特征门控 VFE (Gated Pillar VFE)
    输入点云维度: 6 维 -> [x, y, z, raw_i, rho_hat, delta_rho]
    
    核心门控机制:
    1. 提取点云的真实欧氏距离 R = sqrt(x^2 + y^2 + z^2)
    2. 计算门控因子 gate = sigmoid(MLP(R))，在 R <= 20m 时权重趋近于 1，充分吸纳物理反演收益；
       在 R >= 35m 时权重平滑趋近于 0，将物理通道直接衰减为 0，使模型完全退化为高精度的 Baseline 原始特征。
    3. 送入 PFNLayer，实现平滑自适应融合。
    """
    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        
        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        num_filters = [num_point_features] + list(self.num_filters)

        pfn_layers = []
        for i in range(len(num_filters) - 1):
            in_filters = num_filters[i]
            out_filters = num_filters[i + 1]
            pfn_layers.append(
                PFNLayer(in_filters, out_filters, self.use_norm, last_layer=(i >= len(num_filters) - 2))
            )
        self.pfn_layers = nn.ModuleList(pfn_layers)

        self.voxel_x = voxel_size[0]
        self.voxel_y = voxel_size[1]
        self.voxel_z = voxel_size[2]
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        self.gate_r_ref = float(self.model_cfg.get('GATE_R_REF', 30.0))
        self.gate_hidden_dim = int(self.model_cfg.get('GATE_HIDDEN_DIM', 16))

        # Monotonically decaying distance confidence gate (near-ON, far-OFF)
        self.gate_net = MonotonicDistanceGate(
            hidden_dim=self.gate_hidden_dim,
            out_dim=2,
            r_ref=self.gate_r_ref
        )

    def inspect_gate_curve(self, distances=None):
        return self.gate_net.inspect_gate_curve(distances=distances)

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    def get_paddings_indicator(self, actual_num, max_num, axis=0):
        actual_num = torch.unsqueeze(actual_num, axis + 1)
        max_num_shape = [1] * len(actual_num.shape)
        max_num_shape[axis + 1] = -1
        max_num = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(max_num_shape)
        paddings_indicator = actual_num.int() > max_num
        return paddings_indicator

    def forward(self, batch_dict, **kwargs):
        voxel_features, voxel_num_points, coords = batch_dict['voxels'], batch_dict['voxel_num_points'], batch_dict['voxel_coords']
        
        # 1. 几何聚合特征
        points_mean = voxel_features[:, :, :3].sum(dim=1, keepdim=True) / voxel_num_points.type_as(voxel_features).view(-1, 1, 1)
        f_cluster = voxel_features[:, :, :3] - points_mean

        f_center = torch.zeros_like(voxel_features[:, :, :3])
        f_center[:, :, 0] = voxel_features[:, :, 0] - (coords[:, 3].to(voxel_features.dtype).unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = voxel_features[:, :, 1] - (coords[:, 2].to(voxel_features.dtype).unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = voxel_features[:, :, 2] - (coords[:, 1].to(voxel_features.dtype).unsqueeze(1) * self.voxel_z + self.z_offset)

        # 2. 计算点距离与门控调制
        # voxel_features 结构: [x, y, z, raw_i, rho_hat, delta_rho]
        pts_xyz = voxel_features[:, :, :3]
        pts_raw_i = voxel_features[:, :, 3:4]
        pts_physics = voxel_features[:, :, 4:6] # [rho_hat, delta_rho]

        pts_depth = torch.norm(pts_xyz, p=2, dim=-1, keepdim=True)  # (M, max_pts, 1)
        gate = self.gate_net(pts_depth)  # (M, max_pts, 2)
        # 物理通道门控调制：近处保留完整物理先验，远处单调衰减为0
        gated_physics = pts_physics * gate

        # 重组调制后的点特征: [x, y, z, raw_i, gated_rho, gated_delta]
        gated_voxel_features = torch.cat([pts_xyz, pts_raw_i, gated_physics], dim=-1)

        if self.use_absolute_xyz:
            features = [gated_voxel_features, f_cluster, f_center]
        else:
            features = [gated_voxel_features[..., 3:], f_cluster, f_center]

        if self.with_distance:
            features.append(pts_depth)

        features = torch.cat(features, dim=-1)

        voxel_count = features.shape[1]
        mask = self.get_paddings_indicator(voxel_num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)
        features *= mask
        for pfn in self.pfn_layers:
            features = pfn(features)
        features = features.squeeze(1)
        batch_dict['pillar_features'] = features
        return batch_dict
