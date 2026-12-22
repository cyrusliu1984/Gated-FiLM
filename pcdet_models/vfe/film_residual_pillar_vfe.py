import torch
import torch.nn as nn
import torch.nn.functional as F

from .vfe_template import VFETemplate
from .pillar_vfe import PFNLayer


class FilmResidualPillarVFE(VFETemplate):
    """
    方向A (点子2)：物理先验残差调制 VFE (Physics FiLM Residual Pillar VFE)
    
    设计理念：
    1. 基础流（Base Stream）：输入标准 4 维几何/强度特征 [x, y, z, raw_i] + (cluster, center)，
       保证前向传播的主干结构与纯 Baseline 完全同构同质，性能下限锁死在 Baseline 水平。
    2. 物理调制流（Physics FiLM Stream）：将 [rho_hat, delta_rho] 与距离 R 结合，通过微型 MLP 
       生成特征尺度的缩放系数 gamma 与平移偏置 beta：
       f_modulated = f_base * (1 + gamma) + beta
    3. 零初始化先验（Zero-centered Residual）：gamma 与 beta 最后一层权重初始化为 0。
       在训练初始时刻，f_modulated 严格等于 f_base（完全等价于 Baseline），网络在反向传播中
       渐进、平滑地探索物理反演带来的正向收益，杜绝任何阶段的退化与发散。
    """
    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        
        # 基础特征维度: 4(x,y,z,i) + 6(cluster,center) = 10 维
        base_features = 4 + (6 if self.use_absolute_xyz else 3)
        if self.with_distance:
            base_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        
        # PFNLayer 接受 base_features
        num_filters = [base_features] + list(self.num_filters)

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

        out_dim = self.num_filters[-1]
        self.gate_r_ref = float(self.model_cfg.get('GATE_R_REF', 30.0))

        # FiLM 发生器：输入为 [norm_depth, rho_hat, delta_rho]，输出维度为 2 * out_dim (gamma, beta)
        self.film_generator = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2 * out_dim)
        )
        
        # 零初始化：保证初始状态 100% 退化为 Baseline
        nn.init.zeros_(self.film_generator[2].weight)
        nn.init.zeros_(self.film_generator[2].bias)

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
        
        # 1. 拆分基础特征与物理特征
        # voxel_features: [x, y, z, raw_i, rho_hat, delta_rho]
        pts_xyz = voxel_features[:, :, :3]
        pts_raw_i = voxel_features[:, :, 3:4]
        pts_base_in = torch.cat([pts_xyz, pts_raw_i], dim=-1) # (M, max_pts, 4)
        pts_physics = voxel_features[:, :, 4:6] # [rho_hat, delta_rho]

        # 几何聚合
        points_mean = pts_xyz.sum(dim=1, keepdim=True) / voxel_num_points.type_as(voxel_features).view(-1, 1, 1)
        f_cluster = pts_xyz - points_mean

        f_center = torch.zeros_like(pts_xyz)
        f_center[:, :, 0] = pts_xyz[:, :, 0] - (coords[:, 3].to(voxel_features.dtype).unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = pts_xyz[:, :, 1] - (coords[:, 2].to(voxel_features.dtype).unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = pts_xyz[:, :, 2] - (coords[:, 1].to(voxel_features.dtype).unsqueeze(1) * self.voxel_z + self.z_offset)

        features = [pts_base_in, f_cluster, f_center]
        
        pts_depth = torch.norm(pts_xyz, p=2, dim=-1, keepdim=True)
        if self.with_distance:
            features.append(pts_depth)
        
        features = torch.cat(features, dim=-1) # (M, max_pts, 10)

        # 2. 基础流 PFN 提取
        voxel_count = features.shape[1]
        mask = self.get_paddings_indicator(voxel_num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)
        features *= mask
        for pfn in self.pfn_layers:
            features = pfn(features)
        base_pillar = features.squeeze(1) # (M, 64)

        # 3. 物理残差调制 (FiLM)
        # 计算 Pillar 级别的平均物理量与平均距离
        norm_depth = pts_depth / self.gate_r_ref
        phys_input = torch.cat([norm_depth, pts_physics], dim=-1) # (M, max_pts, 3)
        phys_mean = (phys_input * mask).sum(dim=1) / torch.clamp(voxel_num_points.type_as(voxel_features).view(-1, 1), min=1.0) # (M, 3)

        film_params = self.film_generator(phys_mean) # (M, 128)
        gamma, beta = torch.chunk(film_params, 2, dim=-1) # 各 (M, 64)

        # 调制方程：base * (1 + tanh(gamma)) + beta
        # tanh 约束调制幅度在 [-1, 1] 之间，防止数值溢出
        modulated_pillar = base_pillar * (1.0 + torch.tanh(gamma)) + beta

        batch_dict['pillar_features'] = modulated_pillar
        return batch_dict
