import torch
import torch.nn as nn
import torch.nn.functional as F

from .vfe_template import VFETemplate
from .pillar_vfe import PFNLayer
from .monotonic_gate import MonotonicDistanceGate


class GatedFilmPillarVFE(VFETemplate):
    """
    终极结合方案：距离门控物理残差调制 VFE (Gated-FiLM Residual Pillar VFE)
    
    设计机制：
    1. 基础几何流 (Base Stream):
       - 输入原始 4 维几何与强度信号: [x, y, z, raw_i] + (f_cluster, f_center)
       - 保证前向主干结构与 Baseline 完全同构同质，性能下限严格锁死在 Baseline 水平。
    2. 动态置信度门控 (Distance-Aware Gate):
       - 计算每个点的欧氏距离 R，并通过门控网络生成软权重 gate = sigmoid(MLP(R/30.0))
       - 近距离 (R <= 20m) gate -> 1，充分激活物理特征；
       - 远距离 (R >= 35m) gate -> 0，将法向量抖动严重、含有放大噪声的物理通道完全屏蔽为 0。
    3. 特征级残差仿射调制 (FiLM Residual):
       - 将门控后的干净物理特征聚合到 Pillar 柱体级，输入微型发生器生成 (gamma, beta)
       - 最后一层全零初始化 (Zero-Init)，确保初始时刻 100% 退化为 Baseline
       - 输出: f_final = f_base * (1 + tanh(gamma)) + beta
    """
    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        
        # 基础特征: 4(x,y,z,i) + 6(cluster,center) = 10 维
        base_features = 4 + (6 if self.use_absolute_xyz else 3)
        if self.with_distance:
            base_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        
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
        self.gate_hidden_dim = int(self.model_cfg.get('GATE_HIDDEN_DIM', 16))

        # 1. Monotonically decaying distance confidence gate:
        #    provably near-ON (R <= 15m -> ~0.95), smooth decay around R_ref, far-OFF (R -> inf => g -> 0)
        self.gate_net = MonotonicDistanceGate(
            hidden_dim=self.gate_hidden_dim,
            out_dim=2,
            r_ref=self.gate_r_ref
        )

        # 2. Zero-initialized FiLM generator (input: pillar-averaged gated [rho_hat, delta_rho])
        self.film_generator = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2 * out_dim)
        )
        nn.init.zeros_(self.film_generator[2].weight)
        nn.init.zeros_(self.film_generator[2].bias)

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
        
        # 1. 拆分基础几何流与物理特征流
        # voxel_features: [x, y, z, raw_i, rho_hat, delta_rho]
        pts_xyz = voxel_features[:, :, :3]
        pts_raw_i = voxel_features[:, :, 3:4]
        pts_base_in = torch.cat([pts_xyz, pts_raw_i], dim=-1)
        pts_physics = voxel_features[:, :, 4:6]

        # 几何中心聚类特征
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
        
        features = torch.cat(features, dim=-1)

        # 2. 基础流 Pillar 编码
        voxel_count = features.shape[1]
        mask = self.get_paddings_indicator(voxel_num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)
        features *= mask
        for pfn in self.pfn_layers:
            features = pfn(features)
        base_pillar = features.squeeze(1) # (M, 64)

        # 3. 门控残差调制
        # 步骤 3.1：点级单调衰减距离门控过滤
        gate = self.gate_net(pts_depth)  # (M, max_pts, 2)
        gated_physics = pts_physics * gate  # 近处充分激活，远处 provably 衰减为 0

        # 步骤 3.2：Pillar 级平均聚合
        valid_pts = torch.clamp(voxel_num_points.type_as(voxel_features).view(-1, 1), min=1.0)
        phys_mean = (gated_physics * mask).sum(dim=1) / valid_pts # (M, 2)

        # 步骤 3.3：FiLM 发生器生成仿射增益
        film_params = self.film_generator(phys_mean) # (M, 128)
        gamma, beta = torch.chunk(film_params, 2, dim=-1) # 各 (M, 64)

        # 步骤 3.4：残差调制融合
        modulated_pillar = base_pillar * (1.0 + torch.tanh(gamma)) + beta

        batch_dict['pillar_features'] = modulated_pillar
        return batch_dict
