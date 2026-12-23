import torch
import torch.nn as nn

from .vfe_template import VFETemplate
from .pillar_vfe import PFNLayer
from .physics_uncertainty_modulator import PhysicsUncertaintyRadiometricModulator


class PURMPillarVFE(VFETemplate):
    """
    PURM-Pillar VFE (Upgraded Gated-FiLM v2 for Pillar-Based 3D Detectors such as PointPillars).

    Combines:
      - Immutable Base Geometric Pillar Stream (exact PointPillars PFN on [x, y, z, I_raw, cluster, center])
      - PhysicsUncertaintyRadiometricModulator (learnable AGC + retro mixture + Eq. 5 uncertainty gate)
      - Zero-Initialized FiLM Residual Modulation guaranteeing h_final^(0) == h_base^(0) at step t=0.
    """

    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ

        base_features = 4 + (6 if self.use_absolute_xyz else 3)
        if self.with_distance:
            base_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        num_filters = [base_features] + list(self.num_filters)

        pfn_layers = []
        for i in range(len(num_filters) - 1):
            pfn_layers.append(
                PFNLayer(num_filters[i], num_filters[i + 1], self.use_norm, last_layer=(i >= len(num_filters) - 2))
            )
        self.pfn_layers = nn.ModuleList(pfn_layers)

        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size[0], voxel_size[1], voxel_size[2]
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        out_dim = self.num_filters[-1]
        self.gate_r_ref = float(self.model_cfg.get('GATE_R_REF', 30.0))
        self.gate_hidden_dim = int(self.model_cfg.get('GATE_HIDDEN_DIM', 16))
        self.gate_activation = str(self.model_cfg.get('GATE_ACT', 'relu'))
        self.bounded_film = bool(self.model_cfg.get('BOUNDED_FILM', False))
        self.gamma_scale = float(self.model_cfg.get('GAMMA_SCALE', 0.5))
        self.beta_scale = float(self.model_cfg.get('BETA_SCALE', 0.25))

        self.purm = PhysicsUncertaintyRadiometricModulator(
            r0=float(self.model_cfg.get('PIR_R0', 10.0)),
            r_ref=self.gate_r_ref,
            gate_hidden_dim=self.gate_hidden_dim,
            gate_activation=self.gate_activation,
        )

        # Zero-initialized FiLM generator: 8D physics summary -> 2 * out_dim (gamma, beta)
        self.film_generator = nn.Sequential(
            nn.Linear(self.purm.out_summary_dim, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 2 * out_dim),
        )
        nn.init.zeros_(self.film_generator[2].weight)
        nn.init.zeros_(self.film_generator[2].bias)

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    def inspect_gate_curve(self, distances=None):
        return self.purm.inspect_gate_curve(distances=distances)

    def inspect_physics_params(self):
        return self.purm.inspect_physics_params()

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
        pts_raw_i = voxel_features[:, :, 3:4]
        pts_base_in = torch.cat([pts_xyz, pts_raw_i], dim=-1)

        points_mean = pts_xyz.sum(dim=1, keepdim=True) / torch.clamp(
            voxel_num_points.type_as(voxel_features).view(-1, 1, 1), min=1.0
        )
        f_cluster = pts_xyz - points_mean

        f_center = torch.zeros_like(pts_xyz)
        f_center[:, :, 0] = pts_xyz[:, :, 0] - (coords[:, 3].to(voxel_features.dtype).unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = pts_xyz[:, :, 1] - (coords[:, 2].to(voxel_features.dtype).unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = pts_xyz[:, :, 2] - (coords[:, 1].to(voxel_features.dtype).unsqueeze(1) * self.voxel_z + self.z_offset)

        features = [pts_base_in, f_cluster, f_center]
        if self.with_distance:
            features.append(torch.norm(pts_xyz, p=2, dim=-1, keepdim=True))
        features = torch.cat(features, dim=-1)

        voxel_count = features.shape[1]
        mask = self.get_paddings_indicator(voxel_num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)
        features = features * mask

        for pfn in self.pfn_layers:
            features = pfn(features)
        base_pillar = features.squeeze(1)  # (M, 64)

        phys_summary = self.purm(voxel_features, voxel_num_points, mask)  # (M, 8)
        film_params = self.film_generator(phys_summary)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)

        if self.bounded_film:
            batch_dict['pillar_features'] = (
                base_pillar * (1.0 + self.gamma_scale * torch.tanh(gamma))
                + self.beta_scale * torch.tanh(beta)
            )
        else:
            batch_dict['pillar_features'] = base_pillar * (1.0 + torch.tanh(gamma)) + beta
        return batch_dict


class PURMVoxelVFE(VFETemplate):
    """
    PURM-Voxel VFE (Backbone-Agnostic Voxel Encoder for Sparse 3D CNN / Two-Stage Detectors:
    SECOND, Voxel-RCNN, PV-RCNN).

    Design preserving exact t=0 equivalence with MeanVFE:
      - Computes standard MeanVFE base coordinates & mean raw intensity: [x_bar, y_bar, z_bar, I_bar].
      - Spatial coordinates [x_bar, y_bar, z_bar] remain strictly immutable.
      - Modulates voxel intensity channel via zero-initialized FiLM: I_mod = I_bar * (1 + tanh(gamma)) + beta.
      - Optionally appends `extra_channels` (default 4, total OUT_DIM=8) zero-initialized physics
        embedding channels so VoxelBackBone8x receives strictly identical activations to MeanVFE at t=0
        while progressively learning rich multi-channel radiometric cues during training.
    """

    def __init__(self, model_cfg, num_point_features, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.extra_channels = int(self.model_cfg.get('EXTRA_CHANNELS', 4))
        self.bounded_extra = bool(self.model_cfg.get('BOUNDED_EXTRA', False))
        self.gate_activation = str(self.model_cfg.get('GATE_ACT', 'relu'))
        self.out_dim = 4 + self.extra_channels
        self.gate_r_ref = float(self.model_cfg.get('GATE_R_REF', 30.0))
        self.gate_hidden_dim = int(self.model_cfg.get('GATE_HIDDEN_DIM', 16))

        self.purm = PhysicsUncertaintyRadiometricModulator(
            r0=float(self.model_cfg.get('PIR_R0', 10.0)),
            r_ref=self.gate_r_ref,
            gate_hidden_dim=self.gate_hidden_dim,
            gate_activation=self.gate_activation,
        )

        # Zero-initialized FiLM generator for scalar intensity (gamma_I, beta_I) + extra_channels
        self.voxel_modulator = nn.Sequential(
            nn.Linear(self.purm.out_summary_dim, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 2 + self.extra_channels),
        )
        nn.init.zeros_(self.voxel_modulator[2].weight)
        nn.init.zeros_(self.voxel_modulator[2].bias)

    def get_output_feature_dim(self):
        return self.out_dim

    def inspect_gate_curve(self, distances=None):
        return self.purm.inspect_gate_curve(distances=distances)

    def inspect_physics_params(self):
        return self.purm.inspect_physics_params()

    def get_paddings_indicator(self, actual_num, max_num, axis=0):
        actual_num = torch.unsqueeze(actual_num, axis + 1)
        max_num_shape = [1] * len(actual_num.shape)
        max_num_shape[axis + 1] = -1
        max_num = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(max_num_shape)
        return actual_num.int() > max_num

    def forward(self, batch_dict, **kwargs):
        voxel_features = batch_dict['voxels']
        voxel_num_points = batch_dict['voxel_num_points']

        voxel_count = voxel_features.shape[1]
        mask = self.get_paddings_indicator(voxel_num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)

        normalizer = torch.clamp_min(voxel_num_points.view(-1, 1), min=1.0).type_as(voxel_features)
        base_4d = (voxel_features[:, :, :4] * mask).sum(dim=1) / normalizer  # (M, 4) == MeanVFE
        xyz_mean = base_4d[:, :3]
        i_mean = base_4d[:, 3:4]

        phys_summary = self.purm(voxel_features, voxel_num_points, mask)  # (M, 8)
        mod_out = self.voxel_modulator(phys_summary)  # (M, 2 + extra_channels)
        gamma_i = mod_out[:, 0:1]
        beta_i = mod_out[:, 1:2]
        if self.bounded_extra:
            # Keep modulated intensity & appended radiometric embeddings strictly bounded
            # so SubMConv3d(4+K -> 16) preserves full vertical z/dz geometric bandwidth.
            i_mod = i_mean * (1.0 + 0.5 * torch.tanh(gamma_i)) + 0.25 * torch.tanh(beta_i)
            if self.extra_channels > 0:
                extra_emb = 0.5 * torch.tanh(mod_out[:, 2:])
                out_feat = torch.cat([xyz_mean, i_mod, extra_emb], dim=-1)
            else:
                out_feat = torch.cat([xyz_mean, i_mod], dim=-1)
        else:
            i_mod = i_mean * (1.0 + torch.tanh(gamma_i)) + beta_i
            if self.extra_channels > 0:
                extra_emb = mod_out[:, 2:]
                out_feat = torch.cat([xyz_mean, i_mod, extra_emb], dim=-1)
            else:
                out_feat = torch.cat([xyz_mean, i_mod], dim=-1)

        batch_dict['voxel_features'] = out_feat.contiguous()
        return batch_dict
