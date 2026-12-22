import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .monotonic_gate import MonotonicDistanceGate


class PhysicsUncertaintyRadiometricModulator(nn.Module):
    """
    PURM (Physics-Uncertainty-Guided Radiometric Modulation) Core — Backbone-Agnostic Module.

    Directly operationalizes ALL three physical mechanisms analyzed in Section 3:
      1. Differentiable Sensor-Adaptive Mixture Calibration (Eqs. 2-3):
         - Learnable range decay exponent alpha_phi > 0 & Lambertian exponent kappa_phi in (0, 1).
         - Zero-initialized residual AGC non-linearity correction Delta_psi_agc(R, I_raw).
         - Differentiable Lambertian vs. retro-reflective mixture probability pi_retro in (0, 1)
           preventing over-amplification on license plates, tail-lights, and road signs.
      2. First-Order Error-Propagation Uncertainty Gate (Eq. 5):
         - Computes analytical range-noise variance V_range and grazing-angle variance V_angle
           using learnable noise priors (sigma_I, sigma_theta) and local continuity confidence v_i.
         - Factorized gate g_i = g_mono(R_i) * g_unc(u_range, u_angle, cos_theta, v_i, log(1+|P_j|))
           preserving provable far-range noise immunity: lim_{R -> inf} g_i = 0.
      3. Multi-Statistic Pillar/Voxel Aggregation (mean + max):
         - Preserves sharp local retro-reflective / dark-panel signatures alongside pillar averages.

    Accepts either:
      - Full 8-channel point features: [x, y, z, raw_i, rho_init, delta_rho, cos_theta, normal_conf]
      - Legacy 6-channel point features: [x, y, z, raw_i, rho_init, delta_rho] (auto-recovers proxies)
    """

    def __init__(
        self,
        r0: float = 10.0,
        r_ref: float = 30.0,
        gate_hidden_dim: int = 16,
        eps_cos: float = 0.1,
        rho_tone_scale: float = 1.5,
        gate_activation: str = 'relu',
    ):
        super().__init__()
        self.r0 = float(r0)
        self.r_ref = float(r_ref)
        self.eps_cos = float(eps_cos)
        self.rho_tone_scale = float(rho_tone_scale)
        self.phys_channels = 4  # [rho_phi, delta_rho, intra_pillar_contrast, pi_retro]
        self.out_summary_dim = self.phys_channels * 2  # [mean, max] = 8D

        # 1. Learnable physical parameters (initialized to classical radar equation priors)
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(math.expm1(1.5)), dtype=torch.float32))
        self.raw_kappa = nn.Parameter(torch.tensor(1.7346, dtype=torch.float32))  # sigmoid ~ 0.85

        # Zero-initialized implicit AGC correction Delta_psi_agc(R / R_ref, I_raw)
        self.agc_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.agc_mlp[2].weight)
        nn.init.zeros_(self.agc_mlp[2].bias)

        # Differentiable Lambertian vs. retro-reflective mixture estimator pi_retro (Eq. 3)
        self.retro_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 1),
        )
        # Initialize slightly biased toward Lambertian diffuse regime (~0.2) unless intensity is high
        nn.init.constant_(self.retro_mlp[2].bias, -1.2)

        # 2. First-order error-propagation noise priors (Eq. 5): sigma_I^2, sigma_theta^2 > 0
        self.raw_sigma_i = nn.Parameter(torch.tensor(math.log(math.expm1(0.05)), dtype=torch.float32))
        self.raw_sigma_theta = nn.Parameter(torch.tensor(math.log(math.expm1(0.08)), dtype=torch.float32))

        # Provably monotonic distance decay factor g_mono(R) in (0, 1)^4
        self.mono_gate = MonotonicDistanceGate(
            hidden_dim=gate_hidden_dim,
            out_dim=self.phys_channels,
            r_ref=self.r_ref,
            activation=gate_activation,
        )

        # Uncertainty & local density refinement gate g_unc in (0, 1)^4
        # Input: [u_range, u_angle, cos_theta, normal_conf, log(1 + num_pts)]
        self.unc_gate = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, self.phys_channels),
            nn.Sigmoid(),
        )
        # Initialize bias positive so g_unc starts open (~0.8) and learns to suppress high-uncertainty points
        nn.init.constant_(self.unc_gate[2].bias, 1.4)

    @property
    def alpha_phi(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha)

    @property
    def kappa_phi(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_kappa)

    def forward(
        self,
        voxel_features: torch.Tensor,
        voxel_num_points: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            voxel_features: (M, P, C) with C >= 6 (recommended C == 8)
            voxel_num_points: (M,) integer/float count of valid points per voxel/pillar
            mask: (M, P, 1) float tensor (1.0 for valid points, 0.0 for padded zeros)
        Returns:
            phys_summary: (M, 8) aggregated uncertainty-gated radiometric descriptor [mean, max]
        """
        # Run log/exp/variance physics math in FP32 for numerical precision under AMP/BF16
        orig_dtype = voxel_features.dtype
        with torch.cuda.amp.autocast(enabled=False):
            voxel_features = voxel_features.float()
            mask = mask.float()
            return self._forward_fp32(voxel_features, voxel_num_points, mask).to(orig_dtype)

    def _forward_fp32(
        self,
        voxel_features: torch.Tensor,
        voxel_num_points: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        C = voxel_features.shape[-1]
        pts_xyz = voxel_features[:, :, :3]
        raw_i = torch.clamp(voxel_features[:, :, 3:4], min=0.0)
        rho_init = voxel_features[:, :, 4:5]
        delta_rho = voxel_features[:, :, 5:6]

        depth = torch.norm(pts_xyz, p=2, dim=-1, keepdim=True)  # (M, P, 1)
        depth_safe = torch.clamp(depth, min=1.0)
        norm_depth = depth / self.r_ref

        if C >= 8:
            cos_theta = torch.clamp(voxel_features[:, :, 6:7], min=self.eps_cos, max=1.0)
            normal_conf = torch.clamp(voxel_features[:, :, 7:8], min=0.0, max=1.0)
        else:
            # Graceful fallback for legacy 6-channel data: infer cos_theta proxy from rho_init
            est_i_comp = raw_i * torch.pow(depth_safe / self.r0, 1.5)
            cos_proxy = est_i_comp / torch.clamp(rho_init * 3.0, min=1e-3)
            cos_theta = torch.clamp(cos_proxy, min=self.eps_cos, max=1.0)
            normal_conf = torch.ones_like(cos_theta)

        # --- Stage 1: Differentiable Sensor-Adaptive Mixture Calibration (Eqs. 2-3) ---
        alpha = self.alpha_phi
        kappa = self.kappa_phi
        log_r_ratio = torch.log(depth_safe / self.r0)
        agc_delta = self.agc_mlp(torch.cat([norm_depth, raw_i], dim=-1))

        log_rho_retro = torch.log(raw_i + 1e-3) + alpha * log_r_ratio + agc_delta
        log_rho_diff = log_rho_retro - kappa * torch.log(cos_theta)

        # Smooth tone-mapped reflectance in (0, 1) (non-vanishing gradients)
        lin_retro = torch.exp(torch.clamp(log_rho_retro, min=-6.0, max=4.0))
        lin_diff = torch.exp(torch.clamp(log_rho_diff, min=-6.0, max=4.0))
        rho_retro = lin_retro / (lin_retro + self.rho_tone_scale)
        rho_diff = lin_diff / (lin_diff + self.rho_tone_scale)

        pi_retro = torch.sigmoid(self.retro_mlp(torch.cat([raw_i, norm_depth, cos_theta, delta_rho], dim=-1)))
        rho_phi = (1.0 - pi_retro) * rho_diff + pi_retro * rho_retro

        # Intra-pillar/voxel radiometric contrast (isolates retro-reflectors / dark paint boundaries)
        valid_cnt = torch.clamp(voxel_num_points.type_as(voxel_features).view(-1, 1, 1), min=1.0)
        rho_pillar_mean = (rho_phi * mask).sum(dim=1, keepdim=True) / valid_cnt
        intra_contrast = (rho_phi - rho_pillar_mean) * mask

        phys_desc = torch.cat([rho_phi, delta_rho, intra_contrast, pi_retro], dim=-1)  # (M, P, 4)

        # --- Stage 2: First-Order Error-Propagation Uncertainty Gate (Eq. 5) ---
        sigma_i_sq = F.softplus(self.raw_sigma_i) ** 2
        sigma_th_sq = F.softplus(self.raw_sigma_theta) ** 2
        r_pow = torch.pow(depth_safe / self.r0, alpha)
        sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta * cos_theta, min=0.0))

        var_range = (r_pow * r_pow) * sigma_i_sq / (cos_theta * cos_theta)
        var_angle = ((raw_i * r_pow * sin_theta / (cos_theta * cos_theta)) ** 2) * sigma_th_sq * (2.0 - normal_conf)

        u_range = torch.log1p(torch.clamp(var_range, min=0.0, max=1e4))
        u_angle = torch.log1p(torch.clamp(var_angle, min=0.0, max=1e4))
        log_density = torch.log1p(valid_cnt).expand_as(depth)

        g_mono = self.mono_gate(depth)  # (M, P, 4), provably -> 0 as R -> inf
        unc_in = torch.cat([u_range, u_angle, cos_theta, normal_conf, log_density], dim=-1)
        g_unc = self.unc_gate(unc_in)  # (M, P, 4) in (0, 1)

        total_gate = g_mono * g_unc
        gated_phys = phys_desc * total_gate * mask  # (M, P, 4)

        # --- Stage 3: Dual-Statistic Aggregation (mean + max-pool over valid points) ---
        phys_mean = gated_phys.sum(dim=1) / valid_cnt.squeeze(-1)  # (M, 4)
        neg_inf_fill = torch.where(mask > 0.5, gated_phys, torch.full_like(gated_phys, -1e4))
        phys_max = neg_inf_fill.max(dim=1)[0]
        # Guard against rare empty-mask slices
        has_pts = (mask.sum(dim=1) > 0.5).expand_as(phys_max)
        phys_max = torch.where(has_pts, phys_max, torch.zeros_like(phys_max))

        return torch.cat([phys_mean, phys_max], dim=-1)  # (M, 8)

    @torch.no_grad()
    def inspect_gate_curve(self, distances=None):
        """Return monotonic distance gate curve across all 4 physics channels."""
        return self.mono_gate.inspect_gate_curve(distances=distances)

    @torch.no_grad()
    def inspect_physics_params(self) -> dict:
        """Export interpretable learned radiometric physics parameters for scientific analysis."""
        return {
            'alpha_phi': float(self.alpha_phi.item()),
            'kappa_phi': float(self.kappa_phi.item()),
            'sigma_I': float(F.softplus(self.raw_sigma_i).item()),
            'sigma_theta': float(F.softplus(self.raw_sigma_theta).item()),
            'r_ref': self.r_ref,
        }
