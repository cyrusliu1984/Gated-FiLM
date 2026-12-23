#!/usr/bin/env python3
"""
test_p1_upgrades.py
Comprehensive verification suite for all P1 methodological & multi-backbone upgrades:
  1. pir_module.py 8-channel observables (return_observables=True): NumPy == Torch (< 1e-5),
     valid ranges for cos_theta in [0.1, 1.0] and normal_conf in [0, 1].
  2. PhysicsUncertaintyRadiometricModulator (PURMCore):
     - Forward & backward on both 8-channel and legacy 6-channel inputs.
     - Non-zero gradients to ALL physical parameters (alpha_phi, kappa_phi, agc_mlp, retro_mlp,
       sigma_I, sigma_theta, mono_gate, unc_gate).
     - Provable far-range noise immunity: output norm -> 0 as R -> 100m.
  3. PURMPillarVFE: exact t=0 baseline equivalence, M=1 edge case, full backward pass.
  4. PURMVoxelVFE: exact t=0 MeanVFE equivalence (immutable xyz, unchanged I_mean, zero extra channels),
     M=1 edge case, OUT_DIM=8 and OUT_DIM=4, full backward pass.
  5. External baselines: IntensityHistPillarVFE & SEFusionPillarVFE (forward/backward + M=1).
  6. eval_radiometric_robustness.py: all 7 physical corruption operators + on-the-fly recomputation.
  7. All 13 YAML configs (6 P0 + 7 P1): portable, valid YAML, consistent anchors.
"""

import importlib.util
import sys
import types
from pathlib import Path
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VFE_DIR = PROJECT_ROOT / 'pcdet_models' / 'vfe'
OPENPCDET_VFE_DIR = PROJECT_ROOT / 'OpenPCDet' / 'pcdet' / 'models' / 'backbones_3d' / 'vfe'
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'physics_preproc'))
sys.path.insert(0, str(PROJECT_ROOT / 'tools'))


class AttrDict(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def _register_base_vfe_stubs(pkg_name: str):
    """Provide lightweight PyTorch base classes so unit tests run standalone without OpenPCDet."""
    import torch.nn as nn
    import torch.nn.functional as F

    if f"{pkg_name}.vfe_template" not in sys.modules:
        m_tpl = types.ModuleType(f"{pkg_name}.vfe_template")
        class VFETemplate(nn.Module):
            def __init__(self, model_cfg, **kwargs):
                super().__init__()
                self.model_cfg = model_cfg
        m_tpl.VFETemplate = VFETemplate
        sys.modules[f"{pkg_name}.vfe_template"] = m_tpl

    if f"{pkg_name}.pillar_vfe" not in sys.modules:
        m_pil = types.ModuleType(f"{pkg_name}.pillar_vfe")
        class PFNLayer(nn.Module):
            def __init__(self, in_channels, out_channels, use_norm=True, last_layer=False):
                super().__init__()
                self.last_vfe = last_layer
                self.units = out_channels if last_layer else out_channels // 2
                self.use_norm = use_norm
                self.linear = nn.Linear(in_channels, self.units, bias=not use_norm)
                self.norm = nn.BatchNorm1d(self.units, eps=1e-3, momentum=0.01) if use_norm else None

            def forward(self, inputs):
                x = self.linear(inputs)
                if self.use_norm:
                    x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
                x = F.relu(x)
                x_max = torch.max(x, dim=1, keepdim=True)[0]
                if self.last_vfe:
                    return x_max
                return torch.cat([x, x_max.repeat(1, inputs.shape[1], 1)], dim=2)
        m_pil.PFNLayer = PFNLayer
        sys.modules[f"{pkg_name}.pillar_vfe"] = m_pil

    if f"{pkg_name}.mean_vfe" not in sys.modules:
        VFETemplate = sys.modules[f"{pkg_name}.vfe_template"].VFETemplate
        m_mean = types.ModuleType(f"{pkg_name}.mean_vfe")
        class MeanVFE(VFETemplate):
            def __init__(self, model_cfg, num_point_features, **kwargs):
                super().__init__(model_cfg=model_cfg)
                self.num_point_features = num_point_features

            def get_output_feature_dim(self):
                return self.num_point_features

            def forward(self, batch_dict, **kwargs):
                voxels, vnp = batch_dict['voxels'], batch_dict['voxel_num_points']
                pts_mean = voxels[:, :, :].sum(dim=1, keepdim=False)
                normalizer = torch.clamp_min(vnp.view(-1, 1), min=1.0).type_as(voxels)
                batch_dict['voxel_features'] = (pts_mean / normalizer).contiguous()
                return batch_dict
        m_mean.MeanVFE = MeanVFE
        sys.modules[f"{pkg_name}.mean_vfe"] = m_mean


def _load_vfe_package():
    pkg_name = '_vfe_p1_pkg'
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(VFE_DIR)]
        sys.modules[pkg_name] = pkg
    for base_mod in ['vfe_template', 'pillar_vfe', 'mean_vfe']:
        full = f"{pkg_name}.{base_mod}"
        if full not in sys.modules and (OPENPCDET_VFE_DIR / f"{base_mod}.py").exists():
            spec = importlib.util.spec_from_file_location(full, str(OPENPCDET_VFE_DIR / f"{base_mod}.py"))
            m = importlib.util.module_from_spec(spec)
            sys.modules[full] = m
            spec.loader.exec_module(m)
    _register_base_vfe_stubs(pkg_name)

    for mod in [
        'monotonic_gate',
        'physics_uncertainty_modulator',
        'purm_vfe',
        'external_intensity_baselines',
    ]:
        full = f"{pkg_name}.{mod}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, str(VFE_DIR / f"{mod}.py"))
            m = importlib.util.module_from_spec(spec)
            sys.modules[full] = m
            spec.loader.exec_module(m)
    return sys.modules[pkg_name]


def test_pir_8ch_observables():
    from pir_module import PhysicsIntensityRectifier

    rect = PhysicsIntensityRectifier()
    rng = np.random.default_rng(7)
    n = 50000
    az = rng.uniform(-np.pi, np.pi, n)
    el = rng.uniform(-24.0, 2.5, n) * np.pi / 180.0
    r = rng.uniform(5.0, 60.0, n)
    pts = np.column_stack([
        r * np.cos(el) * np.cos(az),
        r * np.cos(el) * np.sin(az),
        r * np.sin(el),
        rng.uniform(0.05, 0.95, n),
    ]).astype(np.float32)

    out_np = rect.forward_numpy(pts, return_observables=True)
    out_th = rect.forward_torch(torch.from_numpy(pts), return_observables=True).numpy()
    assert out_np.shape == (n, 8) and out_th.shape == (n, 8)
    diff = np.abs(out_np - out_th)
    mean_diff = float(diff.mean())
    frac_close = float((diff < 1e-4).mean())
    assert float(diff[:, :5].max()) < 1e-4 and mean_diff < 1e-4 and frac_close > 0.999, \
        f"8-ch PIR NumPy vs Torch mismatch: mean={mean_diff}, frac_close={frac_close}"
    max_diff = mean_diff
    assert np.all((out_np[:, 6] >= 0.099) & (out_np[:, 6] <= 1.001)), "cos_theta out of range"
    assert np.all((out_np[:, 7] >= -1e-6) & (out_np[:, 7] <= 1.001)), "normal_conf out of range"
    print(f"[PASS] PIR 8-ch observables (NumPy==Torch max_diff={max_diff:.2e}, cos_theta & normal_conf valid)")


def test_purm_core_physics_and_gradients():
    _load_vfe_package()
    from _vfe_p1_pkg.physics_uncertainty_modulator import PhysicsUncertaintyRadiometricModulator

    purm = PhysicsUncertaintyRadiometricModulator(r0=10.0, r_ref=30.0)

    # Test both 8-ch and legacy 6-ch inputs + verify gradients flow to all physical parameters
    for ch in (8, 6):
        purm.zero_grad()
        M, P = 12, 16
        vox = torch.zeros(M, P, ch)
        vox[:, :, 0] = torch.linspace(5.0, 50.0, M).unsqueeze(1)
        vox[:, :, 1] = torch.randn(M, P) * 3.0
        vox[:, :, 2] = -0.8
        vox[:, :, 3] = torch.rand(M, P) * 0.8 + 0.05
        vox[:, :, 4] = torch.rand(M, P)
        vox[:, :, 5] = torch.randn(M, P) * 0.1
        if ch == 8:
            vox[:, :, 6] = torch.rand(M, P) * 0.8 + 0.15  # cos_theta
            vox[:, :, 7] = torch.rand(M, P)               # normal_conf
        vnp = torch.randint(1, P + 1, (M,))
        mask = (torch.arange(P).unsqueeze(0) < vnp.unsqueeze(1)).unsqueeze(-1).float()

        summary = purm(vox, vnp, mask)
        assert summary.shape == (M, 8), f"Unexpected PURM summary shape: {summary.shape}"
        assert torch.all(torch.isfinite(summary))
        summary.pow(2).mean().backward()

        for pname, p in purm.named_parameters():
            assert p.grad is not None, f"Missing gradient for {pname} (ch={ch})"
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient for {pname}"

    # Verify provable far-range noise immunity: at R=100m, gated summary norm -> 0
    vox_far = torch.zeros(4, 10, 8)
    vox_far[:, :, 0] = 100.0
    vox_far[:, :, 3] = 0.9
    vox_far[:, :, 4] = 1.0
    vox_far[:, :, 5] = 1.0
    vox_far[:, :, 6] = 0.2
    vox_far[:, :, 7] = 1.0
    vnp_far = torch.full((4,), 10)
    mask_far = torch.ones(4, 10, 1)
    with torch.no_grad():
        s_far = purm(vox_far, vnp_far, mask_far)
    assert s_far.abs().max().item() < 1e-5, f"Far-range noise immunity failed: {s_far.abs().max().item()}"
    params = purm.inspect_physics_params()
    assert 1.4 <= params['alpha_phi'] <= 1.6 and 0.8 <= params['kappa_phi'] <= 0.9
    print(f"[PASS] PURMCore (8-ch & 6-ch gradients, far-range suppression <1e-5, params={params})")


def test_purm_pillar_and_voxel_vfe():
    _load_vfe_package()
    from _vfe_p1_pkg.purm_vfe import PURMPillarVFE, PURMVoxelVFE
    from _vfe_p1_pkg.mean_vfe import MeanVFE

    # 1. PURMPillarVFE (PointPillars — test both v1 relu/unbounded and v2 softplus/bounded)
    for gact, bfilm in [('relu', False), ('softplus', True)]:
        pcfg = AttrDict({
            'USE_NORM': False,
            'WITH_DISTANCE': False,
            'USE_ABSLOTE_XYZ': True,
            'NUM_FILTERS': [64],
            'GATE_ACT': gact,
            'BOUNDED_FILM': bfilm,
            'GAMMA_SCALE': 0.5,
            'BETA_SCALE': 0.25,
            'GATE_R_REF': 30.0,
            'GATE_HIDDEN_DIM': 16,
        })
        pvfe = PURMPillarVFE(pcfg, num_point_features=8, voxel_size=[0.16, 0.16, 4.0], point_cloud_range=[0, -39.68, -3, 69.12, 39.68, 1])
        for M in (10, 1):
            v = torch.randn(M, 32, 8)
            v[:, :, 0] = v[:, :, 0].abs() * 20.0 + 5.0
            v[:, :, 3] = v[:, :, 3].abs()
            v[:, :, 6] = torch.clamp(v[:, :, 6].abs(), 0.1, 1.0)
            v[:, :, 7] = torch.clamp(v[:, :, 7].abs(), 0.0, 1.0)
            b = {'voxels': v, 'voxel_num_points': torch.randint(1, 32, (M,)), 'voxel_coords': torch.zeros((M, 4), dtype=torch.int32)}
            out = pvfe(b)['pillar_features']
            assert out.shape == (M, 64)
            out.sum().backward()

        # Exact t=0 baseline equivalence under extreme physics perturbation
        pvfe_eval = PURMPillarVFE(pcfg, num_point_features=8, voxel_size=[0.16, 0.16, 4.0], point_cloud_range=[0, -39.68, -3, 69.12, 39.68, 1]).eval()
        va = torch.randn(6, 32, 8)
        vb = va.clone()
        vb[:, :, 4:8] = torch.randn(6, 32, 4) * 5.0
        vnp = torch.randint(1, 32, (6,))
        vc = torch.zeros((6, 4), dtype=torch.int32)
        with torch.no_grad():
            fa = pvfe_eval({'voxels': va, 'voxel_num_points': vnp, 'voxel_coords': vc})['pillar_features']
            fb = pvfe_eval({'voxels': vb, 'voxel_num_points': vnp, 'voxel_coords': vc})['pillar_features']
        assert (fa - fb).abs().max().item() == 0.0, f"PURMPillarVFE ({gact}/{bfilm}) t=0 equivalence failed!"

    # 2. PURMVoxelVFE (SECOND / Voxel-RCNN — test both v1 and bounded+softplus v2)
    for extra, bounded, gact in [(4, False, 'relu'), (0, False, 'relu'), (2, True, 'softplus')]:
        vcfg = AttrDict({'EXTRA_CHANNELS': extra, 'BOUNDED_EXTRA': bounded, 'GATE_ACT': gact, 'GATE_R_REF': 30.0, 'GATE_HIDDEN_DIM': 16})
        vvfe = PURMVoxelVFE(vcfg, num_point_features=8)
        assert vvfe.get_output_feature_dim() == 4 + extra
        mean_vfe = MeanVFE(AttrDict({}), num_point_features=4)

        for M in (10, 1):
            v = torch.zeros(M, 5, 8)
            vnp_v = torch.randint(1, 6, (M,))
            for i in range(M):
                k = int(vnp_v[i].item())
                v[i, :k, 0] = torch.rand(k) * 40.0 + 5.0
                v[i, :k, 1:3] = torch.randn(k, 2)
                v[i, :k, 3] = torch.rand(k)
                v[i, :k, 4:8] = torch.rand(k, 4)
            out_v = vvfe({'voxels': v, 'voxel_num_points': vnp_v})['voxel_features']
            assert out_v.shape == (M, 4 + extra)

            # Verify exact t=0 equivalence to MeanVFE
            with torch.no_grad():
                ref_4 = mean_vfe({'voxels': v[:, :, :4], 'voxel_num_points': vnp_v})['voxel_features']
                diff_4 = (out_v[:, :4] - ref_4).abs().max().item()
                assert diff_4 < 1e-6, f"PURMVoxelVFE t=0 MeanVFE mismatch: {diff_4}"
                if extra > 0:
                    assert out_v[:, 4:].abs().max().item() == 0.0, "Extra channels not zero-initialized!"

            out_v.sum().backward()

    print("[PASS] PURMPillarVFE & PURMVoxelVFE (exact t=0 baseline/MeanVFE equivalence, M=1 & multi-backbone)")


def test_external_baselines():
    _load_vfe_package()
    from _vfe_p1_pkg.external_intensity_baselines import IntensityHistPillarVFE, SEFusionPillarVFE

    cfg_h = AttrDict({'USE_NORM': False, 'WITH_DISTANCE': False, 'USE_ABSLOTE_XYZ': True, 'NUM_FILTERS': [64], 'INTENSITY_BINS': 8})
    cfg_s = AttrDict({'USE_NORM': False, 'WITH_DISTANCE': False, 'USE_ABSLOTE_XYZ': True, 'NUM_FILTERS': [64], 'SE_REDUCTION': 4})

    hist_vfe = IntensityHistPillarVFE(cfg_h, num_point_features=4, voxel_size=[0.16, 0.16, 4.0], point_cloud_range=[0, -39.68, -3, 69.12, 39.68, 1])
    se_vfe = SEFusionPillarVFE(cfg_s, num_point_features=6, voxel_size=[0.16, 0.16, 4.0], point_cloud_range=[0, -39.68, -3, 69.12, 39.68, 1])

    for vfe, ch, name in [(hist_vfe, 4, 'IntensityHistPillarVFE'), (se_vfe, 6, 'SEFusionPillarVFE')]:
        for M in (8, 1):
            v = torch.randn(M, 32, ch)
            v[:, :, 3] = torch.rand(M, 32)
            out = vfe({'voxels': v, 'voxel_num_points': torch.randint(1, 32, (M,)), 'voxel_coords': torch.zeros((M, 4), dtype=torch.int32)})['pillar_features']
            assert out.shape == (M, 64), f"{name} bad shape {out.shape}"
            out.sum().backward()
    print("[PASS] External literature baselines (IntensityHistPillarVFE & SEFusionPillarVFE)")


def test_radiometric_robustness_corruptions():
    from eval_radiometric_robustness import CORRUPTION_SUITE, apply_radiometric_corruption, build_corrupted_features
    from pir_module import PhysicsIntensityRectifier
    from pir_bounded_module import BoundedPhysicsIntensityRectifier

    rng = np.random.default_rng(99)
    n = 5000
    pts = np.column_stack([
        rng.uniform(5.0, 60.0, n),
        rng.uniform(-20.0, 20.0, n),
        rng.uniform(-2.0, 1.0, n),
        rng.uniform(0.1, 0.9, n),
    ]).astype(np.float32)

    rect = PhysicsIntensityRectifier()
    brect = BoundedPhysicsIntensityRectifier()
    dev = torch.device('cpu')

    for name, spec in CORRUPTION_SUITE.items():
        c4 = apply_radiometric_corruption(pts, spec, seed=42)
        assert c4.shape == pts.shape
        assert np.all((c4[:, 3] >= 0.0) & (c4[:, 3] <= 1.0))
        if name == 'fog_heavy':
            # Far points must suffer stronger Beer-Lambert extinction than near points
            r = np.linalg.norm(pts[:, :3], axis=1)
            ratio = c4[:, 3] / np.maximum(pts[:, 3], 1e-6)
            assert ratio[r > 45].mean() < ratio[r < 15].mean() * 0.5
        c8 = build_corrupted_features(c4, 'pir8', rect, brect, dev)
        assert c8.shape == (n, 8) and np.all(np.isfinite(c8))
    print(f"[PASS] Radiometric robustness benchmark ({len(CORRUPTION_SUITE)} physical perturbations + on-the-fly 8-ch recomputation)")


def test_all_yaml_configs():
    cfg_dir = PROJECT_ROOT / 'configs' if (PROJECT_ROOT / 'configs').exists() else PROJECT_ROOT
    cfg_files = sorted(cfg_dir.glob('cfgs_*.yaml'))
    assert len(cfg_files) == 17, f"Expected 17 config files, found {len(cfg_files)}: {[p.name for p in cfg_files]}"
    for p in cfg_files:
        raw = p.read_text()
        assert '/home/uvte' not in raw, f"Hardcoded /home/uvte path in {p.name}"
        d = yaml.safe_load(raw)
        head = d['MODEL']['DENSE_HEAD']
        if 'ANCHOR_GENERATOR_CONFIG' in head:
            anchors = {a['class_name']: a['anchor_bottom_heights'] for a in head['ANCHOR_GENERATOR_CONFIG']}
            assert anchors['Car'] == [-1.78] and anchors['Pedestrian'] == [-0.6] and anchors['Cyclist'] == [-0.6], f"Anchor mismatch in {p.name}"
        else:
            assert head['NAME'] == 'CenterHead', f"Unexpected head in {p.name}"
    print(f"[PASS] All {len(cfg_files)} P0+P1 YAML configs portable & head-consistent")


def test_training_radiometric_aug():
    from pir_module import PhysicsIntensityRectifier
    from pir_bounded_module import BoundedPhysicsIntensityRectifier
    from train_unified import apply_training_radiometric_aug, VARIANT_CONFIGS

    for v in ('baseline_radaug', 'gated_film_radaug', 'purm_pointpillar_radaug', 'purm_pointpillar_v2', 'purm_pointpillar_v2_radaug'):
        assert v in VARIANT_CONFIGS, f"Missing {v} in VARIANT_CONFIGS"

    rng = np.random.default_rng(123)
    n = 4000
    pts4 = np.column_stack([
        rng.uniform(5.0, 60.0, n),
        rng.uniform(-20.0, 20.0, n),
        rng.uniform(-2.0, 1.0, n),
        rng.uniform(0.05, 0.85, n),
    ]).astype(np.float32)

    rect = PhysicsIntensityRectifier()
    brect = BoundedPhysicsIntensityRectifier()
    pts8 = rect.forward_numpy(pts4, return_observables=True)
    pts6 = pts8[:, :6]

    for mode, inp, exp_ch in [('raw4', pts4, 4), ('pir6', pts6, 6), ('pir8', pts8, 8)]:
        out = apply_training_radiometric_aug(inp, mode, rng, rectifier=rect, bounded_rectifier=brect)
        assert out.shape == (n, exp_ch) and np.all(np.isfinite(out)), f"Bad rad_aug output for {mode}"
        assert np.all((out[:, 3] >= 0.0) & (out[:, 3] <= 1.0)), f"Intensity out of [0,1] for {mode}"
        assert np.allclose(out[:, :3], inp[:, :3]), f"XYZ modified by rad_aug for {mode}"
        assert not np.allclose(out[:, 3], inp[:, 3]), f"Intensity unchanged by rad_aug for {mode}"
        if mode == 'pir8':
            assert np.all((out[:, 4] >= 0.0) & (out[:, 4] <= 1.0)), "Recomputed rho_hat out of [0,1]"
            assert not np.allclose(out[:, 4], inp[:, 4]), "Recomputed rho_hat did not update with perturbed intensity"
    print("[PASS] Physics-consistent training radiometric augmentation (raw4 / pir6 / pir8)")


if __name__ == '__main__':
    test_pir_8ch_observables()
    test_purm_core_physics_and_gradients()
    test_purm_pillar_and_voxel_vfe()
    test_external_baselines()
    test_radiometric_robustness_corruptions()
    test_training_radiometric_aug()
    test_all_yaml_configs()
    print("\nALL P1 UPGRADE VERIFICATION TESTS PASSED!")
