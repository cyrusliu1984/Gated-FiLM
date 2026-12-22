#!/usr/bin/env python3
"""
eval_radiometric_robustness.py
Physics-Grounded Radiometric Corruption Robustness Benchmark (Zero-Retraining Stress Test).
Directly validates the claim of "Radiometrically Robust 3D Object Detection" across 4 real-world
radiometric domain shifts (inspired by KITTI-C / Robo3D / Beer-Lambert atmospheric optics):

  1. fog_mild / fog_heavy  : Beer-Lambert atmospheric extinction I' = I * exp(-2 * beta * R)
  2. agc_gamma_dark        : Cross-sensor nonlinear AGC curve shift I' = clip(0.75 * I^1.4, 0, 1)
  3. agc_gamma_bright      : Cross-sensor high-gain AGC shift       I' = clip(1.30 * I^0.7, 0, 1)
  4. shot_noise            : Photodiode & background clutter noise  I' = clip(I + N(0, 0.08^2), 0, 1)
  5. dark_albedo           : Low-albedo / dark-paint attenuation    I' = 0.40 * I (global dark shift)

CRITICAL INTEGRITY GUARANTEE:
  For PIR / Gated-FiLM / PURM models, physical features (rho_hat, delta_rho, cos_theta, normal_conf)
  are recomputed ON-THE-FLY from the CORRUPTED raw point cloud [x, y, z, I'], ensuring zero leakage
  of clean intensity information.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'tools'))
sys.path.insert(0, str(PROJECT_ROOT / 'physics_preproc'))
sys.path.insert(0, str(PROJECT_ROOT / 'OpenPCDet'))

from pir_module import PhysicsIntensityRectifier
from pir_bounded_module import BoundedPhysicsIntensityRectifier
from train_unified import VARIANT_CONFIGS, GATED_VARIANTS, load_batch_to_device
from eval_unified_kitti import compute_unified_diagnostics


CORRUPTION_SUITE = {
    'clean':            {'type': 'none'},
    'fog_mild':         {'type': 'beer_lambert', 'beta': 0.015},
    'fog_heavy':        {'type': 'beer_lambert', 'beta': 0.030},
    'agc_gamma_dark':   {'type': 'agc_gamma', 'gain': 0.75, 'gamma': 1.4},
    'agc_gamma_bright': {'type': 'agc_gamma', 'gain': 1.30, 'gamma': 0.7},
    'shot_noise':       {'type': 'gaussian_noise', 'sigma': 0.08},
    'dark_albedo':      {'type': 'scale', 'factor': 0.40},
}


def apply_radiometric_corruption(points_4d: np.ndarray, spec: dict, seed: int = 42) -> np.ndarray:
    """Apply deterministic physical radiometric corruption to raw [x, y, z, I] point cloud."""
    pts = np.array(points_4d, dtype=np.float32, copy=True)
    ctype = spec['type']
    if ctype == 'none':
        return pts

    xyz = pts[:, :3]
    raw_i = np.clip(pts[:, 3], 0.0, 1.0)
    r = np.linalg.norm(xyz, axis=1)

    if ctype == 'beer_lambert':
        beta = float(spec['beta'])
        # Two-way optical Beer-Lambert attenuation exp(-2 * beta * R)
        pts[:, 3] = np.clip(raw_i * np.exp(-2.0 * beta * r), 0.0, 1.0)
    elif ctype == 'agc_gamma':
        gain = float(spec['gain'])
        gamma = float(spec['gamma'])
        pts[:, 3] = np.clip(gain * np.power(np.maximum(raw_i, 1e-6), gamma), 0.0, 1.0)
    elif ctype == 'gaussian_noise':
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, float(spec['sigma']), size=raw_i.shape).astype(np.float32)
        pts[:, 3] = np.clip(raw_i + noise, 0.0, 1.0)
    elif ctype == 'scale':
        pts[:, 3] = np.clip(raw_i * float(spec['factor']), 0.0, 1.0)
    else:
        raise ValueError(f"Unknown corruption type: {ctype}")

    return pts


def build_corrupted_features(pts_4d_corrupt: np.ndarray, lidar_mode: str, rectifier, bounded_rectifier, device):
    """Recompute downstream features strictly from the corrupted 4D point cloud."""
    if lidar_mode == 'raw4':
        return pts_4d_corrupt
    if lidar_mode == 'bounded4':
        return bounded_rectifier.forward_numpy(pts_4d_corrupt)
    if device.type == 'cuda':
        pts_t = torch.from_numpy(pts_4d_corrupt).to(device)
        aug8 = rectifier.forward_torch(pts_t, return_observables=True).cpu().numpy()
    else:
        aug8 = rectifier.forward_numpy(pts_4d_corrupt, return_observables=True)

    if lidar_mode == 'pir4':
        return np.column_stack([aug8[:, :3], aug8[:, 4]]).astype(np.float32)
    if lidar_mode == 'pir6':
        return aug8[:, :6].astype(np.float32)
    if lidar_mode == 'pir8':
        return aug8.astype(np.float32)
    raise ValueError(f"Unknown lidar_mode: {lidar_mode}")


def run_robustness_benchmark(args):
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg_name, lidar_mode = VARIANT_CONFIGS[args.variant]
    cfg_path = PROJECT_ROOT / 'configs' / cfg_name
    if not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_name
    cfg_from_yaml_file(str(cfg_path), cfg)
    cfg.DATA_CONFIG.DATA_PATH = str(Path(args.data_path).resolve())

    ckpt = torch.load(args.ckpt, map_location=device)
    if 'r_ref' in ckpt and args.variant in GATED_VARIANTS:
        cfg.MODEL.VFE.GATE_R_REF = float(ckpt['r_ref'])

    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=0,
        logger=None,
        training=False,
    )
    val_set = val_loader.dataset
    val_set.root_split_path = val_set.root_path / 'training'

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=val_set)
    state_dict = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device).eval()

    rectifier = PhysicsIntensityRectifier().to(device)
    bounded_rectifier = BoundedPhysicsIntensityRectifier()

    selected = args.corruptions if args.corruptions else list(CORRUPTION_SUITE.keys())
    summary = {'variant': args.variant, 'ckpt': str(args.ckpt), 'corruptions': {}}

    for cname in selected:
        spec = CORRUPTION_SUITE[cname]
        print(f"\n=== Evaluating [{args.variant}] under corruption: {cname} ({spec}) ===")

        def _make_corrupted_loader(cur_spec):
            def _get_lidar(idx):
                raw_path = val_set.root_split_path / 'velodyne' / f"{idx}.bin"
                raw4 = np.fromfile(str(raw_path), dtype=np.float32).reshape(-1, 4)
                frame_seed = abs(hash(str(idx))) % (2**31)
                corrupt4 = apply_radiometric_corruption(raw4, cur_spec, seed=frame_seed)
                return build_corrupted_features(corrupt4, lidar_mode, rectifier, bounded_rectifier, device)
            return _get_lidar

        val_set.get_lidar = _make_corrupted_loader(spec)

        det_annos = []
        all_pred_boxes, all_pred_scores, all_gt_boxes = [], [], []
        with torch.no_grad():
            for batch_dict in val_loader:
                gt_raw = batch_dict['gt_boxes'][0]
                gt_boxes = gt_raw.cpu().numpy() if isinstance(gt_raw, torch.Tensor) else np.asarray(gt_raw)
                gt_cars = gt_boxes[(gt_boxes[:, 3] > 0) & (gt_boxes[:, -1] == 1)]
                all_gt_boxes.append(gt_cars)

                load_batch_to_device(batch_dict, device)
                pred_dicts, _ = model(batch_dict)
                det_annos.extend(
                    val_set.generate_prediction_dicts(batch_dict, pred_dicts, cfg.CLASS_NAMES, output_path=None)
                )
                boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
                scores = pred_dicts[0]['pred_scores'].cpu().numpy()
                labels = pred_dicts[0]['pred_labels'].cpu().numpy()
                car_mask = (labels == 1) & (scores > 0.1)
                all_pred_boxes.append(boxes[car_mask])
                all_pred_scores.append(scores[car_mask])

        _, official_dict = val_set.evaluation(det_annos, cfg.CLASS_NAMES)
        diag_07 = compute_unified_diagnostics(all_pred_boxes, all_pred_scores, all_gt_boxes, iou_thresh=0.70, op_score_thresh=0.40)

        car_3d_mod = float(official_dict.get('Car_3d/moderate_R40', 0.0))
        car_bev_mod = float(official_dict.get('Car_bev/moderate_R40', 0.0))
        summary['corruptions'][cname] = {
            'car_3d_mod_r40': round(car_3d_mod, 4),
            'car_bev_mod_r40': round(car_bev_mod, 4),
            'rotated_bev_ap07': diag_07['rotated_bev_ap_r40'],
            'precision': diag_07['precision'],
            'recall': diag_07['recall'],
            'f1': diag_07['f1'],
            'fp': diag_07['fp'],
        }
        print(f"  -> Car 3D Mod R40={car_3d_mod:.2f}% | BEV Mod R40={car_bev_mod:.2f}% | F1@0.7={diag_07['f1']:.2f}% | FP={diag_07['fp']}")

    if 'clean' in summary['corruptions']:
        clean_3d = max(summary['corruptions']['clean']['car_3d_mod_r40'], 1e-6)
        for cname, vals in summary['corruptions'].items():
            vals['retention_ratio_3d'] = round(vals['car_3d_mod_r40'] / clean_3d, 4)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved radiometric robustness report to {out_p}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate 3D detectors under physical radiometric corruptions.')
    parser.add_argument('--variant', type=str, required=True, choices=list(VARIANT_CONFIGS.keys()))
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--data_path', type=str, default=str(PROJECT_ROOT / 'OpenPCDet' / 'data' / 'kitti'))
    parser.add_argument('--corruptions', nargs='+', default=None, choices=list(CORRUPTION_SUITE.keys()))
    parser.add_argument('--out_json', type=str, default='')
    args = parser.parse_args()
    run_robustness_benchmark(args)
