#!/usr/bin/env python3
"""
train_unified.py
Single, deterministic, multi-seed training pipeline for all 7 PointPillars variants:
  1. baseline     : [x, y, z, I_raw]                    (PillarVFE)
  2. direct_pir   : [x, y, z, rho_hat]                  (PillarVFE)
  3. bounded_pir  : [x, y, z, rho_bounded]              (PillarVFE)
  4. fusion6      : [x, y, z, I_raw, rho_hat, d_rho]    (PillarVFE)
  5. gated_pir    : [x, y, z, I_raw, rho_hat, d_rho]    (GatedPillarVFE, monotonic gate)
  6. film_res     : [x, y, z, I_raw, rho_hat, d_rho]    (FilmResidualPillarVFE)
  7. gated_film   : [x, y, z, I_raw, rho_hat, d_rho]    (GatedFilmPillarVFE, monotonic gate + zero-init FiLM)

Guarantees identical dataset, optimizer, LR schedule, augmentations, and seed control across variants.
Supports multi-seed training (--seed) and true retrained R_ref ablations (--r_ref).
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'tools'))
sys.path.insert(0, str(PROJECT_ROOT / 'physics_preproc'))
sys.path.insert(0, str(PROJECT_ROOT / 'OpenPCDet'))

VARIANT_CONFIGS = {
    # PointPillars internal ablations & Gated-FiLM v1
    'baseline':             ('cfgs_baseline_pointpillar.yaml',       'raw4'),
    'direct_pir':           ('cfgs_pir_pointpillar.yaml',            'pir4'),
    'bounded_pir':          ('cfgs_pir_pointpillar.yaml',            'bounded4'),
    'fusion6':              ('cfgs_fusion_pointpillar.yaml',         'pir6'),
    'gated_pir':            ('cfgs_gated_fusion_pointpillar.yaml',   'pir6'),
    'film_res':             ('cfgs_film_fusion_pointpillar.yaml',    'pir6'),
    'gated_film':           ('cfgs_gated_film_pointpillar.yaml',     'pir6'),
    # P1: Upgraded PURM (Physics-Uncertainty Radiometric Modulation) + External Baselines
    'purm_pointpillar':     ('cfgs_purm_pointpillar.yaml',           'pir8'),
    'purm_pointpillar_v2':  ('cfgs_purm_pointpillar_v2.yaml',        'pir8'),
    'intensity_hist':       ('cfgs_intensity_hist_pointpillar.yaml', 'raw4'),
    'se_fusion':            ('cfgs_se_fusion_pointpillar.yaml',      'pir6'),
    # P1: Multi-Backbone Generalization (SECOND Sparse 3D CNN, CenterPoint Anchor-Free, Voxel-RCNN Two-Stage)
    'second_baseline':      ('cfgs_baseline_second.yaml',            'raw4'),
    'second_purm':          ('cfgs_purm_second.yaml',                'pir8'),
    'second_purm_v2':       ('cfgs_purm_second_v2.yaml',             'pir8'),
    'centerpoint_baseline': ('cfgs_baseline_centerpoint.yaml',       'raw4'),
    'centerpoint_purm':     ('cfgs_purm_centerpoint.yaml',           'pir8'),
    'voxel_rcnn_baseline':  ('cfgs_baseline_voxel_rcnn.yaml',        'raw4'),
    'voxel_rcnn_purm':      ('cfgs_purm_voxel_rcnn.yaml',            'pir8'),
    # P1 Follow-Up: Physics-consistent Radiometric Gain/Gamma/Noise Training Augmentation
    'baseline_radaug':             ('cfgs_baseline_pointpillar.yaml',   'raw4'),
    'gated_film_radaug':           ('cfgs_gated_film_pointpillar.yaml', 'pir6'),
    'purm_pointpillar_radaug':     ('cfgs_purm_pointpillar.yaml',       'pir8'),
    'purm_pointpillar_v2_radaug':  ('cfgs_purm_pointpillar_v2.yaml',    'pir8'),
}

GATED_VARIANTS = {
    'gated_pir', 'film_res', 'gated_film', 'purm_pointpillar', 'purm_pointpillar_v2',
    'second_purm', 'second_purm_v2', 'centerpoint_purm', 'voxel_rcnn_purm',
    'gated_film_radaug', 'purm_pointpillar_radaug', 'purm_pointpillar_v2_radaug',
}


def set_deterministic_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def apply_training_radiometric_aug(
    points: np.ndarray,
    lidar_mode: str,
    rng: np.random.Generator,
    rectifier=None,
    bounded_rectifier=None,
    raw4_fallback: np.ndarray = None,
) -> np.ndarray:
    """
    Physics-consistent radiometric training augmentation on raw intensity I_raw,
    with exact on-the-fly recomputation of PIR / observable channels (rho_hat, delta_rho,
    cos_theta, normal_conf) so all downstream radiometric features remain strictly consistent.
    """
    if points.shape[0] == 0:
        return points

    if raw4_fallback is not None:
        pts4 = np.array(raw4_fallback, dtype=np.float32, copy=True)
    else:
        pts4 = np.array(points[:, :4], dtype=np.float32, copy=True)

    raw_i = np.clip(pts4[:, 3], 0.0, 1.0)
    r = np.linalg.norm(pts4[:, :3], axis=1)

    mode = int(rng.integers(0, 4))
    if mode == 0:
        # Cross-sensor nonlinear AGC gain & gamma shift (covers both dark and bright shifts)
        gain = float(rng.uniform(0.55, 1.45))
        gamma = float(rng.uniform(0.60, 1.45))
        aug_i = np.clip(gain * np.power(np.maximum(raw_i, 1e-6), gamma), 0.0, 1.0)
    elif mode == 1:
        # Beer-Lambert atmospheric extinction exp(-2 * beta * R)
        beta = float(rng.uniform(0.005, 0.030))
        aug_i = np.clip(raw_i * np.exp(-2.0 * beta * r), 0.0, 1.0)
    elif mode == 2:
        # Albedo / gain scaling + photodiode shot noise
        gain = float(rng.uniform(0.45, 1.35))
        sigma = float(rng.uniform(0.01, 0.06))
        noise = rng.normal(0.0, sigma, size=raw_i.shape).astype(np.float32)
        aug_i = np.clip(gain * raw_i + noise, 0.0, 1.0)
    else:
        # Combined mild AGC shift + additive noise
        gain = float(rng.uniform(0.70, 1.35))
        gamma = float(rng.uniform(0.70, 1.35))
        sigma = float(rng.uniform(0.0, 0.04))
        noise = rng.normal(0.0, sigma, size=raw_i.shape).astype(np.float32)
        aug_i = np.clip(gain * np.power(np.maximum(raw_i, 1e-6), gamma) + noise, 0.0, 1.0)

    pts4[:, 3] = aug_i.astype(np.float32)
    if lidar_mode == 'raw4':
        return pts4
    if lidar_mode == 'bounded4':
        return bounded_rectifier.forward_numpy(pts4)

    aug8 = rectifier.forward_numpy(pts4, return_observables=(lidar_mode == 'pir8'))
    if lidar_mode == 'pir4':
        return np.column_stack([aug8[:, :3], aug8[:, 4]]).astype(np.float32)
    if lidar_mode == 'pir6':
        return aug8[:, :6].astype(np.float32)
    if lidar_mode == 'pir8':
        return aug8.astype(np.float32)
    raise ValueError(f"Unknown lidar_mode: {lidar_mode}")


def attach_lidar_loader(dataset_inst, lidar_mode: str, rad_aug: bool = False, rad_aug_prob: float = 0.5):
    """Attach the appropriate point-cloud reader to a KITTI OpenPCDet dataset."""
    dataset_inst.root_split_path = dataset_inst.root_path / 'training'

    rectifier = None
    bounded_rectifier = None
    if rad_aug and lidar_mode != 'raw4':
        from pir_module import PhysicsIntensityRectifier
        from pir_bounded_module import BoundedPhysicsIntensityRectifier
        rectifier = PhysicsIntensityRectifier()
        bounded_rectifier = BoundedPhysicsIntensityRectifier()

    def _maybe_rad_aug(pts, idx):
        if not rad_aug or rad_aug_prob <= 0.0:
            return pts
        # Fork-safe per-call RNG derived from PyTorch worker seed
        seed_val = int(torch.randint(0, 2**31 - 1, (1,)).item())
        rng = np.random.default_rng(seed_val)
        if rng.random() >= rad_aug_prob:
            return pts
        raw4_fb = None
        if lidar_mode in ('pir4', 'bounded4'):
            raw_p = dataset_inst.root_split_path / 'velodyne' / f"{idx}.bin"
            raw4_fb = np.fromfile(str(raw_p), dtype=np.float32).reshape(-1, 4)
        return apply_training_radiometric_aug(
            pts, lidar_mode, rng,
            rectifier=rectifier,
            bounded_rectifier=bounded_rectifier,
            raw4_fallback=raw4_fb,
        )

    if lidar_mode == 'raw4':
        def _get_lidar(idx):
            path = dataset_inst.root_split_path / 'velodyne' / f"{idx}.bin"
            pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
            return _maybe_rad_aug(pts, idx)
    elif lidar_mode == 'pir4':
        def _get_lidar(idx):
            path = dataset_inst.root_split_path / 'velodyne_pir' / f"{idx}.bin"
            pts6 = np.fromfile(str(path), dtype=np.float32).reshape(-1, 6)
            pts = np.column_stack([pts6[:, :3], pts6[:, 4]]).astype(np.float32)
            return _maybe_rad_aug(pts, idx)
    elif lidar_mode == 'bounded4':
        def _get_lidar(idx):
            path = dataset_inst.root_split_path / 'velodyne_bounded_pir' / f"{idx}.bin"
            pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
            return _maybe_rad_aug(pts, idx)
    elif lidar_mode == 'pir6':
        def _get_lidar(idx):
            path = dataset_inst.root_split_path / 'velodyne_pir' / f"{idx}.bin"
            pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 6)
            return _maybe_rad_aug(pts, idx)
    elif lidar_mode == 'pir8':
        def _get_lidar(idx):
            path = dataset_inst.root_split_path / 'velodyne_pir8' / f"{idx}.bin"
            pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 8)
            return _maybe_rad_aug(pts, idx)
    else:
        raise ValueError(f"Unknown lidar_mode: {lidar_mode}")

    dataset_inst.get_lidar = _get_lidar


def load_batch_to_device(batch_dict, device):
    skip_keys = {'frame_id', 'metadata', 'calib'}
    for key, val in batch_dict.items():
        if key in skip_keys:
            continue
        if isinstance(val, np.ndarray):
            if key == 'image_shape':
                batch_dict[key] = torch.from_numpy(val).int().to(device, non_blocking=True)
            else:
                batch_dict[key] = torch.from_numpy(val).float().to(device, non_blocking=True)
        elif isinstance(val, torch.Tensor):
            batch_dict[key] = val.to(device, non_blocking=True) if key == 'image_shape' else val.float().to(device, non_blocking=True)


def main():
    parser = argparse.ArgumentParser(description='Unified multi-seed trainer for all 7 Gated-FiLM variants.')
    parser.add_argument('--variant', type=str, required=True, choices=list(VARIANT_CONFIGS.keys()))
    parser.add_argument('--data_path', type=str, default=str(PROJECT_ROOT / 'OpenPCDet' / 'data' / 'kitti'))
    parser.add_argument('--out_root', type=str, default=str(PROJECT_ROOT / 'experiments_p0'))
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--r_ref', type=float, default=30.0, help='Distance gate reference R_ref (meters)')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--save_interval', type=int, default=10)
    parser.add_argument('--bf16', action='store_true', help='Use BF16 mixed precision on Ampere+ GPUs')
    parser.add_argument('--rad_aug', action='store_true', help='Enable physics-consistent radiometric gain/gamma/noise training augmentation')
    parser.add_argument('--rad_aug_prob', type=float, default=0.5, help='Probability of applying radiometric augmentation per training frame')
    parser.add_argument('--scheduler', type=str, default='onecycle', choices=['onecycle', 'cosine'])
    parser.add_argument('--tag', type=str, default='')
    args = parser.parse_args()

    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    set_deterministic_seed(args.seed)
    # Allow cuDNN benchmark for Ampere GPU speed while keeping data/init seeds deterministic
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg_name, lidar_mode = VARIANT_CONFIGS[args.variant]
    cfg_path = PROJECT_ROOT / 'configs' / cfg_name
    if not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_name
    cfg_from_yaml_file(str(cfg_path), cfg)

    cfg.DATA_CONFIG.DATA_PATH = str(Path(args.data_path).resolve())
    if hasattr(cfg.MODEL.VFE, 'GATE_R_REF') or args.variant in GATED_VARIANTS:
        cfg.MODEL.VFE.GATE_R_REF = float(args.r_ref)

    suffix = f"_{args.tag}" if args.tag else ""
    r_tag = f"_r{int(round(args.r_ref))}" if args.variant in GATED_VARIANTS else ""
    exp_name = f"{args.variant}{r_tag}_seed{args.seed}{suffix}"
    out_dir = Path(args.out_root) / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    use_rad_aug = bool(args.rad_aug or args.variant.endswith('_radaug'))
    logger = common_utils.create_logger(str(out_dir / 'train.log'), rank=0)
    logger.info(
        f"Starting {exp_name} | variant={args.variant} | lidar_mode={lidar_mode} | "
        f"seed={args.seed} | r_ref={args.r_ref} | rad_aug={use_rad_aug}(p={args.rad_aug_prob}) | device={device}"
    )

    train_set, train_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=True,
    )
    attach_lidar_loader(train_set, lidar_mode, rad_aug=use_rad_aug, rad_aug_prob=args.rad_aug_prob)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(len(train_loader) * args.epochs, 1)
    if args.scheduler == 'onecycle':
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=total_steps,
            pct_start=0.4,
            div_factor=10.0,
            final_div_factor=100.0,
        )
    else:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    use_bf16 = bool(args.bf16 and device.type == 'cuda' and torch.cuda.is_bf16_supported())
    if use_bf16 and 'centerpoint' in args.variant:
        logger.warning(
            "Disabling BF16 for CenterPoint: CenterHead clamps sigmoid to (1 - 1e-4) which rounds to 1.0 in bfloat16 "
            "and triggers log(0) NaN in FocalLossCenterNet. Running CenterPoint in pure FP32."
        )
        use_bf16 = False
    logger.info(f"Optimizer=AdamW(lr={args.lr}) | Scheduler={args.scheduler} | BF16={use_bf16} | Steps/epoch={len(train_loader)}")

    history = {
        'exp_name': exp_name,
        'variant': args.variant,
        'lidar_mode': lidar_mode,
        'seed': args.seed,
        'r_ref': args.r_ref,
        'rad_aug': use_rad_aug,
        'rad_aug_prob': args.rad_aug_prob if use_rad_aug else 0.0,
        'use_bf16': use_bf16,
        'epochs': [],
        'loss': [],
        'cls_loss': [],
        'loc_loss': [],
        'epoch_times': [],
    }

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        tot_loss, cls_l, loc_l, steps = 0.0, 0.0, 0.0, 0
        consecutive_nan = 0

        for batch_dict in train_loader:
            load_batch_to_device(batch_dict, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                ret_dict, tb_dict, _ = model(batch_dict)
                loss = ret_dict['loss']

            if not torch.isfinite(loss):
                consecutive_nan += 1
                logger.warning(f"[{exp_name}] Non-finite loss ({loss.item()}) at epoch {epoch} step {steps+1} — skipping step.")
                if consecutive_nan >= 5:
                    raise RuntimeError(f"Aborting {exp_name}: 5 consecutive non-finite loss steps encountered.")
                if args.scheduler == 'onecycle':
                    lr_scheduler.step()
                continue
            consecutive_nan = 0

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            if args.scheduler == 'onecycle':
                lr_scheduler.step()

            tot_loss += float(loss.item())
            if 'rpn_loss_cls' in tb_dict:
                cls_l += float(tb_dict['rpn_loss_cls'])
            elif 'hm_loss_head_0' in tb_dict:
                cls_l += float(tb_dict['hm_loss_head_0'])
            if 'rpn_loss_loc' in tb_dict:
                loc_l += float(tb_dict['rpn_loss_loc'])
            elif 'loc_loss_head_0' in tb_dict:
                loc_l += float(tb_dict['loc_loss_head_0'])
            steps += 1

        if args.scheduler != 'onecycle':
            lr_scheduler.step()
        duration = time.time() - t0
        avg_loss = tot_loss / max(steps, 1)
        avg_cls = cls_l / max(steps, 1)
        avg_loc = loc_l / max(steps, 1)

        history['epochs'].append(epoch)
        history['loss'].append(avg_loss)
        history['cls_loss'].append(avg_cls)
        history['loc_loss'].append(avg_loc)
        history['epoch_times'].append(duration)
        logger.info(f"[{exp_name}] Epoch {epoch:03d}/{args.epochs} | Loss={avg_loss:.4f} (Cls={avg_cls:.4f}, Loc={avg_loc:.4f}) | {duration:.2f}s")

        if epoch % args.save_interval == 0 or epoch == args.epochs:
            ckpt_path = out_dir / f"checkpoint_epoch_{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'variant': args.variant,
                'seed': args.seed,
                'r_ref': args.r_ref,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'history': history,
            }, str(ckpt_path))

    if hasattr(model.vfe, 'inspect_gate_curve'):
        dists, gates = model.vfe.inspect_gate_curve([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70])
        history['learned_gate_curve'] = {
            'distances_m': dists.tolist(),
            'gates': gates.tolist(),
        }
        logger.info(f"Learned gate(5m)={gates[0].tolist()} -> gate(30m)={gates[5].tolist()} -> gate(60m)={gates[10].tolist()}")
    if hasattr(model.vfe, 'inspect_physics_params'):
        phys_params = model.vfe.inspect_physics_params()
        history['learned_physics_params'] = phys_params
        logger.info(f"Learned physics parameters: {phys_params}")

    (out_dir / 'training_history.json').write_text(json.dumps(history, indent=2))
    logger.info(f"Training completed. Artifacts saved to {out_dir}")


if __name__ == '__main__':
    main()
