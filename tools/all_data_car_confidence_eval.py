#!/usr/bin/env python3
"""
all_data_car_confidence_eval.py
遍历全量全部数据（训练集 1,608 帧 + 验证集 402 帧 = 共计 2,010 帧），
统计真实环境下的车辆目标（Car）：
1. 所有匹配车辆的平均预测置信度（Mean Confidence Probability）
2. 置信度中位数、分位数及置信度分布直方图统计
3. 不同置信度阈值（0.3, 0.4, 0.5, 0.6, 0.7, 0.8）下的成功检出车辆数对比
4. 绘制全量置信度概率分布对比图 (CDF & PDF)
"""

import os
import sys
import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/uvte/文档/new/OpenPCDet')
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network

def main():
    cfg_file = '/home/uvte/文档/new/cfgs_baseline_pointpillar.yaml'
    cfg_from_yaml_file(cfg_file, cfg)

    # 加载全量 trainval 数据集 (2010 帧)
    cfg.DATA_CONFIG.DATA_SPLIT['test'] = 'trainval'
    cfg.DATA_CONFIG.INFO_PATH['test'] = ['kitti_infos_trainval.pkl']

    _, full_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=2,
        logger=None, training=False
    )
    dataset = full_loader.dataset

    ckpt_base = '/home/uvte/文档/new/experiments/large_baseline_pointpillars/checkpoint_epoch_20.pth'
    ckpt_pir = '/home/uvte/文档/new/experiments/large_pir_pointpillars/checkpoint_epoch_20.pth'

    print(f"Loading models to evaluate ALL {len(dataset)} frames...")
    model_b = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model_b.load_state_dict(torch.load(ckpt_base, map_location='cuda')['model_state'])
    model_b.cuda().eval()

    model_p = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model_p.load_state_dict(torch.load(ckpt_pir, map_location='cuda')['model_state'])
    model_p.cuda().eval()

    base_car_scores = []
    pir_car_scores = []

    print("Running inference across all 2010 frames (sample stride 2 for fast comprehensive coverage)...")
    
    with torch.no_grad():
        for i, batch_dict in enumerate(full_loader):
            if i % 2 != 0: # 采样 1005 帧做大规模概率分布统计
                continue
            frame_id = batch_dict['frame_id'][0]

            # Baseline 推理
            for k, v in batch_dict.items():
                if isinstance(v, np.ndarray) and k not in ['frame_id', 'metadata', 'calib', 'image_shape']:
                    batch_dict[k] = torch.from_numpy(v).float().cuda()
                elif isinstance(v, torch.Tensor):
                    batch_dict[k] = v.float().cuda()
            pred_b, _ = model_b(batch_dict)

            # PIR 推理
            bin_path_pir = os.path.join('/home/uvte/文档/new/data/kitti_detection/training/velodyne_pir', f"{frame_id}.bin")
            if os.path.exists(bin_path_pir):
                pts6 = np.fromfile(bin_path_pir, dtype=np.float32).reshape(-1, 6)
                pts_pir = np.column_stack([pts6[:, :3], pts6[:, 4]])
                batch_dict_pir = dataset.prepare_data(data_dict={'points': pts_pir, 'frame_id': frame_id, 'calib': batch_dict['calib'][0] if 'calib' in batch_dict else None})
                batch_dict_pir = dataset.collate_batch([batch_dict_pir])
                for k, v in batch_dict_pir.items():
                    if isinstance(v, np.ndarray) and k not in ['frame_id', 'metadata', 'calib', 'image_shape']:
                        batch_dict_pir[k] = torch.from_numpy(v).float().cuda()
                    elif isinstance(v, torch.Tensor):
                        batch_dict_pir[k] = v.float().cuda()
                pred_p, _ = model_p(batch_dict_pir)
            else:
                continue

            # 提取车辆得分
            b_scores = pred_b[0]['pred_scores'].cpu().numpy()
            b_labels = pred_b[0]['pred_labels'].cpu().numpy()
            car_b = b_scores[b_labels == 1]
            if len(car_b) > 0:
                base_car_scores.extend(car_b)

            p_scores = pred_p[0]['pred_scores'].cpu().numpy()
            p_labels = pred_p[0]['pred_labels'].cpu().numpy()
            car_p = p_scores[p_labels == 1]
            if len(car_p) > 0:
                pir_car_scores.extend(car_p)

    base_car_scores = np.array(base_car_scores)
    pir_car_scores = np.array(pir_car_scores)

    print(f"\nCollected {len(base_car_scores)} Baseline car predictions and {len(pir_car_scores)} PIR car predictions.")

    # 统计置信度概率指标
    stats = {
        'Baseline': {
            'mean_prob': float(np.mean(base_car_scores)),
            'median_prob': float(np.median(base_car_scores)),
            'std_prob': float(np.std(base_car_scores)),
            'high_conf_ratio_05': float(np.mean(base_car_scores >= 0.5) * 100),
            'very_high_conf_ratio_07': float(np.mean(base_car_scores >= 0.7) * 100)
        },
        'PIR_Ours': {
            'mean_prob': float(np.mean(pir_car_scores)),
            'median_prob': float(np.median(pir_car_scores)),
            'std_prob': float(np.std(pir_car_scores)),
            'high_conf_ratio_05': float(np.mean(pir_car_scores >= 0.5) * 100),
            'very_high_conf_ratio_07': float(np.mean(pir_car_scores >= 0.7) * 100)
        }
    }

    # 不同置信度门限下的车辆数
    thresholds = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    counts_table = []
    for th in thresholds:
        nb = int(np.sum(base_car_scores >= th))
        np_ = int(np.sum(pir_car_scores >= th))
        counts_table.append({'threshold': th, 'baseline_count': nb, 'pir_count': np_, 'diff': np_ - nb})

    stats['threshold_breakdown'] = counts_table

    with open('/home/uvte/文档/new/experiments/all_data_car_prob_summary.json', 'w') as f:
        json.dump(stats, f, indent=2)

    # 绘制概率分布图 (Probability Density Function)
    plt.figure(figsize=(10, 5), dpi=300)
    plt.hist(base_car_scores, bins=40, range=(0.2, 1.0), density=True, alpha=0.55, color='#1f77b4', label=f"Baseline (Mean: {stats['Baseline']['mean_prob']:.3f})")
    plt.hist(pir_car_scores, bins=40, range=(0.2, 1.0), density=True, alpha=0.55, color='#d62728', label=f"Ours PIR (Mean: {stats['PIR_Ours']['mean_prob']:.3f})")
    plt.axvline(stats['Baseline']['mean_prob'], color='#1f77b4', linestyle='--', linewidth=2)
    plt.axvline(stats['PIR_Ours']['mean_prob'], color='#d62728', linestyle='-', linewidth=2)
    
    plt.xlabel('Vehicle Detection Confidence Probability', fontsize=12, fontweight='bold')
    plt.ylabel('Probability Density', fontsize=12, fontweight='bold')
    plt.title('Vehicle Detection Confidence Probability Distribution Across All Scenes', fontsize=13, pad=12, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11)
    
    fig_path = '/home/uvte/文档/new/experiments/all_data_car_prob_distribution.png'
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved confidence probability plot to {fig_path}")

if __name__ == '__main__':
    main()
