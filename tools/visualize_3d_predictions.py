#!/usr/bin/env python3
"""
visualize_3d_predictions.py
加载大规模训练后的第 20 轮 Baseline 与 PIR-PointPillars 模型，
对验证集真实样本进行 3D 目标检测推理：
1. 经过完整的 NMS 非极大值抑制，每个物体仅保留单一最高置信度检测框
2. 统一线型风格：GT、Baseline 和 Ours 全部采用清晰实线（Solid Line）
   - 绿色实线: Ground Truth (标注真值)
   - 蓝色实线: Baseline (Raw Intensity)
   - 红色实线: Ours (PIR 物理反演)
"""

import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, '/home/uvte/文档/new/OpenPCDet')
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network

def draw_bev_box(ax, box, color, linestyle='-', linewidth=2.0, label=None):
    """
    box: [x, y, z, dx, dy, dz, heading] (LiDAR 坐标系: x向前, y向左, z向上)
    绘制在 BEV 图上: 横轴为 y, 纵轴为 x
    """
    x, y, z, dx, dy, dz, heading = box[:7]
    
    # 局部四个角点 (-dx/2 .. dx/2, -dy/2 .. dy/2)
    corners_local = np.array([
        [-dx / 2.0, -dy / 2.0],
        [-dx / 2.0,  dy / 2.0],
        [ dx / 2.0,  dy / 2.0],
        [ dx / 2.0, -dy / 2.0]
    ])
    
    # 旋转矩阵 (绕 Z 轴旋转 heading)
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    rot_mat = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    
    # 旋转并平移到雷达全局坐标系
    corners_rotated = np.dot(corners_local, rot_mat.T)
    corners_global = corners_rotated + np.array([x, y])
    
    # 在 BEV 坐标系中 (横轴为 Y, 纵轴为 X)
    poly_bev = np.column_stack([corners_global[:, 1], corners_global[:, 0]])
    
    polygon = patches.Polygon(poly_bev, closed=True, fill=False, edgecolor=color,
                              linestyle=linestyle, linewidth=linewidth, label=label)
    ax.add_patch(polygon)

def nms_boxes_numpy(boxes, scores, iou_thresh=0.2):
    """
    后处理级额外 NMS 过滤，彻底消除任何同位置重叠候选框
    """
    if len(boxes) == 0:
        return np.array([])
    
    x1 = boxes[:, 0] - boxes[:, 3] / 2.0
    x2 = boxes[:, 0] + boxes[:, 3] / 2.0
    y1 = boxes[:, 1] - boxes[:, 4] / 2.0
    y2 = boxes[:, 1] + boxes[:, 4] / 2.0
    areas = (x2 - x1) * (y2 - y1)
    
    order = scores.argsort()[::-1]
    keep = []
    
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        ovr = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
        
    return np.array(keep, dtype=np.int64)

def load_trained_model(cfg_file, ckpt_path, dataset):
    cfg_from_yaml_file(cfg_file, cfg)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    ckpt = torch.load(ckpt_path, map_location='cuda')
    model.load_state_dict(ckpt['model_state'])
    model.cuda()
    model.eval()
    return model

def main():
    print("Initializing models and dataset for 3D prediction visualization (Single-Box per Object)...")
    cfg_file_base = '/home/uvte/文档/new/cfgs_baseline_pointpillar.yaml'
    cfg_file_pir = '/home/uvte/文档/new/cfgs_pir_pointpillar.yaml'
    
    cfg_from_yaml_file(cfg_file_base, cfg)
    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=1,
        logger=None, training=False
    )
    val_set = val_loader.dataset

    ckpt_base = '/home/uvte/文档/new/experiments/large_baseline_pointpillars/checkpoint_epoch_20.pth'
    ckpt_pir = '/home/uvte/文档/new/experiments/large_pir_pointpillars/checkpoint_epoch_20.pth'

    model_base = load_trained_model(cfg_file_base, ckpt_base, val_set)
    model_pir = load_trained_model(cfg_file_pir, ckpt_pir, val_set)

    out_dir = '/home/uvte/文档/new/experiments/visualizations'
    os.makedirs(out_dir, exist_ok=True)

    print(f"Running inference and generating clean BEV visualization comparisons...")
    
    saved_count = 0
    with torch.no_grad():
        for i, batch_dict in enumerate(val_loader):
            frame_id = batch_dict['frame_id'][0]
            points_raw = batch_dict['points']
            pts = points_raw[:, 1:5].cpu().numpy() if isinstance(points_raw, torch.Tensor) else points_raw[:, 1:5]
            
            gt_raw = batch_dict['gt_boxes'][0]
            gt_boxes = gt_raw.cpu().numpy() if isinstance(gt_raw, torch.Tensor) else gt_raw
            valid_gt = gt_boxes[gt_boxes[:, 3] > 0]

            # 挑选包含代表性中远距离车辆的场景
            if len(valid_gt) == 0 or np.all(valid_gt[:, 0] < 15.0):
                continue

            # 1. Baseline 推理
            for k, v in batch_dict.items():
                if isinstance(v, np.ndarray) and k not in ['frame_id', 'metadata', 'calib', 'image_shape']:
                    batch_dict[k] = torch.from_numpy(v).float().cuda()
                elif isinstance(v, torch.Tensor):
                    batch_dict[k] = v.float().cuda()
            pred_base, _ = model_base(batch_dict)

            # 2. PIR 推理
            bin_path_pir = os.path.join('/home/uvte/文档/new/data/kitti_detection/training/velodyne_pir', f"{frame_id}.bin")
            if os.path.exists(bin_path_pir):
                pts6 = np.fromfile(bin_path_pir, dtype=np.float32).reshape(-1, 6)
                pts_pir = np.column_stack([pts6[:, :3], pts6[:, 4]])
                
                batch_dict_pir = val_set.prepare_data(data_dict={'points': pts_pir, 'frame_id': frame_id, 'calib': batch_dict['calib'][0] if 'calib' in batch_dict else None})
                batch_dict_pir = val_set.collate_batch([batch_dict_pir])
                for k, v in batch_dict_pir.items():
                    if isinstance(v, np.ndarray) and k not in ['frame_id', 'metadata', 'calib', 'image_shape']:
                        batch_dict_pir[k] = torch.from_numpy(v).float().cuda()
                    elif isinstance(v, torch.Tensor):
                        batch_dict_pir[k] = v.float().cuda()
                pred_pir, _ = model_pir(batch_dict_pir)
            else:
                continue

            # 提取 Baseline 检测框并执行 NMS 抑制
            raw_b_boxes = pred_base[0]['pred_boxes'].cpu().numpy()
            raw_b_scores = pred_base[0]['pred_scores'].cpu().numpy()
            b_conf_mask = raw_b_scores > 0.35
            b_boxes_filt = raw_b_boxes[b_conf_mask]
            b_scores_filt = raw_b_scores[b_conf_mask]
            keep_b = nms_boxes_numpy(b_boxes_filt, b_scores_filt, iou_thresh=0.2)
            boxes_b = b_boxes_filt[keep_b] if len(keep_b) > 0 else np.array([])

            # 提取 Ours PIR 检测框并执行 NMS 抑制
            raw_p_boxes = pred_pir[0]['pred_boxes'].cpu().numpy()
            raw_p_scores = pred_pir[0]['pred_scores'].cpu().numpy()
            p_conf_mask = raw_p_scores > 0.35
            p_boxes_filt = raw_p_boxes[p_conf_mask]
            p_scores_filt = raw_p_scores[p_conf_mask]
            keep_p = nms_boxes_numpy(p_boxes_filt, p_scores_filt, iou_thresh=0.2)
            boxes_p = p_boxes_filt[keep_p] if len(keep_p) > 0 else np.array([])

            # 绘制对比图 (统一实线风格)
            fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=300)

            roi_mask = (pts[:, 0] > 0) & (pts[:, 0] < 65) & (np.abs(pts[:, 1]) < 20) & (pts[:, 2] > -2.5) & (pts[:, 2] < 1.5)
            vis_pts = pts[roi_mask]

            # 左图: Baseline
            axes[0].scatter(vis_pts[:, 1], vis_pts[:, 0], c=vis_pts[:, 3], cmap='gray', s=1.2, alpha=0.5)
            for box in valid_gt:
                draw_bev_box(axes[0], box, color='#2ca02c', linestyle='-', linewidth=2.4) # 绿实线: GT
            for box in boxes_b:
                draw_bev_box(axes[0], box, color='#1f77b4', linestyle='-', linewidth=2.2) # 蓝实线: Baseline

            axes[0].set_title(f"Baseline (Raw Intensity) - Frame: {frame_id}\n[Green Solid: GT, Blue Solid: Baseline Pred]", fontsize=12, fontweight='bold')
            axes[0].set_xlim(-20, 20)
            axes[0].set_ylim(0, 65)
            axes[0].set_xlabel('Lateral Y (m)', fontsize=11, fontweight='bold')
            axes[0].set_ylabel('Forward X (m)', fontsize=11, fontweight='bold')
            axes[0].grid(True, linestyle=':', alpha=0.5)
            axes[0].invert_xaxis()

            # 右图: Ours PIR
            axes[1].scatter(vis_pts[:, 1], vis_pts[:, 0], c=vis_pts[:, 3], cmap='gray', s=1.2, alpha=0.5)
            for box in valid_gt:
                draw_bev_box(axes[1], box, color='#2ca02c', linestyle='-', linewidth=2.4) # 绿实线: GT
            for box in boxes_p:
                draw_bev_box(axes[1], box, color='#d62728', linestyle='-', linewidth=2.4) # 红实线: Ours PIR

            axes[1].set_title(f"Ours: PIR-PointPillars (Physics Inverted) - Frame: {frame_id}\n[Green Solid: GT, Red Solid: Ours PIR Pred]", fontsize=12, fontweight='bold')
            axes[1].set_xlim(-20, 20)
            axes[1].set_ylim(0, 65)
            axes[1].set_xlabel('Lateral Y (m)', fontsize=11, fontweight='bold')
            axes[1].set_ylabel('Forward X (m)', fontsize=11, fontweight='bold')
            axes[1].grid(True, linestyle=':', alpha=0.5)
            axes[1].invert_xaxis()

            out_fig_path = os.path.join(out_dir, f'detection_compare_frame_{frame_id}.png')
            plt.tight_layout()
            plt.savefig(out_fig_path)
            plt.close()
            print(f"Generated clean comparison figure: {out_fig_path}")

            saved_count += 1
            if saved_count >= 3:
                break

    print(f"\nAll clean visualization figures successfully saved to {out_dir}")

if __name__ == '__main__':
    main()
