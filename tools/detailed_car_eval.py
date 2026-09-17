#!/usr/bin/env python3
"""
detailed_car_eval.py
针对车辆类别 (Car) 进行精细化分距离段统计与召回/真阳性 (True Positive) 评估：
1. 距离段划分:
   - 近距离 (Near Range: 0 ~ 20m)
   - 中距离 (Medium Range: 20 ~ 40m)
   - 远距离 (Far Range: > 40m)
2. 计算各距离段的:
   - Ground Truth 车辆总数
   - Baseline 成功匹配的真阳性检测数 (TP, 3D/BEV IoU >= 0.5)
   - Ours PIR 成功匹配的真阳性检测数 (TP, 3D/BEV IoU >= 0.5)
   - 实际召回率 (Recall = TP / GT)
   - 误检数 (False Positives / 虚警)
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, '/home/uvte/文档/new/OpenPCDet')
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network

def bev_iou_matrix(boxes_a, boxes_b):
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    
    # boxes: (N, 7) [x, y, z, dx, dy, dz, heading]
    a_x1 = boxes_a[:, 0] - boxes_a[:, 3] / 2.0
    a_x2 = boxes_a[:, 0] + boxes_a[:, 3] / 2.0
    a_y1 = boxes_a[:, 1] - boxes_a[:, 4] / 2.0
    a_y2 = boxes_a[:, 1] + boxes_a[:, 4] / 2.0
    
    b_x1 = boxes_b[:, 0] - boxes_b[:, 3] / 2.0
    b_x2 = boxes_b[:, 0] + boxes_b[:, 3] / 2.0
    b_y1 = boxes_b[:, 1] - boxes_b[:, 4] / 2.0
    b_y2 = boxes_b[:, 1] + boxes_b[:, 4] / 2.0
    
    ious = np.zeros((len(boxes_a), len(boxes_b)))
    for i in range(len(boxes_a)):
        ix1 = np.maximum(a_x1[i], b_x1)
        iy1 = np.maximum(a_y1[i], b_y1)
        ix2 = np.minimum(a_x2[i], b_x2)
        iy2 = np.minimum(a_y2[i], b_y2)
        
        iw = np.maximum(0.0, ix2 - ix1)
        ih = np.maximum(0.0, iy2 - iy1)
        inter = iw * ih
        area_a = boxes_a[i, 3] * boxes_a[i, 4]
        area_b = boxes_b[:, 3] * boxes_b[:, 4]
        union = area_a + area_b - inter
        ious[i] = inter / np.maximum(union, 1e-6)
    return ious

def evaluate_car_breakdown():
    cfg_file_base = '/home/uvte/文档/new/cfgs_baseline_pointpillar.yaml'
    cfg_file_pir = '/home/uvte/文档/new/cfgs_pir_pointpillar.yaml'
    
    cfg_from_yaml_file(cfg_file_base, cfg)
    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=2,
        logger=None, training=False
    )
    val_set = val_loader.dataset

    ckpt_base = '/home/uvte/文档/new/experiments/large_baseline_pointpillars/checkpoint_epoch_20.pth'
    ckpt_pir = '/home/uvte/文档/new/experiments/large_pir_pointpillars/checkpoint_epoch_20.pth'

    print("Loading Baseline model...")
    model_b = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=val_set)
    model_b.load_state_dict(torch.load(ckpt_base, map_location='cuda')['model_state'])
    model_b.cuda().eval()

    print("Loading Ours PIR model...")
    model_p = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=val_set)
    model_p.load_state_dict(torch.load(ckpt_pir, map_location='cuda')['model_state'])
    model_p.cuda().eval()

    # 统计数据结构: near (<=20m), mid (20-40m), far (>40m)
    ranges = ['Near (0-20m)', 'Medium (20-40m)', 'Far (>40m)', 'Overall']
    stats = {
        r: {
            'gt': 0,
            'base_tp': 0,
            'pir_tp': 0,
            'base_fp': 0,
            'pir_fp': 0,
            'base_pred': 0,
            'pir_pred': 0
        } for r in ranges
    }

    print(f"Running comprehensive evaluation over {len(val_set)} validation scenes...")
    
    with torch.no_grad():
        for i, batch_dict in enumerate(val_loader):
            frame_id = batch_dict['frame_id'][0]
            
            # 提取真实车辆 GT
            gt_raw = batch_dict['gt_boxes'][0]
            gt_boxes = gt_raw.cpu().numpy() if isinstance(gt_raw, torch.Tensor) else gt_raw
            # 类别 1 对应 Car
            car_gt_mask = (gt_boxes[:, 3] > 0) & (gt_boxes[:, -1] == 1)
            gt_cars = gt_boxes[car_gt_mask]

            # 1. Baseline 推理
            for k, v in batch_dict.items():
                if isinstance(v, np.ndarray) and k not in ['frame_id', 'metadata', 'calib', 'image_shape']:
                    batch_dict[k] = torch.from_numpy(v).float().cuda()
                elif isinstance(v, torch.Tensor):
                    batch_dict[k] = v.float().cuda()
            pred_b, _ = model_b(batch_dict)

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
                pred_p, _ = model_p(batch_dict_pir)
            else:
                continue

            # 提取 Car 预测框 (置信度 > 0.3)
            # Baseline
            b_boxes = pred_b[0]['pred_boxes'].cpu().numpy()
            b_scores = pred_b[0]['pred_scores'].cpu().numpy()
            b_labels = pred_b[0]['pred_labels'].cpu().numpy()
            mask_b = (b_scores > 0.3) & (b_labels == 1)
            b_cars = b_boxes[mask_b]

            # PIR
            p_boxes = pred_p[0]['pred_boxes'].cpu().numpy()
            p_scores = pred_p[0]['pred_scores'].cpu().numpy()
            p_labels = pred_p[0]['pred_labels'].cpu().numpy()
            mask_p = (p_scores > 0.3) & (p_labels == 1)
            p_cars = p_boxes[mask_p]

            # 针对不同距离段分别统计
            # 定义测距函数
            def get_dist_key(x_val):
                if x_val <= 20.0:
                    return 'Near (0-20m)'
                elif x_val <= 40.0:
                    return 'Medium (20-40m)'
                else:
                    return 'Far (>40m)'

            # 统计 GT
            for g in gt_cars:
                r_key = get_dist_key(g[0])
                stats[r_key]['gt'] += 1
                stats['Overall']['gt'] += 1

            # 评估 Baseline 匹配
            if len(b_cars) > 0:
                for b in b_cars:
                    r_key = get_dist_key(b[0])
                    stats[r_key]['base_pred'] += 1
                    stats['Overall']['base_pred'] += 1
                    
                if len(gt_cars) > 0:
                    iou_b = bev_iou_matrix(b_cars, gt_cars)
                    # 匹配 IoU >= 0.5 视为 True Positive
                    matched_gt_b = set()
                    for b_idx in range(len(b_cars)):
                        r_key = get_dist_key(b_cars[b_idx, 0])
                        max_iou_idx = np.argmax(iou_b[b_idx])
                        if iou_b[b_idx, max_iou_idx] >= 0.5 and max_iou_idx not in matched_gt_b:
                            stats[r_key]['base_tp'] += 1
                            stats['Overall']['base_tp'] += 1
                            matched_gt_b.add(max_iou_idx)
                        else:
                            stats[r_key]['base_fp'] += 1
                            stats['Overall']['base_fp'] += 1
                else:
                    for b in b_cars:
                        r_key = get_dist_key(b[0])
                        stats[r_key]['base_fp'] += 1
                        stats['Overall']['base_fp'] += 1

            # 评估 PIR 匹配
            if len(p_cars) > 0:
                for p in p_cars:
                    r_key = get_dist_key(p[0])
                    stats[r_key]['pir_pred'] += 1
                    stats['Overall']['pir_pred'] += 1
                    
                if len(gt_cars) > 0:
                    iou_p = bev_iou_matrix(p_cars, gt_cars)
                    matched_gt_p = set()
                    for p_idx in range(len(p_cars)):
                        r_key = get_dist_key(p_cars[p_idx, 0])
                        max_iou_idx = np.argmax(iou_p[p_idx])
                        if iou_p[p_idx, max_iou_idx] >= 0.5 and max_iou_idx not in matched_gt_p:
                            stats[r_key]['pir_tp'] += 1
                            stats['Overall']['pir_tp'] += 1
                            matched_gt_p.add(max_iou_idx)
                        else:
                            stats[r_key]['pir_fp'] += 1
                            stats['Overall']['pir_fp'] += 1
                else:
                    for p in p_cars:
                        r_key = get_dist_key(p[0])
                        stats[r_key]['pir_fp'] += 1
                        stats['Overall']['pir_fp'] += 1

    # 打印格式化表格
    print("\n" + "="*85)
    print(f"{'Distance Range':<18} | {'GT Cars':<8} | {'Baseline TP (Recall)':<22} | {'Ours PIR TP (Recall)':<22} | {'Recall Diff'}")
    print("="*85)
    
    for r in ranges:
        gt = stats[r]['gt']
        b_tp = stats[r]['base_tp']
        p_tp = stats[r]['pir_tp']
        
        b_rec = (b_tp / gt * 100) if gt > 0 else 0.0
        p_rec = (p_tp / gt * 100) if gt > 0 else 0.0
        diff = p_rec - b_rec
        
        diff_str = f"{diff:+.2f}%" if diff != 0 else "0.00%"
        print(f"{r:<18} | {gt:<8} | {b_tp:<4} ({b_rec:6.2f}%)       | {p_tp:<4} ({p_rec:6.2f}%)       | {diff_str}")
    print("="*85)

if __name__ == '__main__':
    evaluate_car_breakdown()
