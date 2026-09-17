#!/usr/bin/env python3
"""
eval_gated_film_ap.py
评测终极结合方案（GatedFilmPillarVFE）在 402 帧验证集上的官方 mAP、Precision、Recall 及各距离区间表现
"""

import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, '/home/uvte/文档/new/OpenPCDet')
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network

def compute_ap(recalls, precisions):
    recalls = np.array(recalls)
    precisions = np.array(precisions)
    ap_clean = 0.0
    for r in np.linspace(0.025, 1.0, 40):
        prec = precisions[recalls >= r]
        if len(prec) > 0:
            ap_clean += np.max(prec)
    return (ap_clean / 40.0) * 100.0

def bev_iou(box1, box2):
    x1_min, x1_max = box1[0] - box1[3]/2, box1[0] + box1[3]/2
    y1_min, y1_max = box1[1] - box1[4]/2, box1[1] + box1[4]/2
    x2_min, x2_max = box2[0] - box2[3]/2, box2[0] + box2[3]/2
    y2_min, y2_max = box2[1] - box2[4]/2, box2[1] + box2[4]/2
    inter = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min)) * max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
    union = box1[3]*box1[4] + box2[3]*box2[4] - inter
    return inter / max(union, 1e-6)

def evaluate_gated_film_model(cfg_file, ckpt_path):
    cfg_from_yaml_file(cfg_file, cfg)
    
    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=0,
        logger=None, training=False
    )
    val_set = val_loader.dataset
    val_set.root_split_path = val_set.root_path / 'training'
    def get_lidar_fusion(idx):
        bin_path = val_set.root_split_path / 'velodyne_pir' / f"{idx}.bin"
        pts6 = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 6)
        return pts6
    val_set.get_lidar = get_lidar_fusion

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=val_set)
    model.load_state_dict(torch.load(ckpt_path, map_location='cuda')['model_state'])
    model.cuda().eval()

    all_pred_boxes = []
    all_pred_scores = []
    all_gt_boxes = []

    with torch.no_grad():
        for i, batch_dict in enumerate(val_loader):
            for k, v in batch_dict.items():
                if isinstance(v, np.ndarray) and k not in ['frame_id', 'metadata', 'calib', 'image_shape']:
                    batch_dict[k] = torch.from_numpy(v).float().cuda()
                elif isinstance(v, torch.Tensor):
                    batch_dict[k] = v.float().cuda()

            gt_raw = batch_dict['gt_boxes'][0]
            gt_boxes = gt_raw.cpu().numpy() if isinstance(gt_raw, torch.Tensor) else gt_raw
            gt_cars = gt_boxes[(gt_boxes[:, 3] > 0) & (gt_boxes[:, -1] == 1)]
            all_gt_boxes.append(gt_cars)

            pred, _ = model(batch_dict)
            boxes = pred[0]['pred_boxes'].cpu().numpy()
            scores = pred[0]['pred_scores'].cpu().numpy()
            labels = pred[0]['pred_labels'].cpu().numpy()

            car_mask = (labels == 1) & (scores > 0.1)
            all_pred_boxes.append(boxes[car_mask])
            all_pred_scores.append(scores[car_mask])

    flat_preds = []
    for f_idx in range(len(all_pred_boxes)):
        for b_idx in range(len(all_pred_boxes[f_idx])):
            flat_preds.append({
                'frame': f_idx,
                'box': all_pred_boxes[f_idx][b_idx],
                'score': all_pred_scores[f_idx][b_idx]
            })

    flat_preds.sort(key=lambda x: x['score'], reverse=True)
    total_gt = sum(len(g) for g in all_gt_boxes)

    matched_gt = {f: set() for f in range(len(all_gt_boxes))}
    tp = np.zeros(len(flat_preds))
    fp = np.zeros(len(flat_preds))

    near_gt, med_gt, far_gt = 0, 0, 0
    near_tp, med_tp, far_tp = 0, 0, 0
    near_fp, med_fp, far_fp = 0, 0, 0

    for gts in all_gt_boxes:
        for g in gts:
            d = np.linalg.norm(g[:2])
            if d <= 20: near_gt += 1
            elif d <= 40: med_gt += 1
            else: far_gt += 1

    for idx, p in enumerate(flat_preds):
        f = p['frame']
        p_box = p['box']
        gts = all_gt_boxes[f]
        d_p = np.linalg.norm(p_box[:2])

        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, g_box in enumerate(gts):
            iou = bev_iou(p_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx

        if best_iou >= 0.5:
            if best_gt_idx not in matched_gt[f]:
                tp[idx] = 1
                matched_gt[f].add(best_gt_idx)
                if p['score'] >= 0.4:
                    if d_p <= 20: near_tp += 1
                    elif d_p <= 40: med_tp += 1
                    else: far_tp += 1
            else:
                fp[idx] = 1
                if p['score'] >= 0.4:
                    if d_p <= 20: near_fp += 1
                    elif d_p <= 40: med_fp += 1
                    else: far_fp += 1
        else:
            fp[idx] = 1
            if p['score'] >= 0.4:
                if d_p <= 20: near_fp += 1
                elif d_p <= 40: med_fp += 1
                else: far_fp += 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / max(total_gt, 1)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1)
    ap = compute_ap(recalls, precisions)

    thresh_mask = np.array([p['score'] >= 0.4 for p in flat_preds])
    if thresh_mask.sum() > 0:
        op_tp = tp[thresh_mask].sum()
        op_fp = fp[thresh_mask].sum()
        prec_at_op = (op_tp / max(op_tp + op_fp, 1)) * 100.0
        rec_at_op = (op_tp / max(total_gt, 1)) * 100.0
        f1_at_op = (2 * prec_at_op * rec_at_op) / max(prec_at_op + rec_at_op, 1e-4)
    else:
        prec_at_op, rec_at_op, f1_at_op = 0.0, 0.0, 0.0

    return {
        'mAP': ap,
        'precision_04': prec_at_op,
        'recall_04': rec_at_op,
        'f1_04': f1_at_op,
        'near_recall': near_tp / max(near_gt, 1) * 100,
        'med_recall': med_tp / max(med_gt, 1) * 100,
        'far_recall': far_tp / max(far_gt, 1) * 100,
        'near_fp': near_fp, 'med_fp': med_fp, 'far_fp': far_fp,
        'total_gt': total_gt,
        'total_preds': len(flat_preds)
    }

if __name__ == '__main__':
    cfg_file = '/home/uvte/文档/new/cfgs_gated_film_pointpillar.yaml'
    ckpt = '/home/uvte/文档/new/experiments/large_gated_film_pointpillars/checkpoint_epoch_20.pth'
    res = evaluate_gated_film_model(cfg_file, ckpt)
    print("\n================ GATED-FiLM FUSION RESULTS ================")
    for k, v in res.items():
        print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")
    with open('/home/uvte/文档/new/experiments/gated_film_eval_results.json', 'w') as f:
        json.dump(res, f, indent=2)
