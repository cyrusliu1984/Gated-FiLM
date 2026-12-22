#!/usr/bin/env python3
"""
eval_unified_kitti.py
Authoritative, single-protocol evaluation pipeline for all 7 variants:
  1. Official KITTI 3D & BEV R40 AP via OpenPCDet's kitti_object_eval_python
     (Car @ IoU=0.70, Pedestrian @ IoU=0.50, Cyclist @ IoU=0.50; Easy / Moderate / Hard).
  2. Exact rotated BEV IoU (Sutherland-Hodgman convex polygon clipping) for unified
     distance-stratified diagnostics (0-20m, 20-40m, >40m, Overall) at IDENTICAL
     score threshold (default 0.40) and Euclidean distance sqrt(x^2 + y^2) for every model.
  3. Authentic, un-smoothed Precision-Recall curve & F1-vs-threshold arrays saved to JSON
     for plotting publication-grade Fig. 3 with operating points strictly on the curve.
  4. Honest end-to-end latency breakdown (PIR preprocessing + model forward pass).
  5. Learned distance gate curve g(R) export for gated models.
"""

import argparse
import json
import math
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

from pir_module import PhysicsIntensityRectifier
from train_unified import VARIANT_CONFIGS, GATED_VARIANTS, attach_lidar_loader, load_batch_to_device


# ---------------------------------------------------------------------------
# Exact 2D Rotated Box IoU (Sutherland-Hodgman Polygon Clipping)
# ---------------------------------------------------------------------------
def box_to_corners_2d(box: np.ndarray) -> np.ndarray:
    """Convert LiDAR 3D box [x, y, z, dx, dy, dz, heading] to 4 CCW BEV corners (4, 2)."""
    cx, cy, dx, dy, yaw = float(box[0]), float(box[1]), float(box[3]), float(box[4]), float(box[6])
    hx, hy = dx * 0.5, dy * 0.5
    local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([cx, cy], dtype=np.float64)


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clip_polygon_against_edge(poly: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Clip a CCW convex polygon against directed half-plane left of edge a -> b."""
    if len(poly) == 0:
        return poly
    edge = b - a

    def is_inside(p):
        return edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0]) >= -1e-12

    def intersect(p1, p2):
        d = p2 - p1
        denom = edge[0] * d[1] - edge[1] * d[0]
        if abs(denom) < 1e-12:
            return p2
        t = (edge[0] * (a[1] - p1[1]) - edge[1] * (a[0] - p1[0])) / denom
        return p1 + t * d

    out = []
    n = len(poly)
    for i in range(n):
        cur = poly[i]
        prev = poly[i - 1]
        cur_in = is_inside(cur)
        prev_in = is_inside(prev)
        if cur_in:
            if not prev_in:
                out.append(intersect(prev, cur))
            out.append(cur)
        elif prev_in:
            out.append(intersect(prev, cur))
    return np.array(out, dtype=np.float64) if out else np.zeros((0, 2), dtype=np.float64)


def rotated_bev_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Exact rotated 2D BEV IoU between two [x, y, z, dx, dy, dz, heading] boxes."""
    area1 = max(float(box1[3]) * float(box1[4]), 0.0)
    area2 = max(float(box2[3]) * float(box2[4]), 0.0)
    if area1 <= 0.0 or area2 <= 0.0:
        return 0.0

    # Fast bounding-circle rejection
    r1 = 0.5 * math.hypot(float(box1[3]), float(box1[4]))
    r2 = 0.5 * math.hypot(float(box2[3]), float(box2[4]))
    if math.hypot(float(box1[0] - box2[0]), float(box1[1] - box2[1])) >= (r1 + r2):
        return 0.0

    poly = box_to_corners_2d(box1)
    clipper = box_to_corners_2d(box2)
    for i in range(4):
        poly = clip_polygon_against_edge(poly, clipper[i], clipper[(i + 1) % 4])
        if len(poly) < 3:
            return 0.0
    inter = polygon_area(poly)
    union = area1 + area2 - inter
    return float(inter / max(union, 1e-9))


# ---------------------------------------------------------------------------
# Unified PR Curve, R40 AP, and Distance-Stratified Diagnostics
# ---------------------------------------------------------------------------
def compute_ap_r40(recalls: np.ndarray, precisions: np.ndarray) -> float:
    ap = 0.0
    for r in np.linspace(1.0 / 40.0, 1.0, 40):
        p = precisions[recalls >= r]
        if p.size > 0:
            ap += float(np.max(p))
    return (ap / 40.0) * 100.0


def compute_unified_diagnostics(
    all_pred_boxes,
    all_pred_scores,
    all_gt_boxes,
    iou_thresh: float = 0.70,
    op_score_thresh: float = 0.40,
):
    """
    Compute exact rotated BEV R40 AP, real PR curve, F1-vs-threshold curve,
    and distance-stratified recall/FP under ONE consistent Euclidean range & score threshold.
    """
    flat_preds = []
    for f_idx, (p_boxes, p_scores) in enumerate(zip(all_pred_boxes, all_pred_scores)):
        for b_idx in range(len(p_boxes)):
            flat_preds.append({
                'frame': f_idx,
                'box': p_boxes[b_idx],
                'score': float(p_scores[b_idx]),
            })
    flat_preds.sort(key=lambda x: x['score'], reverse=True)

    # Distance-stratified GT counts (Euclidean R = sqrt(x^2 + y^2))
    gt_counts = {'near': 0, 'med': 0, 'far': 0}
    for gts in all_gt_boxes:
        for g in gts:
            d = float(np.linalg.norm(g[:2]))
            if d <= 20.0:
                gt_counts['near'] += 1
            elif d <= 40.0:
                gt_counts['med'] += 1
            else:
                gt_counts['far'] += 1
    total_gt = sum(gt_counts.values())

    matched_gt = {f: set() for f in range(len(all_gt_boxes))}
    n_preds = len(flat_preds)
    tp = np.zeros(n_preds, dtype=np.float64)
    fp = np.zeros(n_preds, dtype=np.float64)
    scores_sorted = np.array([p['score'] for p in flat_preds], dtype=np.float64)

    # Track matched GT distance for TPs and pred distance for FPs at op_score_thresh
    op_tp_bins = {'near': 0, 'med': 0, 'far': 0}
    op_fp_bins = {'near': 0, 'med': 0, 'far': 0}

    def dist_bin(dist_val: float) -> str:
        if dist_val <= 20.0:
            return 'near'
        elif dist_val <= 40.0:
            return 'med'
        return 'far'

    for idx, p in enumerate(flat_preds):
        f = p['frame']
        p_box = p['box']
        gts = all_gt_boxes[f]

        best_iou = 0.0
        best_g_idx = -1
        for g_idx, g_box in enumerate(gts):
            iou = rotated_bev_iou(p_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_g_idx = g_idx

        is_op = p['score'] >= op_score_thresh
        if best_iou >= iou_thresh and best_g_idx not in matched_gt[f]:
            tp[idx] = 1.0
            matched_gt[f].add(best_g_idx)
            if is_op:
                # Bin TP by GT Euclidean distance so near_tp + med_tp + far_tp == total_tp strictly
                g_dist = float(np.linalg.norm(gts[best_g_idx][:2]))
                op_tp_bins[dist_bin(g_dist)] += 1
        else:
            fp[idx] = 1.0
            if is_op:
                p_dist = float(np.linalg.norm(p_box[:2]))
                op_fp_bins[dist_bin(p_dist)] += 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / max(total_gt, 1)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1.0)
    ap_r40 = compute_ap_r40(recalls, precisions)

    # Operating point metrics strictly on the same PR trajectory
    op_mask = scores_sorted >= op_score_thresh
    if np.any(op_mask):
        op_tp = int(tp[op_mask].sum())
        op_fp = int(fp[op_mask].sum())
        op_prec = (op_tp / max(op_tp + op_fp, 1)) * 100.0
        op_rec = (op_tp / max(total_gt, 1)) * 100.0
        op_f1 = (2.0 * op_prec * op_rec) / max(op_prec + op_rec, 1e-9)
    else:
        op_tp, op_fp, op_prec, op_rec, op_f1 = 0, 0, 0.0, 0.0, 0.0

    # Authentic F1-vs-threshold sweep
    thresh_grid = np.round(np.linspace(0.10, 0.90, 81), 2)
    f1_curve, prec_curve, rec_curve = [], [], []
    for th in thresh_grid:
        m = scores_sorted >= th
        if np.any(m):
            t_tp = float(tp[m].sum())
            t_fp = float(fp[m].sum())
            p_v = (t_tp / max(t_tp + t_fp, 1.0)) * 100.0
            r_v = (t_tp / max(total_gt, 1)) * 100.0
            f_v = (2.0 * p_v * r_v) / max(p_v + r_v, 1e-9)
        else:
            p_v, r_v, f_v = 0.0, 0.0, 0.0
        prec_curve.append(round(p_v, 4))
        rec_curve.append(round(r_v, 4))
        f1_curve.append(round(f_v, 4))

    # Compact exact PR curve sampled at up to 200 monotonically spaced indices (plus operating point)
    if n_preds > 200:
        sample_idx = np.unique(np.linspace(0, n_preds - 1, 200).astype(int))
    else:
        sample_idx = np.arange(n_preds)

    return {
        'iou_thresh': iou_thresh,
        'op_score_thresh': op_score_thresh,
        'rotated_bev_ap_r40': round(ap_r40, 4),
        'precision': round(op_prec, 4),
        'recall': round(op_rec, 4),
        'f1': round(op_f1, 4),
        'tp': op_tp,
        'fp': op_fp,
        'total_gt': total_gt,
        'gt_bins': gt_counts,
        'near_recall_0_20m': round(op_tp_bins['near'] / max(gt_counts['near'], 1) * 100.0, 4),
        'med_recall_20_40m': round(op_tp_bins['med'] / max(gt_counts['med'], 1) * 100.0, 4),
        'far_recall_gt_40m': round(op_tp_bins['far'] / max(gt_counts['far'], 1) * 100.0, 4),
        'near_fp': op_fp_bins['near'],
        'med_fp': op_fp_bins['med'],
        'far_fp': op_fp_bins['far'],
        'pr_curve': {
            'recall_pct': [round(float(recalls[i] * 100.0), 4) for i in sample_idx],
            'precision_pct': [round(float(precisions[i] * 100.0), 4) for i in sample_idx],
            'score': [round(float(scores_sorted[i]), 4) for i in sample_idx],
        },
        'threshold_sweep': {
            'thresholds': thresh_grid.tolist(),
            'precision_pct': prec_curve,
            'recall_pct': rec_curve,
            'f1_pct': f1_curve,
        },
    }


def benchmark_pir_latency(device: torch.device, n_points: int = 100000, runs: int = 30):
    """Measure honest PIR preprocessing latency (both NumPy CPU and PyTorch device)."""
    rectifier = PhysicsIntensityRectifier().to(device)
    rng = np.random.default_rng(42)
    az = rng.uniform(-np.pi, np.pi, n_points)
    el = rng.uniform(-24.0, 2.5, n_points) * np.pi / 180.0
    r = rng.uniform(5.0, 60.0, n_points)
    pts_np = np.column_stack([
        r * np.cos(el) * np.cos(az),
        r * np.cos(el) * np.sin(az),
        r * np.sin(el),
        rng.uniform(0.05, 0.95, n_points),
    ]).astype(np.float32)

    # Warmup & time PyTorch implementation
    pts_t = torch.from_numpy(pts_np).to(device)
    for _ in range(5):
        _ = rectifier.forward_torch(pts_t)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = rectifier.forward_torch(pts_t)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    torch_ms = (time.perf_counter() - t0) / runs * 1000.0

    # Time NumPy CPU implementation (fewer runs to stay fast)
    t1 = time.perf_counter()
    for _ in range(min(runs, 10)):
        _ = rectifier.forward_numpy(pts_np)
    numpy_ms = (time.perf_counter() - t1) / min(runs, 10) * 1000.0
    return round(torch_ms, 3), round(numpy_ms, 3)


def evaluate_checkpoint(args):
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
    elif args.r_ref is not None and args.variant in GATED_VARIANTS:
        cfg.MODEL.VFE.GATE_R_REF = float(args.r_ref)

    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=args.workers,
        logger=None,
        training=False,
    )
    val_set = val_loader.dataset
    attach_lidar_loader(val_set, lidar_mode)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=val_set)
    state_dict = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device).eval()

    det_annos = []
    all_pred_boxes, all_pred_scores, all_gt_boxes = [], [], []
    forward_times_ms = []

    with torch.no_grad():
        for idx, batch_dict in enumerate(val_loader):
            gt_raw = batch_dict['gt_boxes'][0]
            gt_boxes = gt_raw.cpu().numpy() if isinstance(gt_raw, torch.Tensor) else np.asarray(gt_raw)
            gt_cars = gt_boxes[(gt_boxes[:, 3] > 0) & (gt_boxes[:, -1] == 1)]
            all_gt_boxes.append(gt_cars)

            load_batch_to_device(batch_dict, device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_dicts, _ = model(batch_dict)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            if idx >= 10:  # skip warmup frames
                forward_times_ms.append((time.perf_counter() - t0) * 1000.0)

            annos = val_set.generate_prediction_dicts(
                batch_dict, pred_dicts, cfg.CLASS_NAMES, output_path=None
            )
            det_annos.extend(annos)

            boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            scores = pred_dicts[0]['pred_scores'].cpu().numpy()
            labels = pred_dicts[0]['pred_labels'].cpu().numpy()
            car_mask = (labels == 1) & (scores > 0.1)
            all_pred_boxes.append(boxes[car_mask])
            all_pred_scores.append(scores[car_mask])

    # 1. Official KITTI 3D & BEV R40 AP across Car / Pedestrian / Cyclist (Easy / Mod / Hard)
    official_str, official_dict = val_set.evaluation(det_annos, cfg.CLASS_NAMES)
    official_clean = {k: float(v) for k, v in official_dict.items()}

    # 2. Unified rotated-BEV diagnostics (IoU=0.70 official Car & IoU=0.50 reference)
    diag_07 = compute_unified_diagnostics(
        all_pred_boxes, all_pred_scores, all_gt_boxes, iou_thresh=0.70, op_score_thresh=args.score_thresh
    )
    diag_05 = compute_unified_diagnostics(
        all_pred_boxes, all_pred_scores, all_gt_boxes, iou_thresh=0.50, op_score_thresh=args.score_thresh
    )

    # 3. Honest end-to-end latency breakdown
    model_ms = round(float(np.mean(forward_times_ms)), 3) if forward_times_ms else 0.0
    uses_pir = lidar_mode != 'raw4'
    pir_torch_ms, pir_numpy_ms = benchmark_pir_latency(device) if uses_pir else (0.0, 0.0)
    total_e2e_gpu_ms = round(model_ms + pir_torch_ms, 3)

    results = {
        'variant': args.variant,
        'lidar_mode': lidar_mode,
        'ckpt': str(args.ckpt),
        'data_path': str(cfg.DATA_CONFIG.DATA_PATH),
        'num_val_frames': len(val_set),
        'official_kitti_metrics': official_clean,
        'official_kitti_report': official_str,
        'car_rotated_bev_iou07': diag_07,
        'car_rotated_bev_iou05': diag_05,
        'latency': {
            'device': str(device),
            'model_forward_ms': model_ms,
            'pir_preprocess_torch_ms': pir_torch_ms,
            'pir_preprocess_numpy_ms': pir_numpy_ms,
            'total_end_to_end_ms': total_e2e_gpu_ms,
            'total_end_to_end_fps': round(1000.0 / max(total_e2e_gpu_ms, 1e-6), 2),
        },
    }

    if hasattr(model.vfe, 'inspect_gate_curve'):
        dists, gates = model.vfe.inspect_gate_curve(np.linspace(0.0, 70.0, 71))
        results['learned_gate_curve'] = {
            'distances_m': dists.tolist(),
            'gate_rho': gates[:, 0].tolist(),
            'gate_delta_rho': gates[:, 1].tolist(),
            'all_channels': gates.tolist(),
        }
    if hasattr(model.vfe, 'inspect_physics_params'):
        results['learned_physics_params'] = model.vfe.inspect_physics_params()

    print(official_str)
    print("\n--- Unified Rotated-BEV Diagnostics (Car, score >= %.2f) ---" % args.score_thresh)
    for tag, d in [('IoU=0.70 (KITTI Car)', diag_07), ('IoU=0.50', diag_05)]:
        print(
            f"[{tag}] AP@R40={d['rotated_bev_ap_r40']:.2f}% | P={d['precision']:.2f}% | "
            f"R={d['recall']:.2f}% | F1={d['f1']:.2f}% | TP/FP={d['tp']}/{d['fp']} | "
            f"Near={d['near_recall_0_20m']:.2f}% Med={d['med_recall_20_40m']:.2f}% Far={d['far_recall_gt_40m']:.2f}%"
        )
    print(f"Latency: model={model_ms:.2f}ms + PIR(torch)={pir_torch_ms:.2f}ms => E2E={total_e2e_gpu_ms:.2f}ms ({results['latency']['total_end_to_end_fps']:.1f} FPS)")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved evaluation results to {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Unified Official KITTI 3D/BEV & Rotated Diagnostics Evaluator.')
    parser.add_argument('--variant', type=str, required=True, choices=list(VARIANT_CONFIGS.keys()))
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--data_path', type=str, default=str(PROJECT_ROOT / 'OpenPCDet' / 'data' / 'kitti'))
    parser.add_argument('--r_ref', type=float, default=None)
    parser.add_argument('--score_thresh', type=float, default=0.40)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--out_json', type=str, default='')
    args = parser.parse_args()
    evaluate_checkpoint(args)
