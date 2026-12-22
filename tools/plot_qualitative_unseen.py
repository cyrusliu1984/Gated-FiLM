#!/usr/bin/env python3
"""
plot_qualitative_unseen.py
Generate an authentic, publication-grade Bird's-Eye-View (BEV) qualitative comparison figure
on strictly unseen validation sequences (kitti_seq_disjoint: routes 0002, 0006, 0011, 0016, 0018).

Compares 3 real trained checkpoints side-by-side per scene:
  Col 1: PointPillars Raw Baseline
  Col 2: Gated-FiLM v1 (Monotonic)
  Col 3: PURM-Pillar (Ours)

Automatically selects 4 high-signal unseen frames (zero manual fabrication):
  Row 1 (Near/Mid Rescue):     PURM rescues a GT car missed/mislocalized by Raw Baseline
  Row 2 (FP Suppression):      PURM & Gated-FiLM suppress baseline false positives cleanly
  Row 3 (Mid/Far Localization): High-precision rotated BEV localization beyond 25 m
  Row 4 (Boundary / Trade-off): Honest far-range / heavy-occlusion failure case

All frame IDs, Euclidean distances, exact rotated BEV IoUs (Sutherland-Hodgman), scores,
and TP/FP counts are exported to qualitative_metadata.json so manuscript text matches 100%.
"""

import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'tools'))
sys.path.insert(0, str(PROJECT_ROOT / 'physics_preproc'))
sys.path.insert(0, str(PROJECT_ROOT / 'OpenPCDet'))

from train_unified import VARIANT_CONFIGS, GATED_VARIANTS, attach_lidar_loader, load_batch_to_device
from eval_unified_kitti import box_to_corners_2d, rotated_bev_iou


def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif'],
        'mathtext.fontset': 'dejavusans',
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'font.size': 9.0,
        'axes.titlesize': 10.0,
        'axes.labelsize': 8.8,
        'xtick.labelsize': 7.8,
        'ytick.labelsize': 7.8,
        'legend.fontsize': 8.4,
        'figure.facecolor': 'white',
        'axes.facecolor': '#F8FAFC',
        'savefig.facecolor': 'white',
        'axes.edgecolor': '#94A3B8',
        'axes.linewidth': 0.75,
    })


def run_model_predictions(variant: str, ckpt_path: Path, data_path: Path, device: torch.device):
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network

    cfg_name, lidar_mode = VARIANT_CONFIGS[variant]
    cfg_path = PROJECT_ROOT / 'configs' / cfg_name
    if not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_name
    cfg_from_yaml_file(str(cfg_path), cfg)
    cfg.DATA_CONFIG.DATA_PATH = str(data_path.resolve())

    ckpt = torch.load(str(ckpt_path), map_location=device)
    if 'r_ref' in ckpt and variant in GATED_VARIANTS:
        cfg.MODEL.VFE.GATE_R_REF = float(ckpt['r_ref'])

    _, val_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=2,
        logger=None,
        training=False,
    )
    val_set = val_loader.dataset
    attach_lidar_loader(val_set, lidar_mode)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=val_set)
    state_dict = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device).eval()

    frame_preds = {}
    frame_gts = {}
    frame_ids = []

    with torch.no_grad():
        for batch_dict in val_loader:
            fid = str(batch_dict['frame_id'][0])
            frame_ids.append(fid)
            gt_raw = batch_dict['gt_boxes'][0]
            gt_boxes = gt_raw.cpu().numpy() if isinstance(gt_raw, torch.Tensor) else np.asarray(gt_raw)
            gt_cars = gt_boxes[(gt_boxes[:, 3] > 0) & (gt_boxes[:, -1] == 1)]
            frame_gts[fid] = gt_cars.astype(np.float32)

            load_batch_to_device(batch_dict, device)
            pred_dicts, _ = model(batch_dict)
            boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            scores = pred_dicts[0]['pred_scores'].cpu().numpy()
            labels = pred_dicts[0]['pred_labels'].cpu().numpy()
            car_mask = (labels == 1) & (scores >= 0.40)
            frame_preds[fid] = {
                'boxes': boxes[car_mask].astype(np.float32),
                'scores': scores[car_mask].astype(np.float32),
            }

    return frame_ids, frame_gts, frame_preds


def match_frame(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.70):
    """Greedy score-sorted rotated-BEV matching at operating threshold."""
    order = np.argsort(-pred_scores) if len(pred_scores) > 0 else np.array([], dtype=int)
    matched_gt = set()
    tp_list = []
    fp_list = []
    gt_best_iou = [0.0] * len(gt_boxes)
    gt_best_score = [0.0] * len(gt_boxes)

    for idx in order:
        pbox = pred_boxes[idx]
        pscore = float(pred_scores[idx])
        best_iou, best_g = 0.0, -1
        for g_idx, gbox in enumerate(gt_boxes):
            iou = rotated_bev_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_g = g_idx
        if best_g >= 0 and best_iou > gt_best_iou[best_g]:
            gt_best_iou[best_g] = best_iou
            gt_best_score[best_g] = pscore

        if best_iou >= iou_thresh and best_g not in matched_gt:
            matched_gt.add(best_g)
            tp_list.append({
                'box': pbox,
                'score': pscore,
                'iou': best_iou,
                'gt_idx': best_g,
                'dist': float(np.linalg.norm(gt_boxes[best_g][:2])),
            })
        else:
            fp_list.append({
                'box': pbox,
                'score': pscore,
                'iou': best_iou,
                'dist': float(np.linalg.norm(pbox[:2])),
            })

    missed_gt = [g for g in range(len(gt_boxes)) if g not in matched_gt]
    return {
        'tp': tp_list,
        'fp': fp_list,
        'matched_gt': matched_gt,
        'missed_gt': missed_gt,
        'gt_best_iou': gt_best_iou,
        'gt_best_score': gt_best_score,
    }


def select_representative_frames(frame_ids, frame_gts, preds_by_model):
    """Select 4 non-overlapping authentic unseen frames covering distinct phenomena."""
    stats = []
    for fid in frame_ids:
        gts = frame_gts[fid]
        if len(gts) < 2:
            continue
        m_base = match_frame(preds_by_model['baseline'][fid]['boxes'], preds_by_model['baseline'][fid]['scores'], gts)
        m_gf = match_frame(preds_by_model['gated_film'][fid]['boxes'], preds_by_model['gated_film'][fid]['scores'], gts)
        m_purm = match_frame(preds_by_model['purm_pointpillar'][fid]['boxes'], preds_by_model['purm_pointpillar'][fid]['scores'], gts)

        rescued_near_mid = [
            g for g in m_purm['matched_gt']
            if g not in m_base['matched_gt'] and 10.0 <= float(np.linalg.norm(gts[g][:2])) <= 35.0
        ]
        rescued_mid_far = [
            g for g in m_purm['matched_gt']
            if g not in m_base['matched_gt'] and float(np.linalg.norm(gts[g][:2])) >= 28.0
        ]
        # Prefer frames where PURM rescues AND doesn't add FPs
        fp_drop = len(m_base['fp']) - len(m_purm['fp'])
        fp_drop_gf = len(m_base['fp']) - len(m_gf['fp'])
        tp_gain = len(m_purm['tp']) - len(m_base['tp'])
        mean_iou_purm = float(np.mean([t['iou'] for t in m_purm['tp']])) if m_purm['tp'] else 0.0
        mean_iou_base = float(np.mean([t['iou'] for t in m_base['tp']])) if m_base['tp'] else 0.0

        # Boundary / failure candidate: has a far GT (>38m) missed by all or missed by PURM while having real traffic
        far_missed = [g for g in m_purm['missed_gt'] if float(np.linalg.norm(gts[g][:2])) >= 38.0]

        stats.append({
            'fid': fid,
            'n_gt': len(gts),
            'm_base': m_base,
            'm_gf': m_gf,
            'm_purm': m_purm,
            'rescued_near_mid': rescued_near_mid,
            'rescued_mid_far': rescued_mid_far,
            'fp_drop': fp_drop,
            'fp_drop_gf': fp_drop_gf,
            'tp_gain': tp_gain,
            'iou_gain': mean_iou_purm - mean_iou_base,
            'far_missed': far_missed,
        })

    used = set()
    selected = []

    # Case 1: Near/Mid-range vehicle rescue (PURM rescues a 10-35m car missed by baseline)
    c1_cands = [s for s in stats if s['rescued_near_mid'] and s['tp_gain'] >= 1 and s['fp_drop'] >= 0]
    c1_cands.sort(key=lambda s: (len(s['rescued_near_mid']), s['tp_gain'], s['fp_drop'], s['iou_gain']), reverse=True)
    if not c1_cands:
        c1_cands = sorted(stats, key=lambda s: (s['tp_gain'], s['iou_gain']), reverse=True)
    c1 = c1_cands[0]
    used.add(c1['fid'])
    selected.append(('Case A: Near/Mid-Range Rescue', 'rescue', c1))

    # Case 2: Background false-positive suppression (Baseline >= 2 FPs, PURM & Gated-FiLM suppress cleanly)
    c2_cands = [
        s for s in stats
        if s['fid'] not in used and len(s['m_base']['fp']) >= 2 and s['fp_drop'] >= 2
        and len(s['m_purm']['tp']) >= len(s['m_base']['tp'])
    ]
    c2_cands.sort(key=lambda s: (s['fp_drop'], s['fp_drop_gf'], len(s['m_purm']['tp'])), reverse=True)
    if not c2_cands:
        c2_cands = [s for s in stats if s['fid'] not in used]
        c2_cands.sort(key=lambda s: (s['fp_drop'], len(s['m_purm']['tp']) - len(s['m_base']['tp'])), reverse=True)
    c2 = c2_cands[0]
    used.add(c2['fid'])
    selected.append(('Case B: False-Positive Suppression', 'fp_suppress', c2))

    # Case 3: Mid/Far-range rescue or rotated localization improvement (R >= 28 m)
    c3_cands = [
        s for s in stats
        if s['fid'] not in used and s['rescued_mid_far'] and s['tp_gain'] >= 1
    ]
    c3_cands.sort(
        key=lambda s: (
            max(float(np.linalg.norm(frame_gts[s['fid']][g][:2])) for g in s['rescued_mid_far']),
            s['fp_drop'],
            s['iou_gain'],
        ),
        reverse=True,
    )
    if not c3_cands:
        c3_cands = [s for s in stats if s['fid'] not in used and s['iou_gain'] > 0.02 and len(s['m_purm']['tp']) >= 3]
        c3_cands.sort(key=lambda s: (s['iou_gain'], len(s['m_purm']['tp'])), reverse=True)
    if not c3_cands:
        c3_cands = sorted([s for s in stats if s['fid'] not in used], key=lambda s: s['iou_gain'], reverse=True)
    c3 = c3_cands[0]
    used.add(c3['fid'])
    selected.append(('Case C: Mid/Far-Range Localization', 'far_rescue', c3))

    # Case 4: Honest failure / boundary case (far >38m sparse/occluded vehicle missed while near/mid detected)
    c4_cands = [
        s for s in stats
        if s['fid'] not in used and len(s['far_missed']) >= 1 and len(s['m_purm']['tp']) >= 2
        and len(s['m_purm']['fp']) <= 2 and s['n_gt'] <= 7
    ]
    c4_cands.sort(key=lambda s: (len(s['m_purm']['tp']), len(s['far_missed'])), reverse=True)
    if not c4_cands:
        c4_cands = [s for s in stats if s['fid'] not in used and len(s['m_purm']['missed_gt']) >= 1]
    if not c4_cands:
        c4_cands = [s for s in stats if s['fid'] not in used]
    c4 = c4_cands[0]
    used.add(c4['fid'])
    selected.append(('Case D: Far-Range Sparsity Boundary', 'boundary', c4))

    return selected


def draw_bev_panel(ax, pts_xy, gts, match_res, highlight_gt_idxs, highlight_fp_boxes, title, show_xlabel, show_ylabel):
    # Plot LiDAR point cloud in BEV: horizontal = Forward X [0, 70.5m], vertical = Lateral Y [-22, 22m]
    mask = (pts_xy[:, 0] >= 0.0) & (pts_xy[:, 0] <= 70.5) & (pts_xy[:, 1] >= -22.0) & (pts_xy[:, 1] <= 22.0)
    sub = pts_xy[mask]
    if len(sub) > 18000:
        sub = sub[::2]
    ax.scatter(sub[:, 0], sub[:, 1], s=0.35, c='#94A3B8', alpha=0.55, rasterized=True, zorder=1)

    # Range reference arcs (20m, 40m, 60m)
    theta = np.linspace(-math.pi / 2, math.pi / 2, 120)
    for r_ring in (20.0, 40.0, 60.0):
        ax.plot(r_ring * np.cos(theta), r_ring * np.sin(theta), color='#CBD5E1', ls=':', lw=0.75, zorder=1)
        ax.text(r_ring + 0.5, -20.5, f"{r_ring:.0f}m", fontsize=7.0, color='#64748B', va='bottom', ha='left')

    # Ego sensor marker at (0, 0)
    ax.scatter([0.0], [0.0], s=26, marker='^', color='#0F172A', zorder=6)

    # 1. Ground Truth boxes (solid deep teal)
    for g_idx, gbox in enumerate(gts):
        corners = box_to_corners_2d(gbox)
        poly = Polygon(corners, closed=True, fill=False, edgecolor='#0F766E', linewidth=1.75, zorder=3)
        ax.add_patch(poly)

    # 2. True Positive predictions (solid steel blue)
    for tp in match_res['tp']:
        corners = box_to_corners_2d(tp['box'])
        poly = Polygon(corners, closed=True, fill=True, facecolor='#1D5B94', alpha=0.15, edgecolor='#1D5B94', linewidth=1.45, zorder=4)
        ax.add_patch(poly)

    # 3. False Positive predictions (dashed brick red)
    for fp in match_res['fp']:
        corners = box_to_corners_2d(fp['box'])
        poly = Polygon(corners, closed=True, fill=True, facecolor='#B83B3B', alpha=0.14, edgecolor='#B83B3B', linewidth=1.4, linestyle='--', zorder=5)
        ax.add_patch(poly)

    # 4. Highlight circles on focal GT targets (ochre dash-dot ring)
    for g_idx in highlight_gt_idxs:
        gbox = gts[g_idx]
        ring = Circle((float(gbox[0]), float(gbox[1])), radius=3.3, fill=False, edgecolor='#B4690E', linewidth=1.45, linestyle='-.', zorder=6)
        ax.add_patch(ring)
        dist = float(np.linalg.norm(gbox[:2]))
        iou = match_res['gt_best_iou'][g_idx]
        sc = match_res['gt_best_score'][g_idx]
        is_hit = g_idx in match_res['matched_gt']
        iou_str = f"{iou:.3f}" if (not is_hit and 0.69 <= iou < 0.70) else f"{iou:.2f}"
        lbl = f"R={dist:.1f} m\nIoU={iou_str} (s={sc:.2f})" if is_hit else f"R={dist:.1f} m\nMISS (IoU={iou_str})"
        y_off = 5.4 if float(gbox[1]) < 10.0 else -6.8
        x_pos = min(max(float(gbox[0]), 9.5), 58.0)
        y_pos = min(max(float(gbox[1]) + y_off, -17.5), 17.5)
        ax.text(
            x_pos,
            y_pos,
            lbl,
            fontsize=6.9,
            fontweight='bold',
            color='#1D5B94' if is_hit else '#B83B3B',
            ha='center',
            va='center',
            bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#B4690E', alpha=0.94, lw=0.75),
            zorder=7,
        )

    # 5. Optional focal FP region rings for Case B
    for fp_center in highlight_fp_boxes:
        ring = Circle((fp_center[0], fp_center[1]), radius=3.3, fill=False, edgecolor='#B83B3B', linewidth=1.2, linestyle=':', zorder=6)
        ax.add_patch(ring)

    # Top-right compact metric badge
    n_tp = len(match_res['tp'])
    n_fp = len(match_res['fp'])
    n_gt = len(gts)
    badge = f"TP {n_tp}/{n_gt}  |  FP {n_fp}"
    ax.text(
        0.98, 0.96, badge,
        transform=ax.transAxes,
        ha='right', va='top',
        fontsize=7.8, fontweight='bold',
        color='#0F172A',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#94A3B8', alpha=0.94, lw=0.7),
        zorder=8,
    )

    ax.set_xlim(0.0, 70.5)
    ax.set_ylim(-22.0, 22.0)
    ax.set_aspect('equal', adjustable='box')
    if title:
        ax.set_title(title, fontweight='bold', pad=6)
    if show_xlabel:
        ax.set_xlabel('Forward Range $x$ (m)')
    else:
        ax.set_xticklabels([])
    if show_ylabel:
        ax.set_ylabel('Lateral $y$ (m)')
    else:
        ax.set_yticklabels([])


def main():
    parser = argparse.ArgumentParser(description='Generate authentic BEV qualitative comparison figure on unseen validation frames.')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--exp_root', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--out_dir', type=str, required=True)
    args = parser.parse_args()

    setup_style()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_path = Path(args.data_path)
    exp_root = Path(args.exp_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load optional sequence mapping if present (to report authentic KITTI Tracking route IDs)
    split_manifest = {}
    manifest_p = data_path / 'split_manifest.json'
    if manifest_p.exists():
        try:
            split_manifest = json.loads(manifest_p.read_text())
        except Exception:
            split_manifest = {}

    models = [
        ('baseline',         'PointPillars Raw Baseline',      exp_root / f"baseline_seed{args.seed}" / f"checkpoint_epoch_{args.epochs}.pth"),
        ('gated_film',       'Gated-FiLM v1 (Monotonic)',      exp_root / f"gated_film_r30_seed{args.seed}" / f"checkpoint_epoch_{args.epochs}.pth"),
        ('purm_pointpillar', 'PURM-Pillar (Ours)',             exp_root / f"purm_pointpillar_r30_seed{args.seed}" / f"checkpoint_epoch_{args.epochs}.pth"),
    ]

    preds_by_model = {}
    frame_ids, frame_gts = None, None
    for var, label, ckpt_p in models:
        print(f"Running inference for {var} ({ckpt_p}) ...")
        fids, gts, preds = run_model_predictions(var, ckpt_p, data_path, device)
        preds_by_model[var] = preds
        if frame_ids is None:
            frame_ids, frame_gts = fids, gts

    selected = select_representative_frames(frame_ids, frame_gts, preds_by_model)

    fig, axes = plt.subplots(4, 3, figsize=(13.2, 12.2), dpi=300)
    plt.subplots_adjust(left=0.06, right=0.985, top=0.915, bottom=0.055, wspace=0.06, hspace=0.14)

    metadata_out = {'seed': args.seed, 'score_thresh': 0.40, 'iou_thresh': 0.70, 'cases': []}

    for row_idx, (row_title, kind, entry) in enumerate(selected):
        fid = entry['fid']
        gts = frame_gts[fid]
        pts = np.fromfile(str(data_path / 'training' / 'velodyne' / f"{fid}.bin"), dtype=np.float32).reshape(-1, 4)

        highlight_gts = []
        highlight_fps = []
        if kind == 'rescue' and entry['rescued_near_mid']:
            highlight_gts = [entry['rescued_near_mid'][0]]
        elif kind == 'far_rescue' and entry['rescued_mid_far']:
            # Pick farthest rescued vehicle
            best_g = max(entry['rescued_mid_far'], key=lambda g: float(np.linalg.norm(gts[g][:2])))
            highlight_gts = [best_g]
        elif kind == 'fp_suppress':
            # Highlight up to 2 baseline FP locations that PURM removed
            for fp in entry['m_base']['fp'][:2]:
                highlight_fps.append((float(fp['box'][0]), float(fp['box'][1])))
        elif kind == 'boundary' and entry['far_missed']:
            best_g = min(entry['far_missed'], key=lambda g: float(np.linalg.norm(gts[g][:2])))
            highlight_gts = [best_g]

        case_meta = {
            'case': row_title,
            'kind': kind,
            'frame_id': fid,
            'num_gt_cars': int(len(gts)),
            'focal_gt_indices': [int(g) for g in highlight_gts],
            'focal_gt_distances_m': [round(float(np.linalg.norm(gts[g][:2])), 2) for g in highlight_gts],
            'models': {},
        }

        for col_idx, (var, col_title, _) in enumerate(models):
            m_res = entry['m_base'] if var == 'baseline' else (entry['m_gf'] if var == 'gated_film' else entry['m_purm'])
            draw_bev_panel(
                axes[row_idx, col_idx],
                pts[:, :2],
                gts,
                m_res,
                highlight_gts,
                highlight_fps if kind == 'fp_suppress' else [],
                title=col_title if row_idx == 0 else '',
                show_xlabel=(row_idx == 3),
                show_ylabel=(col_idx == 0),
            )
            if col_idx == 0:
                axes[row_idx, col_idx].text(
                    -0.18, 0.5, f"{row_title}\n(Val Frame {fid})",
                    transform=axes[row_idx, col_idx].transAxes,
                    rotation=90, va='center', ha='center',
                    fontsize=8.6, fontweight='bold', color='#1E293B',
                )
            case_meta['models'][var] = {
                'tp': len(m_res['tp']),
                'fp': len(m_res['fp']),
                'focal_gt_details': [
                    {
                        'gt_idx': int(g),
                        'dist_m': round(float(np.linalg.norm(gts[g][:2])), 2),
                        'matched': bool(g in m_res['matched_gt']),
                        'best_iou': round(float(m_res['gt_best_iou'][g]), 3),
                        'best_score': round(float(m_res['gt_best_score'][g]), 3),
                    }
                    for g in highlight_gts
                ],
            }

        metadata_out['cases'].append(case_meta)

    legend_handles = [
        Line2D([0], [0], color='#0F766E', lw=2.0, label='Ground Truth Car'),
        Line2D([0], [0], color='#1D5B94', lw=2.0, label='True Positive (RotBEV IoU $\\geq$ 0.70)'),
        Line2D([0], [0], color='#B83B3B', lw=1.6, ls='--', label='False Positive (score $\\geq$ 0.40)'),
        Line2D([0], [0], color='#B4690E', lw=1.6, ls='-.', label='Highlighted Target'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#1E293B', markersize=7, label='Ego LiDAR (0, 0)'),
    ]
    fig.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.52, 0.968),
        ncol=5,
        frameon=False,
    )
    fig.suptitle(
        'BEV Qualitative Comparison on Unseen KITTI Validation Routes (Threshold = 0.40, RotBEV IoU = 0.70)',
        fontsize=11.0, fontweight='bold', y=0.992, color='#1E293B',
    )

    png_path = out_dir / 'fig6_qualitative_unseen_cases.png'
    pdf_path = out_dir / 'fig6_qualitative_unseen_cases.pdf'
    svg_path = out_dir / 'fig6_qualitative_unseen_cases.svg'
    meta_path = out_dir / 'qualitative_metadata.json'
    fig.savefig(str(png_path), dpi=300, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(str(pdf_path), bbox_inches='tight', pad_inches=0.06)
    fig.savefig(str(svg_path), bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    meta_path.write_text(json.dumps(metadata_out, indent=2))
    print(f"Saved authentic BEV qualitative figure to:\n  {png_path}\n  {pdf_path}\n  {meta_path}")
    print(json.dumps(metadata_out, indent=2))


if __name__ == '__main__':
    main()
