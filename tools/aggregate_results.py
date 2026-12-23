#!/usr/bin/env python3
"""
aggregate_results.py
Aggregate single-seed or multi-seed JSON outputs from eval_unified_kitti.py and
eval_radiometric_robustness.py into clean console summaries, Markdown tables,
and publication-ready LaTeX tables for sn-article-p1-revised.tex.
"""

import argparse
import json
from pathlib import Path
import numpy as np


VARIANT_DISPLAY = [
    ('baseline',             'PointPillars', 'Raw Baseline (PillarVFE)'),
    ('direct_pir',           'PointPillars', 'Direct PIR (Replace)'),
    ('bounded_pir',          'PointPillars', 'Bounded PIR (Clamped)'),
    ('intensity_hist',       'PointPillars', 'Intensity-Hist VFE [Sensors\'24]'),
    ('se_fusion',            'PointPillars', 'SE-Attention Fusion [CVPR\'18]'),
    ('fusion6',              'PointPillars', 'Early Fusion-6'),
    ('gated_pir',            'PointPillars', 'Gated-PIR (Monotonic)'),
    ('film_res',             'PointPillars', 'FiLM-Residual'),
    ('gated_film',           'PointPillars', 'Gated-FiLM v1 (Monotonic)'),
    ('purm_pointpillar',     'PointPillars', 'PURM-Pillar (Unbounded v1)'),
    ('purm_pointpillar_v2',  'PointPillars', 'PURM (Bounded+Softplus, Ours)'),
    ('baseline_radaug',      'PointPillars', 'Raw Baseline + RadAug'),
    ('gated_film_radaug',    'PointPillars', 'Gated-FiLM v1 + RadAug'),
    ('purm_pointpillar_radaug',    'PointPillars', 'PURM-Pillar v1 + RadAug'),
    ('purm_pointpillar_v2_radaug', 'PointPillars', 'PURM + RadAug (Ours)'),
    ('second_baseline',      'SECOND',       'Raw Baseline (MeanVFE)'),
    ('second_purm',          'SECOND',       'PURM-Voxel v1 (Unbounded)'),
    ('second_purm_v2',       'SECOND',       'PURM-Voxel v2 (Bounded+Softplus)'),
    ('centerpoint_baseline', 'CenterPoint',  'Raw Baseline (MeanVFE)'),
    ('centerpoint_purm',     'CenterPoint',  'PURM-Voxel (Ours)'),
    ('voxel_rcnn_baseline',  'Voxel-RCNN',   'Raw Baseline (MeanVFE)'),
    ('voxel_rcnn_purm',      'Voxel-RCNN',   'PURM-Voxel (Ours)'),
]


def load_eval_runs(eval_root: Path):
    """Collect per-variant lists of JSON dicts across seed* subdirectories (or flat dir)."""
    by_variant = {}
    json_files = list(eval_root.glob('seed*/*.json'))
    if not json_files:
        json_files = list(eval_root.glob('*.json'))
    for p in sorted(json_files):
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        v = obj.get('variant')
        if v:
            by_variant.setdefault(v, []).append(obj)
    return by_variant


def fmt_stat(vals, show_std=True, decimals=2):
    arr = np.array(vals, dtype=np.float64)
    if arr.size == 0:
        return '--'
    mean = float(arr.mean())
    if arr.size == 1 or not show_std:
        return f"{mean:.{decimals}f}"
    std = float(arr.std(ddof=1))
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def extract_metric(run: dict, key: str, default=np.nan):
    off = run.get('official_kitti_metrics', {})
    if key in off:
        return float(off[key])
    # Fallback keys in OpenPCDet KITTI eval dict
    alt_map = {
        'Car_3d/easy_R40': 'Car_3d/easy_R40',
        'Car_3d/moderate_R40': 'Car_3d/moderate_R40',
        'Car_3d/hard_R40': 'Car_3d/hard_R40',
        'Car_bev/moderate_R40': 'Car_bev/moderate_R40',
        'Pedestrian_3d/moderate_R40': 'Pedestrian_3d/moderate_R40',
        'Cyclist_3d/moderate_R40': 'Cyclist_3d/moderate_R40',
    }
    k2 = alt_map.get(key, key)
    return float(off.get(k2, default))


def build_main_markdown(by_variant: dict) -> str:
    lines = [
        "## Main Official KITTI 3D & BEV R40 Benchmark (Sequence-Disjoint Val)",
        "",
        "| Backbone | Variant | Seeds | Car 3D Easy | Car 3D Mod | Car 3D Hard | Car BEV Mod | Ped 3D Mod | Cyc 3D Mod | RotBEV@0.7 F1 | Near Rec | Far Rec | FP | E2E ms |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, bb, label in VARIANT_DISPLAY:
        runs = by_variant.get(key, [])
        if not runs:
            continue
        c3e = [extract_metric(r, 'Car_3d/easy_R40') for r in runs]
        c3m = [extract_metric(r, 'Car_3d/moderate_R40') for r in runs]
        c3h = [extract_metric(r, 'Car_3d/hard_R40') for r in runs]
        cbm = [extract_metric(r, 'Car_bev/moderate_R40') for r in runs]
        p3m = [extract_metric(r, 'Pedestrian_3d/moderate_R40') for r in runs]
        y3m = [extract_metric(r, 'Cyclist_3d/moderate_R40') for r in runs]
        f1s = [r['car_rotated_bev_iou07']['f1'] for r in runs]
        nrs = [r['car_rotated_bev_iou07']['near_recall_0_20m'] for r in runs]
        frs = [r['car_rotated_bev_iou07']['far_recall_gt_40m'] for r in runs]
        fps = [r['car_rotated_bev_iou07']['fp'] for r in runs]
        lat = [r['latency']['total_end_to_end_ms'] for r in runs]
        lines.append(
            f"| {bb} | {label} | {len(runs)} | {fmt_stat(c3e)} | {fmt_stat(c3m)} | {fmt_stat(c3h)} | "
            f"{fmt_stat(cbm)} | {fmt_stat(p3m)} | {fmt_stat(y3m)} | {fmt_stat(f1s)} | "
            f"{fmt_stat(nrs, False)} | {fmt_stat(frs, False)} | {fmt_stat(fps, False, 0)} | {fmt_stat(lat, False, 1)} |"
        )

    lines.append("")
    lines.append("### Learned Physics Parameters (PURM Variants)")
    for key, bb, label in VARIANT_DISPLAY:
        runs = [r for r in by_variant.get(key, []) if 'learned_physics_params' in r]
        if runs:
            a_vals = [r['learned_physics_params']['alpha_phi'] for r in runs]
            k_vals = [r['learned_physics_params']['kappa_phi'] for r in runs]
            si_vals = [r['learned_physics_params']['sigma_I'] for r in runs]
            st_vals = [r['learned_physics_params']['sigma_theta'] for r in runs]
            lines.append(
                f"- **{bb} / {label}** (n={len(runs)}): $\\alpha_\\phi={fmt_stat(a_vals, True, 3)}$, "
                f"$\\kappa_\\phi={fmt_stat(k_vals, True, 3)}$, $\\sigma_I={fmt_stat(si_vals, True, 4)}$, "
                f"$\\sigma_\\theta={fmt_stat(st_vals, True, 4)}$"
            )
    return "\n".join(lines) + "\n"


def build_robustness_markdown(robust_dir: Path) -> str:
    if not robust_dir or not robust_dir.exists():
        return ""
    files = sorted(robust_dir.glob('*.json'))
    if not files:
        return ""
    cols = ['clean', 'fog_mild', 'fog_heavy', 'agc_gamma_dark', 'agc_gamma_bright', 'shot_noise', 'dark_albedo']
    lines = [
        "## Zero-Retraining Radiometric Corruption Robustness (Car 3D Mod R40 / Retention)",
        "",
        "| Variant | Clean | Fog Mild | Fog Heavy | AGC Dark | AGC Bright | Shot Noise | Dark Albedo | Mean Retention |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    data_map = {}
    for p in files:
        obj = json.loads(p.read_text())
        data_map[obj['variant']] = obj

    for key, bb, label in VARIANT_DISPLAY:
        if key not in data_map:
            continue
        corr = data_map[key].get('corruptions', {})
        row = [f"{bb}: {label}"]
        rets = []
        for c in cols:
            if c in corr:
                v = corr[c]['car_3d_mod_r40']
                ret = corr[c].get('retention_ratio_3d', None)
                if c != 'clean' and ret is not None:
                    rets.append(ret)
                    row.append(f"{v:.2f} ({ret*100:.1f}%)")
                else:
                    row.append(f"{v:.2f}")
            else:
                row.append('--')
        mean_ret = f"{np.mean(rets)*100:.1f}%" if rets else '--'
        row.append(mean_ret)
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description='Aggregate P0/P1 benchmark JSONs into Markdown summary.')
    parser.add_argument('--eval_dir', type=str, required=True)
    parser.add_argument('--robust_dir', type=str, default='')
    parser.add_argument('--out_md', type=str, default='')
    args = parser.parse_args()

    by_variant = load_eval_runs(Path(args.eval_dir))
    md = build_main_markdown(by_variant)
    if args.robust_dir:
        md += "\n" + build_robustness_markdown(Path(args.robust_dir))

    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md)
        print(f"Saved summary report to {args.out_md}")


if __name__ == '__main__':
    main()
