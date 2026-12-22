#!/usr/bin/env python3
"""
plot_p0_figures.py
Publication-grade, Microsoft Visio-compatible & Springer/Nature-styled vector figure suite.

Exports EVERY figure in three synchronized formats:
  - .svg (svg.fonttype='none': 100% editable shapes & text nodes in Microsoft Visio / Illustrator)
  - .pdf (pdf.fonttype=42: crisp vector fonts for LaTeX pdflatex)
  - .png (300 DPI high-resolution preview)

Unified Journal Visual System:
  - Sans-serif typography (DejaVu Sans / Arial-like) with clean sans math (dejavusans)
  - Restrained, colorblind-safe Visio/Nature palette (Steel Navy, Deep Teal, Slate, Warm Ochre, Brick Red, Indigo)
  - Orthogonal 90-degree Visio elbow connectors for architecture schematics
  - Despined top/right axes, subtle #E2E8F0 gridlines, lowercase bold panel letters (a, b, c)
  - Exact equation numbers matching sn-article-p1-revised.tex (Eqs. 2, 3, 4, 5-7, 8, 9)
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---------------------------------------------------------------------------
# Unified Visio / Journal Theme & Colorblind-Safe Palette
# ---------------------------------------------------------------------------
PALETTE = {
    'teal':       '#0F766E',  # Primary hero (PURM-Pillar / PURM-Voxel v2)
    'teal_bg':    '#F0FDFA',
    'teal_pill':  '#CCFBF1',
    'blue':       '#1D5B94',  # Secondary hero (Gated-FiLM v1 / CenterPoint PURM)
    'blue_bg':    '#F0F6FC',
    'blue_pill':  '#DCEBFA',
    'slate':      '#52606D',  # Neutral baseline
    'slate_bg':   '#F8FAFC',
    'slate_line': '#CBD5E1',
    'ochre':      '#B4690E',  # External baseline (Intensity-Hist) / Contrast
    'ochre_bg':   '#FEF9EC',
    'red':        '#B83B3B',  # Direct PIR / RadAug highlight / Retro channel
    'red_bg':     '#FEF2F2',
    'indigo':     '#6B4E9B',  # SE-Fusion / CenterPoint Baseline
    'indigo_bg':  '#F5F3FF',
    'ink':        '#1E293B',  # Primary text
    'subink':     '#475569',  # Secondary text
    'grid':       '#E2E8F0',
}


def apply_journal_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif'],
        'mathtext.fontset': 'dejavusans',
        'svg.fonttype': 'none',      # Keep text editable in Microsoft Visio / Illustrator
        'pdf.fonttype': 42,          # Embed TrueType fonts in PDF
        'ps.fonttype': 42,
        'font.size': 9.0,
        'axes.labelsize': 9.5,
        'axes.titlesize': 10.0,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.0,
        'axes.linewidth': 0.85,
        'axes.edgecolor': '#334155',
        'axes.labelcolor': PALETTE['ink'],
        'xtick.color': '#334155',
        'ytick.color': '#334155',
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })


def save_all_formats(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f'{stem}.svg', bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out_dir / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)
    print(f"Saved Visio-editable SVG + PDF + PNG: {out_dir / stem}.(svg|pdf|png)")


def add_panel_label(ax, letter: str, dx: float = -0.11, dy: float = 1.05):
    ax.text(
        dx, dy, letter,
        transform=ax.transAxes,
        fontsize=11.5, fontweight='bold', color=PALETTE['ink'],
        ha='left', va='bottom',
    )


# ---------------------------------------------------------------------------
# Visio-Style Orthogonal Drawing Primitives
# ---------------------------------------------------------------------------
def visio_box(
    ax, x, y, w, h, title, body='',
    fc='#FFFFFF', ec='#334155', header_fc=None,
    title_color='#0F172A', lw=1.25, radius=0.10,
    title_fs=9.0, body_fs=7.9, shadow=True,
):
    """Draw a clean Visio-style rounded process block with optional subtle drop shadow and top bar."""
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.045, y - 0.045), w, h,
            boxstyle=f'round,pad=0.0,rounding_size={radius}',
            facecolor='#E2E8F0', edgecolor='none', alpha=0.55, zorder=2,
        )
        ax.add_patch(sh)

    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0.0,rounding_size={radius}',
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)

    if header_fc and body:
        hh = min(0.42, h * 0.28)
        hdr = FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle=f'round,pad=0.0,rounding_size={radius}',
            facecolor=header_fc, edgecolor=ec, linewidth=lw * 0.85, zorder=4,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2, y + h - hh / 2, title,
            ha='center', va='center', fontsize=title_fs, fontweight='bold',
            color=title_color, zorder=5,
        )
        ax.text(
            x + w / 2, y + (h - hh) / 2, body,
            ha='center', va='center', fontsize=body_fs, color=PALETTE['ink'],
            linespacing=1.38, zorder=5,
        )
    elif body:
        ax.text(
            x + w / 2, y + h * 0.72, title,
            ha='center', va='center', fontsize=title_fs, fontweight='bold',
            color=title_color, zorder=5,
        )
        ax.text(
            x + w / 2, y + h * 0.30, body,
            ha='center', va='center', fontsize=body_fs, color=PALETTE['ink'],
            linespacing=1.35, zorder=5,
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha='center', va='center', fontsize=title_fs, fontweight='bold',
            color=title_color, zorder=5,
        )


def visio_ortho_arrow(ax, pts, color='#334155', lw=1.35, ls='-', label=None, lx=0.0, ly=0.0):
    """Draw a crisp Microsoft Visio orthogonal polyline with an arrowhead on the final segment."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_capstyle='round', zorder=4)
    arr = FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle='-|>,head_length=5.5,head_width=3.2',
        color=color, linewidth=lw, linestyle=ls, mutation_scale=1.0, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            lx, ly, label, ha='center', va='center', fontsize=7.8, fontweight='bold',
            color=color,
            bbox=dict(boxstyle='round,pad=0.16', facecolor='white', edgecolor='none', alpha=0.92),
            zorder=6,
        )


# ---------------------------------------------------------------------------
# Fig. 2 (Main Architecture): Visio-Grade PURM Schematic (100% Aligned w/ Revised Paper)
# ---------------------------------------------------------------------------
def plot_purm_architecture_vector(out_dir: Path):
    """Clean Visio-style orthogonal block diagram for PURM (PointPillars, SECOND, CenterPoint)."""
    fig, ax = plt.subplots(figsize=(13.8, 5.5), dpi=300)
    ax.set_xlim(0.0, 14.55)
    ax.set_ylim(0.0, 5.75)
    ax.axis('off')

    # --- Container 1: Base Geometric Stream (Top) ---
    bg_top = FancyBboxPatch(
        (2.35, 3.22), 9.25, 2.32,
        boxstyle='round,pad=0.0,rounding_size=0.14',
        facecolor=PALETTE['blue_bg'], edgecolor='#93B7DC',
        linewidth=1.1, linestyle='--', zorder=1,
    )
    ax.add_patch(bg_top)
    ax.text(
        2.55, 5.33, 'Base Geometric Stream (Immutable Coordinates; Exact Baseline Equivalence at t = 0)',
        ha='left', va='center', fontsize=8.4, fontweight='bold', color=PALETTE['blue'],
        bbox=dict(boxstyle='round,pad=0.20', facecolor=PALETTE['blue_pill'], edgecolor='#93B7DC', lw=0.7),
        zorder=4,
    )

    # --- Container 2: PURM Radiometric-Uncertainty Stream (Bottom) ---
    bg_bot = FancyBboxPatch(
        (2.35, 0.22), 9.25, 2.52,
        boxstyle='round,pad=0.0,rounding_size=0.14',
        facecolor=PALETTE['teal_bg'], edgecolor='#7CC5BE',
        linewidth=1.1, linestyle='--', zorder=1,
    )
    ax.add_patch(bg_bot)
    ax.text(
        2.55, 0.43, 'PURM Stream: Differentiable Mixture Calibration + First-Order Error-Propagation Uncertainty Gating',
        ha='left', va='center', fontsize=8.4, fontweight='bold', color=PALETTE['teal'],
        bbox=dict(boxstyle='round,pad=0.20', facecolor=PALETTE['teal_pill'], edgecolor='#7CC5BE', lw=0.7),
        zorder=4,
    )

    # --- Left Input Node ---
    visio_box(
        ax, 0.15, 2.18, 1.65, 1.55,
        'Raw LiDAR Scan',
        '$\\mathbf{P} \\in \\mathbb{R}^{N \\times 4}$\n$[x, y, z, I_{\\mathrm{raw}}]$\n(Velodyne HDL-64E)',
        fc='#FFFFFF', ec=PALETTE['slate'], header_fc='#E2E8F0', title_color=PALETTE['ink'],
        title_fs=8.6, body_fs=7.6,
    )

    # --- Top Row Blocks (strictly aligned with bottom grid) ---
    visio_box(
        ax, 2.55, 3.45, 4.15, 1.60,
        'Standard Geometric Encoder',
        'Pillar path (PointPillars): PFN $\\rightarrow \\mathbf{h}_{\\mathrm{base}} \\in \\mathbb{R}^{64}$\n'
        'Voxel path (SECOND / CenterPoint): MeanVFE $[\\bar{x}, \\bar{y}, \\bar{z}, \\bar{I}]$',
        fc='#FFFFFF', ec=PALETTE['blue'], header_fc=PALETTE['blue_pill'], title_color=PALETTE['blue'],
        title_fs=8.8, body_fs=7.7,
    )
    visio_box(
        ax, 7.15, 3.45, 4.25, 1.60,
        'Zero-Initialized FiLM Residual Modulation',
        'Pillar: $\\mathbf{h} = \\mathbf{h}_{\\mathrm{base}} \\odot (1 + \\tanh \\gamma) + \\beta$\n'
        'Voxel v2: $\\tilde{I} = \\bar{I}(1 + 0.5\\tanh\\gamma_I) + 0.25\\tanh\\beta_I$\n'
        'Compact residual: $\\mathbf{e} = 0.5\\tanh(\\tilde{\\mathbf{e}}) \\in \\mathbb{R}^2$',
        fc='#FFFFFF', ec=PALETTE['teal'], header_fc=PALETTE['teal_pill'], title_color=PALETTE['teal'],
        title_fs=8.8, body_fs=7.5,
    )

    # --- Bottom Row Blocks (4 equal-width Visio blocks, exact same y=0.76, h=1.78, w=2.02, gap=0.25) ---
    bw, bh, by, gap = 2.02, 1.76, 0.76, 0.25
    bx = [2.55 + i * (bw + gap) for i in range(4)]

    visio_box(
        ax, bx[0], by, bw, bh,
        '1. Range Observables',
        '$64 \\times 1024$ GPU Proj.\n(2.01 ms on A6000)\nEq. (4) Discontinuity Mask\nOutputs: $c_i, v_i, \\Delta\\rho_i$',
        fc='#FFFFFF', ec=PALETTE['teal'], header_fc=PALETTE['teal_pill'], title_color=PALETTE['teal'],
        title_fs=8.2, body_fs=7.3,
    )
    visio_box(
        ax, bx[1], by, bw, bh,
        '2. Mixture Calibration',
        'Learnable $\\alpha_\\phi, \\kappa_\\phi$\nZero-Init AGC $\\Delta\\psi_{\\mathrm{agc}}$\nRetro Gate $\\pi_{\\mathrm{retro}}$ (Eq. 2)\nEqs. (5)–(7) $\\rightarrow \\hat{\\rho}_{\\phi,i}$',
        fc='#FFFFFF', ec=PALETTE['teal'], header_fc=PALETTE['teal_pill'], title_color=PALETTE['teal'],
        title_fs=8.2, body_fs=7.3,
    )
    visio_box(
        ax, bx[2], by, bw, bh,
        '3. Uncertainty Gate',
        'Eq. (8) Monotonic $g_{\\mathrm{mono}}(R)$\nSoftplus (v2) / ReLU (v1)\nEq. (3) Variance Proxies\nEq. (9) $\\mathbf{g}_i = \\mathbf{g}_{\\mathrm{mono}} \\odot \\mathbf{g}_{\\mathrm{unc}}$',
        fc='#FFFFFF', ec=PALETTE['ochre'], header_fc=PALETTE['ochre_bg'], title_color=PALETTE['ochre'],
        title_fs=8.2, body_fs=7.3,
    )
    visio_box(
        ax, bx[3], by, bw, bh,
        '4. Dual-Stat FiLM Head',
        'Gated $\\tilde{\\mathbf{f}}_{\\mathrm{phys},i} = \\mathbf{f}_{\\mathrm{phys},i} \\odot \\mathbf{g}_i$\nPool: [Mean, Max] $\\rightarrow \\mathbb{R}^8$\nZero-Init MLP ($\\mathbf{W}=0, \\mathbf{b}=0$)\nOutputs: $\\gamma, \\beta, \\tilde{\\mathbf{e}}$',
        fc='#FFFFFF', ec=PALETTE['indigo'], header_fc=PALETTE['indigo_bg'], title_color=PALETTE['indigo'],
        title_fs=7.7, body_fs=7.3,
    )

    # --- Right Output Node ---
    visio_box(
        ax, 12.15, 2.18, 2.22, 1.55,
        '3D Detectors & Heads',
        'PointPillars (2D Pillar)\nSECOND (Sparse 3D)\nCenterPoint (Anchor-Free)',
        fc='#FFFFFF', ec=PALETTE['slate'], header_fc='#E2E8F0', title_color=PALETTE['ink'],
        title_fs=8.2, body_fs=7.6,
    )

    # --- Crisp 90-Degree Orthogonal Visio Connectors ---
    # Split bus from Input (x=1.80 -> trunk x=2.08 -> top y=4.25 & bottom y=1.64)
    visio_ortho_arrow(ax, [(1.80, 2.95), (2.08, 2.95), (2.08, 4.25), (2.55, 4.25)], color=PALETTE['blue'])
    visio_ortho_arrow(ax, [(1.80, 2.95), (2.08, 2.95), (2.08, 1.64), (bx[0], 1.64)], color=PALETTE['teal'])

    # Top horizontal connector
    visio_ortho_arrow(ax, [(6.70, 4.25), (7.15, 4.25)], color=PALETTE['blue'])

    # Bottom horizontal chain
    visio_ortho_arrow(ax, [(bx[0] + bw, 1.64), (bx[1], 1.64)], color=PALETTE['teal'])
    visio_ortho_arrow(ax, [(bx[1] + bw, 1.64), (bx[2], 1.64)], color=PALETTE['teal'])
    visio_ortho_arrow(ax, [(bx[2] + bw, 1.64), (bx[3], 1.64)], color=PALETTE['ochre'])

    # Vertical FiLM conditioning arrow straight up into Top-Right Modulation block
    mid_x3 = bx[3] + bw / 2
    visio_ortho_arrow(
        ax, [(mid_x3, by + bh), (mid_x3, 3.45)],
        color=PALETTE['indigo'], label='$\\gamma, \\beta, \\tilde{\\mathbf{e}}$',
        lx=mid_x3 + 0.42, ly=2.99,
    )

    # Top-Right Modulation -> Right Detector Output (90-degree elbow)
    visio_ortho_arrow(
        ax, [(11.40, 4.25), (11.82, 4.25), (11.82, 2.95), (12.15, 2.95)],
        color=PALETTE['teal'], label='$\\mathbf{h}_{\\mathrm{final}}$',
        lx=11.82, ly=4.50,
    )

    save_all_formats(fig, out_dir, 'fig2_purm_architecture')


# ---------------------------------------------------------------------------
# Fig. 3: Precision-Recall & F1 Threshold Sweep (Unified Visio/Journal Style)
# ---------------------------------------------------------------------------
def plot_authentic_pr_and_f1(eval_data: dict, diag_key: str, out_dir: Path):
    style_map = [
        ('baseline',         'Raw Baseline',               PALETTE['slate'], '-.', 'o'),
        ('direct_pir',       'Direct PIR (Eq. 4)',         PALETTE['red'],   '--', 's'),
        ('intensity_hist',   'Intensity-Hist (Sensors\'24)', PALETTE['ochre'], ':',  '^'),
        ('gated_film',       'Gated-FiLM v1 (Ours)',       PALETTE['blue'],  '-',  'D'),
        ('purm_pointpillar', 'PURM-Pillar (Ours)',         PALETTE['teal'],  '-',  '*'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), dpi=300)
    plt.subplots_adjust(wspace=0.25)

    for key, label, color, ls, marker in style_map:
        if key not in eval_data:
            continue
        d = eval_data[key][diag_key]
        rec = np.array(d['pr_curve']['recall_pct'])
        prec = np.array(d['pr_curve']['precision_pct'])
        ap = d['rotated_bev_ap_r40']
        is_hero = key in {'gated_film', 'purm_pointpillar'}

        ax1.plot(rec, prec, color=color, linestyle=ls, linewidth=2.1 if is_hero else 1.5,
                 label=f'{label} (AP {ap:.2f}%)', zorder=4 if is_hero else 3)
        ax1.scatter([d['recall']], [d['precision']], color=color, marker=marker,
                    s=95 if marker == '*' else 52, edgecolor='white', linewidth=0.9, zorder=6)

        th = np.array(d['threshold_sweep']['thresholds'])
        f1 = np.array(d['threshold_sweep']['f1_pct'])
        peak_f1 = float(np.max(f1))
        ax2.plot(th, f1, color=color, linestyle=ls, linewidth=2.1 if is_hero else 1.5,
                 label=f'{label} (Peak {peak_f1:.2f}%)', zorder=4 if is_hero else 3)

    add_panel_label(ax1, 'a', dx=-0.12, dy=1.03)
    ax1.set_title('Precision–Recall Curves (Rotated BEV, IoU = 0.70)', fontweight='bold', pad=8)
    ax1.set_xlabel('Recall (%)')
    ax1.set_ylabel('Precision (%)')
    ax1.set_xlim(0, 70)
    ax1.set_ylim(25, 103)
    ax1.grid(True, color=PALETTE['grid'], linewidth=0.6)
    ax1.legend(loc='lower left', fontsize=7.6)

    add_panel_label(ax2, 'b', dx=-0.12, dy=1.03)
    ax2.axvline(0.40, color='#64748B', linestyle=':', linewidth=1.2, label='Operating threshold (0.40)')
    ax2.set_title('F1-Score Across Confidence Thresholds', fontweight='bold', pad=8)
    ax2.set_xlabel('Confidence Score Threshold')
    ax2.set_ylabel('F1-Score (%)')
    ax2.set_xlim(0.10, 0.90)
    ax2.set_ylim(15, 70)
    ax2.grid(True, color=PALETTE['grid'], linewidth=0.6)
    ax2.legend(loc='lower left', fontsize=7.6)

    save_all_formats(fig, out_dir, 'fig3_pr_frontier_comparison')


# ---------------------------------------------------------------------------
# Fig. 4: Distance-Stratified Recall & False Positive Suppression
# ---------------------------------------------------------------------------
def plot_distance_and_fp(eval_data: dict, diag_key: str, out_dir: Path):
    order = [
        ('baseline',         'Raw\nBaseline',      'Raw Baseline'),
        ('direct_pir',       'Direct\nPIR',        'Direct PIR'),
        ('bounded_pir',      'Bounded\nPIR',       'Bounded PIR'),
        ('fusion6',          'Early\nFusion-6',    'Early Fusion-6'),
        ('se_fusion',        'SE-\nFusion',        'SE-Fusion'),
        ('intensity_hist',   'Intensity-\nHist',   'Intensity-Hist'),
        ('gated_film',       'Gated-\nFiLM v1',    'Gated-FiLM v1'),
        ('purm_pointpillar', 'PURM-\nPillar',      'PURM-Pillar'),
    ]
    present = [(k, xl, yl) for k, xl, yl in order if k in eval_data]
    if not present:
        return

    x_labels = [xl for _, xl, _ in present]
    y_labels = [yl for _, _, yl in present]
    near_r = [eval_data[k][diag_key]['near_recall_0_20m'] for k, _, _ in present]
    far_r = [eval_data[k][diag_key]['far_recall_gt_40m'] for k, _, _ in present]
    all_r = [eval_data[k][diag_key]['recall'] for k, _, _ in present]
    fps = [eval_data[k][diag_key]['fp'] for k, _, _ in present]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=300, gridspec_kw={'width_ratios': [1.22, 1.0]})
    plt.subplots_adjust(wspace=0.30)

    x = np.arange(len(present))
    w = 0.25
    b1 = ax1.bar(x - w, near_r, w, label='Near (0–20 m)', color=PALETTE['blue'], alpha=0.88, edgecolor='white', lw=0.5)
    b2 = ax1.bar(x,     far_r,  w, label='Far (>40 m)',   color=PALETTE['ochre'], alpha=0.88, edgecolor='white', lw=0.5)
    b3 = ax1.bar(x + w, all_r,  w, label='Overall (0–70 m)', color=PALETTE['teal'], alpha=0.88, edgecolor='white', lw=0.5)

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.3, f'{h:.1f}',
                     ha='center', va='bottom', fontsize=6.6, color=PALETTE['ink'], rotation=90)

    add_panel_label(ax1, 'a', dx=-0.10, dy=1.08)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=7.5)
    ax1.set_ylabel('Rotated-BEV Recall at IoU = 0.70 (%)')
    ax1.set_title('Distance-Stratified Vehicle Recall', fontweight='bold', pad=24)
    ax1.set_ylim(0, 106)
    ax1.grid(axis='y', color=PALETTE['grid'], linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.11), ncol=3, fontsize=7.8)

    y = np.arange(len(present))
    bar_colors = [
        PALETTE['teal'] if k == 'purm_pointpillar'
        else (PALETTE['blue'] if k == 'gated_film'
              else (PALETTE['red'] if k in {'direct_pir', 'bounded_pir'}
                    else (PALETTE['ochre'] if k in {'se_fusion', 'intensity_hist'} else PALETTE['slate'])))
        for k, _, _ in present
    ]
    ax2.barh(y, fps, height=0.58, color=bar_colors, alpha=0.88, edgecolor='white', lw=0.5)
    for yi, fp_val in zip(y, fps):
        ax2.text(fp_val + 8, yi, str(fp_val), va='center', ha='left', fontsize=8.0, fontweight='bold', color=PALETTE['ink'])

    add_panel_label(ax2, 'b', dx=-0.22, dy=1.08)
    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlabel('Total False Positives (score $\\geq 0.40$)')
    ax2.set_title('False-Positive Suppression (Seed 42)', fontweight='bold', pad=24)
    ax2.set_xlim(0, max(fps) * 1.16)
    ax2.grid(axis='x', color=PALETTE['grid'], linewidth=0.6)
    ax2.set_axisbelow(True)

    save_all_formats(fig, out_dir, 'fig4_distance_and_fp_tradeoff')


# ---------------------------------------------------------------------------
# Fig. 5 (Gate Curves): 3-Panel Equal-Width Monotonic Gate Curves
# ---------------------------------------------------------------------------
def plot_gate_curve_comparison(eval_data: dict, out_dir: Path):
    has_gf = 'gated_film' in eval_data and 'learned_gate_curve' in eval_data['gated_film']
    has_purm = 'purm_pointpillar' in eval_data and 'learned_gate_curve' in eval_data['purm_pointpillar']
    has_sec = (
        'second_purm' in eval_data and 'learned_gate_curve' in eval_data['second_purm']
        and 'second_purm_v2' in eval_data and 'learned_gate_curve' in eval_data['second_purm_v2']
    )
    if not (has_gf or has_purm or has_sec):
        return

    n_cols = int(has_gf) + int(has_purm) + int(has_sec)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.1 * n_cols, 3.65), dpi=300, sharey=True)
    if n_cols == 1:
        axes = [axes]
    plt.subplots_adjust(wspace=0.14)
    ax_idx = 0

    def style_gate_ax(ax, letter, title, show_ylabel):
        ax.axvspan(0, 20, color='#CCFBF1', alpha=0.30, zorder=0)
        ax.axvspan(40, 70, color='#FEE2E2', alpha=0.28, zorder=0)
        ax.axvline(30.0, color='#64748B', linestyle='--', linewidth=1.0, zorder=1)
        ax.set_xlim(0, 70)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel('Euclidean Distance $R$ (m)')
        if show_ylabel:
            ax.set_ylabel('Gate Activation $g(R)$')
        ax.set_title(title, fontweight='bold', pad=8, fontsize=9.2)
        ax.grid(True, color=PALETTE['grid'], linewidth=0.6)
        add_panel_label(ax, letter, dx=-0.09 if show_ylabel else -0.05, dy=1.03)

    if has_gf:
        ax = axes[ax_idx]
        gc = eval_data['gated_film']['learned_gate_curve']
        d = np.array(gc['distances_m'])
        style_gate_ax(ax, 'a', 'Gated-FiLM v1 (PointPillars)', show_ylabel=(ax_idx == 0))
        ax.plot(d, gc['gate_rho'], color=PALETTE['blue'], lw=2.1, label='$g_{\\rho}(R)$ (Reflectance)')
        ax.plot(d, gc['gate_delta_rho'], color=PALETTE['ochre'], lw=2.0, ls='-.', label='$g_{\\Delta\\rho}(R)$ (Contrast)')
        ax.text(31.5, 0.56, '$R_{\\mathrm{ref}} = 30$ m', fontsize=7.6, color='#475569')
        ax.legend(loc='lower left', fontsize=7.6)
        ax_idx += 1

    if has_purm:
        ax = axes[ax_idx]
        gc = eval_data['purm_pointpillar']['learned_gate_curve']
        d = np.array(gc['distances_m'])
        ch = np.array(gc['all_channels'])
        style_gate_ax(ax, 'b', 'PURM-Pillar (4-Ch Monotonic)', show_ylabel=(ax_idx == 0))
        specs = [
            ('$g_{\\rho}$ (Calibrated $\\hat{\\rho}$)', PALETTE['blue'], '-'),
            ('$g_{\\Delta\\rho}$ (Range Contrast)', PALETTE['teal'], '--'),
            ('$g_{\\delta\\rho}$ (Intra-Pillar)', PALETTE['ochre'], '-.'),
            ('$g_{\\pi}$ (Retro-Refl. $\\pi_{\\mathrm{retro}}$)', PALETTE['red'], '-'),
        ]
        for c_i, (lbl, col, ls) in enumerate(specs):
            if c_i < ch.shape[1]:
                ax.plot(d, ch[:, c_i], color=col, ls=ls, lw=2.3 if c_i == 3 else 1.7, label=lbl)
        ax.legend(loc='lower left', fontsize=7.5)
        ax_idx += 1

    if has_sec:
        ax = axes[ax_idx]
        gc1 = eval_data['second_purm']['learned_gate_curve']
        gc2 = eval_data['second_purm_v2']['learned_gate_curve']
        d = np.array(gc2['distances_m'])
        ch1 = np.array(gc1['all_channels'])
        ch2 = np.array(gc2['all_channels'])
        style_gate_ax(ax, 'c', 'SECOND: v1 ReLU vs. v2 Softplus', show_ylabel=(ax_idx == 0))
        ax.plot(d, ch1[:, 0], color='#64748B', ls=':', lw=1.8, label='v1 ReLU $g_{\\rho}$ (stalled)')
        ax.plot(d, ch1[:, 3], color='#94A3B8', ls='--', lw=1.8, label='v1 ReLU $g_{\\pi}$ (stalled)')
        ax.plot(d, ch2[:, 2], color=PALETTE['ochre'], ls='-.', lw=2.0, label='v2 Softplus $g_{\\delta\\rho}$ (active)')
        ax.plot(d, ch2[:, 3], color=PALETTE['teal'], ls='-', lw=2.3, label='v2 Softplus $g_{\\pi}$ (active)')
        ax.legend(loc='lower left', fontsize=7.5)

    save_all_formats(fig, out_dir, 'fig_monotonic_gate_curve')


# ---------------------------------------------------------------------------
# Fig. 5/6 (Robustness): 2-Panel Zero-Retraining Radiometric Corruption Chart
# ---------------------------------------------------------------------------
def plot_robustness_suite(robust_dir: Path, out_dir: Path):
    if not robust_dir or not robust_dir.exists():
        return
    data = {}
    for p in sorted(robust_dir.glob('*.json')):
        obj = json.loads(p.read_text())
        data[obj['variant']] = obj
    if not data:
        return

    conds = ['clean', 'fog_mild', 'fog_heavy', 'agc_gamma_dark', 'agc_gamma_bright', 'shot_noise', 'dark_albedo']
    cond_labels = ['Clean', 'Fog\nMild', 'Fog\nHeavy', 'AGC\nDark', 'AGC\nBright', 'Shot\nNoise', 'Dark\nAlbedo']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), dpi=300)
    plt.subplots_adjust(wspace=0.22)
    x = np.arange(len(conds))

    pp_series = [
        ('baseline',                'Raw Baseline',               PALETTE['slate'],  '-.', 'o'),
        ('intensity_hist',          'Intensity-Hist (Sensors\'24)', PALETTE['ochre'],  ':',  '^'),
        ('se_fusion',               'SE-Fusion (CVPR\'18)',       PALETTE['indigo'], '--', 's'),
        ('gated_film',              'Gated-FiLM v1 (Ours)',       PALETTE['blue'],   '-',  'D'),
        ('purm_pointpillar',        'PURM-Pillar (Ours)',         PALETTE['teal'],   '-',  '*'),
        ('purm_pointpillar_radaug', 'PURM-Pillar + RadAug',       PALETTE['red'],    '-',  'P'),
    ]
    for key, lbl, col, ls, mk in pp_series:
        if key not in data:
            continue
        vals = [data[key]['corruptions'][c]['car_3d_mod_r40'] for c in conds]
        is_hero = key in {'gated_film', 'purm_pointpillar', 'purm_pointpillar_radaug'}
        ax1.plot(x, vals, color=col, ls=ls, marker=mk,
                 markersize=7.0 if mk in {'*', 'P'} else 5.2,
                 markeredgecolor='white', markeredgewidth=0.6,
                 lw=2.1 if is_hero else 1.5, label=lbl)

    add_panel_label(ax1, 'a', dx=-0.11, dy=1.03)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_labels, fontsize=8.0)
    ax1.set_ylabel('Car 3D Moderate AP@0.70 (R40, %)')
    ax1.set_title('PointPillars Under Radiometric Shifts', fontweight='bold', pad=8)
    ax1.set_ylim(25, 62)
    ax1.grid(True, color=PALETTE['grid'], linewidth=0.6)
    ax1.legend(loc='lower left', fontsize=7.4)

    sec_series = [
        ('second_baseline',      'SECOND Baseline (MeanVFE)',       PALETTE['slate'],  '--', 'o'),
        ('second_purm_v2',       'SECOND + PURM-Voxel v2 (Ours)',   PALETTE['teal'],   '-',  '*'),
        ('centerpoint_baseline', 'CenterPoint Baseline (FP32)',     PALETTE['indigo'], '--', 's'),
        ('centerpoint_purm',     'CenterPoint + PURM-Voxel v2',     PALETTE['blue'],   '-',  'D'),
    ]
    all_sec = []
    for key, lbl, col, ls, mk in sec_series:
        if key not in data:
            continue
        vals = [data[key]['corruptions'][c]['car_3d_mod_r40'] for c in conds]
        if max(vals) <= 0.1:
            continue
        all_sec.extend(vals)
        is_hero = key in {'second_purm_v2', 'centerpoint_purm'}
        ax2.plot(x, vals, color=col, ls=ls, marker=mk,
                 markersize=7.6 if mk == '*' else 5.5,
                 markeredgecolor='white', markeredgewidth=0.6,
                 lw=2.2 if is_hero else 1.6, label=lbl)

    add_panel_label(ax2, 'b', dx=-0.11, dy=1.03)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cond_labels, fontsize=8.0)
    ax2.set_ylabel('Car 3D Moderate AP@0.70 (R40, %)')
    ax2.set_title('Sparse 3D Backbones (SECOND & CenterPoint)', fontweight='bold', pad=8)
    if all_sec:
        ax2.set_ylim(48.5, max(all_sec) + 2.5)
    ax2.grid(True, color=PALETTE['grid'], linewidth=0.6)
    ax2.legend(loc='lower left', fontsize=7.6)

    save_all_formats(fig, out_dir, 'fig5_radiometric_robustness')


def main():
    parser = argparse.ArgumentParser(description='Generate Visio-compatible journal figures.')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--eval-dir', type=str, default='')
    parser.add_argument('--robust-dir', type=str, default='')
    parser.add_argument('--iou', type=str, default='07', choices=['07', '05'])
    parser.add_argument('--arch-only', action='store_true')
    args = parser.parse_args()

    apply_journal_style()
    out_dir = Path(args.out_dir)
    plot_purm_architecture_vector(out_dir)

    if args.arch_only or not args.eval_dir:
        return

    eval_dir = Path(args.eval_dir)
    eval_data = {}
    for p in sorted(eval_dir.glob('*.json')):
        obj = json.loads(p.read_text())
        if 'variant' in obj:
            eval_data[obj['variant']] = obj

    diag_key = f'car_rotated_bev_iou{args.iou}'
    plot_authentic_pr_and_f1(eval_data, diag_key, out_dir)
    plot_distance_and_fp(eval_data, diag_key, out_dir)
    plot_gate_curve_comparison(eval_data, out_dir)
    if args.robust_dir:
        plot_robustness_suite(Path(args.robust_dir), out_dir)


if __name__ == '__main__':
    main()
