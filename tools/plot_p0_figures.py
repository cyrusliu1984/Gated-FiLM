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
# Fig. 1 (Main Architecture): Intuitive Visual Visio-Style PURM Diagram
# ---------------------------------------------------------------------------
def _draw_mini_lidar_scan(ax, x0, y0, w, h):
    """Mini icon: LiDAR sensor rays hitting a near car (dense) and far clutter (sparse)."""
    from matplotlib.patches import Circle, Rectangle, Polygon
    # Panel frame
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.06',
        facecolor='#F8FAFC', edgecolor='#CBD5E1', linewidth=0.75, zorder=4,
    ))
    # Sensor dot on left
    sx, sy = x0 + 0.16 * w, y0 + 0.50 * h
    ax.add_patch(Circle((sx, sy), 0.055 * h, facecolor=PALETTE['blue'], edgecolor='white', lw=0.6, zorder=7))
    # Faint laser fan rays
    for dy_frac in [-0.34, -0.17, 0.0, 0.17, 0.34]:
        ax.plot([sx, x0 + 0.88 * w], [sy, sy + dy_frac * h],
                color='#CBD5E1', lw=0.55, ls='--', zorder=5)
    # Near car outline (clean teal box + dense points)
    cx, cy, cw, ch = x0 + 0.38 * w, y0 + 0.30 * h, 0.25 * w, 0.36 * h
    ax.add_patch(FancyBboxPatch(
        (cx, cy), cw, ch, boxstyle='round,pad=0.0,rounding_size=0.03',
        facecolor='#CCFBF1', edgecolor=PALETTE['teal'], lw=0.9, zorder=6,
    ))
    pts_near_x = [cx + 0.03 * w, cx + 0.08 * w, cx + 0.14 * w, cx + 0.20 * w, cx + 0.05 * w, cx + 0.16 * w]
    pts_near_y = [cy + 0.08 * h, cy + 0.28 * h, cy + 0.10 * h, cy + 0.26 * h, cy + 0.20 * h, cy + 0.18 * h]
    ax.scatter(pts_near_x, pts_near_y, s=9, color=PALETTE['teal'], zorder=7)
    # Far noisy clutter specks
    pts_far_x = [x0 + 0.76 * w, x0 + 0.82 * w, x0 + 0.86 * w, x0 + 0.79 * w]
    pts_far_y = [y0 + 0.24 * h, y0 + 0.72 * h, y0 + 0.44 * h, y0 + 0.62 * h]
    ax.scatter(pts_far_x, pts_far_y, s=7, color=PALETTE['ochre'], alpha=0.85, zorder=7)
    ax.text(cx + cw / 2, y0 + 0.12 * h, 'Near target', ha='center', va='center',
            fontsize=6.5, color=PALETTE['teal'], fontweight='bold', zorder=7)
    ax.text(x0 + 0.82 * w, y0 + 0.85 * h, 'Far noise', ha='center', va='center',
            fontsize=6.3, color=PALETTE['ochre'], zorder=7)


def _draw_mini_pillar_voxel(ax, x0, y0, w, h):
    """Mini icon: 2D Pillar columns (left) + 3D Sparse Voxels (right)."""
    from matplotlib.patches import Rectangle, Polygon
    # Left sub-card: 2D Pillars
    lw_box = w * 0.46
    ax.add_patch(FancyBboxPatch(
        (x0, y0), lw_box, h, boxstyle='round,pad=0.0,rounding_size=0.06',
        facecolor='#F8FBFF', edgecolor='#B8D3EE', lw=0.8, zorder=4,
    ))
    # Draw 3 vertical pillar bars
    bar_hs = [0.46, 0.64, 0.52]
    for i, bh in enumerate(bar_hs):
        bx = x0 + lw_box * (0.14 + i * 0.26)
        bw_i = lw_box * 0.18
        by_i = y0 + h * 0.28
        ax.add_patch(Rectangle((bx, by_i), bw_i, h * bh * 0.88,
                               facecolor='#93C5FD', edgecolor=PALETTE['blue'], lw=0.8, zorder=5))
    ax.text(x0 + lw_box / 2, y0 + h * 0.13, '2D Pillars (PointPillars)',
            ha='center', va='center', fontsize=7.0, fontweight='bold', color=PALETTE['blue'], zorder=6)

    # Right sub-card: 3D Sparse Voxels
    rx0 = x0 + w * 0.54
    ax.add_patch(FancyBboxPatch(
        (rx0, y0), lw_box, h, boxstyle='round,pad=0.0,rounding_size=0.06',
        facecolor='#F8FBFF', edgecolor='#B8D3EE', lw=0.8, zorder=4,
    ))
    # Draw small 3x3 sparse voxel grid with filled active cells
    grid_x0 = rx0 + lw_box * 0.24
    grid_y0 = y0 + h * 0.30
    cw = lw_box * 0.17
    ch = h * 0.18
    active = {(0, 0), (1, 0), (1, 1), (2, 1), (1, 2)}
    for gx in range(3):
        for gy in range(3):
            fc = '#60A5FA' if (gx, gy) in active else '#EFF6FF'
            ec = PALETTE['blue'] if (gx, gy) in active else '#BFDBFE'
            ax.add_patch(Rectangle((grid_x0 + gx * cw, grid_y0 + gy * ch), cw, ch,
                                   facecolor=fc, edgecolor=ec, lw=0.7, zorder=5))
    ax.text(rx0 + lw_box / 2, y0 + h * 0.13, '3D Voxels (SECOND / CP)',
            ha='center', va='center', fontsize=7.0, fontweight='bold', color=PALETTE['blue'], zorder=6)


def _draw_mini_film_knob(ax, x0, y0, w, h):
    """Mini visual: Identity bypass + Multiply (Scale) + Add (Shift) FiLM residual node."""
    from matplotlib.patches import Circle
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.06',
        facecolor='#F5FDFB', edgecolor='#99D5CE', lw=0.8, zorder=4,
    ))
    ym = y0 + h * 0.62
    # Main horizontal flow line
    x_in = x0 + 0.06 * w
    x_mul = x0 + 0.34 * w
    x_add = x0 + 0.62 * w
    x_out = x0 + 0.94 * w
    ax.plot([x_in, x_mul - 0.055 * w], [ym, ym], color=PALETTE['blue'], lw=1.4, zorder=5)
    ax.plot([x_mul + 0.055 * w, x_add - 0.055 * w], [ym, ym], color=PALETTE['teal'], lw=1.4, zorder=5)
    visio_ortho_arrow(ax, [(x_add + 0.055 * w, ym), (x_out, ym)], color=PALETTE['teal'], lw=1.4)

    # Circle nodes for Multiply and Add
    r_c = 0.14 * h
    for cx, sym, col in [(x_mul, '×', PALETTE['indigo']), (x_add, '+', PALETTE['indigo'])]:
        ax.add_patch(Circle((cx, ym), r_c, facecolor='white', edgecolor=col, lw=1.25, zorder=6))
        ax.text(cx, ym, sym, ha='center', va='center', fontsize=9.5, fontweight='bold', color=col, zorder=7)
        # Clear upward input arrow from Scale/Shift label into circle
        visio_ortho_arrow(ax, [(cx, y0 + h * 0.24), (cx, ym - r_c - 0.01)], color=col, lw=1.1)

    ax.text(x_mul, y0 + h * 0.12, 'Scale', ha='center', va='center', fontsize=7.0, color=PALETTE['indigo'], fontweight='bold', zorder=6)
    ax.text(x_add, y0 + h * 0.12, 'Shift', ha='center', va='center', fontsize=7.0, color=PALETTE['indigo'], fontweight='bold', zorder=6)
    ax.text(x_in + 0.10 * w, ym + 0.22 * h, 'Geometry', ha='center', va='center', fontsize=7.0, color=PALETTE['blue'], fontweight='bold', zorder=6)
    ax.text(x_out - 0.12 * w, ym + 0.22 * h, 'Tuned', ha='center', va='center', fontsize=7.0, color=PALETTE['teal'], fontweight='bold', zorder=6)


def _draw_mini_range_mask(ax, x0, y0, w, h):
    """Mini icon for Step 1: 2D range grid with clean green target interior and red masked silhouette edge."""
    from matplotlib.patches import Rectangle
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.05',
        facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.7, zorder=4,
    ))
    nx, ny = 8, 4
    gx0, gy0 = x0 + 0.08 * w, y0 + 0.15 * h
    cw, ch = (0.84 * w) / nx, (0.70 * h) / ny
    for i in range(nx):
        for j in range(ny):
            if 2 <= i <= 5 and 1 <= j <= 2:
                fc, ec = '#99F6E4', PALETTE['teal']   # clean surface
            elif (i in (1, 6) and 1 <= j <= 2) or (2 <= i <= 5 and j in (0, 3)):
                fc, ec = '#FECACA', PALETTE['red']    # depth-jump edge masked
            else:
                fc, ec = '#F1F5F9', '#CBD5E1'         # background
            ax.add_patch(Rectangle((gx0 + i * cw, gy0 + j * ch), cw * 0.92, ch * 0.90,
                                   facecolor=fc, edgecolor=ec, lw=0.6, zorder=5))


def _draw_mini_reflection_mix(ax, x0, y0, w, h):
    """Mini icon for Step 2: Diffuse matte body vs Retro-reflective plate split."""
    from matplotlib.patches import Wedge, Rectangle
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.05',
        facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.7, zorder=4,
    ))
    # Left half: Matte diffuse scattering (semi-circle dome)
    lx, ly = x0 + 0.26 * w, y0 + 0.24 * h
    ax.plot([lx - 0.16 * w, lx + 0.16 * w], [ly, ly], color=PALETTE['slate'], lw=1.4, zorder=5)
    ax.add_patch(Wedge((lx, ly), 0.34 * h, 0, 180, facecolor='#CCFBF1', edgecolor=PALETTE['teal'], lw=0.9, zorder=5))
    ax.text(lx, y0 + 0.80 * h, 'Diffuse', ha='center', va='center', fontsize=6.7, fontweight='bold', color=PALETTE['teal'], zorder=6)

    # Divider "+"
    ax.text(x0 + 0.50 * w, y0 + 0.48 * h, '+', ha='center', va='center', fontsize=8.5, fontweight='bold', color=PALETTE['subink'], zorder=6)

    # Right half: Retro-reflective sharp return beam (clean parallel in/out rays)
    rx, ry = x0 + 0.75 * w, y0 + 0.22 * h
    ax.plot([rx - 0.14 * w, rx + 0.14 * w], [ry, ry], color=PALETTE['ochre'], lw=2.0, zorder=5)
    visio_ortho_arrow(ax, [(rx - 0.13 * w, ry + 0.44 * h), (rx - 0.02 * w, ry + 0.05 * h)], color=PALETTE['ochre'], lw=1.1)
    visio_ortho_arrow(ax, [(rx + 0.04 * w, ry + 0.05 * h), (rx - 0.06 * w, ry + 0.46 * h)], color=PALETTE['red'], lw=1.25)
    ax.text(rx, y0 + 0.82 * h, 'Retro', ha='center', va='center', fontsize=6.8, fontweight='bold', color=PALETTE['red'], zorder=6)


def _draw_mini_gate_curve(ax, x0, y0, w, h):
    """Mini icon for Step 3: Monotonically decreasing distance trust curve (Near=1 -> Far=0)."""
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.05',
        facecolor='#FFFDF7', edgecolor='#E8C99B', lw=0.7, zorder=4,
    ))
    px0, py0 = x0 + 0.10 * w, y0 + 0.16 * h
    pw, ph = 0.80 * w, 0.66 * h
    # Axes
    ax.plot([px0, px0, px0 + pw], [py0 + ph, py0, py0], color=PALETTE['slate'], lw=0.8, zorder=5)
    # Smooth downward sigmoid curve
    t = np.linspace(0, 1, 50)
    g = 1.0 / (1.0 + np.exp(8.0 * (t - 0.48)))
    xs = px0 + t * pw
    ys = py0 + 0.05 * ph + 0.82 * ph * g
    ax.fill_between(xs, py0, ys, color='#FDE68A', alpha=0.45, zorder=5)
    ax.plot(xs, ys, color=PALETTE['ochre'], lw=1.6, zorder=6)
    ax.text(px0 + 0.25 * pw, py0 + 0.42 * ph, 'Near: 1', ha='center', va='center',
            fontsize=6.5, fontweight='bold', color=PALETTE['teal'], zorder=7)
    ax.text(px0 + 0.78 * pw, py0 + 0.42 * ph, 'Far: 0', ha='center', va='center',
            fontsize=6.5, fontweight='bold', color=PALETTE['ochre'], zorder=7)


def _draw_mini_pool_zero(ax, x0, y0, w, h):
    """Mini icon for Step 4: Mean + Max pooling feeding a Zero-Initialized MLP."""
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.05',
        facecolor='#FAF8FF', edgecolor='#C9BBE6', lw=0.7, zorder=4,
    ))
    # Two stacked pills on left: Mean & Max
    bw_p, bh_p = 0.34 * w, 0.30 * h
    ax.add_patch(FancyBboxPatch((x0 + 0.06 * w, y0 + 0.56 * h), bw_p, bh_p,
                                boxstyle='round,pad=0.0,rounding_size=0.04',
                                facecolor='#EDE9FE', edgecolor=PALETTE['indigo'], lw=0.8, zorder=5))
    ax.text(x0 + 0.23 * w, y0 + 0.71 * h, 'Mean', ha='center', va='center',
            fontsize=6.7, fontweight='bold', color=PALETTE['indigo'], zorder=6)

    ax.add_patch(FancyBboxPatch((x0 + 0.06 * w, y0 + 0.14 * h), bw_p, bh_p,
                                boxstyle='round,pad=0.0,rounding_size=0.04',
                                facecolor='#EDE9FE', edgecolor=PALETTE['indigo'], lw=0.8, zorder=5))
    ax.text(x0 + 0.23 * w, y0 + 0.29 * h, 'Max', ha='center', va='center',
            fontsize=6.7, fontweight='bold', color=PALETTE['indigo'], zorder=6)

    # Right pill: Zero-Init MLP
    ax.add_patch(FancyBboxPatch((x0 + 0.54 * w, y0 + 0.22 * h), 0.40 * w, 0.56 * h,
                                boxstyle='round,pad=0.0,rounding_size=0.05',
                                facecolor=PALETTE['indigo'], edgecolor=PALETTE['indigo'], lw=0.8, zorder=5))
    ax.text(x0 + 0.74 * w, y0 + 0.50 * h, 'Zero-Init\nMLP', ha='center', va='center',
            fontsize=6.7, fontweight='bold', color='white', linespacing=1.15, zorder=6)

    # Connecting arrows
    visio_ortho_arrow(ax, [(x0 + 0.40 * w, y0 + 0.71 * h), (x0 + 0.54 * w, y0 + 0.58 * h)], color=PALETTE['indigo'], lw=1.0)
    visio_ortho_arrow(ax, [(x0 + 0.40 * w, y0 + 0.29 * h), (x0 + 0.54 * w, y0 + 0.42 * h)], color=PALETTE['indigo'], lw=1.0)


def _draw_mini_cnn_backbone(ax, x0, y0, w, h):
    """Mini icon for 2D/3D CNN Backbone: 3-stage stacked conv feature maps shrinking left-to-right."""
    from matplotlib.patches import Rectangle
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.06',
        facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.75, zorder=4,
    ))
    # Draw 3 stacked feature-map stages (progressively smaller height, deeper channel stack)
    stages = [
        (x0 + 0.08 * w, y0 + 0.22 * h, 0.16 * w, 0.56 * h, 3, '#BFDBFE', '#2563EB'),
        (x0 + 0.40 * w, y0 + 0.28 * h, 0.16 * w, 0.44 * h, 3, '#93C5FD', '#1D4ED8'),
        (x0 + 0.72 * w, y0 + 0.34 * h, 0.16 * w, 0.32 * h, 3, '#60A5FA', '#1E3A8A'),
    ]
    for sx, sy, sw, sh, n_layers, fc, ec in stages:
        for k in range(n_layers - 1, -1, -1):
            dx = k * 0.028 * w
            dy = k * 0.045 * h
            ax.add_patch(Rectangle(
                (sx + dx, sy + dy), sw, sh,
                facecolor=fc, edgecolor=ec, lw=0.85, alpha=0.92, zorder=5 + (n_layers - k),
            ))
    # Tiny connecting conv arrows
    visio_ortho_arrow(ax, [(x0 + 0.31 * w, y0 + 0.52 * h), (x0 + 0.39 * w, y0 + 0.52 * h)],
                      color=PALETTE['slate'], lw=1.0)
    visio_ortho_arrow(ax, [(x0 + 0.63 * w, y0 + 0.52 * h), (x0 + 0.71 * w, y0 + 0.52 * h)],
                      color=PALETTE['slate'], lw=1.0)
    ax.text(x0 + 0.50 * w, y0 + 0.11 * h, '2D / Sparse 3D Conv Layers',
            ha='center', va='center', fontsize=6.4, fontweight='bold', color='#1E3A8A', zorder=9)


def _draw_mini_bev_output(ax, x0, y0, w, h):
    """Mini icon for Output: BEV detected car (green/teal rotated box) + muted clutter."""
    from matplotlib.patches import Polygon
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle='round,pad=0.0,rounding_size=0.06',
        facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.75, zorder=4,
    ))
    # Rotated 3D/BEV box for detected car
    car_poly = Polygon([
        (x0 + 0.16 * w, y0 + 0.34 * h),
        (x0 + 0.54 * w, y0 + 0.24 * h),
        (x0 + 0.60 * w, y0 + 0.58 * h),
        (x0 + 0.22 * w, y0 + 0.68 * h),
    ], closed=True, facecolor='#CCFBF1', edgecolor=PALETTE['teal'], lw=1.35, zorder=6)
    ax.add_patch(car_poly)
    ax.text(x0 + 0.38 * w, y0 + 0.46 * h, 'Car', ha='center', va='center',
            fontsize=6.8, fontweight='bold', color=PALETTE['teal'], zorder=7)
    # Suppressed clutter X on right
    cx, cy = x0 + 0.80 * w, y0 + 0.56 * h
    ax.plot([cx - 0.06 * w, cx + 0.06 * w], [cy - 0.10 * h, cy + 0.10 * h], color=PALETTE['red'], lw=1.3, zorder=7)
    ax.plot([cx - 0.06 * w, cx + 0.06 * w], [cy + 0.10 * h, cy - 0.10 * h], color=PALETTE['red'], lw=1.3, zorder=7)
    ax.text(x0 + 0.78 * w, y0 + 0.25 * h, 'FP cut', ha='center', va='center',
            fontsize=6.5, fontweight='bold', color=PALETTE['red'], zorder=7)


def plot_purm_architecture_vector(out_dir: Path):
    """Visual, low-formula, three-stage Visio schematic clearly placing PURM+FiLM inside front-end VFE before CNN backbone."""
    fig, ax = plt.subplots(figsize=(14.8, 6.65), dpi=300)
    ax.set_xlim(0.0, 15.52)
    ax.set_ylim(0.0, 6.96)
    ax.axis('off')

    # =========================================================================
    # STAGE 1 OUTER MASTER CONTAINER: PURM-Enhanced Front-End VFE
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (2.22, 0.14), 9.50, 6.68,
        boxstyle='round,pad=0.0,rounding_size=0.16',
        facecolor='#FAFCFF', edgecolor='#0F766E',
        linewidth=1.65, linestyle='--', zorder=0.5,
    ))
    ax.text(
        6.97, 6.56,
        'Stage 1: PURM-Enhanced Front-End VFE  —  Plug-In Replacement Before CNN Backbone',
        ha='center', va='center', fontsize=8.6, fontweight='bold', color='#FFFFFF',
        bbox=dict(boxstyle='round,pad=0.28', facecolor='#0F766E', edgecolor='#0F766E', lw=0.8),
        zorder=5,
    )

    # --- Sub-Lane 1A: Top Geometry Stream ---
    ax.add_patch(FancyBboxPatch(
        (2.38, 3.74), 9.18, 2.50,
        boxstyle='round,pad=0.0,rounding_size=0.13',
        facecolor=PALETTE['blue_bg'], edgecolor='#93B7DC',
        linewidth=1.0, linestyle='-', zorder=1,
    ))
    ax.text(
        2.55, 6.02, 'Geometry Stream — Raw 3D xyz Untouched, Exact Baseline at t = 0',
        ha='left', va='center', fontsize=8.1, fontweight='bold', color=PALETTE['blue'],
        bbox=dict(boxstyle='round,pad=0.20', facecolor=PALETTE['blue_pill'], edgecolor='#93B7DC', lw=0.75),
        zorder=4,
    )

    # --- Sub-Lane 1B: Bottom Physics & Reliability Side-Branch ---
    ax.add_patch(FancyBboxPatch(
        (2.38, 0.28), 9.18, 3.02,
        boxstyle='round,pad=0.0,rounding_size=0.13',
        facecolor=PALETTE['teal_bg'], edgecolor='#7CC5BE',
        linewidth=1.0, linestyle='-', zorder=1,
    ))
    ax.text(
        2.55, 0.50, 'PURM Radiometric Side-Branch — Calibrate Intensity  →  Gate Clutter  →  Safe Residual',
        ha='left', va='center', fontsize=8.0, fontweight='bold', color=PALETTE['teal'],
        bbox=dict(boxstyle='round,pad=0.20', facecolor=PALETTE['teal_pill'], edgecolor='#7CC5BE', lw=0.75),
        zorder=4,
    )

    # =========================================================================
    # STAGE 2 OUTER MASTER CONTAINER: Downstream Detector (Unchanged)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (12.74, 0.14), 2.64, 6.68,
        boxstyle='round,pad=0.0,rounding_size=0.16',
        facecolor='#F8FAFC', edgecolor='#475569',
        linewidth=1.65, linestyle='--', zorder=0.5,
    ))
    ax.text(
        14.06, 6.56, 'Stage 2: Downstream',
        ha='center', va='center', fontsize=8.6, fontweight='bold', color='#FFFFFF',
        bbox=dict(boxstyle='round,pad=0.28', facecolor='#334155', edgecolor='#334155', lw=0.8),
        zorder=5,
    )
    ax.text(
        14.06, 6.14, 'Unchanged Detector',
        ha='center', va='center', fontsize=7.5, fontweight='bold', color='#475569', zorder=5,
    )

    # --- Left Input Card ---
    ax.add_patch(FancyBboxPatch(
        (0.14 + 0.045, 2.38 - 0.045), 1.70, 2.16, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#E2E8F0', edgecolor='none', alpha=0.55, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (0.14, 2.38), 1.70, 2.16, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#FFFFFF', edgecolor=PALETTE['slate'], lw=1.25, zorder=3,
    ))
    ax.add_patch(FancyBboxPatch(
        (0.14, 4.12), 1.70, 0.42, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#E2E8F0', edgecolor=PALETTE['slate'], lw=1.05, zorder=4,
    ))
    ax.text(0.99, 4.33, 'Raw LiDAR Scan', ha='center', va='center',
            fontsize=8.5, fontweight='bold', color=PALETTE['ink'], zorder=5)
    _draw_mini_lidar_scan(ax, 0.24, 3.08, 1.50, 0.92)
    ax.text(0.99, 2.72, '3D points (x, y, z)\n+ raw intensity I',
            ha='center', va='center', fontsize=7.5, color=PALETTE['ink'], linespacing=1.28, zorder=5)

    # --- Top Row Card A: Base Pillar / Voxel VFE ---
    ax.add_patch(FancyBboxPatch(
        (2.55 + 0.045, 3.90 - 0.045), 4.15, 1.88, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#E2E8F0', edgecolor='none', alpha=0.55, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (2.55, 3.90), 4.15, 1.88, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#FFFFFF', edgecolor=PALETTE['blue'], lw=1.25, zorder=3,
    ))
    ax.add_patch(FancyBboxPatch(
        (2.55, 5.36), 4.15, 0.42, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor=PALETTE['blue_pill'], edgecolor=PALETTE['blue'], lw=1.05, zorder=4,
    ))
    ax.text(4.625, 5.57, 'Point-to-Grid Encoding (Original VFE)', ha='center', va='center',
            fontsize=8.3, fontweight='bold', color=PALETTE['blue'], zorder=5)
    _draw_mini_pillar_voxel(ax, 2.70, 4.30, 3.85, 0.95)
    ax.text(4.625, 4.09, 'Voxelize raw points into base features to modulate',
            ha='center', va='center', fontsize=7.1, color=PALETTE['subink'], zorder=5)

    # --- Top Row Card B: Zero-Init Residual Tuning (FiLM) ---
    ax.add_patch(FancyBboxPatch(
        (7.18 + 0.045, 3.90 - 0.045), 4.22, 1.88, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#E2E8F0', edgecolor='none', alpha=0.55, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (7.18, 3.90), 4.22, 1.88, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#FFFFFF', edgecolor=PALETTE['teal'], lw=1.25, zorder=3,
    ))
    ax.add_patch(FancyBboxPatch(
        (7.18, 5.36), 4.22, 0.42, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor=PALETTE['teal_pill'], edgecolor=PALETTE['teal'], lw=1.05, zorder=4,
    ))
    ax.text(9.29, 5.57, 'Zero-Init Residual Tuning (FiLM)', ha='center', va='center',
            fontsize=8.7, fontweight='bold', color=PALETTE['teal'], zorder=5)
    _draw_mini_film_knob(ax, 7.34, 4.30, 3.90, 0.95)
    ax.text(9.29, 4.09, 'Pillar: bounded 64D FiLM  |  Voxel: bounded I + 2 cues',
            ha='center', va='center', fontsize=6.9, fontweight='bold', color=PALETTE['ink'], zorder=5)

    # --- Bottom Row: 4 Equal-Width Visual Step Cards ---
    bw, bh, by, gap = 2.02, 2.24, 0.80, 0.256
    bx = [2.55 + i * (bw + gap) for i in range(4)]

    cards = [
        (bx[0], '1. Edge-Clean View', PALETTE['teal'], PALETTE['teal_pill'],
         _draw_mini_range_mask,
         'Project to 2D range grid\nMask depth-jump edges\n(2.01 ms on GPU)'),
        (bx[1], '2. Smart Calibration', PALETTE['teal'], PALETTE['teal_pill'],
         _draw_mini_reflection_mix,
         'Learn range & angle laws\nCompensate sensor AGC\nSplit diffuse vs. retro'),
        (bx[2], '3. Reliability Gate', PALETTE['ochre'], PALETTE['ochre_bg'],
         _draw_mini_gate_curve,
         'Smooth Softplus decay\nMonotonic over range R\nMute far & noisy points'),
        (bx[3], '4. Safe Tuning Head', PALETTE['indigo'], PALETTE['indigo_bg'],
         _draw_mini_pool_zero,
         'Mean + Max pooling\nKeep sharp bright cues\nStart at 0 (safe init)'),
    ]

    for cx, title, ec, hfc, draw_icon, desc in cards:
        ax.add_patch(FancyBboxPatch(
            (cx + 0.04, by - 0.04), bw, bh, boxstyle='round,pad=0.0,rounding_size=0.10',
            facecolor='#E2E8F0', edgecolor='none', alpha=0.55, zorder=2,
        ))
        ax.add_patch(FancyBboxPatch(
            (cx, by), bw, bh, boxstyle='round,pad=0.0,rounding_size=0.10',
            facecolor='#FFFFFF', edgecolor=ec, lw=1.25, zorder=3,
        ))
        ax.add_patch(FancyBboxPatch(
            (cx, by + bh - 0.40), bw, 0.40, boxstyle='round,pad=0.0,rounding_size=0.10',
            facecolor=hfc, edgecolor=ec, lw=1.0, zorder=4,
        ))
        ax.text(cx + bw / 2, by + bh - 0.20, title, ha='center', va='center',
                fontsize=8.1, fontweight='bold', color=ec, zorder=5)
        draw_icon(ax, cx + 0.12, by + 0.90, bw - 0.24, 0.84)
        ax.text(cx + bw / 2, by + 0.45, desc, ha='center', va='center',
                fontsize=7.2, color=PALETTE['ink'], linespacing=1.30, zorder=5)

    # --- Right Column Top Card: 2D / 3D CNN Backbone ---
    ax.add_patch(FancyBboxPatch(
        (12.90 + 0.045, 3.80 - 0.045), 2.32, 2.12, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#E2E8F0', edgecolor='none', alpha=0.55, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (12.90, 3.80), 2.32, 2.12, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#FFFFFF', edgecolor='#334155', lw=1.25, zorder=3,
    ))
    ax.add_patch(FancyBboxPatch(
        (12.90, 5.50), 2.32, 0.42, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#DBEAFE', edgecolor='#334155', lw=1.05, zorder=4,
    ))
    ax.text(14.06, 5.71, '2D / 3D CNN Backbone', ha='center', va='center',
            fontsize=8.2, fontweight='bold', color='#1E3A8A', zorder=5)
    _draw_mini_cnn_backbone(ax, 13.02, 4.44, 2.08, 0.95)
    ax.text(14.06, 4.10, 'PointPillars (2D CNN)\nSECOND / CenterPoint (3D)',
            ha='center', va='center', fontsize=7.1, color=PALETTE['ink'], linespacing=1.26, zorder=5)

    # --- Right Column Bottom Card: 3D Detection Head ---
    ax.add_patch(FancyBboxPatch(
        (12.90 + 0.045, 0.64 - 0.045), 2.32, 2.30, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#E2E8F0', edgecolor='none', alpha=0.55, zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (12.90, 0.64), 2.32, 2.30, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#FFFFFF', edgecolor='#334155', lw=1.25, zorder=3,
    ))
    ax.add_patch(FancyBboxPatch(
        (12.90, 2.52), 2.32, 0.42, boxstyle='round,pad=0.0,rounding_size=0.10',
        facecolor='#E2E8F0', edgecolor='#334155', lw=1.05, zorder=4,
    ))
    ax.text(14.06, 2.73, '3D Detection Head', ha='center', va='center',
            fontsize=8.2, fontweight='bold', color=PALETTE['ink'], zorder=5)
    _draw_mini_bev_output(ax, 13.02, 1.38, 2.08, 1.02)
    ax.text(14.06, 0.99, '3D Boxes & Classes\n(+AP, -7% to -10% FP)',
            ha='center', va='center', fontsize=7.1, color=PALETTE['ink'], linespacing=1.26, zorder=5)

    # =========================================================================
    # CRISP 90-DEGREE ORTHOGONAL VISIO CONNECTORS
    # =========================================================================
    # Split bus from Input into Stage 1
    visio_ortho_arrow(ax, [(1.84, 3.46), (2.04, 3.46), (2.04, 4.84), (2.55, 4.84)], color=PALETTE['blue'])
    visio_ortho_arrow(ax, [(1.84, 3.46), (2.04, 3.46), (2.04, 1.92), (bx[0], 1.92)], color=PALETTE['teal'])

    # Top horizontal connector inside Stage 1
    visio_ortho_arrow(ax, [(6.70, 4.84), (7.18, 4.84)], color=PALETTE['blue'])

    # Bottom horizontal chain inside Stage 1
    visio_ortho_arrow(ax, [(bx[0] + bw, 1.92), (bx[1], 1.92)], color=PALETTE['teal'])
    visio_ortho_arrow(ax, [(bx[1] + bw, 1.92), (bx[2], 1.92)], color=PALETTE['teal'])
    visio_ortho_arrow(ax, [(bx[2] + bw, 1.92), (bx[3], 1.92)], color=PALETTE['ochre'])

    # Vertical FiLM conditioning arrow straight up into Top-Right Modulation block
    mid_x3 = bx[3] + bw / 2
    visio_ortho_arrow(
        ax, [(mid_x3, by + bh), (mid_x3, 3.90)],
        color=PALETTE['indigo'], label='Scale & Shift',
        lx=mid_x3 + 0.56, ly=3.52,
    )

    # Straight horizontal output arrow: Stage 1 (FiLM) -> Stage 2 (2D/3D CNN Backbone)
    visio_ortho_arrow(
        ax, [(11.40, 4.84), (12.90, 4.84)],
        color='#0F766E', lw=1.9, label='Tuned VFE\nFeatures',
        lx=12.23, ly=5.28,
    )

    # Vertical downstream arrow inside Stage 2: CNN Backbone -> 3D Detection Head
    visio_ortho_arrow(
        ax, [(14.06, 3.80), (14.06, 2.94)],
        color='#334155', lw=1.6, label='BEV\nFeatures',
        lx=14.60, ly=3.37,
    )

    save_all_formats(fig, out_dir, 'fig2_purm_architecture')


# ---------------------------------------------------------------------------
# Fig. 2: Precision-Recall & F1 Threshold Sweep (Unified PURM Across Backbones)
# ---------------------------------------------------------------------------
def plot_authentic_pr_and_f1(eval_data: dict, diag_key: str, out_dir: Path):
    style_map = [
        ('baseline',            'PointPillars Baseline',        PALETTE['slate'],  '--', 'o'),
        ('direct_pir',          'PointPillars + Direct PIR',    PALETTE['red'],    ':',  's'),
        ('intensity_hist',      'PointPillars + Intensity-Hist',PALETTE['ochre'],  '-.', '^'),
        ('purm_pointpillar_v2', 'PointPillars + PURM (Ours)',   PALETTE['blue'],   '-',  'D'),
        ('second_baseline',     'SECOND Baseline',              PALETTE['indigo'], '--', 's'),
        ('second_purm_v2',      'SECOND + PURM (Ours)',         PALETTE['teal'],   '-',  '*'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=300)
    plt.subplots_adjust(wspace=0.25)

    for key, label, color, ls, marker in style_map:
        if key not in eval_data:
            continue
        d = eval_data[key][diag_key]
        rec = np.array(d['pr_curve']['recall_pct'])
        prec = np.array(d['pr_curve']['precision_pct'])
        ap = d['rotated_bev_ap_r40']
        is_hero = key in {'purm_pointpillar_v2', 'second_purm_v2'}

        ax1.plot(rec, prec, color=color, linestyle=ls, linewidth=2.3 if key == 'second_purm_v2' else (2.0 if is_hero else 1.5),
                 label=f'{label}  |  AP {ap:.2f}%', zorder=4 if is_hero else 3)
        ax1.scatter([d['recall']], [d['precision']], color=color, marker=marker,
                    s=95 if marker == '*' else 50, edgecolor='white', linewidth=0.9, zorder=6)

        th = np.array(d['threshold_sweep']['thresholds'])
        f1 = np.array(d['threshold_sweep']['f1_pct'])
        peak_f1 = float(np.max(f1))
        ax2.plot(th, f1, color=color, linestyle=ls, linewidth=2.3 if key == 'second_purm_v2' else (2.0 if is_hero else 1.5),
                 label=f'{label}  |  Peak {peak_f1:.2f}%', zorder=4 if is_hero else 3)

    add_panel_label(ax1, 'a', dx=-0.12, dy=1.03)
    ax1.set_title('Precision–Recall Curves (Rotated BEV, IoU = 0.70)', fontweight='bold', pad=8)
    ax1.set_xlabel('Recall (%)')
    ax1.set_ylabel('Precision (%)')
    ax1.set_xlim(0, 70)
    ax1.set_ylim(25, 103)
    ax1.grid(True, color=PALETTE['grid'], linewidth=0.6)
    from matplotlib.font_manager import FontProperties
    fp_norm = FontProperties(size=7.3, weight='normal')
    fp_bold = FontProperties(size=7.3, weight='bold')
    leg1 = ax1.legend(loc='lower left', prop=fp_norm, frameon=True, facecolor='white', framealpha=0.92, edgecolor='#CBD5E1')
    for txt in leg1.get_texts():
        if 'SECOND + PURM' in txt.get_text():
            txt.set_fontproperties(fp_bold)
            txt.set_color(PALETTE['teal'])

    add_panel_label(ax2, 'b', dx=-0.12, dy=1.03)
    ax2.axvline(0.40, color='#64748B', linestyle=':', linewidth=1.2, label='Operating threshold: 0.40')
    ax2.set_title('F1-Score Across Confidence Thresholds', fontweight='bold', pad=8)
    ax2.set_xlabel('Confidence Score Threshold')
    ax2.set_ylabel('F1-Score (%)')
    ax2.set_xlim(0.10, 0.90)
    ax2.set_ylim(15, 70)
    ax2.grid(True, color=PALETTE['grid'], linewidth=0.6)
    leg2 = ax2.legend(loc='lower left', prop=fp_norm, frameon=True, facecolor='white', framealpha=0.92, edgecolor='#CBD5E1')
    for txt in leg2.get_texts():
        if 'SECOND + PURM' in txt.get_text():
            txt.set_fontproperties(fp_bold)
            txt.set_color(PALETTE['teal'])

    save_all_formats(fig, out_dir, 'fig3_pr_frontier_comparison')


# ---------------------------------------------------------------------------
# Fig. 3: Cross-Backbone Distance-Stratified Recall & False-Positive Suppression
# ---------------------------------------------------------------------------
def plot_distance_and_fp(eval_data: dict, diag_key: str, out_dir: Path, all_seeds_root: Path = None):
    """Compare Raw Baseline vs. unified PURM across all 3 backbones (3-seed mean where available)."""
    def avg_metric(variant: str, field: str):
        vals = []
        if all_seeds_root and all_seeds_root.exists():
            for sd in sorted(all_seeds_root.glob('seed*')):
                p = sd / f'{variant}.json'
                if p.exists():
                    vals.append(json.loads(p.read_text())[diag_key][field])
        if not vals and variant in eval_data:
            vals.append(eval_data[variant][diag_key][field])
        return float(np.mean(vals)) if vals else 0.0

    order = [
        ('baseline',             'PointPillars\nBaseline',  'PointPillars Baseline'),
        ('purm_pointpillar_v2',  'PointPillars\n+ PURM',    'PointPillars + PURM (Ours)'),
        ('second_baseline',      'SECOND\nBaseline',        'SECOND Baseline'),
        ('second_purm_v2',       'SECOND\n+ PURM',          'SECOND + PURM (Ours)'),
        ('centerpoint_baseline', 'CenterPoint\nBaseline',   'CenterPoint Baseline'),
        ('centerpoint_purm',     'CenterPoint\n+ PURM',     'CenterPoint + PURM (Ours)'),
    ]
    present = [(k, xl, yl) for k, xl, yl in order if k in eval_data]
    if not present:
        return

    x_labels = [xl for _, xl, _ in present]
    y_labels = [yl for _, _, yl in present]
    near_r = [avg_metric(k, 'near_recall_0_20m') for k, _, _ in present]
    far_r = [avg_metric(k, 'far_recall_gt_40m') for k, _, _ in present]
    all_r = [avg_metric(k, 'recall') for k, _, _ in present]
    fps = [int(round(avg_metric(k, 'fp'))) for k, _, _ in present]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.25), dpi=300, gridspec_kw={'width_ratios': [1.22, 1.0]})
    plt.subplots_adjust(wspace=0.45)

    x = np.arange(len(present))
    w = 0.25
    b1 = ax1.bar(x - w, near_r, w, label='Near (0–20 m)', color=PALETTE['blue'], alpha=0.88, edgecolor='white', lw=0.5)
    b2 = ax1.bar(x,     far_r,  w, label='Far (>40 m)',   color=PALETTE['ochre'], alpha=0.88, edgecolor='white', lw=0.5)
    b3 = ax1.bar(x + w, all_r,  w, label='Overall (0–70 m)', color=PALETTE['teal'], alpha=0.88, edgecolor='white', lw=0.5)

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.3, f'{h:.1f}',
                     ha='center', va='bottom', fontsize=6.8, color=PALETTE['ink'], rotation=90)

    # Subtle vertical dividers between backbone families
    for sep_x in (1.5, 3.5):
        if sep_x < len(present) - 0.5:
            ax1.axvline(sep_x, color='#CBD5E1', linestyle='--', linewidth=0.9, zorder=1)

    add_panel_label(ax1, 'a', dx=-0.10, dy=1.08)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=7.8)
    ax1.set_ylabel('Rotated-BEV Recall at IoU = 0.70 (%)')
    ax1.set_title('Cross-Backbone Distance-Stratified Recall', fontweight='bold', pad=24)
    ax1.set_ylim(0, 108)
    ax1.grid(axis='y', color=PALETTE['grid'], linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.11), ncol=3, fontsize=7.8)

    y = np.arange(len(present))
    bar_colors = [
        PALETTE['teal'] if 'purm' in k else PALETTE['slate']
        for k, _, _ in present
    ]
    ax2.barh(y, fps, height=0.56, color=bar_colors, alpha=0.90, edgecolor='white', lw=0.5)
    for i, (yi, fp_val) in enumerate(zip(y, fps)):
        tag = str(fp_val)
        if i % 2 == 1 and fps[i - 1] > 0:
            pct = (fp_val - fps[i - 1]) / fps[i - 1] * 100.0
            tag = f'{fp_val} ({pct:+.1f}%)'
        ax2.text(fp_val + 8, yi, tag, va='center', ha='left', fontsize=7.8,
                 fontweight='bold' if i % 2 == 1 else 'normal',
                 color=PALETTE['teal'] if i % 2 == 1 else PALETTE['ink'])

    for sep_y in (1.5, 3.5):
        if sep_y < len(present) - 0.5:
            ax2.axhline(sep_y, color='#CBD5E1', linestyle='--', linewidth=0.9, zorder=1)

    add_panel_label(ax2, 'b', dx=-0.38, dy=1.08)
    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlabel('Total False Positives (score $\\geq 0.40$)')
    ax2.set_title('Consistent False-Positive Reduction', fontweight='bold', pad=24)
    ax2.set_xlim(0, max(fps) * 1.32)
    ax2.grid(axis='x', color=PALETTE['grid'], linewidth=0.6)
    ax2.set_axisbelow(True)

    save_all_formats(fig, out_dir, 'fig4_distance_and_fp_tradeoff')


# ---------------------------------------------------------------------------
# Fig. 4 (Gate Curves): 3-Panel Equal-Width Monotonic Softplus Gates Across All 3 Backbones
# ---------------------------------------------------------------------------
def plot_gate_curve_comparison(eval_data: dict, out_dir: Path):
    has_pp = 'purm_pointpillar_v2' in eval_data and 'learned_gate_curve' in eval_data['purm_pointpillar_v2']
    has_sec = (
        'second_purm' in eval_data and 'learned_gate_curve' in eval_data['second_purm']
        and 'second_purm_v2' in eval_data and 'learned_gate_curve' in eval_data['second_purm_v2']
    )
    has_cp = 'centerpoint_purm' in eval_data and 'learned_gate_curve' in eval_data['centerpoint_purm']
    if not (has_pp or has_sec or has_cp):
        return

    n_cols = int(has_pp) + int(has_sec) + int(has_cp)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.35 * n_cols, 3.75), dpi=300)
    if n_cols == 1:
        axes = [axes]
    plt.subplots_adjust(wspace=0.25)
    ax_idx = 0

    def style_gate_ax(ax, letter, title):
        ax.axvspan(0, 20, color='#CCFBF1', alpha=0.30, zorder=0)
        ax.axvspan(40, 70, color='#FEE2E2', alpha=0.28, zorder=0)
        ax.axvline(30.0, color='#64748B', linestyle='--', linewidth=1.0, zorder=1)
        ax.set_xlim(0, 70)
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(axis='y', labelleft=True)
        ax.set_xlabel('Distance from LiDAR (m)')
        ax.set_ylabel('Gate Weight')
        ax.set_title(title, fontweight='bold', pad=8, fontsize=9.2)
        ax.grid(True, color=PALETTE['grid'], linewidth=0.6)
        add_panel_label(ax, letter, dx=-0.12, dy=1.03)

    specs = [
        ('Calibrated reflectance', PALETTE['blue'], '-'),
        ('Local spatial contrast', PALETTE['teal'], '--'),
        ('Intra-voxel contrast', PALETTE['ochre'], '-.'),
        ('Retro-reflection cue', PALETTE['red'], '-'),
    ]

    if has_pp:
        ax = axes[ax_idx]
        gc = eval_data['purm_pointpillar_v2']['learned_gate_curve']
        d = np.array(gc['distances_m'])
        ch = np.array(gc['all_channels'])
        style_gate_ax(ax, 'a', 'PointPillars + PURM (Softplus)')
        for c_i, (lbl, col, ls) in enumerate(specs):
            if c_i < ch.shape[1]:
                ax.plot(d, ch[:, c_i], color=col, ls=ls, lw=2.3 if c_i == 3 else 1.7, label=lbl)
        ax.text(28.4, 0.52, 'Ref. 30 m', fontsize=7.5, color='#475569', ha='right')
        ax.legend(loc='lower left', fontsize=7.3, frameon=True, facecolor='white', framealpha=0.90, edgecolor='#CBD5E1')
        ax_idx += 1

    if has_sec:
        ax = axes[ax_idx]
        gc1 = eval_data['second_purm']['learned_gate_curve']
        gc2 = eval_data['second_purm_v2']['learned_gate_curve']
        d = np.array(gc2['distances_m'])
        ch1 = np.array(gc1['all_channels'])
        ch2 = np.array(gc2['all_channels'])
        style_gate_ax(ax, 'b', 'SECOND: ReLU vs. Softplus')
        ax.plot(d, ch1[:, 0], color='#64748B', ls=':', lw=1.8, label='ReLU: reflectance (stalled)')
        ax.plot(d, ch1[:, 3], color='#94A3B8', ls='--', lw=1.8, label='ReLU: retro-refl. (stalled)')
        ax.plot(d, ch2[:, 2], color=PALETTE['ochre'], ls='-.', lw=2.0, label='Softplus: intra-voxel (active)')
        ax.plot(d, ch2[:, 3], color=PALETTE['teal'], ls='-', lw=2.3, label='Softplus: retro-refl. (active)')
        ax.legend(loc='lower left', fontsize=7.2, frameon=True, facecolor='white', framealpha=0.90, edgecolor='#CBD5E1')
        ax_idx += 1

    if has_cp:
        ax = axes[ax_idx]
        gc = eval_data['centerpoint_purm']['learned_gate_curve']
        d = np.array(gc['distances_m'])
        ch = np.array(gc['all_channels'])
        style_gate_ax(ax, 'c', 'CenterPoint + PURM (Softplus)')
        for c_i, (lbl, col, ls) in enumerate(specs):
            if c_i < ch.shape[1]:
                ax.plot(d, ch[:, c_i], color=col, ls=ls, lw=2.3 if c_i == 3 else 1.7, label=lbl)
        ax.legend(loc='lower left', fontsize=7.3, frameon=True, facecolor='white', framealpha=0.90, edgecolor='#CBD5E1')

    save_all_formats(fig, out_dir, 'fig_monotonic_gate_curve')


# ---------------------------------------------------------------------------
# Fig. 5 (Robustness): 2-Panel Zero-Retraining Radiometric Corruption Chart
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

    shift_conds = conds[1:]
    shift_labels = cond_labels[1:]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=300)
    plt.subplots_adjust(wspace=0.25)

    # Panel a (LEFT): Sparse 3D Backbones (SECOND & CenterPoint) — absolute AP where PURM clearly leads
    x1 = np.arange(len(conds))
    sec_series = [
        ('second_baseline',      'SECOND Baseline',          PALETTE['slate'],  '--', 'o'),
        ('second_purm_v2',       'SECOND + PURM (Ours)',     PALETTE['teal'],   '-',  '*'),
        ('centerpoint_baseline', 'CenterPoint Baseline',     PALETTE['indigo'], '--', 's'),
        ('centerpoint_purm',     'CenterPoint + PURM (Ours)',PALETTE['blue'],   '-',  'D'),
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
        ax1.plot(x1, vals, color=col, ls=ls, marker=mk,
                 markersize=7.6 if mk == '*' else 5.6,
                 markeredgecolor='white', markeredgewidth=0.6,
                 lw=2.3 if is_hero else 1.6, label=lbl, zorder=4 if is_hero else 3)

    add_panel_label(ax1, 'a', dx=-0.12, dy=1.03)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cond_labels, fontsize=8.0)
    ax1.set_ylabel('Car 3D Moderate AP@0.70 (%)')
    ax1.set_title('Sparse 3D Backbones Under Radiometric Shifts', fontweight='bold', pad=8)
    if all_sec:
        ax1.set_ylim(51.5, max(all_sec) + 2.4)
    ax1.grid(True, color=PALETTE['grid'], linewidth=0.6)
    from matplotlib.font_manager import FontProperties
    fp_n1 = FontProperties(size=7.5, weight='normal')
    fp_b1 = FontProperties(size=7.5, weight='bold')
    leg1 = ax1.legend(loc='lower left', prop=fp_n1, frameon=True, facecolor='white', framealpha=0.92, edgecolor='#CBD5E1')
    for txt in leg1.get_texts():
        if 'PURM' in txt.get_text():
            txt.set_fontproperties(fp_b1)

    # Panel b (RIGHT): PointPillars Relative Retention (% of Clean AP) — highlights true stability & RadAug cure
    x2 = np.arange(len(shift_conds))
    pp_ret_series = [
        ('baseline',                   'PointPillars Baseline',         PALETTE['slate'], '-.', 'o'),
        ('purm_pointpillar_v2',        'PointPillars + PURM (Ours)',    PALETTE['teal'],  '-',  '*'),
        ('baseline_radaug',            'Baseline + RadAug',             PALETTE['blue'],  '--', 'D'),
        ('purm_pointpillar_v2_radaug', 'PURM + RadAug (Ours)',          PALETTE['red'],   '-',  'P'),
    ]
    ax2.axhline(100.0, color='#64748B', linestyle=':', linewidth=1.2, zorder=1, label='Clean AP reference: 100%')
    for key, lbl, col, ls, mk in pp_ret_series:
        if key not in data:
            continue
        clean_ap = data[key]['corruptions']['clean']['car_3d_mod_r40']
        rets = [100.0 * data[key]['corruptions'][c]['car_3d_mod_r40'] / clean_ap for c in shift_conds]
        is_hero = key in {'purm_pointpillar_v2', 'purm_pointpillar_v2_radaug'}
        ax2.plot(x2, rets, color=col, ls=ls, marker=mk,
                 markersize=7.6 if mk in {'*', 'P'} else 5.5,
                 markeredgecolor='white', markeredgewidth=0.6,
                 lw=2.2 if is_hero else 1.6, label=lbl, zorder=4 if is_hero else 3)

    add_panel_label(ax2, 'b', dx=-0.12, dy=1.03)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(shift_labels, fontsize=8.0)
    ax2.set_ylabel('Relative Retention vs. Clean AP (%)')
    ax2.set_title('PointPillars Relative Retention & RadAug Recovery', fontweight='bold', pad=8)
    ax2.set_ylim(66, 113)
    ax2.grid(True, color=PALETTE['grid'], linewidth=0.6)
    fp_n2 = FontProperties(size=7.4, weight='normal')
    fp_b2 = FontProperties(size=7.4, weight='bold')
    leg2 = ax2.legend(loc='lower left', prop=fp_n2, frameon=True, facecolor='white', framealpha=0.92, edgecolor='#CBD5E1')
    for txt in leg2.get_texts():
        if 'PURM' in txt.get_text():
            txt.set_fontproperties(fp_b2)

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
    plot_distance_and_fp(eval_data, diag_key, out_dir, all_seeds_root=eval_dir.parent)
    plot_gate_curve_comparison(eval_data, out_dir)
    if args.robust_dir:
        plot_robustness_suite(Path(args.robust_dir), out_dir)


if __name__ == '__main__':
    main()
