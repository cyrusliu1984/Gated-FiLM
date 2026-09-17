#!/usr/bin/env python3
"""
plot_sci_figures.py
绘制达到顶会/Nature/Springer SCI 标准的论文高分辨率图表 (300+ DPI, PDF/EPS/PNG)
Figure 1: 7 大模型综合性能对比条形/雷达图 (Comprehensive Benchmark Comparison across 7 Configurations)
Figure 2: 距离区间召回率与虚警抑制演变曲线 (Distance-wise Recall & FP Dynamics)
Figure 3: 提出的 Gated-FiLM 残差调制网络架构图 (Gated-FiLM Residual Pillar Architecture)
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['axes.linewidth'] = 1.2

OUT_DIR = '/home/uvte/文档/new/sn-article-template/figures'
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------------
# 图 1: 7大模型综合性能对比 (Figure 1: Benchmark Evolution)
# -------------------------------------------------------------
def plot_benchmark_bars():
    with open('/home/uvte/文档/new/experiments/master_7models_summary.json') as f:
        data = json.load(f)

    labels = [
        'Baseline\n(Raw I)', 
        'Direct PIR\n(Replace)', 
        'Bounded PIR\n(Clamped)', 
        'Fusion-6\n(Early Concat)', 
        'Gated-PIR\n(Distance Gated)', 
        'FiLM-Res\n(Residual FiLM)', 
        'Gated-FiLM\n(Ours Combined)'
    ]
    keys = list(data.keys())
    maps = [data[k]['mAP'] for k in keys]
    f1s = [data[k]['F1'] for k in keys]
    recalls = [data[k]['Recall'] for k in keys]
    precisions = [data[k]['Precision'] for k in keys]

    x = np.arange(len(labels))
    width = 0.20

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
    
    c_map = '#2b5c8f'
    c_f1 = '#d95f02'
    c_rec = '#7570b3'
    c_prec = '#1b9e77'

    rects1 = ax.bar(x - 1.5*width, maps, width, label='BEV mAP@0.5 (%)', color=c_map, edgecolor='black', linewidth=0.8, alpha=0.9)
    rects2 = ax.bar(x - 0.5*width, f1s, width, label='F1-Score (@0.4) (%)', color=c_f1, edgecolor='black', linewidth=0.8, alpha=0.9)
    rects3 = ax.bar(x + 0.5*width, recalls, width, label='Recall (@0.4) (%)', color=c_rec, edgecolor='black', linewidth=0.8, alpha=0.9)
    rects4 = ax.bar(x + 1.5*width, precisions, width, label='Precision (@0.4) (%)', color=c_prec, edgecolor='black', linewidth=0.8, alpha=0.9)

    ax.set_ylabel('Metric Score (%)', fontweight='bold')
    ax.set_title('Evolution of 3D LiDAR Detection Across 7 Physical Modeling & Fusion Paradigms', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='semibold')
    ax.set_ylim(60, 96)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', ncol=4, frameon=True, edgecolor='gray')

    # 高亮 Baseline 基准线与 Ours 突破
    ax.axhline(y=80.71, color='red', linestyle=':', linewidth=1.5, alpha=0.8)
    ax.text(6, 82.5, 'Ours: 80.88%\nF1: 81.85%', ha='center', va='bottom', color='#b2182b', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#fee0d2', edgecolor='#b2182b', alpha=0.8))

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, 'fig1_benchmark_comparison.png')
    plt.savefig(fig_path, dpi=300)
    plt.savefig(os.path.join(OUT_DIR, 'fig1_benchmark_comparison.pdf'))
    plt.close()
    print(f"Saved: {fig_path}")

# -------------------------------------------------------------
# 图 2: 距离感知召回率与虚警权衡曲线 (Figure 2: Distance-wise Recall & FP Tradeoff)
# -------------------------------------------------------------
def plot_distance_tradeoff():
    with open('/home/uvte/文档/new/experiments/master_7models_summary.json') as f:
        data = json.load(f)

    rep_models = [
        ('Baseline', data['Baseline (Raw Intensity)'], '#333333', 's', '-'),
        ('Naive PIR', data['Raw PIR (Option 1 Replace)'], '#d95f02', '^', '--'),
        ('Fusion-6', data['Fusion-6 (Option 2 Early Concat)'], '#7570b3', 'o', '-.'),
        ('Gated-FiLM (Ours)', data['Gated-FiLM Residual (Ultimate Combined)'], '#e41a1c', '*', '-')
    ]

    ranges = ['0-20m (Near)', '20-40m (Medium)', '>40m (Far)']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    for name, m, color, marker, ls in rep_models:
        y_vals = [m['Near_Recall_0_20m'], m['Med_Recall_20_40m'], m['Far_Recall_gt_40m']]
        ax1.plot(ranges, y_vals, color=color, marker=marker, markersize=8, linestyle=ls, label=name)
        for i, txt in enumerate(y_vals):
            ax1.annotate(f"{txt:.1f}%", (i, txt), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=9)

    ax1.set_ylabel('Recall Rate (%)', fontweight='bold')
    ax1.set_title('(a) Distance-dependent Recall Comparison', fontweight='bold')
    ax1.set_ylim(25, 102)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='lower left', frameon=True)

    models_name = ['Baseline', 'Naive PIR', 'Fusion-6', 'Gated-PIR', 'Gated-FiLM (Ours)']
    fp_near = [data['Baseline (Raw Intensity)']['Near_FP'], 
               data['Raw PIR (Option 1 Replace)']['Near_FP'],
               data['Fusion-6 (Option 2 Early Concat)']['Near_FP'],
               data['Gated-PIR (Idea 1 Distance Gated)']['Near_FP'],
               data['Gated-FiLM Residual (Ultimate Combined)']['Near_FP']]
    fp_total = [data['Baseline (Raw Intensity)']['Total_FP'], 
                data['Raw PIR (Option 1 Replace)']['Total_FP'],
                data['Fusion-6 (Option 2 Early Concat)']['Total_FP'],
                data['Gated-PIR (Idea 1 Distance Gated)']['Total_FP'],
                data['Gated-FiLM Residual (Ultimate Combined)']['Total_FP']]

    x = np.arange(len(models_name))
    w = 0.35
    ax2.bar(x - w/2, fp_near, w, label='Near False Positives (0-20m)', color='#fdbf6f', edgecolor='black')
    ax2.bar(x + w/2, fp_total, w, label='Total Scene False Positives', color='#e31a1c', edgecolor='black', alpha=0.85)

    ax2.set_ylabel('Number of False Positives (Count)', fontweight='bold')
    ax2.set_title('(b) False Positive Suppression Across Architectures', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models_name, rotation=15, ha='right', fontweight='semibold')
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    ax2.legend(loc='upper right', frameon=True)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, 'fig2_distance_and_fp_tradeoff.png')
    plt.savefig(fig_path, dpi=300)
    plt.savefig(os.path.join(OUT_DIR, 'fig2_distance_and_fp_tradeoff.pdf'))
    plt.close()
    print(f"Saved: {fig_path}")

# -------------------------------------------------------------
# 图 3: 架构示意图 (Figure 3: Network Architecture)
# -------------------------------------------------------------
def plot_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis('off')

    rect_back = patches.FancyBboxPatch((2, 2), 96, 46, boxstyle="round,pad=0.8", facecolor="#f8f9fa", edgecolor="#adb5bd", linewidth=1.5)
    ax.add_patch(rect_back)

    ax.text(50, 45, "Gated-FiLM Residual Pillar VFE Architecture", fontsize=15, fontweight='bold', ha='center', color='#212529')

    # 1. 输入点云
    ax.text(12, 34, "Input Point Cloud\nP in R^(N x 6)", ha='center', va='center', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#e9ecef', edgecolor='#495057', linewidth=1.5))
    ax.text(12, 25, "[x, y, z, I_raw, rho_hat, delta_rho]", ha='center', va='center', fontsize=10, color='#0d6efd')

    ax.annotate('', xy=(24, 34), xytext=(19, 34), arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6))
    
    # 2. 基础几何支路
    ax.text(37, 34, "Base Pillar Stream\n[x, y, z, I_raw, f_cluster, f_center]\nLinear + BN + ReLU", ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#cfe2ff', edgecolor='#084298', linewidth=1.5))

    # 3. 距离门控支路
    ax.annotate('', xy=(22, 16), xytext=(15, 23), arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6))
    ax.text(37, 16, "Distance Confidence Gate\ng = sigmoid(MLP(R / R0))\nSoft Distance Filtering", ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fff3cd', edgecolor='#664d03', linewidth=1.5))

    # 4. 门控乘法
    ax.annotate('', xy=(50, 16), xytext=(48, 16), arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6))
    ax.text(57, 16, "Gated Physics\n[rho_hat, delta_rho] * g\nNear: 1 | Far: 0", ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#d1e7dd', edgecolor='#0f5132', linewidth=1.5))

    # 5. FiLM 发生器
    ax.annotate('', xy=(70, 16), xytext=(64, 16), arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6))
    ax.text(78, 16, "FiLM Generator\n(gamma, beta) = MLP(f_phys)\nZero-Initialized", ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8d7da', edgecolor='#842029', linewidth=1.5))

    # 6. 特征融合调制节点
    ax.annotate('', xy=(68, 34), xytext=(52, 34), arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6))
    ax.annotate('', xy=(68, 34), xytext=(78, 22), arrowprops=dict(facecolor='#842029', shrink=0.05, width=1.5, headwidth=6))

    ax.text(80, 34, "Adaptive Residual\nModulation\nf_out = f_base * (1 + tanh(gamma)) + beta", ha='center', va='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#d2f4ea', edgecolor='#0a3622', linewidth=2.0))

    ax.annotate('', xy=(94, 34), xytext=(90, 34), arrowprops=dict(facecolor='black', shrink=0.05, width=2.0, headwidth=7))
    ax.text(95, 34, "To BEV\nBackbone", ha='left', va='center', fontsize=10, fontweight='bold', color='#495057')

    fig_path = os.path.join(OUT_DIR, 'fig3_network_architecture.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig3_network_architecture.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig_path}")

if __name__ == '__main__':
    plot_benchmark_bars()
    plot_distance_tradeoff()
    plot_architecture_diagram()
    print("All SCI publication figures generated successfully in sn-article-template/figures/")
