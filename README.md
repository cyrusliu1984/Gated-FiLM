# Rethinking Physical Intensity Rectification in Mechanical Scanning LiDAR 3D Detection

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official PyTorch implementation of **"Rethinking Physical Intensity Rectification in Mechanical Scanning LiDAR 3D Detection: An Empirical Anatomy of Failure and a Distance-Gated Residual Solution"**.

---

## 📖 Overview

While radiometric physics indicates that measured LiDAR intensity attenuates quadratically with distance $R$ and scales with beam incident cosine $\cos\theta$, this paper systematically investigates why **naively substituting raw intensity with physically inverted reflectance ($\hat{\rho}$)** leads to catastrophic 3D detection degradation.

Through empirical error analysis on mechanical LiDAR (Velodyne HDL-64E), we identify:
1. **Unconstrained Range Variance Explosion:** Range compensation factor $(R/R_0)^{2\alpha}$ amplifies far-field noise by **$>216\times$ at 60m**, causing a 4-fold surge in false alarms on distant roadside clutter (94 -> 361 FP).
2. **Ill-Conditioned Grazing Angles:** Finite beam resolution triggers numerical divergence near $\cos\theta \to 0$.
3. **The Proposed Solution:** We introduce **Gated-FiLM Residual Pillar**, integrating a neural distance confidence gate $g(R)$ with zero-initialized Feature-wise Linear Modulation (FiLM).

![Motivation](docs/fig1_failure_dilemma_and_solution.png)

### 🌟 Key Benchmark Results on KITTI (1,317 Vehicles)

| Architecture Configuration | BEV mAP (%) | Precision (%) | Recall (%) | F1-Score (%) | Total FP | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| (1) Raw PointPillars Baseline | 80.71 | 90.41 | 73.04 | 80.81 | 94 | **16.2 ms** (61.7 FPS) |
| (2) Direct Naive PIR | 70.26 (-10.45) | 72.27 (-18.14) | 71.45 | 71.86 | 361 (+284%) | 16.2 ms |
| **(7) Proposed Gated-FiLM (Ours)** | **80.88 (+0.17)** | **89.61** | **75.32 (+2.28%)** | **81.85 (+1.04%)** | **115** | **18.5 ms** (54.1 FPS) |

> **Highlight**: Gated-FiLM expands the safety-critical detection frontier, rescuing **+30 previously missed vehicles** (especially dark, oblique panels in the near field) while preserving high baseline precision and running at real-time speeds (>54 FPS).

---

## 🛠️ Architecture

![Architecture](docs/fig2_network_architecture.png)

The framework decouples input point clouds into:
- **Base Geometric Stream:** Standard $[x, y, z, I_{\text{raw}}]$ pillar encoding, ensuring the baseline lower bound.
- **Adaptive Physics Stream:** Spherical range image projection for fast normal extraction, paired with a distance confidence gate $g(R)$ that decays to 0 at $R > 40\text{m}$.
- **Zero-Init FiLM Residual Generator:** Modulates pillar features with affine parameters $\boldsymbol{\gamma}$ and $\boldsymbol{\beta}$ initialized to zero ($\mathbf{h}_{\text{out}} = \mathbf{h}_{\text{base}} \odot (1 + \tanh\boldsymbol{\gamma}) + \boldsymbol{\beta}$), mathematically guaranteeing baseline equivalence at optimization step $t=0$.

---

## 🚀 Getting Started

### 1. Environment Installation
```bash
git clone https://github.com/your-username/Gated-FiLM-LiDAR.git
cd Gated-FiLM-LiDAR

conda create -n gated_film python=3.8 -y
conda activate gated_film

pip install -r requirements.txt
# Install spconv matching your CUDA version:
pip install spconv-cu118
```

### 2. Physical Reflectance Pre-extraction
Extract spherical range image normals and local reflectance contrast:
```bash
python physics_preproc/batch_extract_tracking_to_detection.py \
    --data_path data/kitti_tracking \
    --output_path data/kitti_detection/velodyne_pir
```

### 3. Training
Train the proposed Gated-FiLM model from scratch:
```bash
python tools/train_gated_film.py \
    --cfg_file configs/cfgs_gated_film_pointpillar.yaml \
    --epochs 20 \
    --batch_size 4
```

### 4. Evaluation
Evaluate official KITTI 40-point BEV mAP, Precision, Recall, and F1-score:
```bash
python tools/eval_gated_film_ap.py \
    --cfg_file configs/cfgs_gated_film_pointpillar.yaml \
    --ckpt experiments/gated_film/checkpoint_epoch_20.pth
```

### 5. Qualitative Visualization
Visualize 3D detections comparing Raw Baseline vs. Gated-FiLM:
```bash
python tools/visualize_3d_predictions.py \
    --frame_id 0004_000152 \
    --baseline_ckpt experiments/baseline/checkpoint_epoch_20.pth \
    --ours_ckpt experiments/gated_film/checkpoint_epoch_20.pth
```

---

## 📊 Precision-Recall Frontier

![PR Frontier](docs/fig3_pr_frontier_comparison.png)

---

## 📜 Citation

If you find this code or research useful in your work, please cite:

```bibtex
@article{liu2026rethinking,
  title={Rethinking Physical Intensity Rectification in Mechanical Scanning LiDAR 3D Detection: An Empirical Anatomy of Failure and a Distance-Gated Residual Solution},
  author={Liu, Xiaochuan and Yang, Zhenyuan and Yang, Feng and Zhang, Jianan and Zhao, Quanxiao and Wei, Shuaimin},
  journal={arXiv preprint},
  year={2026}
}
```

## 📄 License
This project is released under the [MIT License](LICENSE).
