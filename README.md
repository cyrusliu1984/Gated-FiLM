# Physics-Uncertainty-Guided Radiometric Modulation (PURM) for 3D LiDAR Object Detection

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **"Physics-Uncertainty-Guided Radiometric Modulation for Backbone-Agnostic and Robust 3D LiDAR Object Detection"** (including stabilized **PURM-Voxel v2**, **PURM-Pillar**, and monotonic **Gated-FiLM v1**).

---

## Overview

Raw LiDAR intensity encodes surface reflectance cues complementary to 3D geometry, but measured returns vary strongly with range, incidence angle, sensor automatic gain control (AGC), and non-Lambertian retro-reflection. Offline analytical Physical Intensity Rectification (PIR) amplifies long-range photodiode noise and becomes unstable near depth discontinuities and retro-reflectors.

**PURM** links differentiable radiometric calibration with 3D feature learning through three coupled modules:

1. **GPU-Vectorized Range-Image Observables (`physics_preproc/pir_module.py`)**: Extracts 8-channel observables (`[x, y, z, I_raw, rho_hat, delta_rho, cos_theta, normal_conf]`) with an adaptive depth-discontinuity filter (Eq. 4) in **2.01 ms** per 100k-point scan on an RTX A6000.
2. **Differentiable Mixture Calibration & Factorized Uncertainty Gating (`pcdet_models/vfe/physics_uncertainty_modulator.py`, `monotonic_gate.py`)**: Learns range/incidence exponents ($\alpha_\phi, \kappa_\phi$), a zero-initialized AGC residual, and a diffuse-versus-retro-reflective mixture gate ($\pi_{\text{retro}}$), gated by a structurally monotonic distance prior (ReLU v1 / non-dying Softplus v2) multiplied by first-order error-propagation variance cues.
3. **Zero-Initialized Backbone-Agnostic FiLM Integration (`pcdet_models/vfe/purm_vfe.py`)**: Guarantees exact equivalence to the base encoder (`PillarVFE` / `MeanVFE`) at initialization ($t = 0$) across **PointPillars** (2D pillar), **SECOND** (sparse 3D anchor-based), and **CenterPoint** (sparse 3D anchor-free).

![PURM Architecture](docs/fig2_purm_architecture.png)

---

## Key Benchmark Results (Strict Sequence-Disjoint KITTI Split)

Evaluated on **714 completely unseen validation scans** across 5 held-out routes (`0002, 0006, 0011, 0016, 0018`, zero spatial/temporal overlap with the 3,293 training scans across 16 routes) using official OpenPCDet rotated 3D & BEV AP@R40 metrics. Full tables are archived in [`results/BENCHMARK_SUMMARY.md`](results/BENCHMARK_SUMMARY.md).

### Main Detection Results (Official KITTI R40 & Unified RotBEV@0.70 Diagnostics)

| Backbone | Method | Seeds | Car 3D Easy | Car 3D Mod | Car 3D Hard | Car BEV Mod | RotBEV F1 | Far Rec | FP | E2E (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PointPillars** | Raw Baseline (`PillarVFE`) | 3 | 77.10 ± 2.57 | 53.01 ± 0.85 | 48.91 ± 1.33 | 68.57 ± 0.77 | 60.04 ± 0.80 | 25.39 | 637 | 17.4 |
| PointPillars | Early Fusion-6 | 1 | 76.14 | 52.17 | 47.62 | 68.98 | 60.70 | 25.07 | 603 | 19.1 |
| PointPillars | SE-Attention [CVPR'18] | 1 | 75.91 | 53.14 | 48.73 | 67.16 | 60.26 | 26.46 | 619 | 20.9 |
| PointPillars | Intensity-Hist [Sensors'24] | 1 | **84.88** | 55.58 | 50.78 | **70.98** | **62.07** | **27.16** | 574 | **17.2** |
| PointPillars | **Gated-FiLM v1 (Monotonic)** | 3 | 77.92 ± 4.05 | 53.25 ± 2.93 | 48.71 ± 2.74 | 68.93 ± 1.10 | 61.34 ± 0.96 | 26.81 | **570** | 20.9 |
| PointPillars | **PURM-Pillar (v1, peak 56.32)** | 3 | 75.26 ± 4.56 | 51.59 ± 4.11 | 47.62 ± 3.63 | 67.58 ± 1.55 | 60.51 ± 0.72 | 25.62 | 577 | 26.6 |
| **SECOND** | Raw Baseline (`MeanVFE`) | 3 | 85.35 ± 4.43 | 57.36 ± 2.37 | **54.09 ± 1.99** | 70.93 ± 2.06 | 62.45 ± 0.75 | 19.94 | 423 | **23.4** |
| SECOND | PURM-Voxel v1 (Unbounded+ReLU) | 1 | 83.72 | 54.71 | 50.36 | 72.50 | 62.87 | 18.95 | 397 | 30.3 |
| **SECOND** | **PURM-Voxel v2 (Bounded+Softplus)** | **3** | **87.41 ± 0.50** | **57.47 ± 0.26** | 53.53 ± 0.33 | **73.01 ± 1.06** | **63.37 ± 0.72** | **20.35** | **382** | 30.5 |
| **CenterPoint** | Raw Baseline (FP32) | 1 | 87.53 | 63.20 | 60.49 | **78.76** | **69.71** | 27.34 | 457 | **31.1** |
| **CenterPoint** | **PURM-Voxel v2 (Ours, FP32)** | **1** | **90.37** | **64.57** | **61.52** | 75.71 | 68.24 | **27.77** | **425** | 39.4 |

### Zero-Retraining Radiometric Robustness & Gate Dynamics

- **`SECOND + PURM-Voxel v2`** beats SECOND Baseline under **all six** radiometric corruptions (`56.76–57.47%` vs. `55.59–55.83%`, `99.7%` mean retention) and cuts three-seed Car 3D Moderate s.d. **9.1-fold** (`2.37% → 0.26%`).
- **`CenterPoint + PURM-Voxel v2`** beats CenterPoint Baseline on **5 of 6** corruptions (`64.67–65.03%`).
- **`RadAug`** (physics-consistent radiometric training augmentation) eliminates 2D brightening collapse on PointPillars, raising `AGC Bright` retention from **53.7% → 101.0%** (`103.0%` mean retention).

![Monotonic Gate Curves](docs/fig_monotonic_gate_curve.png)
![Radiometric Robustness](docs/fig5_radiometric_robustness.png)

---

## Repository Structure

```text
Gated-FiLM/
├── pcdet_models/vfe/      # PURM, MonotonicDistanceGate (ReLU/Softplus), Gated-FiLM & external VFE baselines
├── physics_preproc/       # GPU/CPU PIR 8-ch observable extractor & strict sequence-disjoint KITTI builders
├── configs/               # All 16 portable YAML configs (PointPillars, SECOND v1/v2, CenterPoint, Voxel-RCNN)
├── tools/                 # Unified multi-seed trainer (+ RadAug), official KITTI evaluator, robustness & plotting
├── scripts/               # OpenPCDet installer & reproducible GPU benchmark scripts
├── tests/                 # Standalone unit tests (run without OpenPCDet or GPU)
├── results/               # Verified benchmark summary & qualitative frame metadata
└── docs/                  # Publication figures
```

---

## Quick Start

### 1. Environment & Standalone Verification
```bash
git clone https://github.com/cyrusliu1984/Gated-FiLM.git
cd Gated-FiLM

conda create -n purm python=3.8 -y
conda activate purm
pip install -r requirements.txt

# Verify all core modules, monotonic gate invariants, PURM gradients, RadAug & configs (CPU, <3s)
python tests/test_p0_fixes.py
python tests/test_p1_upgrades.py
```

### 2. Install Custom VFE Modules into OpenPCDet
```bash
git clone https://github.com/open-mmlab/OpenPCDet.git
# Install OpenPCDet & matching spconv (e.g., pip install spconv-cu118)
bash scripts/install_into_openpcdet.sh ./OpenPCDet
```

### 3. Prepare Sequence-Disjoint KITTI Data
```bash
# Option A: Sequence-disjoint KITTI Tracking split (16 train / 5 unseen val routes)
python physics_preproc/batch_extract_tracking_to_detection.py \
    --zip_dir /path/to/kitti_tracking_zips \
    --output_dir data/kitti_seq_disjoint \
    --use_gpu

# Option B: Standard KITTI 3D Object Detection (3,712 train / 3,769 val)
python physics_preproc/prepare_standard_kitti_pir.py \
    --data_root data/kitti \
    --use_gpu
```

### 4. Training, Official Evaluation & Radiometric Stress Testing
```bash
# Train stabilized SECOND + PURM-Voxel v2
python tools/train_unified.py \
    --variant second_purm_v2 \
    --data_path data/kitti_seq_disjoint \
    --out_root experiments_p1_seq \
    --epochs 25 --batch_size 16 --lr 0.003 --seed 42 --bf16

# Train anchor-free CenterPoint + PURM-Voxel v2 (pure FP32 enforced automatically)
python tools/train_unified.py \
    --variant centerpoint_purm \
    --data_path data/kitti_seq_disjoint \
    --out_root experiments_p1_seq \
    --epochs 25 --batch_size 8 --lr 0.002 --seed 42

# Train PointPillars with physics-consistent radiometric augmentation (--rad_aug)
python tools/train_unified.py \
    --variant purm_pointpillar_radaug \
    --data_path data/kitti_seq_disjoint \
    --out_root experiments_p1_seq \
    --epochs 25 --batch_size 16 --lr 0.003 --seed 42 --bf16 --rad_aug

# Official KITTI 3D/BEV R40 + exact rotated-BEV diagnostics
python tools/eval_unified_kitti.py \
    --variant second_purm_v2 \
    --ckpt experiments_p1_seq/second_purm_v2_r30_seed42/checkpoint_epoch_25.pth \
    --data_path data/kitti_seq_disjoint \
    --out_json experiments_p1_seq/eval_jsons/seed42/second_purm_v2.json

# Six-corruption zero-retraining radiometric stress test
python tools/eval_radiometric_robustness.py \
    --variant second_purm_v2 \
    --ckpt experiments_p1_seq/second_purm_v2_r30_seed42/checkpoint_epoch_25.pth \
    --data_path data/kitti_seq_disjoint \
    --out_json experiments_p1_seq/robustness/second_purm_v2.json
```

---

## Qualitative Results on Unseen Routes

![Qualitative BEV Comparison](docs/fig6_qualitative_unseen_cases.png)

---

## Acknowledgements

This work was supported by the Sichuan Provincial Science and Technology Achievement Transformation Demonstration Project (Grant No. 2024ZHCG0176, Application No. 24RGZN0011), titled *"Application and Demonstration of Intelligent Fusion Processing for LiDAR Data"*. We thank the Key Laboratory of Laser Intelligent Perception for providing experimental facilities and technical support.

## License

This project is released under the [MIT License](LICENSE).
