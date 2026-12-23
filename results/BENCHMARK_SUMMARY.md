## Main Official KITTI 3D & BEV R40 Benchmark (Sequence-Disjoint Val)

| Backbone | Variant | Seeds | Car 3D Easy | Car 3D Mod | Car 3D Hard | Car BEV Mod | Ped 3D Mod | Cyc 3D Mod | RotBEV@0.7 F1 | Near Rec | Far Rec | FP | E2E ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PointPillars | Raw Baseline (PillarVFE) | 3 | 77.10 ± 2.57 | 53.01 ± 0.85 | 48.91 ± 1.33 | 68.57 ± 0.77 | 26.65 ± 3.37 | 50.18 ± 2.58 | 60.04 ± 0.80 | 83.31 | 25.39 | 637 | 17.4 |
| PointPillars | Direct PIR (Replace) | 1 | 78.64 | 54.11 | 50.72 | 69.02 | 31.95 | 50.57 | 59.90 | 81.99 | 26.38 | 627 | 21.4 |
| PointPillars | Bounded PIR (Clamped) | 1 | 81.21 | 56.03 | 51.81 | 67.67 | 26.75 | 47.20 | 60.19 | 82.24 | 24.80 | 573 | 17.9 |
| PointPillars | Intensity-Hist VFE [Sensors'24] | 1 | 84.88 | 55.58 | 50.78 | 70.98 | 30.72 | 48.36 | 62.07 | 83.85 | 27.16 | 574 | 17.2 |
| PointPillars | SE-Attention Fusion [CVPR'18] | 1 | 75.91 | 53.14 | 48.73 | 67.16 | 37.63 | 54.60 | 60.26 | 83.11 | 26.46 | 619 | 20.9 |
| PointPillars | Early Fusion-6 | 1 | 76.14 | 52.17 | 47.62 | 68.98 | 32.49 | 52.98 | 60.70 | 83.11 | 25.07 | 603 | 19.1 |
| PointPillars | Gated-FiLM v1 (Monotonic) | 3 | 77.92 ± 4.05 | 53.25 ± 2.93 | 48.71 ± 2.74 | 68.93 ± 1.10 | 28.67 ± 4.78 | 47.98 ± 0.78 | 61.34 ± 0.96 | 83.02 | 26.81 | 570 | 20.9 |
| PointPillars | PURM-Pillar (Unbounded v1) | 3 | 75.26 ± 4.56 | 51.59 ± 4.11 | 47.62 ± 3.63 | 67.58 ± 1.55 | 31.50 ± 6.20 | 48.23 ± 1.55 | 60.51 ± 0.72 | 82.36 | 25.62 | 577 | 26.6 |
| PointPillars | PURM (Bounded+Softplus, Ours) | 3 | 75.19 ± 1.02 | 50.31 ± 1.13 | 46.82 ± 1.61 | 67.23 ± 0.57 | 23.25 ± 3.70 | 47.64 ± 3.74 | 60.53 ± 0.77 | 82.98 | 25.59 | 574 | 26.2 |
| PointPillars | Raw Baseline + RadAug | 1 | 81.35 | 54.46 | 49.85 | 69.71 | 27.66 | 48.37 | 60.38 | 82.36 | 24.54 | 552 | 17.8 |
| PointPillars | Gated-FiLM v1 + RadAug | 1 | 79.97 | 54.08 | 49.46 | 67.89 | 31.97 | 42.94 | 60.37 | 81.86 | 26.20 | 557 | 21.7 |
| PointPillars | PURM-Pillar v1 + RadAug | 3 | 73.37 ± 3.24 | 50.02 ± 1.60 | 46.67 ± 2.14 | 67.16 ± 0.54 | 25.82 ± 4.95 | 47.91 ± 2.07 | 59.92 ± 0.50 | 81.33 | 26.38 | 609 | 26.4 |
| PointPillars | PURM + RadAug (Ours) | 1 | 75.49 | 50.81 | 47.96 | 67.25 | 31.83 | 50.12 | 59.74 | 83.73 | 25.07 | 672 | 26.1 |
| SECOND | Raw Baseline (MeanVFE) | 3 | 85.35 ± 4.43 | 57.36 ± 2.37 | 54.09 ± 1.99 | 70.93 ± 2.06 | 42.74 ± 1.80 | 50.25 ± 5.16 | 62.45 ± 0.75 | 82.03 | 19.94 | 423 | 23.4 |
| SECOND | PURM-Voxel v1 (Unbounded) | 1 | 83.72 | 54.71 | 50.36 | 72.50 | 41.93 | 44.48 | 62.87 | 82.11 | 18.95 | 397 | 30.3 |
| SECOND | PURM-Voxel v2 (Bounded+Softplus) | 3 | 87.41 ± 0.50 | 57.47 ± 0.26 | 53.53 ± 0.33 | 73.01 ± 1.06 | 42.58 ± 1.18 | 47.13 ± 3.34 | 63.37 ± 0.72 | 82.40 | 20.35 | 382 | 30.5 |
| CenterPoint | Raw Baseline (MeanVFE) | 1 | 87.53 | 63.20 | 60.49 | 78.76 | 45.76 | 60.44 | 69.71 | 87.95 | 27.34 | 457 | 31.1 |
| CenterPoint | PURM-Voxel (Ours) | 1 | 90.37 | 64.57 | 61.52 | 75.71 | 39.52 | 62.98 | 68.24 | 86.83 | 27.77 | 425 | 39.4 |

### Learned Physics Parameters (PURM Variants)
- **PointPillars / PURM-Pillar (Unbounded v1)** (n=3): $\alpha_\phi=0.976 ± 0.042$, $\kappa_\phi=0.834 ± 0.032$, $\sigma_I=0.0876 ± 0.0034$, $\sigma_\theta=0.1479 ± 0.0204$
- **PointPillars / PURM (Bounded+Softplus, Ours)** (n=3): $\alpha_\phi=0.900 ± 0.139$, $\kappa_\phi=0.859 ± 0.022$, $\sigma_I=0.0977 ± 0.0169$, $\sigma_\theta=0.1205 ± 0.0189$
- **PointPillars / PURM-Pillar v1 + RadAug** (n=3): $\alpha_\phi=0.977 ± 0.037$, $\kappa_\phi=0.854 ± 0.008$, $\sigma_I=0.0809 ± 0.0100$, $\sigma_\theta=0.1790 ± 0.0043$
- **PointPillars / PURM + RadAug (Ours)** (n=1): $\alpha_\phi=1.391$, $\kappa_\phi=0.881$, $\sigma_I=0.1184$, $\sigma_\theta=0.1638$
- **SECOND / PURM-Voxel v1 (Unbounded)** (n=1): $\alpha_\phi=1.272$, $\kappa_\phi=0.682$, $\sigma_I=0.0741$, $\sigma_\theta=0.0814$
- **SECOND / PURM-Voxel v2 (Bounded+Softplus)** (n=3): $\alpha_\phi=1.380 ± 0.206$, $\kappa_\phi=0.839 ± 0.021$, $\sigma_I=0.1093 ± 0.0566$, $\sigma_\theta=0.0811 ± 0.0330$
- **CenterPoint / PURM-Voxel (Ours)** (n=1): $\alpha_\phi=1.109$, $\kappa_\phi=0.794$, $\sigma_I=0.0766$, $\sigma_\theta=0.1160$

## Zero-Retraining Radiometric Corruption Robustness (Car 3D Mod R40 / Retention)

| Variant | Clean | Fog Mild | Fog Heavy | AGC Dark | AGC Bright | Shot Noise | Dark Albedo | Mean Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PointPillars: Raw Baseline (PillarVFE) | 53.38 | 50.92 (95.4%) | 51.13 (95.8%) | 50.99 (95.5%) | 38.00 (71.2%) | 53.19 (99.6%) | 50.62 (94.8%) | 92.1% |
| PointPillars: Direct PIR (Replace) | 54.11 | 56.43 (104.3%) | 56.78 (104.9%) | 57.27 (105.8%) | 52.68 (97.4%) | 54.13 (100.0%) | 57.41 (106.1%) | 103.1% |
| PointPillars: Intensity-Hist VFE [Sensors'24] | 55.58 | 53.46 (96.2%) | 52.96 (95.3%) | 54.36 (97.8%) | 44.31 (79.7%) | 54.92 (98.8%) | 54.51 (98.1%) | 94.3% |
| PointPillars: SE-Attention Fusion [CVPR'18] | 53.14 | 53.43 (100.5%) | 51.39 (96.7%) | 52.60 (99.0%) | 48.43 (91.1%) | 53.36 (100.4%) | 53.44 (100.6%) | 98.1% |
| PointPillars: Gated-FiLM v1 (Monotonic) | 55.98 | 56.75 (101.4%) | 54.45 (97.3%) | 56.74 (101.4%) | 34.74 (62.1%) | 54.09 (96.6%) | 56.10 (100.2%) | 93.1% |
| PointPillars: PURM-Pillar (Unbounded v1) | 56.32 | 53.55 (95.1%) | 53.31 (94.7%) | 53.01 (94.1%) | 30.26 (53.7%) | 56.60 (100.5%) | 53.16 (94.4%) | 88.7% |
| PointPillars: PURM (Bounded+Softplus, Ours) | 51.08 | 51.24 (100.3%) | 52.01 (101.8%) | 51.22 (100.3%) | 36.41 (71.3%) | 51.48 (100.8%) | 51.65 (101.1%) | 95.9% |
| PointPillars: Raw Baseline + RadAug | 54.46 | 55.95 (102.7%) | 55.67 (102.2%) | 55.62 (102.1%) | 53.80 (98.8%) | 54.85 (100.7%) | 55.56 (102.0%) | 101.4% |
| PointPillars: Gated-FiLM v1 + RadAug | 54.08 | 55.67 (103.0%) | 55.89 (103.4%) | 55.60 (102.8%) | 52.37 (96.9%) | 54.35 (100.5%) | 55.95 (103.5%) | 101.7% |
| PointPillars: PURM-Pillar v1 + RadAug | 51.80 | 52.84 (102.0%) | 52.80 (101.9%) | 54.01 (104.3%) | 52.30 (101.0%) | 53.85 (104.0%) | 54.31 (104.8%) | 103.0% |
| PointPillars: PURM + RadAug (Ours) | 50.81 | 52.18 (102.7%) | 54.99 (108.2%) | 51.47 (101.3%) | 49.79 (98.0%) | 51.19 (100.8%) | 53.83 (106.0%) | 102.8% |
| SECOND: Raw Baseline (MeanVFE) | 55.63 | 55.66 (100.1%) | 55.65 (100.0%) | 55.59 (99.9%) | 55.83 (100.4%) | 55.63 (100.0%) | 55.62 (100.0%) | 100.1% |
| SECOND: PURM-Voxel v1 (Unbounded) | 54.71 | 55.04 (100.6%) | 55.94 (102.2%) | 55.26 (101.0%) | 54.22 (99.1%) | 54.75 (100.1%) | 55.32 (101.1%) | 100.7% |
| SECOND: PURM-Voxel v2 (Bounded+Softplus) | 57.22 | 57.12 (99.8%) | 56.99 (99.6%) | 57.04 (99.7%) | 57.47 (100.4%) | 56.76 (99.2%) | 57.04 (99.7%) | 99.7% |
| CenterPoint: Raw Baseline (MeanVFE) | 63.20 | 63.52 (100.5%) | 63.36 (100.2%) | 63.31 (100.2%) | 62.68 (99.2%) | 63.18 (100.0%) | 63.41 (100.3%) | 100.1% |
| CenterPoint: PURM-Voxel (Ours) | 64.57 | 64.92 (100.5%) | 64.90 (100.5%) | 64.76 (100.3%) | 60.13 (93.1%) | 64.67 (100.2%) | 65.03 (100.7%) | 99.2% |
