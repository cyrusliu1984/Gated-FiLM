#!/usr/bin/env python3
"""
prepare_standard_kitti_pir.py
Preprocess the official KITTI 3D Object Detection benchmark (7,481 training frames,
official sequence-disjoint 3,712 train / 3,769 val split in OpenPCDet/data/kitti/ImageSets)
to generate:
  - training/velodyne_pir/*.bin         (N, 6) [x, y, z, raw_i, rho_hat, delta_rho]
  - training/velodyne_bounded_pir/*.bin (N, 4) [x, y, z, rho_bounded]
using the fixed Eq. (7) depth-discontinuity filtered PIR modules, and optionally
generate standard OpenPCDet kitti_infos_*.pkl metadata.
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'OpenPCDet'))

from pir_module import PhysicsIntensityRectifier
from pir_bounded_module import BoundedPhysicsIntensityRectifier


def preprocess_velodyne(data_root: Path, overwrite: bool = False, use_torch_gpu: bool = False):
    velo_dir = data_root / 'training' / 'velodyne'
    pir_dir = data_root / 'training' / 'velodyne_pir'
    pir8_dir = data_root / 'training' / 'velodyne_pir8'
    bounded_dir = data_root / 'training' / 'velodyne_bounded_pir'

    if not velo_dir.exists():
        raise FileNotFoundError(
            f"KITTI velodyne directory not found: {velo_dir}\n"
            "Please place official KITTI 3D Object Detection data under --data_root with:\n"
            "  ImageSets/{train.txt,val.txt,test.txt}\n"
            "  training/{velodyne,label_2,calib,image_2}"
        )

    pir_dir.mkdir(parents=True, exist_ok=True)
    pir8_dir.mkdir(parents=True, exist_ok=True)
    bounded_dir.mkdir(parents=True, exist_ok=True)

    rectifier = PhysicsIntensityRectifier()
    bounded_rectifier = BoundedPhysicsIntensityRectifier()

    if use_torch_gpu:
        import torch
        if not torch.cuda.is_available():
            print("[WARN] CUDA not available; falling back to NumPy CPU preprocessing.")
            use_torch_gpu = False
        else:
            rectifier = rectifier.cuda()

    bin_files = sorted(glob.glob(str(velo_dir / '*.bin')))
    print(f"Found {len(bin_files)} velodyne frames in {velo_dir}")
    t0 = time.time()

    for idx, bin_path in enumerate(bin_files, 1):
        stem = Path(bin_path).stem
        pir_out = pir_dir / f"{stem}.bin"
        pir8_out = pir8_dir / f"{stem}.bin"
        bnd_out = bounded_dir / f"{stem}.bin"

        if not overwrite and pir_out.exists() and pir8_out.exists() and bnd_out.exists():
            continue

        pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
        if overwrite or not pir_out.exists() or not pir8_out.exists():
            if use_torch_gpu:
                import torch
                pts_t = torch.from_numpy(pts).cuda()
                aug8 = rectifier.forward_torch(pts_t, return_observables=True).cpu().numpy()
            else:
                aug8 = rectifier.forward_numpy(pts, return_observables=True)
            if overwrite or not pir8_out.exists():
                aug8.tofile(str(pir8_out))
            if overwrite or not pir_out.exists():
                aug8[:, :6].astype(np.float32).tofile(str(pir_out))

        if overwrite or not bnd_out.exists():
            bnd4 = bounded_rectifier.forward_numpy(pts)
            bnd4.tofile(str(bnd_out))

        if idx % 500 == 0 or idx == len(bin_files):
            elapsed = time.time() - t0
            print(f"Processed {idx}/{len(bin_files)} frames ({elapsed:.1f}s)")


def generate_kitti_infos(data_root: Path, workers: int = 4):
    import yaml
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import create_kitti_infos

    cfg_path = PROJECT_ROOT / 'OpenPCDet' / 'tools' / 'cfgs' / 'dataset_configs' / 'kitti_dataset.yaml'
    with open(cfg_path, 'r') as f:
        dataset_cfg = EasyDict(yaml.safe_load(f))

    create_kitti_infos(
        dataset_cfg=dataset_cfg,
        class_names=['Car', 'Pedestrian', 'Cyclist'],
        data_path=data_root,
        save_path=data_root,
        workers=workers,
    )


def main():
    parser = argparse.ArgumentParser(description='Prepare standard KITTI 3D Object Detection PIR features.')
    parser.add_argument('--data_root', type=str, default=str(PROJECT_ROOT / 'OpenPCDet' / 'data' / 'kitti'))
    parser.add_argument('--overwrite', action='store_true', help='Recompute existing PIR .bin files.')
    parser.add_argument('--gpu', action='store_true', help='Use PyTorch CUDA acceleration for 6-ch PIR.')
    parser.add_argument('--create_infos', action='store_true', help='Also run OpenPCDet create_kitti_infos.')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    preprocess_velodyne(data_root, overwrite=args.overwrite, use_torch_gpu=args.gpu)
    if args.create_infos:
        generate_kitti_infos(data_root, workers=args.workers)


if __name__ == '__main__':
    main()
