#!/usr/bin/env python3
"""
batch_extract_tracking_to_detection.py
Convert KITTI Tracking sequences to KITTI Detection format with a STRICT
SEQUENCE-DISJOINT train/val split (eliminating frame-level temporal data leakage).
Balanced default validation routes: 0002, 0006, 0011, 0016, 0018
  (~18% frames, ~26% Car, ~21% Pedestrian, ~18% Cyclist, 0% sequence overlap).
Generates:
  - training/velodyne/*.bin             (N, 4) raw [x, y, z, I]
  - training/velodyne_pir/*.bin         (N, 6) [x, y, z, I, rho_hat, delta_rho]
  - training/velodyne_pir8/*.bin        (N, 8) [x, y, z, I, rho_hat, delta_rho, cos_theta, normal_conf]
  - training/velodyne_bounded_pir/*.bin (N, 4) [x, y, z, rho_bounded]
And optionally runs OpenPCDet create_kitti_infos.
"""

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'OpenPCDet'))

from pir_module import PhysicsIntensityRectifier
from pir_bounded_module import BoundedPhysicsIntensityRectifier

DEFAULT_VAL_SEQUENCES = {'0002', '0006', '0011', '0016', '0018'}


def convert_tracking_to_detection(
    zip_dir: Path,
    dst_root: Path,
    sequences=None,
    val_sequences=None,
    sample_stride: int = 2,
    overwrite: bool = False,
    use_gpu: bool = False,
):
    val_seq_set = set(val_sequences) if val_sequences is not None else set(DEFAULT_VAL_SEQUENCES)

    train_velo = dst_root / 'training' / 'velodyne'
    train_velo_pir = dst_root / 'training' / 'velodyne_pir'
    train_velo_pir8 = dst_root / 'training' / 'velodyne_pir8'
    train_velo_bnd = dst_root / 'training' / 'velodyne_bounded_pir'
    train_label = dst_root / 'training' / 'label_2'
    train_calib = dst_root / 'training' / 'calib'
    train_img = dst_root / 'training' / 'image_2'
    imgsets_dir = dst_root / 'ImageSets'

    for d in [train_velo, train_velo_pir, train_velo_pir8, train_velo_bnd, train_label, train_calib, train_img, imgsets_dir]:
        d.mkdir(parents=True, exist_ok=True)

    rectifier = PhysicsIntensityRectifier()
    bounded_rectifier = BoundedPhysicsIntensityRectifier()

    if use_gpu:
        import torch
        if torch.cuda.is_available():
            rectifier = rectifier.cuda()
        else:
            use_gpu = False

    velo_zip = zipfile.ZipFile(zip_dir / 'data_tracking_velodyne.zip')
    calib_zip = zipfile.ZipFile(zip_dir / 'data_tracking_calib.zip')
    label_zip = zipfile.ZipFile(zip_dir / 'data_tracking_label_2.zip')
    img_zip = zipfile.ZipFile(zip_dir / 'data_tracking_image_2.zip')

    if sequences is None:
        training_bins = [f for f in velo_zip.namelist() if f.startswith('training/velodyne/') and f.endswith('.bin')]
        sequences = sorted(list(set(f.split('/')[2] for f in training_bins)))

    train_ids, val_ids = [], []
    t0 = time.time()
    print(f"Converting {len(sequences)} sequences (stride={sample_stride}, gpu={use_gpu}); val sequences={sorted(val_seq_set)}")

    for seq in sequences:
        label_file = f"training/label_02/{seq}.txt"
        labels_by_frame = {}
        if label_file in label_zip.namelist():
            for line in label_zip.read(label_file).decode('utf-8').splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                frame_idx = int(parts[0])
                labels_by_frame.setdefault(frame_idx, []).append(' '.join(parts[2:]))

        calib_raw = calib_zip.read(f"training/calib/{seq}.txt").decode('utf-8').splitlines()
        calib_dict = {}
        for line in calib_raw:
            parts = line.strip().split(':')
            if len(parts) == 2:
                calib_dict[parts[0].strip()] = parts[1].strip()
            else:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    calib_dict[parts[0].strip()] = parts[1].strip()

        calib_formatted = (
            f"P0: {calib_dict.get('P0', '')}\n"
            f"P1: {calib_dict.get('P1', '')}\n"
            f"P2: {calib_dict.get('P2', '')}\n"
            f"P3: {calib_dict.get('P3', '')}\n"
            f"R0_rect: {calib_dict.get('R_rect', calib_dict.get('R0_rect', ''))}\n"
            f"Tr_velo_to_cam: {calib_dict.get('Tr_velo_cam', calib_dict.get('Tr_velo_to_cam', ''))}\n"
            f"Tr_imu_to_velo: {calib_dict.get('Tr_imu_velo', calib_dict.get('Tr_imu_to_velo', ''))}\n"
        )

        seq_prefix = f"training/velodyne/{seq}/"
        bin_names = sorted(f for f in velo_zip.namelist() if f.startswith(seq_prefix) and f.endswith('.bin'))
        sampled_bins = bin_names[::sample_stride]
        target_list = val_ids if seq in val_seq_set else train_ids
        split_tag = 'VAL' if seq in val_seq_set else 'TRAIN'
        print(f"Sequence {seq} [{split_tag}]: extracting {len(sampled_bins)} / {len(bin_names)} frames ({time.time()-t0:.1f}s)")

        for bin_name in sampled_bins:
            sub_id = os.path.basename(bin_name).replace('.bin', '')
            frame_num = int(sub_id)
            global_id = f"{seq}_{sub_id}"
            target_list.append(global_id)

            velo_dst = train_velo / f"{global_id}.bin"
            pir_dst = train_velo_pir / f"{global_id}.bin"
            pir8_dst = train_velo_pir8 / f"{global_id}.bin"
            bnd_dst = train_velo_bnd / f"{global_id}.bin"

            need_pts = overwrite or (not velo_dst.exists()) or (not pir_dst.exists()) or (not pir8_dst.exists()) or (not bnd_dst.exists())
            if need_pts:
                pts = np.frombuffer(velo_zip.read(bin_name), dtype=np.float32).reshape(-1, 4)
                if overwrite or not velo_dst.exists():
                    pts.tofile(str(velo_dst))
                if overwrite or not pir_dst.exists() or not pir8_dst.exists():
                    if use_gpu:
                        import torch
                        aug8 = rectifier.forward_torch(torch.from_numpy(pts).cuda(), return_observables=True).cpu().numpy()
                    else:
                        aug8 = rectifier.forward_numpy(pts, return_observables=True)
                    if overwrite or not pir8_dst.exists():
                        aug8.tofile(str(pir8_dst))
                    if overwrite or not pir_dst.exists():
                        aug8[:, :6].astype(np.float32).tofile(str(pir_dst))
                if overwrite or not bnd_dst.exists():
                    bounded_rectifier.forward_numpy(pts).tofile(str(bnd_dst))

            calib_dst = train_calib / f"{global_id}.txt"
            if overwrite or not calib_dst.exists():
                calib_dst.write_text(calib_formatted)

            label_dst = train_label / f"{global_id}.txt"
            if overwrite or not label_dst.exists():
                raw_lines = labels_by_frame.get(frame_num, [])
                valid_objs = [l for l in raw_lines if not l.startswith('DontCare')]
                dontcares = [l for l in raw_lines if l.startswith('DontCare')]
                sorted_lines = valid_objs + dontcares
                label_dst.write_text('\n'.join(sorted_lines) + ('\n' if sorted_lines else ''))

            img_dst = train_img / f"{global_id}.png"
            if overwrite or not img_dst.exists():
                img_path_in_zip = f"training/image_02/{seq}/{sub_id}.png"
                if img_path_in_zip in img_zip.namelist():
                    img_dst.write_bytes(img_zip.read(img_path_in_zip))

    # Strict sequence-disjoint split (ZERO temporal leakage between train and val)
    assert set(train_ids).isdisjoint(set(val_ids))
    (imgsets_dir / 'train.txt').write_text('\n'.join(train_ids) + '\n')
    (imgsets_dir / 'val.txt').write_text('\n'.join(val_ids) + '\n')
    (imgsets_dir / 'trainval.txt').write_text('\n'.join(train_ids + val_ids) + '\n')
    (imgsets_dir / 'test.txt').write_text('')

    print(f"\nSequence-disjoint conversion done in {time.time()-t0:.1f}s: Train={len(train_ids)} frames | Val={len(val_ids)} frames.")


def generate_kitti_infos(dst_root: Path, workers: int = 4):
    import yaml
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import create_kitti_infos

    cfg_path = PROJECT_ROOT / 'OpenPCDet' / 'tools' / 'cfgs' / 'dataset_configs' / 'kitti_dataset.yaml'
    with open(cfg_path, 'r') as f:
        dataset_cfg = EasyDict(yaml.safe_load(f))

    create_kitti_infos(
        dataset_cfg=dataset_cfg,
        class_names=['Car', 'Pedestrian', 'Cyclist'],
        data_path=dst_root,
        save_path=dst_root,
        workers=workers,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sequence-disjoint KITTI Tracking extraction.')
    parser.add_argument('--zip_dir', type=str, required=True, help='Directory containing data_tracking_*.zip')
    parser.add_argument('--dst_root', type=str, required=True, help='Output KITTI detection directory')
    parser.add_argument('--sample_stride', type=int, default=2)
    parser.add_argument('--val_sequences', nargs='+', default=sorted(DEFAULT_VAL_SEQUENCES))
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--create_infos', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    convert_tracking_to_detection(
        zip_dir=Path(args.zip_dir),
        dst_root=Path(args.dst_root),
        val_sequences=args.val_sequences,
        sample_stride=args.sample_stride,
        overwrite=args.overwrite,
        use_gpu=args.gpu,
    )
    if args.create_infos:
        generate_kitti_infos(Path(args.dst_root), workers=args.workers)
