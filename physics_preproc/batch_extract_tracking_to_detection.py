#!/usr/bin/env python3
"""
batch_extract_tracking_to_detection.py
批量遍历全量 21 个真实道路驾驶序列 (0000 ~ 0020)，
以均匀时间步长采样提取超过 2,000 帧高多样性雷达点云，
无损转换为标准的 KITTI Detection 数据集格式，并直接执行 PIR 物理反射率反演增强。
"""

import os
import zipfile
import numpy as np
from pir_module import PhysicsIntensityRectifier

def convert_tracking_to_detection(sequences=None, sample_stride=4):
    dst_root = '/home/uvte/文档/new/data/kitti_detection'
    train_velo = os.path.join(dst_root, 'training', 'velodyne')
    train_velo_pir = os.path.join(dst_root, 'training', 'velodyne_pir')
    train_label = os.path.join(dst_root, 'training', 'label_2')
    train_calib = os.path.join(dst_root, 'training', 'calib')
    train_img = os.path.join(dst_root, 'training', 'image_2')
    imgsets_dir = os.path.join(dst_root, 'ImageSets')
    
    os.makedirs(train_velo, exist_ok=True)
    os.makedirs(train_velo_pir, exist_ok=True)
    os.makedirs(train_label, exist_ok=True)
    os.makedirs(train_calib, exist_ok=True)
    os.makedirs(train_img, exist_ok=True)
    os.makedirs(imgsets_dir, exist_ok=True)

    rectifier = PhysicsIntensityRectifier()

    velo_zip = zipfile.ZipFile('/home/uvte/文档/new/data/data_tracking_velodyne.zip')
    calib_zip = zipfile.ZipFile('/home/uvte/文档/new/data/data_tracking_calib.zip')
    label_zip = zipfile.ZipFile('/home/uvte/文档/new/data/data_tracking_label_2.zip')
    img_zip = zipfile.ZipFile('/home/uvte/文档/new/data/data_tracking_image_2.zip')

    if sequences is None:
        training_bins = [f for f in velo_zip.namelist() if f.startswith('training/velodyne/') and f.endswith('.bin')]
        sequences = sorted(list(set([f.split('/')[2] for f in training_bins])))

    all_ids = []
    print(f"Starting FULL conversion for all {len(sequences)} sequences: {sequences} (sample_stride={sample_stride})...")

    for seq in sequences:
        # 1. 解析标注并确保 DontCare 排序在最后 (严格符合 KITTI 规范)
        label_file = f"training/label_02/{seq}.txt"
        labels_by_frame = {}
        if label_file in label_zip.namelist():
            lines = label_zip.read(label_file).decode('utf-8').splitlines()
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                frame_idx = int(parts[0])
                obj_line = ' '.join(parts[2:])
                if frame_idx not in labels_by_frame:
                    labels_by_frame[frame_idx] = []
                labels_by_frame[frame_idx].append(obj_line)

        # 2. 读取并格式化该序列的标定 calib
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

        # 3. 读取该序列的点云文件
        seq_prefix = f"training/velodyne/{seq}/"
        bin_names = sorted([f for f in velo_zip.namelist() if f.startswith(seq_prefix) and f.endswith('.bin')])
        
        sampled_bins = bin_names[::sample_stride]
        print(f"Sequence {seq}: extracting {len(sampled_bins)} frames (out of {len(bin_names)})...")

        for bin_name in sampled_bins:
            sub_id = os.path.basename(bin_name).replace('.bin', '')
            frame_num = int(sub_id)
            global_id = f"{seq}_{sub_id}"
            all_ids.append(global_id)

            velo_dst_path = os.path.join(train_velo, f"{global_id}.bin")
            pir_dst_path = os.path.join(train_velo_pir, f"{global_id}.bin")
            
            # 如果已存在则无需重复解压和计算
            if not os.path.exists(velo_dst_path) or not os.path.exists(pir_dst_path):
                bin_data = velo_zip.read(bin_name)
                pts = np.frombuffer(bin_data, dtype=np.float32).reshape(-1, 4)
                pts.tofile(velo_dst_path)

                aug_pts = rectifier.forward_numpy(pts)
                aug_pts.tofile(pir_dst_path)

            calib_dst_path = os.path.join(train_calib, f"{global_id}.txt")
            if not os.path.exists(calib_dst_path):
                with open(calib_dst_path, 'w') as f:
                    f.write(calib_formatted)

            label_dst_path = os.path.join(train_label, f"{global_id}.txt")
            if not os.path.exists(label_dst_path):
                raw_lines = labels_by_frame.get(frame_num, [])
                valid_objs = [l for l in raw_lines if not l.startswith('DontCare')]
                dontcares = [l for l in raw_lines if l.startswith('DontCare')]
                sorted_lines = valid_objs + dontcares
                with open(label_dst_path, 'w') as f:
                    f.write('\n'.join(sorted_lines) + ('\n' if sorted_lines else ''))

            img_dst_path = os.path.join(train_img, f"{global_id}.png")
            if not os.path.exists(img_dst_path):
                img_path_in_zip = f"training/image_02/{seq}/{sub_id}.png"
                if img_path_in_zip in img_zip.namelist():
                    with open(img_dst_path, 'wb') as f:
                        f.write(img_zip.read(img_path_in_zip))

    # 4. 划分训练集与验证集 (80% train, 20% val)
    np.random.seed(42)
    shuffled_ids = np.random.permutation(all_ids).tolist()
    split_idx = int(len(shuffled_ids) * 0.8)
    train_ids = shuffled_ids[:split_idx]
    val_ids = shuffled_ids[split_idx:]

    with open(os.path.join(imgsets_dir, 'train.txt'), 'w') as f:
        f.write('\n'.join(train_ids) + '\n')
    with open(os.path.join(imgsets_dir, 'val.txt'), 'w') as f:
        f.write('\n'.join(val_ids) + '\n')
    with open(os.path.join(imgsets_dir, 'trainval.txt'), 'w') as f:
        f.write('\n'.join(shuffled_ids) + '\n')

    print(f"\n=======================================================")
    print(f"FULL Conversion Done! Total {len(all_ids)} frames.")
    print(f"Train set: {len(train_ids)} frames | Val set: {len(val_ids)} frames.")
    print(f"=======================================================")

if __name__ == '__main__':
    convert_tracking_to_detection(sequences=None, sample_stride=4)
