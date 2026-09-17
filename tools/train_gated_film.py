#!/usr/bin/env python3
"""
train_gated_film.py
训练终极结合方案：距离门控物理残差调制网络 (Gated-FiLM Residual PointPillars)
结合点子1（距离置信度门控过滤）与点子2（特征级FiLM残差调制保底）
训练集: 1608 帧，验证集: 402 帧，20 Epochs，RTX A6000
"""

import os
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, '/home/uvte/文档/new/OpenPCDet')
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils

def load_to_gpu(batch_dict):
    for key, val in batch_dict.items():
        if isinstance(val, np.ndarray) and key not in ['frame_id', 'metadata', 'calib', 'image_shape']:
            batch_dict[key] = torch.from_numpy(val).float().cuda()
        elif isinstance(val, torch.Tensor):
            batch_dict[key] = val.float().cuda()

def main():
    cfg_file = '/home/uvte/文档/new/cfgs_gated_film_pointpillar.yaml'
    exp_name = 'large_gated_film_pointpillars'
    epochs = 20
    batch_size = 4

    print(f"\n=======================================================")
    print(f"Running Experiment: {exp_name} (Gated-FiLM, Epochs={epochs})")
    print(f"=======================================================")

    out_dir = os.path.join('/home/uvte/文档/new/experiments', exp_name)
    os.makedirs(out_dir, exist_ok=True)
    cfg_from_yaml_file(cfg_file, cfg)

    logger = common_utils.create_logger(os.path.join(out_dir, 'train.log'), rank=0)
    
    # 构建训练集 Loader
    train_set, train_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=batch_size,
        dist=False, workers=4,
        logger=logger,
        training=True
    )

    # 读取 6 通道点云
    for dset in [train_set]:
        dset.root_split_path = dset.root_path / 'training'
        def make_get_lidar_fusion(dataset_inst):
            def get_lidar_fusion(idx):
                bin_path = dataset_inst.root_split_path / 'velodyne_pir' / f"{idx}.bin"
                pts6 = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 6)
                return pts6
            return get_lidar_fusion
        dset.get_lidar = make_get_lidar_fusion(dset)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
    model.cuda()

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {
        'exp_name': exp_name,
        'epochs': [],
        'loss': [],
        'cls_loss': [],
        'loc_loss': [],
        'epoch_times': []
    }

    print(f"[{exp_name}] Start Training on RTX A6000...")
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        tot_loss, cls_l, loc_l, steps = 0.0, 0.0, 0.0, 0

        for batch_dict in train_loader:
            load_to_gpu(batch_dict)
            optimizer.zero_grad()

            ret_dict, tb_dict, _ = model(batch_dict)
            loss = ret_dict['loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

            tot_loss += loss.item()
            if 'rpn_loss_cls' in tb_dict:
                cls_l += float(tb_dict['rpn_loss_cls'])
            if 'rpn_loss_loc' in tb_dict:
                loc_l += float(tb_dict['rpn_loss_loc'])
            steps += 1

        lr_scheduler.step()
        t1 = time.time()
        
        avg_loss = tot_loss / max(steps, 1)
        avg_cls = cls_l / max(steps, 1)
        avg_loc = loc_l / max(steps, 1)
        duration = t1 - t0

        history['epochs'].append(epoch)
        history['loss'].append(avg_loss)
        history['cls_loss'].append(avg_cls)
        history['loc_loss'].append(avg_loc)
        history['epoch_times'].append(duration)

        print(f"[{exp_name}] Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} (Cls: {avg_cls:.4f}, Loc: {avg_loc:.4f}) | {duration:.2f}s")

        if epoch % 5 == 0 or epoch == epochs:
            ckpt_path = os.path.join(out_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'history': history
            }, ckpt_path)

    with open(os.path.join(out_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"Training Completed! Checkpoint saved to {out_dir}")

if __name__ == '__main__':
    main()
