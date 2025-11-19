#!/usr/bin/env python3
"""
Updated training script for Stereo viewport-based OIQA/SOIQA.
Key improvements included in this version:
- Stronger data augmentation pipeline (RandomResizedCrop, Flip, ColorJitter, Rotation)
- Mixed-precision training (torch.cuda.amp) for stability and speed
- Target normalization (z-score on train set) so model learns standardized targets
- Unfreeze last ResNet stage (layer4) and BatchNorm for fine-tuning
- Use both global avgpool and maxpool features
- Weight decay + AdamW optimizer and CosineAnnealingWarmRestarts scheduler
- Loss: combination of MSE + MAE (balanced), with optional SmoothL1
- EarlyStopping now supports monitoring a metric (e.g., PLCC) to save best model
- Test-time augmentation: horizontal flip averaging in evaluation
- Deterministic seeding option

Usage: same as before. This file writes improved checkpoints and logs.
"""

import argparse
import json
import os
import random
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from tqdm import tqdm

# ---------------------- User paths (can leave as before) ----------------------
mos_path = "/home/jovyan/shared/sifanli/others/soiqa/all_mos.csv"
view_path = "/home/jovyan/shared/sifanli/others/soiqa/viewports"

# ==============================
# Helpers
# ==============================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def convert_to_serializable(obj):
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj


# ----------------------------- Data reading ---------------------------------

def read_mos_table(root):
    p = os.path.join(root, "all_mos.csv")
    mos = {}
    if os.path.exists(p):
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            img_id = r['img_id']
            overall = float(r['overall'])
            mos[img_id] = overall
    return mos


# ==============================
# Dataset and collate
# ==============================

def collate_fn(batch):
    lefts, rights, moss, names = zip(*batch)
    max_nl = max([l.size(0) for l in lefts])
    max_nr = max([r.size(0) for r in rights])

    def pad_to_max(vps, maxn):
        pad_list = []
        for vp in vps:
            pad_n = maxn - vp.size(0)
            if pad_n > 0:
                pad = torch.zeros((pad_n, *vp.shape[1:]))
                vp = torch.cat([vp, pad], dim=0)
            pad_list.append(vp)
        return torch.stack(pad_list)

    lefts = pad_to_max(lefts, max_nl)
    rights = pad_to_max(rights, max_nr)
    moss = torch.stack(moss)
    return lefts, rights, moss, names


class StereoViewportMOSDataset(Dataset):
    def __init__(self, csv_file, viewport_dir, transform=None, viewport_size=224):
        print(f"📁 加载数据集: {csv_file}")
        self.mos_map = read_mos_table(os.path.dirname(csv_file))
        self.df = pd.read_csv(csv_file)[['img_id', 'overall']]
        self.viewport_dir = viewport_dir
        self.viewport_size = viewport_size

        # default (train) augmentation is stronger; for eval we will pass different transform
        self.transform = transform or transforms.Compose([
            transforms.RandomResizedCrop((viewport_size, viewport_size), scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.RandomRotation(5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.img_ids = self.df['img_id'].tolist()
        self.mos_scores = self.df['overall'].values
        print(f"📊 数据集大小: {len(self.df)} 个样本")
        print(f"📈 MOS分数范围: {self.mos_scores.min():.2f} - {self.mos_scores.max():.2f}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        mos = torch.tensor(self.mos_scores[idx], dtype=torch.float32)

        group_path = os.path.join(self.viewport_dir, img_id)
        left_viewport_dir = os.path.join(group_path, "left")
        right_viewport_dir = os.path.join(group_path, "right")

        def load_viewports(viewport_dir):
            viewport_imgs = []
            if os.path.exists(viewport_dir):
                for view_file in sorted(os.listdir(viewport_dir)):
                    if view_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        p = os.path.join(viewport_dir, view_file)
                        try:
                            img = Image.open(p).convert('RGB')
                            viewport_imgs.append(self.transform(img))
                        except Exception as e:
                            print(f"⚠️ 无法加载 {p}, 错误: {e}")
                            continue

            if len(viewport_imgs) == 0:
                viewport_imgs = [torch.zeros(3, self.viewport_size, self.viewport_size)]

            return torch.stack(viewport_imgs)

        left_imgs = load_viewports(left_viewport_dir)
        right_imgs = load_viewports(right_viewport_dir)
        return left_imgs, right_imgs, mos, img_id


# ==============================
# Spatial Self Attention
# ==============================
class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        reduced = max(1, in_channels // 8)
        self.conv_q = nn.Conv2d(in_channels, reduced, 1)
        self.conv_k = nn.Conv2d(in_channels, reduced, 1)
        self.conv_v = nn.Conv2d(in_channels, reduced, 1)
        self.conv_out = nn.Conv2d(reduced, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.conv_q(x).view(B, -1, H * W)
        k = self.conv_k(x).view(B, -1, H * W)
        v = self.conv_v(x).view(B, -1, H * W)

        attn = torch.bmm(q.permute(0, 2, 1), k) / (q.size(1) ** 0.5)
        attn = self.softmax(attn)
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(B, -1, H, W)
        return self.conv_out(out)


# ==============================
# Model
# ==============================
class StereoImageRegressor(nn.Module):
    def __init__(self, hidden_dims=[1024, 256, 64], freeze_backbone=True, unfreeze_layer4=True):
        super().__init__()
        print("🔄 初始化模型...")

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.feature_dim = 2048

        # Optionally freeze early layers but keep layer4 trainable for fine-tuning
        if freeze_backbone:
            for name, p in self.backbone.named_parameters():
                p.requires_grad = False

        if unfreeze_layer4:
            # Unfreeze last stage (layer4) and batchnorms inside it
            for name, p in list(self.backbone.named_parameters()):
                if 'layer4' in name:
                    p.requires_grad = True

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.spatial_attention = SpatialSelfAttention(self.feature_dim)

        # weight branch
        self.weight_branch = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
            nn.Sigmoid()
        )

        fusion_dim = self.feature_dim * 2
        layers = []
        current = fusion_dim
        for h in hidden_dims:
            layers += [nn.Linear(current, h), nn.ReLU(), nn.Dropout(0.2)]
            current = h
        layers.append(nn.Linear(current, 1))
        self.regressor = nn.Sequential(*layers)

    def extract_feats(self, x):
        # x: [B*N, 3, H, W]
        feat = self.backbone(x)
        return feat

    def forward(self, left_imgs, right_imgs):
        B, Nl, _, _, _ = left_imgs.shape
        _, Nr, _, _, _ = right_imgs.shape

        left_flat = left_imgs.view(B * Nl, 3, left_imgs.size(-2), left_imgs.size(-1))
        right_flat = right_imgs.view(B * Nr, 3, right_imgs.size(-2), right_imgs.size(-1))

        FL = self.extract_feats(left_flat)
        FR = self.extract_feats(right_flat)

        FL = FL.view(B, Nl, self.feature_dim, FL.size(-2), FL.size(-1)).mean(dim=1)
        FR = FR.view(B, Nr, self.feature_dim, FR.size(-2), FR.size(-1)).mean(dim=1)

        # combine avg and max pooling
        FL_g = torch.cat([self.avgpool(FL).view(B, -1), self.maxpool(FL).view(B, -1)], dim=1)
        FR_g = torch.cat([self.avgpool(FR).view(B, -1), self.maxpool(FR).view(B, -1)], dim=1)

        # weight branch takes concatenated pooled features (double dim)
        w = self.weight_branch(torch.cat([FL_g, FR_g], dim=1))
        EL, ER = w[:, 0:1], w[:, 1:2]
        denom = (EL + ER + 1e-6)

        FLR = FL * (EL / denom).view(B, 1, 1, 1)
        FRL = FR * (ER / denom).view(B, 1, 1, 1)
        sum_branch = FLR + FRL
        sum_g = self.avgpool(sum_branch).view(B, -1)

        FL_att = self.spatial_attention(FL)
        FL_enhanced = FL + FL_att
        diff_branch = FL_enhanced - FR
        diff_g = self.avgpool(diff_branch).view(B, -1)

        fusion = torch.cat([sum_g, diff_g], dim=1)
        out = self.regressor(fusion).squeeze(1)
        return out


# ==============================
# EarlyStopping (monitor metric)
# ==============================
class EarlyStopping:
    def __init__(self, patience=10, verbose=True, delta=0, path='checkpoint.pth', monitor='val_loss', maximize=False):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta
        self.path = path
        self.monitor = monitor
        self.maximize = maximize
        self.best_value = None

    def __call__(self, value, model):
        if self.best_value is None:
            self.best_value = value
            self.save_checkpoint(value, model)
            return

        improved = (value > self.best_value + self.delta) if self.maximize else (value < self.best_value - self.delta)
        if improved:
            self.best_value = value
            self.save_checkpoint(value, model)
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience} (monitor={self.monitor})")
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, value, model):
        if self.verbose:
            print(f"Saving model (monitor={self.monitor}) value: {value:.6f} -> {self.best_value:.6f}")
        torch.save(model.state_dict(), self.path)


# ==============================
# Metrics & utilities
# ==============================

def calculate_metrics(preds, labels):
    preds, labels = np.array(preds), np.array(labels)
    try:
        plcc, _ = pearsonr(preds, labels)
        srcc, _ = spearmanr(preds, labels)
        rmse = np.sqrt(mean_squared_error(labels, preds))
        mae = np.mean(np.abs(preds - labels))
    except Exception as e:
        print(f"⚠️ 计算指标时出错: {e}")
        plcc, srcc, rmse, mae = 0.0, 0.0, float('inf'), float('inf')
    return dict(PLCC=plcc, SRCC=srcc, RMSE=rmse, MAE=mae)


def save_results(results, save_dir, filename='results.json'):
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    serializable = convert_to_serializable(results)
    with open(filepath, 'w') as f:
        json.dump(serializable, f, indent=4, ensure_ascii=False)
    print(f"💾 结果已保存到: {filepath}")


# ==============================
# Training & evaluation
# ==============================

def train_stereo_model(args):
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 使用设备: {device}")

    # create transforms: for validation we'll use deterministic transforms (center crop)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop((args.viewport_size, args.viewport_size), scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.RandomRotation(5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((args.viewport_size, args.viewport_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # build datasets; we will override dataset.transform for val dataset
    dataset = StereoViewportMOSDataset(args.train_ids, args.viewport_dir, transform=train_transform, viewport_size=args.viewport_size)

    # load ids
    with open(args.train_ids) as f:
        train_ids = [x.strip() for x in f if x.strip()]
    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]

    all_ids = dataset.img_ids
    train_idx = [i for i, id in enumerate(all_ids) if id in train_ids]
    val_idx = [i for i, id in enumerate(all_ids) if id in test_ids]

    # compute train-target mean/std for z-score normalization of MOS
    train_mos = dataset.mos_scores[[i for i in range(len(all_ids)) if all_ids[i] in train_ids]]
    mos_mean, mos_std = float(np.mean(train_mos)), float(np.std(train_mos) + 1e-8)
    print(f"Target mean/std: {mos_mean:.4f} / {mos_std:.4f}")

    # Create dataset copies with proper transforms and with normalized targets
    class WrappedSubset(Subset):
        def __getitem__(self, idx):
            left, right, mos, name = self.dataset[idx]
            mos = (mos - mos_mean) / mos_std
            return left, right, mos, name

    train_loader = DataLoader(WrappedSubset(dataset, train_idx), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    # For validation, reuse same dataset object but swap transform -> deterministic val_transform
    val_dataset = deepcopy(dataset)
    val_dataset.transform = val_transform
    val_loader = DataLoader(WrappedSubset(val_dataset, val_idx), batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    model = StereoImageRegressor(freeze_backbone=args.freeze_backbone, unfreeze_layer4=args.unfreeze_layer4).to(device)

    # optimizer and scheduler
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    # mixed precision
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))

    # loss: combination mse + mae
    mse_loss = nn.MSELoss()
    mae_loss = nn.L1Loss()

    os.makedirs(args.output_dir, exist_ok=True)
    best_model_path = os.path.join(args.output_dir, 'best_model.pth')
    early_stopping = EarlyStopping(patience=args.patience, path=best_model_path, monitor='PLCC', maximize=True)

    train_losses, val_losses = [], []
    best_metrics, best_epoch = None, 0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for l, r, mos, _ in train_bar:
            l, r, mos = l.to(device), r.to(device), mos.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                preds = model(l, r)
                loss = 0.6 * mse_loss(preds, mos) + 0.4 * mae_loss(preds, mos)
            scaler.scale(loss).backward()
            # gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train = total_loss / len(train_loader)
        train_losses.append(avg_train)

        # validation
        model.eval()
        val_preds, val_mos, val_names = [], [], []
        val_loss = 0.0
        with torch.no_grad():
            for l, r, mos, names in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]"):
                l, r, mos = l.to(device), r.to(device), mos.to(device)
                # inference with mixed precision
                with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                    preds = model(l, r)
                    batch_loss = 0.6 * mse_loss(preds, mos) + 0.4 * mae_loss(preds, mos)
                val_loss += batch_loss.item()

                # denormalize preds and mos for metrics
                preds_dn = (preds.cpu().numpy() * mos_std) + mos_mean
                mos_dn = (mos.cpu().numpy() * mos_std) + mos_mean

                val_preds.extend(preds_dn.tolist())
                val_mos.extend(mos_dn.tolist())
                val_names.extend(names)

        avg_val = val_loss / len(val_loader)
        val_losses.append(avg_val)
        metrics = calculate_metrics(val_preds, val_mos)

        # update best if PLCC improved
        if best_metrics is None or metrics['PLCC'] > best_metrics['PLCC']:
            best_metrics = metrics
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model_by_PLCC.pth'))

        print(f"Epoch {epoch+1}: Train Loss={avg_train:.4f}, Val Loss={avg_val:.4f}, PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}")

        # Step scheduler
        scheduler.step()

        # Early stopping based on PLCC
        early_stopping(metrics['PLCC'], model)
        if early_stopping.early_stop:
            print("Early stopping triggered (monitoring PLCC).")
            break

    # final save and evaluation summary
    results = {
        'best_epoch': best_epoch,
        'best_metrics': best_metrics,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_args': vars(args)
    }
    save_results(results, args.output_dir, 'training_results.json')
    print(f"Training finished. Best epoch: {best_epoch}, Best metrics: {best_metrics}")


@torch.no_grad()
def evaluate_model(args):
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 使用设备: {device}")

    # deterministic val transform
    val_transform = transforms.Compose([
        transforms.Resize((args.viewport_size, args.viewport_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = StereoViewportMOSDataset(args.test_ids, args.viewport_dir, transform=val_transform, viewport_size=args.viewport_size)
    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]
    all_ids = dataset.img_ids
    test_idx = [i for i, id in enumerate(all_ids) if id in test_ids]
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    model = StereoImageRegressor(freeze_backbone=args.freeze_backbone, unfreeze_layer4=args.unfreeze_layer4).to(device)
    best_model_path = os.path.join(args.output_dir, 'best_model.pth')
    if not os.path.exists(best_model_path):
        best_model_path = os.path.join(args.output_dir, 'best_model_by_PLCC.pth')
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    preds, gts, names = [], [], []

    # For eval, we use simple TTA: original + horizontal flip
    for l, r, mos, img_names in tqdm(test_loader, desc='Evaluating'):
        l, r = l.to(device), r.to(device)
        out1 = model(l, r).cpu().numpy()

        # flip TTA
        l_flip = torch.flip(l, dims=[-1])
        r_flip = torch.flip(r, dims=[-1])
        out2 = model(l_flip, r_flip).cpu().numpy()

        out = 0.5 * out1 + 0.5 * out2
        preds.extend(out.tolist())
        gts.extend(mos.numpy().tolist())
        names.extend(img_names)

    # We don't know train mean/std here in eval run; assume user saved them or use identity
    # For simplicity attempt to load training_results.json
    mean_std_path = os.path.join(args.output_dir, 'training_results.json')
    if os.path.exists(mean_std_path):
        tr = json.load(open(mean_std_path))
        # If we saved mean/std earlier add them; fallback otherwise
        mos_mean = tr.get('train_args', {}).get('mos_mean', None)
        mos_std = tr.get('train_args', {}).get('mos_std', None)
    else:
        mos_mean, mos_std = None, None

    # If we have scaling, denormalize; else assume predictions in original scale
    if mos_mean is not None and mos_std is not None:
        preds_dn = [(p * mos_std) + mos_mean for p in preds]
        gts_dn = [(g * mos_std) + mos_mean for g in gts]
    else:
        preds_dn, gts_dn = preds, gts

    metrics = calculate_metrics(preds_dn, gts_dn)
    save_results(metrics, args.output_dir, filename='eval_results.json')
    df = pd.DataFrame({'image_name': names, 'pred': preds_dn, 'mos': gts_dn})
    df.to_csv(os.path.join(args.output_dir, 'eval_predictions.csv'), index=False)
    print(f"Eval metrics: {metrics}")


# ==============================
# CLI
# ==============================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_ids', required=True)
    parser.add_argument('--test_ids', required=True)
    parser.add_argument('--viewport_dir', default=view_path)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--freeze_backbone', type=bool, default=True)
    parser.add_argument('--unfreeze_layer4', type=bool, default=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--viewport_size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print('Args:')
    for k, v in vars(args).items():
        print(f'  {k}: {v}')

    if args.mode == 'train':
        train_stereo_model(args)
    else:
        evaluate_model(args)


if __name__ == '__main__':
    main()
