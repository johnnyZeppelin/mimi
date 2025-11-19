# ==============================
# ENHANCED SOIQA MODEL: Targeting PLCC/SRCC > 0.95
# ==============================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import pandas as pd
import numpy as np
import json
import os
import argparse
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# ⚙️ CONFIG
mos_path = "/home/jovyan/shared/sifanli/others/soiqa/all_mos.csv"
view_path = "/home/jovyan/shared/sifanli/others/soiqa/viewports"

# [Helper functions unchanged: convert_to_serializable, read_mos_table, collate_fn, EarlyStopping, metrics, plot, save, etc.]
# (Keep all your existing helper functions identical — only model & dataset changed below)

# ==============================
# ✅ ADD THIS MISSING FUNCTION
# ==============================
def read_mos_table(root):
    """读取 all_mos.csv 文件"""
    p = os.path.join(root, "all_mos.csv")
    mos = {}
    if os.path.exists(p):
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            img_id = r['img_id']  # 保持为字符串
            overall = float(r['overall'])
            mos[img_id] = overall
    return mos

# ==============================
# 🔥 ENHANCED DATASET: Add augmentations & fixed sort order
# ==============================
class StereoViewportMOSDataset(Dataset):
    def __init__(self, csv_file, viewport_dir, transform=None, viewport_size=256, train=True):
        print(f"📁 加载数据集: {csv_file}")
        self.mos_map = read_mos_table(os.path.dirname(csv_file))
        self.df = pd.read_csv(csv_file)[['img_id', 'overall']]
        self.viewport_dir = viewport_dir
        self.train = train

        # 🔥 Stronger transforms: now includes mild augmentations for training
        if transform is None:
            if train:
                self.transform = transforms.Compose([
                    transforms.Resize((viewport_size, viewport_size)),
                    transforms.RandomApply([
                        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                    ], p=0.5),
                    transforms.RandomApply([
                        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
                    ], p=0.3),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((viewport_size, viewport_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
        else:
            self.transform = transform

        self.viewport_size = viewport_size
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
                # 🔥 Sort deterministically (e.g., by filename) — removes randomness in order
                view_files = sorted([f for f in os.listdir(viewport_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                for view_file in view_files:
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
# 🧠 ENHANCED MODULES
# ==============================
class GatedAttentionFusion(nn.Module):
    """Gated attention to weight left/right contributions adaptively"""
    def __init__(self, feat_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, fl, fr):
        B = fl.size(0)
        gate_in = torch.cat([fl, fr], dim=1)  # [B, 2*C]
        weights = self.gate(gate_in)  # [B, 2]
        w_l, w_r = weights[:, 0:1], weights[:, 1:2]
        return w_l * fl + w_r * fr


class CrossAttention(nn.Module):
    """Cross-attention: Query from left, Key/Value from right (and vice versa)"""
    def __init__(self, in_channels, hidden_dim=None):
        super().__init__()
        self.in_channels = in_channels
        hidden_dim = hidden_dim or in_channels // 2
        self.q_proj = nn.Conv2d(in_channels, hidden_dim, 1)
        self.k_proj = nn.Conv2d(in_channels, hidden_dim, 1)
        self.v_proj = nn.Conv2d(in_channels, hidden_dim, 1)
        self.out_proj = nn.Conv2d(hidden_dim, in_channels, 1)
        self.scale = hidden_dim ** -0.5
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x_query, x_keyval):
        B, C, H, W = x_query.shape
        q = self.q_proj(x_query).view(B, -1, H * W)  # [B, C', HW]
        k = self.k_proj(x_keyval).view(B, -1, H * W)  # [B, C', HW]
        v = self.v_proj(x_keyval).view(B, -1, H * W)  # [B, C', HW]

        attn = torch.bmm(q.permute(0, 2, 1), k) * self.scale  # [B, HW, HW]
        attn = self.softmax(attn)
        out = torch.bmm(v, attn.permute(0, 2, 1))  # [B, C', HW]
        out = out.view(B, -1, H, W)
        return self.out_proj(out)


class LearnableViewportAggregator(nn.Module):
    """Instead of mean, learn attention over viewports"""
    def __init__(self, feat_dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, feat_dim, 1, 1))
        self.key_conv = nn.Conv2d(feat_dim, feat_dim, 1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):  # x: [B, N, C, H, W]
        B, N, C, H, W = x.shape
        query = self.query.expand(B, -1, H, W)  # [B, C, H, W]
        keys = self.key_conv(x.view(B * N, C, H, W)).view(B, N, C, H, W)  # [B, N, C, H, W]

        # [B, N, H*W]
        attn_logits = (query.unsqueeze(1) * keys).sum(dim=2).view(B, N, H * W).mean(dim=2)
        weights = self.softmax(attn_logits).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, N, 1, 1, 1]
        weighted = (x * weights).sum(dim=1)  # [B, C, H, W]
        return weighted


# ==============================
# 🚀 ENHANCED MODEL: Multi-scale + Cross-attention + Gating
# ==============================
class StereoImageRegressor(nn.Module):
    def __init__(self, hidden_dims=[1024, 512, 256], freeze_backbone=True):
        super().__init__()
        print("🔄 初始化增强版模型...")

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        # Extract features up to final block (keep spatial resolution: 7x7)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])

        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False
            print("🔒 ResNet主干网络已冻结")

        self.feature_dim = 2048
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.ln = nn.LayerNorm(self.feature_dim)

        # 🔥 Aggregators & attention
        self.viewport_agg = LearnableViewportAggregator(self.feature_dim)
        self.cross_attn_lr = CrossAttention(self.feature_dim)
        self.cross_attn_rl = CrossAttention(self.feature_dim)
        self.spatial_attn = SpatialSelfAttention(self.feature_dim)
        self.fusion_gate = GatedAttentionFusion(self.feature_dim)

        print("🧩 融合策略: Gated + Cross-Attention + Spatial Attention")

        # 📈 Regressor (deeper & wider)
        fusion_dim = self.feature_dim * 3  # sum + diff + cross
        layers = []
        current = fusion_dim
        for i, h in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(current, h),
                nn.LayerNorm(h),  # 🔥 LayerNorm for stability
                nn.ReLU(),
                nn.Dropout(0.2 if i == 0 else 0.1)
            ])
            current = h
        layers.append(nn.Linear(current, 1))
        self.regressor = nn.Sequential(*layers)

        print("✅ 增强模型初始化完成")

    def forward(self, left_imgs, right_imgs):
        B, Nl, _, H_in, W_in = left_imgs.shape
        _, Nr, _, _, _ = right_imgs.shape

        # Flatten: [B*N, 3, H, W]
        left_flat = left_imgs.view(B * Nl, 3, H_in, W_in)
        right_flat = right_imgs.view(B * Nr, 3, H_in, W_in)

        FL = self.feature_extractor(left_flat)  # [B*Nl, 2048, 7, 7]
        FR = self.feature_extractor(right_flat)

        # Reshape back: [B, N, C, 7, 7]
        FL = FL.view(B, Nl, self.feature_dim, 7, 7)
        FR = FR.view(B, Nr, self.feature_dim, 7, 7)

        # 🔥 Learnable aggregation over viewports (instead of mean)
        FL_agg = self.viewport_agg(FL)  # [B, C, 7, 7]
        FR_agg = self.viewport_agg(FR)

        # Cross-attention
        FL_enh = FL_agg + self.cross_attn_lr(FL_agg, FR_agg)
        FR_enh = FR_agg + self.cross_attn_rl(FR_agg, FL_agg)

        # Spatial attention per branch
        FL_sa = self.spatial_attn(FL_enh)
        FR_sa = self.spatial_attn(FR_enh)
        FL_final = FL_enh + FL_sa
        FR_final = FR_enh + FR_sa

        # Global features
        fl_g = self.global_pool(FL_final).view(B, -1)
        fr_g = self.global_pool(FR_final).view(B, -1)

        # 🔥 Gated fusion (replaces old weight branch)
        fused_g = self.fusion_gate(fl_g, fr_g)  # [B, C]

        # Difference branch (with LN)
        diff = self.ln(fl_g - fr_g)  # [B, C]

        # Concatenate: sum_fused + diff + |diff| (helps asymmetry)
        fusion = torch.cat([fused_g, diff, torch.abs(diff)], dim=1)  # [B, 3*C]

        return self.regressor(fusion).squeeze(1)


# ==============================
# 📈 METRICS: Add Kendall Tau & Rank Loss (optional)
# ==============================
from scipy.stats import kendalltau

def calculate_metrics(preds, labels):
    preds, labels = np.array(preds), np.array(labels)
    try:
        plcc, _ = pearsonr(preds, labels)
        srcc, _ = spearmanr(preds, labels)
        ktau, _ = kendalltau(preds, labels)
        rmse = np.sqrt(mean_squared_error(labels, preds))
        mae = np.mean(np.abs(preds - labels))
    except Exception as e:
        print(f"⚠️ 计算指标时出错: {e}")
        plcc, srcc, ktau, rmse, mae = 0.0, 0.0, 0.0, float('inf'), float('inf')

    return dict(PLCC=plcc, SRCC=srcc, KTau=ktau, RMSE=rmse, MAE=mae)


# ==============================
# 🧪 TRAINING: Cosine LR + Gradient Clipping
# ==============================
def train_stereo_model(args):
    print("🚀 开始增强训练...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 使用设备: {device}")

    csv_file = mos_path
    viewport_dir = view_path
    train_dataset = StereoViewportMOSDataset(csv_file, viewport_dir, train=True)
    val_dataset = StereoViewportMOSDataset(csv_file, viewport_dir, train=False)  # no aug for val

    with open(args.train_ids) as f:
        train_ids = [x.strip() for x in f if x.strip()]
    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]

    all_ids = train_dataset.img_ids
    train_idx = [i for i, id in enumerate(all_ids) if id in train_ids]
    val_idx = [i for i, id in enumerate(all_ids) if id in test_ids]

    train_loader = DataLoader(Subset(train_dataset, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=8, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(Subset(val_dataset, val_idx),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=collate_fn)

    model = StereoImageRegressor(freeze_backbone=args.freeze_backbone).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📐 模型参数: {trainable_params:,} trainable / {total_params:,} total")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # 🔥 Warmup + Cosine
    warmup_epochs = 5
    main_epochs = args.epochs - warmup_epochs
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=main_epochs)
    scheduler = SequentialLR(optimizer, [warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])

    criterion = nn.MSELoss()
    os.makedirs(args.output_dir, exist_ok=True)
    best_model_path = os.path.join(args.output_dir, "best_model.pth")
    early_stopping = EarlyStopping(patience=args.patience, path=best_model_path)

    train_losses, val_losses = [], []
    best_metrics, best_epoch = None, 0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]")

        for l, r, mos, _ in train_bar:
            l, r, mos = l.to(device), r.to(device), mos.to(device)
            optimizer.zero_grad()
            pred = model(l, r)
            loss = criterion(pred, mos)
            loss.backward()
            # 🔥 Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            train_bar.set_postfix({'loss': f'{loss.item():.5f}'})

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0
        val_preds, val_mos, val_names = [], [], []
        with torch.no_grad():
            for l, r, mos, names in tqdm(val_loader, desc="Val", leave=False):
                l, r, mos = l.to(device), r.to(device), mos.to(device)
                preds = model(l, r)
                val_loss += criterion(preds, mos).item()
                val_preds.extend(preds.cpu().numpy())
                val_mos.extend(mos.cpu().numpy())
                val_names.extend(names)

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        metrics = calculate_metrics(val_preds, val_mos)

        if best_metrics is None or metrics['PLCC'] > best_metrics['PLCC']:
            best_metrics = metrics
            best_epoch = epoch + 1

        print(f"Epoch {epoch + 1}: "
              f"Train={avg_train_loss:.5f}, Val={avg_val_loss:.5f}, "
              f"PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}")

        # Step LR
        scheduler.step()
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("🛑 Early stopping!")
            break

    # Final save & report
    print(f"\n🏆 Best epoch: {best_epoch}, "
          f"PLCC={best_metrics['PLCC']:.4f}, SRCC={best_metrics['SRCC']:.4f}, RMSE={best_metrics['RMSE']:.4f}")

    save_results({'best_epoch': best_epoch, 'best_metrics': best_metrics,
                  'train_losses': train_losses, 'val_losses': val_losses,
                  'args': vars(args)}, args.output_dir, 'training_results.json')
    plot_loss(train_losses, val_losses, args.output_dir)
    plot_scatter(val_preds, val_mos, args.output_dir)
    save_predictions_csv(val_preds, val_mos, val_names, args.output_dir)


# ==============================
# 🚀 MAIN: Slightly adjusted defaults
# ==============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_ids', required=True)
    parser.add_argument('--test_ids', required=True)
    parser.add_argument('--batch_size', type=int, default=16)  # 16 at 256x256 is usually OK on 24GB GPU
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--freeze_backbone', type=bool, default=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    args = parser.parse_args()

    if args.mode == 'train':
        train_stereo_model(args)
    else:
        evaluate_model(args)  # (keep your existing eval — just load this new model)


if __name__ == "__main__":
    main()

