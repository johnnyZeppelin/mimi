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
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import torch.nn.functional as F

mos_path = "/home/jovyan/shared/sifanli/others/soiqa/all_mos.csv"
view_path = "/home/jovyan/shared/sifanli/others/soiqa/viewports"

# ==============================
# 辅助函数：转换数据类型为JSON可序列化
# ==============================
def convert_to_serializable(obj):
    """将对象转换为JSON可序列化的格式"""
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


def read_mos_table(root):
    """读取 all_mos.csv 文件"""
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
# 自定义collate函数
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
        return torch.stack(pad_list)  # [B, maxn, 3, H, W]

    lefts = pad_to_max(lefts, max_nl)
    rights = pad_to_max(rights, max_nr)
    moss = torch.stack(moss)
    return lefts, rights, moss, names

# ==============================
# 空间自注意力模块
# ==============================
class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        reduced = in_channels // 8
        self.conv_q = nn.Conv2d(in_channels, reduced, 1)
        self.conv_k = nn.Conv2d(in_channels, reduced, 1)
        self.conv_v = nn.Conv2d(in_channels, reduced, 1)
        self.conv_out = nn.Conv2d(reduced, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.conv_q(x).view(B, -1, H * W)  # [B, C', HW]
        k = self.conv_k(x).view(B, -1, H * W)  # [B, C', HW]
        v = self.conv_v(x).view(B, -1, H * W)  # [B, C', HW]

        attn = torch.bmm(q.permute(0, 2, 1), k) / (q.size(1) ** 0.5)  # [B, HW, HW]
        attn = self.softmax(attn)
        out = torch.bmm(v, attn.permute(0, 2, 1))  # [B, C', HW]
        out = out.view(B, -1, H, W)
        return self.conv_out(out)

# ==============================
# Enhanced Dataset with Viewport Attention
# ==============================
class EnhancedStereoDataset(Dataset):
    def __init__(self, csv_file, viewport_dir, transform, viewport_size=224, id_list=None):
        print(f"📁 Loading dataset from {csv_file}")
        self.mos_map = read_mos_table(os.path.dirname(csv_file))
        self.df = pd.read_csv(csv_file)[['img_id', 'overall']]
        
        if id_list is not None:
            self.df = self.df[self.df['img_id'].isin(id_list)]
            print(f"🔍 Filtering to {len(id_list)} specified IDs")
        
        self.viewport_dir = viewport_dir
        self.transform = transform
        self.viewport_size = viewport_size
        self.img_ids = self.df['img_id'].tolist()
        self.mos_scores = self.df['overall'].values
        
        print(f"📊 Dataset size: {len(self.df)} samples")
        print(f"📈 MOS range: {self.mos_scores.min():.2f} - {self.mos_scores.max():.2f}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        mos = torch.tensor(self.mos_scores[idx], dtype=torch.float32)

        group_path = os.path.join(self.viewport_dir, img_id)
        left_dir = os.path.join(group_path, "left")
        right_dir = os.path.join(group_path, "right")

        def load_viewports(vp_dir):
            viewports = []
            if os.path.exists(vp_dir):
                for f in sorted(os.listdir(vp_dir)):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        try:
                            img = Image.open(os.path.join(vp_dir, f)).convert('RGB')
                            viewports.append(self.transform(img))
                        except Exception as e:
                            print(f"⚠️ Failed loading {f}: {e}")
            
            if not viewports:
                viewports = [torch.zeros(3, self.viewport_size, self.viewport_size)]
            return torch.stack(viewports)

        left_vps = load_viewports(left_dir)
        right_vps = load_viewports(right_dir)
        return left_vps, right_vps, mos, img_id

# ==============================
# Viewport Quality Estimation Module
# ==============================
class ViewportQualityEstimator(nn.Module):
    def __init__(self, feature_dim=2048):
        super().__init__()
        self.quality_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )
    
    def forward(self, features):
        """
        features: [B, N, C, H, W]
        Returns viewport quality scores: [B, N]
        """
        B, N, C, H, W = features.shape
        features_flat = features.view(B * N, C, H, W)
        scores = self.quality_net(features_flat)  # [B*N, 1]
        return scores.view(B, N)

# ==============================
# Cross-Attention Fusion Module
# ==============================
class CrossAttentionFusion(nn.Module):
    def __init__(self, feature_dim=2048):
        super().__init__()
        self.query = nn.Linear(feature_dim, feature_dim // 8)
        self.key = nn.Linear(feature_dim, feature_dim // 8)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.scale = (feature_dim // 8) ** -0.5
        self.norm = nn.LayerNorm(feature_dim)
        
    def forward(self, sum_features, diff_features):
        """
        sum_features: [B, C]
        diff_features: [B, C]
        Returns fused features: [B, 2C]
        """
        B, C = sum_features.shape
        
        # Cross-attention between branches
        q = self.query(sum_features).unsqueeze(1)  # [B, 1, C//8]
        k = self.key(diff_features).unsqueeze(1)   # [B, 1, C//8]
        v = self.value(diff_features).unsqueeze(1) # [B, 1, C]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, 1, 1]
        attn = F.softmax(attn, dim=-1)
        diff_enhanced = (attn @ v).squeeze(1)  # [B, C]
        
        # Residual connection and normalization
        diff_enhanced = self.norm(diff_enhanced + diff_features)
        
        # Concatenate original and enhanced features
        return torch.cat([sum_features, diff_enhanced], dim=1)

# ==============================
# Enhanced Model Architecture
# ==============================
class EnhancedStereoRegressor(nn.Module):
    def __init__(self, hidden_dims=[2048, 512, 128], freeze_backbone="partial"):
        super().__init__()
        print("🔄 Initializing enhanced model...")
        
        # Backbone with selective unfreezing
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])
        self.feature_dim = 2048
        
        # Configure backbone freezing
        if freeze_backbone == "full":
            for p in self.feature_extractor.parameters():
                p.requires_grad = False
            print("🔒 ResNet fully frozen")
        elif freeze_backbone == "partial":
            # Freeze early layers, unfreeze later layers
            for name, child in self.feature_extractor.named_children():
                if int(name) < 6:  # Freeze layers 0-5
                    for p in child.parameters():
                        p.requires_grad = False
                else:  # Unfreeze layers 6+
                    for p in child.parameters():
                        p.requires_grad = True
            print("🔓 ResNet partially unfrozen (layers 6+ trainable)")
        else:  # "none"
            for p in self.feature_extractor.parameters():
                p.requires_grad = True
            print("✅ ResNet fully trainable")
        
        # Viewport attention modules
        self.viewport_attn_left = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.viewport_attn_right = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Viewport quality estimation
        self.quality_estimator = ViewportQualityEstimator(self.feature_dim)
        
        # Spatial and channel attention
        self.spatial_attn = SpatialSelfAttention(self.feature_dim)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.feature_dim, self.feature_dim//8, 1),
            nn.ReLU(),
            nn.Conv2d(self.feature_dim//8, self.feature_dim, 1),
            nn.Sigmoid()
        )
        
        # Branch weighting module - FIXED: Defined in __init__
        self.weight_branch = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
        # Cross-attention fusion
        self.cross_attn_fusion = CrossAttentionFusion(self.feature_dim)
        
        # Enhanced regressor
        fusion_dim = self.feature_dim * 2  # After cross-attention fusion
        layers = []
        current_dim = fusion_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(current_dim, h),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.BatchNorm1d(h)
            ])
            current_dim = h
        layers.append(nn.Linear(current_dim, 1))
        self.regressor = nn.Sequential(*layers)
        print(f"✅ Model initialized with fusion dim: {fusion_dim}")

    def forward(self, left_imgs, right_imgs):
        B, Nl, C, H, W = left_imgs.shape
        _, Nr, _, _, _ = right_imgs.shape
        
        # Process all viewports
        left_flat = left_imgs.view(B * Nl, C, H, W)
        right_flat = right_imgs.view(B * Nr, C, H, W)
        
        FL_all = self.feature_extractor(left_flat)  # [B*Nl, 2048, 7, 7]
        FR_all = self.feature_extractor(right_flat)
        
        # Reshape to [B, N, C, H, W]
        FL = FL_all.view(B, Nl, self.feature_dim, 7, 7)
        FR = FR_all.view(B, Nr, self.feature_dim, 7, 7)
        
        # Viewport quality estimation
        left_quality = self.quality_estimator(FL)  # [B, Nl]
        right_quality = self.quality_estimator(FR) # [B, Nr]
        
        # Viewport attention with quality gating
        FL_g = FL.mean(dim=[3,4])  # [B, Nl, 2048]
        FR_g = FR.mean(dim=[3,4])  # [B, Nr, 2048]
        
        attn_l = self.viewport_attn_left(FL_g).squeeze(2)  # [B, Nl]
        attn_r = self.viewport_attn_right(FR_g).squeeze(2) # [B, Nr]
        
        # Combine attention with quality scores
        attn_l = attn_l * left_quality
        attn_r = attn_r * right_quality
        
        attn_l = F.softmax(attn_l, dim=1).unsqueeze(2).unsqueeze(3).unsqueeze(4)
        attn_r = F.softmax(attn_r, dim=1).unsqueeze(2).unsqueeze(3).unsqueeze(4)
        
        # Aggregate features using attention
        FL_agg = (FL * attn_l).sum(dim=1)  # [B, 2048, 7, 7]
        FR_agg = (FR * attn_r).sum(dim=1)  # [B, 2048, 7, 7]
        
        # Global features
        FL_g = FL_agg.mean(dim=[2,3])  # [B, 2048]
        FR_g = FR_agg.mean(dim=[2,3])  # [B, 2048]
        
        # Sum branch with weighted fusion - FIXED: Use pre-defined module
        weights = self.weight_branch(torch.cat([FL_g, FR_g], dim=1))
        weights = F.softmax(weights, dim=1)
        
        sum_branch = FL_agg * weights[:,0:1].view(B,1,1,1) + FR_agg * weights[:,1:2].view(B,1,1,1)
        
        # Spatial-channel attention
        sum_att = self.spatial_attn(sum_branch)
        sum_att = sum_att * self.channel_attn(sum_att)
        sum_final = sum_branch + sum_att
        sum_g = sum_final.mean(dim=[2,3])  # [B, 2048]
        
        # Difference branch with attention
        diff_branch = FL_agg - FR_agg
        diff_att = self.spatial_attn(diff_branch)
        diff_att = diff_att * self.channel_attn(diff_att)
        diff_final = diff_branch + diff_att
        diff_g = diff_final.mean(dim=[2,3])  # [B, 2048]
        
        # Cross-attention fusion
        fused = self.cross_attn_fusion(sum_g, diff_g)  # [B, 4096]
        
        # Final prediction
        return self.regressor(fused).squeeze(1)

# ==============================
# Advanced Early Stopping & Metrics
# ==============================
class AdvancedEarlyStopping:
    def __init__(self, patience=15, mode='max', verbose=True, path='best_model.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.path = path
        self.mode = mode
        self.best_metrics = None
        
    def __call__(self, score, model, metrics=None):
        if self.mode == 'max':
            score = -score  # We want to minimize negative score
            
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model, metrics)
        elif score > self.best_score:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(model, metrics)
            self.counter = 0
            
    def save_checkpoint(self, model, metrics):
        if self.verbose:
            print(f"🏆 New best model saved (score: {-self.best_score:.4f})")
        torch.save({
            'model_state_dict': model.state_dict(),
            'metrics': metrics
        }, self.path)
        self.best_metrics = metrics

def calculate_metrics(preds, labels):
    preds, labels = np.array(preds), np.array(labels)
    plcc, _ = pearsonr(preds, labels)
    srcc, _ = spearmanr(preds, labels)
    rmse = np.sqrt(mean_squared_error(labels, preds))
    mae = np.mean(np.abs(preds - labels))
    return {
        'PLCC': plcc, 
        'SRCC': srcc, 
        'RMSE': rmse,
        'MAE': mae
    }

def save_results(results, save_dir, filename='results.json'):
    """保存结果到JSON文件，确保所有数据类型都可序列化"""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)

    # 转换所有数据为JSON可序列化格式
    serializable_results = convert_to_serializable(results)

    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=4, ensure_ascii=False)
    print(f"💾 结果已保存到: {filepath}")


def plot_loss(train_losses, val_losses, save_dir):
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    path = os.path.join(save_dir, 'train_val_loss.png')
    plt.savefig(path)
    plt.close()
    print(f"📊 损失曲线已保存到: {path}")


def plot_scatter(preds, labels, save_dir, title="Prediction vs Ground Truth", fname="pred_vs_true.png"):
    plt.figure()
    plt.scatter(labels, preds, alpha=0.6)
    min_val = min(np.min(labels), np.min(preds))
    max_val = max(np.max(labels), np.max(preds))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    plt.xlabel('Ground Truth MOS')
    plt.ylabel('Predicted MOS')
    plt.title(title)
    path = os.path.join(save_dir, fname)
    plt.savefig(path)
    plt.close()
    print(f"📈 散点图已保存到: {path}")


def save_predictions_csv(preds, labels, names, save_dir, filename="predictions.csv"):
    df = pd.DataFrame({'image_name': names, 'pred': [float(p) for p in preds], 'mos': [float(l) for l in labels]})
    path = os.path.join(save_dir, filename)
    df.to_csv(path, index=False)
    print(f"📄 预测结果CSV已保存到: {path}")

# ==============================
# Training Function with Advanced Scheduling
# ==============================
def train_enhanced_model(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Starting training on {device}")
    
    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load ID lists
    with open(args.train_ids) as f:
        train_ids = [line.strip() for line in f if line.strip()]
    with open(args.test_ids) as f:
        test_ids = [line.strip() for line in f if line.strip()]
    
    # Create datasets
    full_dataset = EnhancedStereoDataset(
        mos_path, view_path, 
        transform=None,  # Will set transforms later
    )
    
    # Create subsets
    all_ids = full_dataset.img_ids
    train_idx = [i for i, id in enumerate(all_ids) if id in train_ids]
    val_idx = [i for i, id in enumerate(all_ids) if id in test_ids]
    
    print(f"📋 Data split:")
    print(f"  🏋️ Training samples: {len(train_idx)}")
    print(f"  🧪 Validation samples: {len(val_idx)}")
    
    # Apply transforms to subsets
    train_dataset = Subset(full_dataset, train_idx)
    train_dataset.dataset.transform = train_transform
    
    val_dataset = Subset(full_dataset, val_idx)
    val_dataset.dataset.transform = test_transform
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=6,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size*2,  # Larger batch for validation
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    # Initialize model
    model = EnhancedStereoRegressor(
        hidden_dims=[2048, 512, 128],
        freeze_backbone=args.freeze_backbone
    ).to(device)
    
    # Optimizer with layer-specific learning rates
    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if 'feature_extractor' in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': args.lr * 0.1},
        {'params': other_params, 'lr': args.lr}
    ], weight_decay=1e-4)
    
    # Schedulers
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=args.epochs*0.8)
    scheduler_plateau = ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, 
        patience=5, verbose=True, min_lr=1e-6
    )
    
    # Loss and early stopping
    criterion = nn.SmoothL1Loss(beta=0.5)
    early_stopping = AdvancedEarlyStopping(
        patience=args.patience,
        mode='max',
        path=os.path.join(args.output_dir, 'best_model.pth')
    )
    
    # Training loop
    best_plcc = 0
    train_history = {'loss': [], 'plcc': []}
    val_history = {'loss': [], 'plcc': []}
    
    for epoch in range(1, args.epochs+1):
        # Training phase
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for left, right, mos, _ in pbar:
            left, right, mos = left.to(device), right.to(device), mos.to(device)
            
            optimizer.zero_grad()
            preds = model(left, right)
            loss = criterion(preds, mos)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_preds.extend(preds.detach().cpu().numpy())
            train_labels.extend(mos.cpu().numpy())
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_preds, val_labels, val_names = [], [], []
        
        with torch.no_grad():
            for left, right, mos, names in tqdm(val_loader, desc="Validating"):
                left, right, mos = left.to(device), right.to(device), mos.to(device)
                preds = model(left, right)
                loss = criterion(preds, mos)
                
                val_loss += loss.item()
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(mos.cpu().numpy())
                val_names.extend(names)
        
        # Calculate metrics
        train_metrics = calculate_metrics(train_preds, train_labels)
        val_metrics = calculate_metrics(val_preds, val_labels)
        
        # Update schedulers
        scheduler_cosine.step()
        scheduler_plateau.step(val_metrics['PLCC'])
        
        # Record history
        train_history['loss'].append(train_loss/len(train_loader))
        train_history['plcc'].append(train_metrics['PLCC'])
        val_history['loss'].append(val_loss/len(val_loader))
        val_history['plcc'].append(val_metrics['PLCC'])
        
        # Early stopping check (based on PLCC)
        early_stopping(-val_metrics['PLCC'], model, val_metrics)
        
        # Save best model based on PLCC
        if val_metrics['PLCC'] > best_plcc:
            best_plcc = val_metrics['PLCC']
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_plcc_model.pth'))
        
        # Log results
        log_msg = (
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss/len(val_loader):.4f} | "
            f"Val PLCC: {val_metrics['PLCC']:.4f} | "
            f"Val SRCC: {val_metrics['SRCC']:.4f} | "
            f"Val RMSE: {val_metrics['RMSE']:.4f}"
        )
        print(log_msg)
        
        # Check early stopping
        if early_stopping.early_stop:
            print(f"🛑 Early stopping triggered at epoch {epoch}")
            break
    
    # Final results
    print("\n" + "="*50)
    print(f"🎯 Training completed. Best validation PLCC: {best_plcc:.4f}")
    print(f"🏆 Best model metrics: {early_stopping.best_metrics}")
    print("="*50)
    
    # Save results
    results = {
        'best_metrics': early_stopping.best_metrics,
        'best_plcc': best_plcc,
        'train_history': train_history,
        'val_history': val_history,
        'args': vars(args)
    }
    
    save_results(results, args.output_dir, 'training_results.json')
    plot_loss(train_history['loss'], val_history['loss'], args.output_dir)
    plot_scatter(val_preds, val_labels, args.output_dir, title=f"PLCC: {val_metrics['PLCC']:.4f}")
    save_predictions_csv(val_preds, val_labels, val_names, args.output_dir, 'best_predictions.csv')
    
    return early_stopping.best_metrics

# ==============================
# Main Function
# ==============================
def main():
    parser = argparse.ArgumentParser(description="Enhanced Stereo Image Quality Assessment")
    parser.add_argument('--train_ids', required=True, help='Path to training IDs file')
    parser.add_argument('--test_ids', required=True, help='Path to testing IDs file')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--freeze_backbone', choices=['full', 'partial', 'none'], default='partial',
                        help='Backbone freezing strategy')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--mode', choices=['train', 'eval'], default='train', help='Execution mode')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Print configuration
    print("\n" + "="*50)
    print("🔧 Configuration:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("="*50 + "\n")
    
    if args.mode == 'train':
        train_enhanced_model(args)
    else:
        print("Evaluation mode not implemented in this version. Use --mode train")
        # TODO: Implement evaluation mode

if __name__ == "__main__":
    main()

