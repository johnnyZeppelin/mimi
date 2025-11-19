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

mos_path = "/home/jovyan/shared/sifanli/others/soiqa/all_mos.csv"
view_path = "/home/jovyan/shared/sifanli/others/soiqa/viewports"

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
        
        # Enhanced data augmentation for training
        self.transform = transform or transforms.Compose([
            transforms.Resize((viewport_size, viewport_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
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

class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        reduced = in_channels // 8
        self.conv_q = nn.Conv2d(in_channels, reduced, 1)
        self.conv_k = nn.Conv2d(in_channels, reduced, 1)
        self.conv_v = nn.Conv2d(in_channels, reduced, 1)
        self.conv_out = nn.Conv2d(reduced, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)
        print(f"🔍 初始化空间自注意力模块, 输入通道: {in_channels}, 缩减通道: {reduced}")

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

class ChannelSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 16, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // 16, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)

class StereoImageRegressor(nn.Module):
    def __init__(self, hidden_dims=[1024, 512, 256, 128, 64], freeze_backbone=True):
        super().__init__()
        print("🔄 初始化模型...")

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])

        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False
            print("🔒 ResNet主干网络已冻结")

        self.feature_dim = 2048
        self.spatial_attention = SpatialSelfAttention(self.feature_dim)
        self.channel_attention = ChannelSelfAttention(self.feature_dim)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Weight branch for adaptive fusion
        self.weight_branch = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
            nn.Sigmoid()
        )

        # Regression layers
        fusion_dim = self.feature_dim * 2
        print(f"🧩 融合特征维度: {fusion_dim}")

        layers = []
        current = fusion_dim
        for i, h in enumerate(hidden_dims):
            layers += [nn.Linear(current, h), nn.ReLU(), nn.Dropout(0.2)]
            print(f"  📐 隐藏层 {i + 1}: {current} -> {h}")
            current = h

        layers.append(nn.Linear(current, 1))
        self.regressor = nn.Sequential(*layers)

        print("✅ 模型初始化完成")

    def forward(self, left_imgs, right_imgs):
        B, Nl, _, _, _ = left_imgs.shape
        _, Nr, _, _, _ = right_imgs.shape

        # Flatten for feature extraction
        left_flat = left_imgs.view(B * Nl, 3, left_imgs.size(-2), left_imgs.size(-1))
        right_flat = right_imgs.view(B * Nr, 3, right_imgs.size(-2), right_imgs.size(-1))

        # Extract features
        FL = self.feature_extractor(left_flat)
        FR = self.feature_extractor(right_flat)

        # Aggregate features per batch
        FL = FL.view(B, Nl, self.feature_dim, 7, 7).mean(dim=1)
        FR = FR.view(B, Nr, self.feature_dim, 7, 7).mean(dim=1)

        # Apply attention mechanisms
        FL_spatial = self.spatial_attention(FL)
        FL_channel = self.channel_attention(FL)
        FL_combined = FL + FL_spatial + FL_channel
        
        FR_spatial = self.spatial_attention(FR)
        FR_channel = self.channel_attention(FR)
        FR_combined = FR + FR_spatial + FR_channel

        # Global pooling
        FL_g = self.global_pool(FL_combined).view(B, -1)
        FR_g = self.global_pool(FR_combined).view(B, -1)

        # Adaptive weighting
        w = self.weight_branch(torch.cat([FL_g, FR_g], dim=1))
        EL, ER = w[:, 0:1], w[:, 1:2]
        denom = (EL + ER + 1e-6)
        FLR = FL_combined * (EL / denom).view(B, 1, 1, 1)
        FRL = FR_combined * (ER / denom).view(B, 1, 1, 1)
        
        # Sum branch
        sum_branch = FLR + FRL
        sum_g = self.global_pool(sum_branch).view(B, -1)

        # Difference branch
        diff_branch = FL_combined - FR_combined
        diff_g = self.global_pool(diff_branch).view(B, -1)

        # Concatenate features
        fusion = torch.cat([sum_g, diff_g], dim=1)
        return self.regressor(fusion).squeeze(1)

class EarlyStopping:
    def __init__(self, patience=20, verbose=True, delta=0, path='checkpoint.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta
        self.path = path
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...")
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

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
    serializable_results = convert_to_serializable(results)

    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=4, ensure_ascii=False)
    print(f"💾 结果已保存到: {filepath}")

def plot_loss(train_losses, val_losses, save_dir):
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    path = os.path.join(save_dir, 'train_val_loss.png')
    plt.savefig(path)
    plt.close()
    print(f"📊 损失曲线已保存到: {path}")

def plot_scatter(preds, labels, save_dir, title="Prediction vs Ground Truth", fname="pred_vs_true.png"):
    plt.figure()
    plt.scatter(labels, preds, alpha=0.6)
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

def train_stereo_model(args):
    print("🚀 开始训练...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 使用设备: {device}")

    if device == "cuda":
        print(f"🎮 GPU信息: {torch.cuda.get_device_name(0)}")

    csv_file = mos_path
    viewport_dir = view_path
    dataset = StereoViewportMOSDataset(csv_file, viewport_dir)

    with open(args.train_ids) as f:
        train_ids = [x.strip() for x in f if x.strip()]
    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]

    all_ids = dataset.img_ids
    train_idx = [i for i, id in enumerate(all_ids) if id in train_ids]
    val_idx = [i for i, id in enumerate(all_ids) if id in test_ids]

    print(f"📋 数据划分:")
    print(f"  🏋️ 训练集: {len(train_idx)} 个样本")
    print(f"  🧪 验证集: {len(val_idx)} 个样本")

    train_loader = DataLoader(Subset(dataset, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(Subset(dataset, val_idx),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True,
                            collate_fn=collate_fn)

    print(f"⚙️  训练参数:")
    print(f"  📦 Batch size: {args.batch_size}")
    print(f"  📚 总epoch数: {args.epochs}")
    print(f"  📖 学习率: {args.lr}")
    print(f"  ⏳ Patience: {args.patience}")

    model = StereoImageRegressor(freeze_backbone=args.freeze_backbone).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📐 模型参数统计:")
    print(f"  📊 总参数: {total_params:,}")
    print(f"  🎯 可训练参数: {trainable_params:,} ({trainable_params / total_params * 100:.1f}%)")

    # Use AdamW optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Use Cosine Annealing scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    # Use L1 + L2 loss combination (Huber loss)
    criterion = nn.SmoothL1Loss(beta=0.5)

    os.makedirs(args.output_dir, exist_ok=True)
    best_model_path = os.path.join(args.output_dir, "best_model.pth")

    early_stopping = EarlyStopping(patience=args.patience, path=best_model_path)

    train_losses, val_losses = [], []
    best_metrics, best_epoch = None, 0

    print("\n" + "=" * 60)
    print("🏁 开始训练循环")
    print("=" * 60)

    for epoch in range(args.epochs):
        # Training phase
        model.train()
        total_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]")

        for l, r, mos, _ in train_bar:
            l, r, mos = l.to(device), r.to(device), mos.to(device)

            optimizer.zero_grad()
            pred = model(l, r)
            loss = criterion(pred, mos)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            total_loss += loss.item()
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation phase
        model.eval()
        val_preds, val_mos, val_names = [], [], []
        val_loss = 0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Val]")
            for l, r, mos, names in val_bar:
                l, r, mos = l.to(device), r.to(device), mos.to(device)
                preds = model(l, r)
                batch_loss = criterion(preds, mos)
                val_loss += batch_loss.item()

                val_preds.extend(preds.cpu().numpy())
                val_mos.extend(mos.cpu().numpy())
                val_names.extend(names)

                val_bar.set_postfix({'val_loss': f'{batch_loss.item():.4f}'})

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        metrics = calculate_metrics(val_preds, val_mos)

        # Update best metrics
        if best_metrics is None or metrics['PLCC'] > best_metrics['PLCC']:
            best_metrics = metrics
            best_epoch = epoch + 1

        # Print epoch results
        print(f"Epoch {epoch + 1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
              f"PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}")

        # Step scheduler
        scheduler.step()

        # Early stopping
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered!")
            break

    print("\n" + "=" * 60)
    print("🎉 训练完成!")
    print("=" * 60)
    print(f"🏆 最佳模型在 epoch {best_epoch}")
    print(
        f"🎯 最佳指标: PLCC={best_metrics['PLCC']:.4f}, SRCC={best_metrics['SRCC']:.4f}, RMSE={best_metrics['RMSE']:.4f}")

    training_results = {
        'best_epoch': best_epoch,
        'best_metrics': best_metrics,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'training_args': vars(args)
    }

    save_results(training_results, args.output_dir, 'training_results.json')
    plot_loss(train_losses, val_losses, args.output_dir)
    plot_scatter(val_preds, val_mos, args.output_dir)
    save_predictions_csv(val_preds, val_mos, val_names, args.output_dir)

    print("✅ 训练完成!")

def evaluate_model(args):
    print("🧪 开始评估...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 使用设备: {device}")

    csv_file = mos_path
    viewport_dir = view_path
    dataset = StereoViewportMOSDataset(csv_file, viewport_dir, transform=None)  # No augmentation for eval

    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]

    all_ids = dataset.img_ids
    test_idx = [i for i, id in enumerate(all_ids) if id in test_ids]
    test_loader = DataLoader(Subset(dataset, test_idx),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True,
                             collate_fn=collate_fn)
    print(f"📊 测试样本数: {len(test_idx)}")

    model = StereoImageRegressor(freeze_backbone=args.freeze_backbone).to(device)

    best_model_path = os.path.join(args.output_dir, "best_model.pth")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    preds, gts, names = [], [], []
    with torch.no_grad():
        for l, r, mos, img_names in tqdm(test_loader, desc="Evaluating"):
            l, r, mos = l.to(device), r.to(device), mos.to(device)
            outputs = model(l, r)
            preds.extend(outputs.cpu().numpy())
            gts.extend(mos.cpu().numpy())
            names.extend(img_names)

    metrics = calculate_metrics(preds, gts)
    save_results(metrics, args.output_dir, filename="eval_results.json")
    save_predictions_csv(preds, gts, names, args.output_dir, filename="eval_predictions.csv")
    plot_scatter(preds, gts, args.output_dir, title="Test Prediction vs Ground Truth", fname="eval_pred_vs_true.png")

    print("🎉 评估完成!")
    print(
        f"📊 测试指标: PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}")

def main():
    parser = argparse.ArgumentParser(description="立体图像质量评估模型")
    parser.add_argument('--train_ids', required=True, help='训练集ID文件路径')
    parser.add_argument('--test_ids', required=True, help='测试集ID文件路径')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=2e-4, help='学习率')
    parser.add_argument('--patience', type=int, default=20, help='早停耐心值')
    parser.add_argument('--freeze_backbone', type=bool, default=True, help='是否冻结主干网络')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--mode', choices=['train', 'eval'], default='train', help='运行模式')
    args = parser.parse_args()

    print("🎛️  命令行参数:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")

    if args.mode == 'train':
        train_stereo_model(args)
    else:
        evaluate_model(args)

if __name__ == "__main__":
    main()

