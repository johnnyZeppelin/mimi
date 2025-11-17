# Modified soiqa_resnet_vp_AVP_nosp.py
# 2025-11-12 改动说明见文件头部注释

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
import torch.nn.functional as F

mos_path = "/home/jovyan/shared/sifanli/others/soiqa/all_mos.csv"
view_path = "/home/jovyan/shared/sifanli/others/soiqa/viewports"

# === 从 all_main.py 移植的 FFBlock 相关模块 ===

class WindowedSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, window_size=7):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        # x: B x C x H x W
        B, C, H, W = x.shape
        ws = self.window_size

        # pad if necessary
        pad_h = (ws - (H % ws)) % ws
        pad_w = (ws - (W % ws)) % ws
        if pad_h or pad_w:
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h))
            _, _, H, W = x.shape

        # reshape into windows
        x = x.unfold(2, ws, ws).unfold(3, ws, ws)  # B x C x nH x nW x ws x ws
        nH = x.size(2)
        nW = x.size(3)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()  # B x nH x nW x C x ws x ws
        x = x.view(B * nH * nW, C, ws * ws).permute(0, 2, 1)  # (B*nH*nW) x (ws*ws) x C

        # apply MHSA (treat tokens as sequence)
        out, _ = self.attn(x, x, x)  # (B*nH*nW) x (ws*ws) x C
        out = out.permute(0, 2, 1).contiguous().view(B, nH, nW, C, ws, ws)
        out = out.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, nH * ws, nW * ws)

        # 修复这里：正确的裁剪方式
        if pad_h or pad_w:
            out = out[:, :, :H - pad_h if pad_h else H, :W - pad_w if pad_w else W]

        return out


class FFBlock(nn.Module):
    def __init__(self, bd_channels, bs_channels, out_channels=128):
        super().__init__()
        self.bd_channels = bd_channels
        self.bs_channels = bs_channels

        # 对BD特征应用空间注意力
        self.bd_sw = WindowedSelfAttention(bd_channels, num_heads=8, window_size=7)
        self.bd_gelu = nn.GELU()
        self.bd_conv = nn.Conv2d(bd_channels, bd_channels, kernel_size=1)

        # 对BS特征应用层归一化和卷积
        self.bs_ln = nn.LayerNorm(bs_channels)
        self.bs_gelu = nn.GELU()
        self.bs_conv = nn.Conv2d(bs_channels, bs_channels, kernel_size=1)

        # 特征融合卷积
        self.fusion_conv = nn.Conv2d(bd_channels + bs_channels, out_channels, kernel_size=1)

    def forward(self, BD, BS):
        # BD和BS都是4D特征: [B, C, H, W]

        # 处理BD特征
        BD_sw = self.bd_sw(BD)
        BD_t = BD + self.bd_gelu(self.bd_conv(BD_sw))

        # 处理BS特征 - 需要处理LayerNorm的维度
        BS_permuted = BS.permute(0, 2, 3, 1)  # [B, H, W, C]
        BS_ln = self.bs_ln(BS_permuted)
        BS_ln = BS_ln.permute(0, 3, 1, 2)  # [B, C, H, W]
        BS_t = BS + self.bs_gelu(self.bs_conv(BS_ln))

        # 拼接特征
        F = torch.cat([BD_t, BS_t], dim=1)
        return self.fusion_conv(F)


# ==============================
# 辅助函数
# ==============================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def convert_to_serializable(obj):
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(x) for x in obj]
    else:
        return obj


# ==============================
# 数据加载 & collate
# ==============================
def read_mos_table(root):
    path = os.path.join(root, "all_mos.csv")
    mos = {}
    if os.path.exists(path):
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            mos[r['img_id']] = float(r['overall'])
    return mos


def collate_fn(batch):
    lefts, rights, moss, names = zip(*batch)
    max_nl = max([l.size(0) for l in lefts])
    max_nr = max([r.size(0) for r in rights])

    def pad_to_max(vps, maxn):
        padded = []
        for vp in vps:
            pad_n = maxn - vp.size(0)
            if pad_n > 0:
                pad = torch.zeros((pad_n, *vp.shape[1:]), device=vp.device)
                vp = torch.cat([vp, pad], dim=0)
            padded.append(vp)
        return torch.stack(padded)

    return pad_to_max(lefts, max_nl), pad_to_max(rights, max_nr), torch.stack(moss), names


class StereoViewportMOSDataset(Dataset):
    def __init__(self, csv_file, viewport_dir, viewport_size=224):
        print(f"📁 加载数据集: {csv_file}")
        self.mos_map = read_mos_table(os.path.dirname(csv_file))
        self.df = pd.read_csv(csv_file)[['img_id', 'overall']]
        self.viewport_dir = viewport_dir
        self.transform = transforms.Compose([
            transforms.Resize((viewport_size, viewport_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.img_ids = self.df['img_id'].tolist()
        self.mos_scores = self.df['overall'].values
        print(f"📊 数据集大小: {len(self.df)} 样本")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        mos = torch.tensor(self.mos_scores[idx], dtype=torch.float32)
        gpath = os.path.join(self.viewport_dir, img_id)

        def load_vp(path):
            vs = []
            if os.path.exists(path):
                for f in sorted(os.listdir(path)):
                    if f.lower().endswith(('.png', '.jpg')):
                        img = Image.open(os.path.join(path, f)).convert('RGB')
                        vs.append(self.transform(img))
            if len(vs) == 0:
                vs = [torch.zeros(3, 224, 224)]
            return torch.stack(vs)

        left = load_vp(os.path.join(gpath, 'left'))
        right = load_vp(os.path.join(gpath, 'right'))
        return left, right, mos, img_id


# ==============================
# 模块定义
# ==============================
class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        mid = max(in_channels // 8, 8)
        self.q = nn.Conv2d(in_channels, mid, 1)
        self.k = nn.Conv2d(in_channels, mid, 1)
        self.v = nn.Conv2d(in_channels, mid, 1)
        self.o = nn.Conv2d(mid, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).view(B, -1, H * W)
        k = self.k(x).view(B, -1, H * W)
        v = self.v(x).view(B, -1, H * W)
        attn = torch.bmm(q.permute(0, 2, 1), k) / (q.size(1) ** 0.5)
        attn = self.softmax(attn)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, -1, H, W)
        return self.o(out)


class ResNetStages(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        res = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.stem = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool)
        self.layer1 = res.layer1
        self.layer2 = res.layer2
        self.layer3 = res.layer3
        self.layer4 = res.layer4

    def forward(self, x):
        x = self.stem(x)
        s1 = self.layer1(x)
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return {'s2': s2, 's3': s3, 's4': s4}


# ==============================
# 主体模型 - 使用自定义FFBlock，移除适配器
# ==============================
class StereoImageRegressor(nn.Module):
    def __init__(self, freeze_backbone=True, pretrained_resnet=True):
        super().__init__()
        print("🔧 初始化模型: 多尺度差分 + 自定义FFBlock (无适配器)")
        self.backbone = ResNetStages(pretrained=pretrained_resnet)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            print("🧊 冻结 ResNet 主干")

        # 通道配置
        self.s2_ch, self.s3_ch, self.s4_ch = 512, 1024, 2048
        self.att2 = SpatialSelfAttention(512)
        self.att3 = SpatialSelfAttention(1024)
        self.att4 = SpatialSelfAttention(2048)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.weight_branch = nn.Sequential(
            nn.Linear(self.s4_ch * 2, 128), nn.ReLU(), nn.Linear(128, 2), nn.Sigmoid()
        )

        # 使用自定义FFBlock (从all_main.py移植)
        self.bd_channels = self.s2_ch + self.s3_ch + self.s4_ch  # 3584

        # 修改：由于拼接操作，bs_channels需要翻倍
        self.bs_channels = 512 * 2  # 从512改为1024，因为拼接后通道数翻倍

        print(f"🚨 FFBlock参数: bd_channels={self.bd_channels}, bs_channels={self.bs_channels}")
        self.ff_block = FFBlock(
            bd_channels=self.bd_channels,  # BD分支: 3584
            bs_channels=self.bs_channels,  # BS分支: 1024 (修改后)
            out_channels=512  # 输出通道
        )

        # 输出回归
        self.regressor = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 1)
        )

        total_params = count_parameters(self)
        print(f"📦 模型参数量: {total_params / 1e6:.3f} M")
        print(f"✅ 使用自定义FFBlock，无需适配器")

    def forward(self, Limgs, Rimgs):
        B, Nl, _, H, W = Limgs.shape
        _, Nr, _, _, _ = Rimgs.shape
        Lflat = Limgs.view(B * Nl, 3, H, W)
        Rflat = Rimgs.view(B * Nr, 3, H, W)
        L = self.backbone(Lflat);
        R = self.backbone(Rflat)

        def agg(fdict, n):
            return {k: fdict[k].view(B, n, fdict[k].size(1),
                                     fdict[k].size(2), fdict[k].size(3)).mean(1)
                    for k in fdict}

        L = agg(L, Nl);
        R = agg(R, Nr)

        # --- 差分多尺度 ---
        FL2, FR2 = L['s2'], R['s2']
        FL3, FR3 = L['s3'], R['s3']
        FL4, FR4 = L['s4'], R['s4']

        FL2_t = FL2 + self.att2(FL2);
        diff2 = FL2_t - FR2
        FL3_t = FL3 + self.att3(FL3);
        diff3 = FL3_t - FR3
        FL4_t = FL4 + self.att4(FL4);
        diff4 = FL4_t - FR4

        diff3_up = F.interpolate(diff3, size=diff2.shape[-2:], mode='bilinear', align_corners=False)
        s3_out = torch.cat([diff3_up, diff2], 1)
        diff4_up = F.interpolate(diff4, size=diff2.shape[-2:], mode='bilinear', align_corners=False)
        final_bd = torch.cat([diff4_up, s3_out], 1)

        # --- 和分支 ---
        Ls4g = self.global_pool(L['s4']).view(B, -1)
        Rs4g = self.global_pool(R['s4']).view(B, -1)
        w = self.weight_branch(torch.cat([Ls4g, Rs4g], 1))
        EL, ER = w[:, 0:1], w[:, 1:2];
        denom = EL + ER + 1e-6

        # 修改：将加法改为拼接
        FLR = FL2 * (EL / denom).view(B, 1, 1, 1)
        FRL = FR2 * (ER / denom).view(B, 1, 1, 1)
        sum_branch = torch.cat([FLR, FRL], dim=1)  # 修改：拼接而不是相加

        # 🔍 调试打印
        if not hasattr(self, "_printed"):
            print(f"🧠 FFBlock输入尺寸 BD={final_bd.shape}, BS={sum_branch.shape}")
            self._printed = True

        # --- 直接使用FFBlock融合 (无需适配器) ---
        fused = self.ff_block(final_bd, sum_branch)

        # 🔍 调试：检查fused的形状
        if not hasattr(self, "_fused_printed"):
            print(f"🧩 FFBlock输出 fused 形状: {fused.shape}")
            self._fused_printed = True

        # --- 输出回归 ---
        # FFBlock输出已经是空间特征图 [B, C, H, W]
        pooled = F.adaptive_avg_pool2d(fused, (1, 1)).view(B, -1)

        return self.regressor(pooled).squeeze(1)


# ==============================
# EarlyStopping 类
# ==============================
class EarlyStopping:
    def __init__(self, patience=10, verbose=True, delta=0, path='checkpoint.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta
        self.path = path
        self.val_loss_min = float('inf')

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
            print(f"Validation loss decreased ({self.val_loss_min:.6f} → {val_loss:.6f}). Saving model...")
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


# ==============================
# 训练与评估流程
# ==============================
def calculate_metrics(preds, labels):
    preds, labels = np.array(preds), np.array(labels)
    plcc, _ = pearsonr(preds, labels)
    srcc, _ = spearmanr(preds, labels)
    rmse = np.sqrt(mean_squared_error(labels, preds))
    return {'PLCC': plcc, 'SRCC': srcc, 'RMSE': rmse}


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
        try:
            print(f"🎮 GPU信息: {torch.cuda.get_device_name(0)}")
        except:
            pass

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

    train_loader = DataLoader(Subset(dataset, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(Subset(dataset, val_idx),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True,
                            collate_fn=collate_fn)

    model = StereoImageRegressor(freeze_backbone=args.freeze_backbone).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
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
            optimizer.step()
            total_loss += loss.item()
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        avg_train_loss = total_loss / max(1, len(train_loader))
        train_losses.append(avg_train_loss)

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
        avg_val_loss = val_loss / max(1, len(val_loader))
        val_losses.append(avg_val_loss)
        metrics = calculate_metrics(val_preds, val_mos)
        if best_metrics is None or metrics['PLCC'] > best_metrics['PLCC']:
            best_metrics = metrics
            best_epoch = epoch + 1
        print(f"Epoch {epoch + 1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
              f"PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}")
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered!")
            break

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
    csv_file = mos_path
    viewport_dir = view_path
    dataset = StereoViewportMOSDataset(csv_file, viewport_dir)

    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]

    all_ids = dataset.img_ids
    test_idx = [i for i, id in enumerate(all_ids) if id in test_ids]
    test_loader = DataLoader(Subset(dataset, test_idx),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True,
                             collate_fn=collate_fn)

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
    print(f"📊 测试指标: PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="立体图像质量评估模型（多尺度差分 + 自定义FFBlock）")
    parser.add_argument('--train_ids', required=True, help='训练集ID文件路径')
    parser.add_argument('--test_ids', required=True, help='测试集ID文件路径')
    parser.add_argument('--batch_size', type=int, default=4, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--freeze_backbone', type=bool, default=True, help='是否冻结主干网络')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--mode', choices=['train', 'eval'], default='train', help='运行模式')
    args = parser.parse_args()

    if args.mode == 'train':
        train_stereo_model(args)
    else:
        evaluate_model(args)


if __name__ == "__main__":
    main()