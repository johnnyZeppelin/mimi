
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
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
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

try:
    from torch.amp import autocast, GradScaler  # modern API
    _USE_TORCH_AMP = True
except Exception:
    from torch.cuda.amp import autocast, GradScaler  # fallback
    _USE_TORCH_AMP = False

mos_path = "/home/jovyan/shared/sifanli/others/soiqa/all_mos.csv"
view_path = "/home/jovyan/shared/sifanli/others/soiqa/viewports"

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

def collate_fn(batch):
    lefts, rights, moss, names = zip(*batch)
    nl = [l.size(0) for l in lefts]
    nr = [r.size(0) for r in rights]
    max_nl = max(nl) if len(nl) > 0 else 0
    max_nr = max(nr) if len(nr) > 0 else 0

    def pad_and_mask(vps, maxn):
        padded, masks = [], []
        for vp in vps:
            n = vp.size(0)
            pad_n = maxn - n
            if pad_n > 0:
                pad = torch.zeros((pad_n, *vp.shape[1:]))
                vp = torch.cat([vp, pad], dim=0)
            padded.append(vp)
            m = torch.zeros(maxn)
            m[:n] = 1.0
            masks.append(m)
        return torch.stack(padded), torch.stack(masks)

    if max_nl == 0:
        lefts = torch.zeros((len(batch), 0, 3, 224, 224))
        lmask = torch.zeros((len(batch), 0))
    else:
        lefts, lmask = pad_and_mask(lefts, max_nl)

    if max_nr == 0:
        rights = torch.zeros((len(batch), 0, 3, 224, 224))
        rmask = torch.zeros((len(batch), 0))
    else:
        rights, rmask = pad_and_mask(rights, max_nr)

    moss = torch.stack(moss)
    return lefts, rights, lmask, rmask, moss, names

class StereoViewportMOSDataset(Dataset):
    def __init__(self, csv_file, viewport_dir, transform=None, viewport_size=224, is_train=False):
        print(f"📁 加载数据集: {csv_file}")
        self.mos_map = read_mos_table(os.path.dirname(csv_file))
        self.df = pd.read_csv(csv_file)[['img_id', 'overall']]
        self.viewport_dir = viewport_dir
        if transform is not None:
            self.transform = transform
        else:
            if is_train:
                self.transform = transforms.Compose([
                    transforms.Resize((viewport_size, viewport_size)),
                    transforms.RandomApply([transforms.ColorJitter(0.05,0.05,0.05,0.02)], p=0.3),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((viewport_size, viewport_size)),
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
            imgs = []
            if os.path.exists(viewport_dir):
                for view_file in sorted(os.listdir(viewport_dir)):
                    if view_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        p = os.path.join(viewport_dir, view_file)
                        try:
                            img = Image.open(p).convert('RGB')
                            imgs.append(self.transform(img))
                        except Exception as e:
                            print(f"⚠️ 无法加载 {p}, 错误: {e}")
                            continue
            if len(imgs) == 0:
                return torch.zeros((0, 3, self.viewport_size, self.viewport_size))
            return torch.stack(imgs)

        left_imgs = load_viewports(left_viewport_dir)
        right_imgs = load_viewports(right_viewport_dir)
        return left_imgs, right_imgs, mos, img_id

class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        reduced = max(1, in_channels // 8)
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

class ViewportAttention(nn.Module):
    """FP16-safe attention over viewports with masking."""
    def __init__(self, c):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, V, mask):
        B, N, C, H, W = V.shape
        if N == 0:
            return torch.zeros((B, C, H, W), device=V.device, dtype=V.dtype)
        g = V.mean(dim=[3,4])                            # [B,N,C]
        logits = self.mlp(g.float()).squeeze(-1)         # compute in FP32 for stability
        mask_bool = mask.to(dtype=torch.bool, device=logits.device)
        # Use dtype-safe minimum to avoid FP16 overflow
        neg_inf = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~mask_bool, neg_inf) # [B,N]
        attn = torch.softmax(logits, dim=1).to(dtype=V.dtype)  # back to input dtype
        attn = attn.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B,N,1,1,1]
        pooled = (V * attn).sum(dim=1)                   # [B,C,H,W]
        return pooled

class StereoImageRegressor(nn.Module):
    def __init__(self, hidden_dims=[1024, 256, 64], use_view_attn=False):
        super().__init__()
        print("🔄 初始化模型...")
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])
        self.feature_dim = 2048

        self.spatial_attention = SpatialSelfAttention(self.feature_dim)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.use_view_attn = use_view_attn
        if self.use_view_attn:
            self.viewpool = ViewportAttention(self.feature_dim)

        self.weight_branch = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2)
        )

        fusion_dim = self.feature_dim * 2
        print(f"🧩 融合特征维度: {fusion_dim}")
        layers = []
        current = fusion_dim
        for i, h in enumerate(hidden_dims):
            layers += [nn.Linear(current, h), nn.ReLU(), nn.Dropout(0.1)]
            print(f"  📐 隐藏层 {i + 1}: {current} -> {h}")
            current = h
        layers.append(nn.Linear(current, 1))
        self.regressor = nn.Sequential(*layers)
        print("✅ 模型初始化完成")

    def masked_mean(self, feats, mask):
        if feats.size(1) == 0:
            return torch.zeros((feats.size(0), feats.size(2), feats.size(3), feats.size(4)), device=feats.device, dtype=feats.dtype)
        mask = mask.view(mask.size(0), mask.size(1), 1, 1, 1)
        feats = feats * mask
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return feats.sum(dim=1) / denom

    def _infer_feat_hw(self, H, W, device):
        with torch.no_grad():
            x = torch.zeros(1, 3, H, W, device=device)
            y = self.feature_extractor(x)
            return y.shape[2], y.shape[3]

    def forward(self, left_imgs, right_imgs, lmask, rmask):
        B, Nl, _, H, W = left_imgs.shape
        _, Nr, _, _, _ = right_imgs.shape

        Hf = Wf = None
        FL = FR = None

        if Nl > 0:
            FL_raw = self.feature_extractor(left_imgs.view(B * Nl, 3, H, W))
            _, C, Hf, Wf = FL_raw.shape
            FL = FL_raw.view(B, Nl, C, Hf, Wf)
        if Nr > 0:
            FR_raw = self.feature_extractor(right_imgs.view(B * Nr, 3, H, W))
            _, C2, Hf2, Wf2 = FR_raw.shape
            if Hf is None:
                Hf, Wf = Hf2, Wf2
            FR = FR_raw.view(B, Nr, C2, Hf, Wf)

        if FL is None:
            if Hf is None or Wf is None:
                Hf, Wf = self._infer_feat_hw(H, W, left_imgs.device)
            FL = left_imgs.new_zeros((B, 0, self.feature_dim, Hf, Wf))
        if FR is None:
            if Hf is None or Wf is None:
                Hf, Wf = self._infer_feat_hw(H, W, right_imgs.device)
            FR = right_imgs.new_zeros((B, 0, self.feature_dim, Hf, Wf))

        if self.use_view_attn:
            FL_agg = self.viewpool(FL, lmask)
            FR_agg = self.viewpool(FR, rmask)
        else:
            FL_agg = self.masked_mean(FL, lmask)
            FR_agg = self.masked_mean(FR, rmask)

        FL_g = self.global_pool(FL_agg).view(B, -1)
        FR_g = self.global_pool(FR_agg).view(B, -1)

        w_logits = self.weight_branch(torch.cat([FL_g, FR_g], dim=1))
        w = torch.softmax(w_logits, dim=1)
        EL, ER = w[:, 0:1], w[:, 1:2]

        FLR = FL_agg * EL.view(B,1,1,1)
        FRL = FR_agg * ER.view(B,1,1,1)
        sum_branch = FLR + FRL
        sum_g = self.global_pool(sum_branch).view(B, -1)

        FL_att = self.spatial_attention(FL_agg)
        FR_att = self.spatial_attention(FR_agg)
        FL_enh = FL_agg + FL_att
        FR_enh = FR_agg + FR_att
        diff_branch = FL_enh - FR_enh
        diff_g = self.global_pool(diff_branch).view(B, -1)

        fusion = torch.cat([sum_g, diff_g], dim=1)
        return self.regressor(fusion).squeeze(1)

class EarlyStoppingMax:
    def __init__(self, patience=10, verbose=True, path='checkpoint.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best = -np.inf
        self.early_stop = False
        self.path = path

    def __call__(self, metric_value, model):
        if metric_value <= self.best + 1e-12:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            if self.verbose:
                print(f"Metric improved ({self.best:.6f} --> {metric_value:.6f}). Saving model...")
            torch.save(model.state_dict(), self.path)
            self.best = metric_value
            self.counter = 0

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

def logistic4(x, b1, b2, b3, b4):
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(b2 * (x - b3)))) + b4

def fit_calibration(preds, labels):
    x = np.array(preds, dtype=np.float64)
    y = np.array(labels, dtype=np.float64)
    p0 = [1.0, 1.0, x.mean(), y.mean()]
    try:
        popt, _ = curve_fit(logistic4, x, y, p0=p0, maxfev=5000)
        return popt.tolist()
    except Exception as e:
        print(f"⚠️ 标定拟合失败: {e}")
        return None

def apply_calibration(preds, params):
    if params is None:
        return preds
    b1, b2, b3, b4 = params
    x = np.array(preds, dtype=np.float64)
    y = logistic4(x, b1, b2, b3, b4)
    return y.tolist()

def pearson_loss(pred, target):
    pred = pred - pred.mean()
    target = target - target.mean()
    num = (pred * target).sum()
    den = pred.norm() * target.norm() + 1e-8
    return 1.0 - num / den

def build_transforms(viewport_size, is_train):
    if is_train:
        return transforms.Compose([
            transforms.Resize((viewport_size, viewport_size)),
            transforms.RandomApply([transforms.ColorJitter(0.05,0.05,0.05,0.02)], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((viewport_size, viewport_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def unfreeze_backbone_layers(model, mode='layer4'):
    for p in model.feature_extractor.parameters():
        p.requires_grad = False
    modules = list(model.feature_extractor.children())
    if mode == 'layer4' and len(modules) >= 1:
        for p in modules[-1].parameters():
            p.requires_grad = True
    elif mode == 'layer34' and len(modules) >= 2:
        for p in modules[-2].parameters():
            p.requires_grad = True
        for p in modules[-1].parameters():
            p.requires_grad = True

def param_groups_for_optimizer(model, base_lr, unfreeze_mode):
    head_params, backbone_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith('feature_extractor'):
            backbone_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if len(head_params) > 0:
        groups.append({'params': head_params, 'lr': base_lr})
    if len(backbone_params) > 0:
        groups.append({'params': backbone_params, 'lr': base_lr * 0.1})
    return groups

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

def logistic4(x, b1, b2, b3, b4):
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(b2 * (x - b3)))) + b4

def fit_calibration(preds, labels):
    x = np.array(preds, dtype=np.float64)
    y = np.array(labels, dtype=np.float64)
    p0 = [1.0, 1.0, x.mean(), y.mean()]
    try:
        popt, _ = curve_fit(logistic4, x, y, p0=p0, maxfev=5000)
        return popt.tolist()
    except Exception as e:
        print(f"⚠️ 标定拟合失败: {e}")
        return None

def apply_calibration(preds, params):
    if params is None:
        return preds
    b1, b2, b3, b4 = params
    x = np.array(preds, dtype=np.float64)
    y = logistic4(x, b1, b2, b3, b4)
    return y.tolist()

def pearson_loss(pred, target):
    pred = pred - pred.mean()
    target = target - target.mean()
    num = (pred * target).sum()
    den = pred.norm() * target.norm() + 1e-8
    return 1.0 - num / den

def build_transforms(viewport_size, is_train):
    if is_train:
        return transforms.Compose([
            transforms.Resize((viewport_size, viewport_size)),
            transforms.RandomApply([transforms.ColorJitter(0.05,0.05,0.05,0.02)], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((viewport_size, viewport_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def unfreeze_backbone_layers(model, mode='layer4'):
    for p in model.feature_extractor.parameters():
        p.requires_grad = False
    modules = list(model.feature_extractor.children())
    if mode == 'layer4' and len(modules) >= 1:
        for p in modules[-1].parameters():
            p.requires_grad = True
    elif mode == 'layer34' and len(modules) >= 2:
        for p in modules[-2].parameters():
            p.requires_grad = True
        for p in modules[-1].parameters():
            p.requires_grad = True

def param_groups_for_optimizer(model, base_lr, unfreeze_mode):
    head_params, backbone_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith('feature_extractor'):
            backbone_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if len(head_params) > 0:
        groups.append({'params': head_params, 'lr': base_lr})
    if len(backbone_params) > 0:
        groups.append({'params': backbone_params, 'lr': base_lr * 0.1})
    return groups

def train_stereo_model(args):
    print("🚀 开始训练...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 使用设备: {device}")
    if device == "cuda":
        print(f"🎮 GPU信息: {torch.cuda.get_device_name(0)}")

    csv_file = mos_path
    viewport_dir = view_path

    ds_train = StereoViewportMOSDataset(csv_file, viewport_dir,
                                        transform=build_transforms(args.viewport_size, True),
                                        viewport_size=args.viewport_size, is_train=True)
    ds_val = StereoViewportMOSDataset(csv_file, viewport_dir,
                                      transform=build_transforms(args.viewport_size, False),
                                      viewport_size=args.viewport_size, is_train=False)

    with open(args.train_ids) as f:
        train_ids = [x.strip() for x in f if x.strip()]
    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]

    all_ids = ds_train.img_ids
    train_idx = [i for i, id in enumerate(all_ids) if id in train_ids]
    val_idx = [i for i, id in enumerate(all_ids) if id in test_ids]

    print(f"📋 数据划分:")
    print(f"  🏋️ 训练集: {len(train_idx)} 个样本")
    print(f"  🧪 验证集: {len(val_idx)} 个样本")

    train_loader = DataLoader(Subset(ds_train, train_idx),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(Subset(ds_val, val_idx),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True,
                            collate_fn=collate_fn)

    print(f"⚙️  训练参数:")
    print(f"  📦 Batch size: {args.batch_size}")
    print(f"  📚 总epoch数: {args.epochs}")
    print(f"  📖 学习率: {args.lr}")
    print(f"  ⏳ Patience: {args.patience}")
    print(f"  🎯 Unfreeze: {args.unfreeze}")
    print(f"  🧠 Pearson α: {args.pearson_alpha}")
    print(f"  🔎 Viewport attention: {args.use_viewport_attention}")
    print(f"  🧮 AMP: {args.amp}  (using {'torch.amp' if _USE_TORCH_AMP else 'torch.cuda.amp'})")

    model = StereoImageRegressor(use_view_attn=args.use_viewport_attention).to(device)
    unfreeze_backbone_layers(model, args.unfreeze)

    groups = param_groups_for_optimizer(model, args.lr, args.unfreeze)
    optimizer = AdamW(groups, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    scaler = GradScaler(enabled=(device=='cuda' and args.amp))

    os.makedirs(args.output_dir, exist_ok=True)
    best_model_path = os.path.join(args.output_dir, "best_model.pth")
    calib_path = os.path.join(args.output_dir, "calibration_params.json")

    early_stopping = EarlyStoppingMax(patience=args.patience, path=best_model_path)

    train_losses, val_losses = [], []
    best_metrics, best_epoch = None, 0
    best_calib = None

    print("\n" + "=" * 60)
    print("🏁 开始训练循环")
    print("=" * 60)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]")

        for l, r, lmask, rmask, mos, _ in train_bar:
            l, r, lmask, rmask, mos = l.to(device), r.to(device), lmask.to(device), rmask.to(device), mos.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type='cuda', enabled=(device=='cuda' and args.amp)):
                pred = model(l, r, lmask, rmask)
                loss = criterion(pred, mos) + args.pearson_alpha * pearson_loss(pred, mos)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            train_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = total_loss / max(1, len(train_loader))
        train_losses.append(avg_train_loss)

        model.eval()
        val_preds, val_mos, val_names = [], [], []
        val_loss = 0.0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Val]")
            for l, r, lmask, rmask, mos, names in val_bar:
                l, r, lmask, rmask, mos = l.to(device), r.to(device), lmask.to(device), rmask.to(device), mos.to(device)
                with autocast(device_type='cuda', enabled=(device=='cuda' and args.amp)):
                    preds = model(l, r, lmask, rmask)
                    batch_loss = criterion(preds, mos)
                val_loss += batch_loss.item()
                val_preds.extend(preds.cpu().numpy())
                val_mos.extend(mos.cpu().numpy())
                val_names.extend(names)
                val_bar.set_postfix({'val_loss': f'{batch_loss.item():.4f}'})

        avg_val_loss = val_loss / max(1, len(val_loader))
        val_losses.append(avg_val_loss)

        metrics = calculate_metrics(val_preds, val_mos)

        key_metric = metrics.get(args.select_best_metric, metrics['PLCC'])
        if best_metrics is None or key_metric > best_metrics.get(args.select_best_metric, -np.inf):
            best_metrics = metrics
            best_epoch = epoch + 1
            if args.calibrate:
                best_calib = fit_calibration(val_preds, val_mos)
                if best_calib is not None:
                    with open(calib_path, 'w') as f:
                        json.dump({'params': best_calib}, f, indent=2, ensure_ascii=False)

        print(f"Epoch {epoch + 1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
              f"PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}")

        early_stopping(key_metric, model)
        scheduler.step()
        if early_stopping.early_stop:
            print("Early stopping triggered!")
            break

    print("\n" + "=" * 60)
    print("🎉 训练完成!")
    print("=" * 60)
    print(f"🏆 最佳模型在 epoch {best_epoch}")
    print(f"🎯 最佳指标: PLCC={best_metrics['PLCC']:.4f}, SRCC={best_metrics['SRCC']:.4f}, RMSE={best_metrics['RMSE']:.4f}")

    training_results = {
        'best_epoch': best_epoch,
        'best_metrics': best_metrics,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'training_args': vars(args),
        'calibration_params': best_calib
    }
    save_results(training_results, args.output_dir, 'training_results.json')
    plot_loss(train_losses, val_losses, args.output_dir)
    plot_scatter(val_preds, val_mos, args.output_dir)
    save_predictions_csv(val_preds, val_mos, val_names, args.output_dir)

    if args.calibrate and best_calib is not None:
        with open(calib_path, 'w') as f:
            json.dump({'params': best_calib}, f, indent=2, ensure_ascii=False)
        print(f"🧭 校准参数已保存到: {calib_path}")

    print("✅ 训练完成!")

def evaluate_model(args):
    print("🧪 开始评估...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 使用设备: {device}")

    csv_file = mos_path
    viewport_dir = view_path
    ds_test = StereoViewportMOSDataset(csv_file, viewport_dir,
                                       transform=build_transforms(args.viewport_size, False),
                                       viewport_size=args.viewport_size, is_train=False)

    with open(args.test_ids) as f:
        test_ids = [x.strip() for x in f if x.strip()]

    all_ids = ds_test.img_ids
    test_idx = [i for i, id in enumerate(all_ids) if id in test_ids]
    test_loader = DataLoader(Subset(ds_test, test_idx),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True,
                             collate_fn=collate_fn)
    print(f"📊 测试样本数: {len(test_idx)}")

    model = StereoImageRegressor(use_view_attn=args.use_viewport_attention).to(device)

    best_model_path = os.path.join(args.output_dir, "best_model.pth")
    state = torch.load(best_model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    calib_params = None
    calib_path = os.path.join(args.output_dir, "calibration_params.json")
    if args.calibrate and os.path.exists(calib_path):
        try:
            with open(calib_path, 'r') as f:
                calib_params = json.load(f).get('params', None)
            print("🧭 载入标定参数用于测试评估")
        except Exception as e:
            print(f"⚠️ 无法载入标定参数: {e}")

    preds, gts, names = [], [], []
    with torch.no_grad():
        for l, r, lmask, rmask, mos, img_names in tqdm(test_loader, desc="Evaluating"):
            l, r, lmask, rmask, mos = l.to(device), r.to(device), lmask.to(device), rmask.to(device), mos.to(device)
            outputs = model(l, r, lmask, rmask)
            preds.extend(outputs.cpu().numpy())
            gts.extend(mos.cpu().numpy())
            names.extend(img_names)

    if calib_params is not None:
        preds = apply_calibration(preds, calib_params)

    metrics = calculate_metrics(preds, gts)
    save_results(metrics, args.output_dir, filename="eval_results.json")
    save_predictions_csv(preds, gts, names, args.output_dir, filename="eval_predictions.csv")
    plot_scatter(preds, gts, args.output_dir, title="Test Prediction vs Ground Truth", fname="eval_pred_vs_true.png")

    print("🎉 评估完成!")
    print(f"📊 测试指标: PLCC={metrics['PLCC']:.4f}, SRCC={metrics['SRCC']:.4f}, RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}")

def main():
    parser = argparse.ArgumentParser(description="立体图像质量评估模型（v3，FP16安全掩码）")
    parser.add_argument('--train_ids', required=True, help='训练集ID文件路径')
    parser.add_argument('--test_ids', required=True, help='验证/测试ID文件路径')
    parser.add_argument('--batch_size', type=int, default=4, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--viewport_size', type=int, default=224, help='视口大小（可尝试288/320）')
    parser.add_argument('--pearson_alpha', type=float, default=0.2, help='Pearson loss 权重')
    parser.add_argument('--unfreeze', choices=['none', 'layer4', 'layer34'], default='layer4', help='微调策略')
    parser.add_argument('--use_viewport_attention', action='store_true', help='使用视口注意力聚合')
    parser.add_argument('--amp', action='store_true', help='使用混合精度训练')
    parser.add_argument('--calibrate', action='store_true', help='启用4参数逻辑回归标定')
    parser.add_argument('--select_best_metric', choices=['PLCC','SRCC'], default='PLCC', help='保存最佳模型的指标')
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
