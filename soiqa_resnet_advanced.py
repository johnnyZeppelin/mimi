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
import random

mos_path = "/home/jovyan/shared/sifanli/others/soiqa/all_mos.csv"
view_path = "/home/jovyan/shared/sifanli/others/soiqa/viewports"

# ==============================
# Helper Functions
# ==============================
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

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

# ==============================
# Custom Collate with Masking
# ==============================
def collate_fn(batch):
    lefts, rights, moss, names = zip(*batch)
    max_nl = max([l.size(0) for l in lefts])
    max_nr = max([r.size(0) for r in rights])

    def pad_to_max(vps, maxn):
        pad_list = []
        mask_list = [] # 1 for valid, 0 for pad
        for vp in vps:
            n = vp.size(0)
            pad_n = maxn - n
            mask = torch.cat([torch.ones(n), torch.zeros(pad_n)], dim=0)
            
            if pad_n > 0:
                pad = torch.zeros((pad_n, *vp.shape[1:]))
                vp = torch.cat([vp, pad], dim=0)
            
            pad_list.append(vp)
            mask_list.append(mask)
        return torch.stack(pad_list), torch.stack(mask_list).bool()

    lefts, left_masks = pad_to_max(lefts, max_nl)
    rights, right_masks = pad_to_max(rights, max_nr)
    moss = torch.stack(moss)
    return lefts, left_masks, rights, right_masks, moss, names

# ==============================
# Dataset
# ==============================
class StereoViewportMOSDataset(Dataset):
    def __init__(self, csv_file, viewport_dir, is_train=False, viewport_size=224):
        self.mos_map = read_mos_table(os.path.dirname(csv_file))
        self.df = pd.read_csv(csv_file)[['img_id', 'overall']]
        self.viewport_dir = viewport_dir
        self.viewport_size = viewport_size
        
        # Data Augmentation for Training
        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((viewport_size, viewport_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((viewport_size, viewport_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        self.img_ids = self.df['img_id'].tolist()
        self.mos_scores = self.df['overall'].values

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
                # Ensure consistent sorting
                files = sorted([f for f in os.listdir(viewport_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                for view_file in files:
                    p = os.path.join(viewport_dir, view_file)
                    try:
                        img = Image.open(p).convert('RGB')
                        viewport_imgs.append(self.transform(img))
                    except Exception:
                        continue
            
            if len(viewport_imgs) == 0:
                viewport_imgs = [torch.zeros(3, self.viewport_size, self.viewport_size)]
            
            return torch.stack(viewport_imgs)

        left_imgs = load_viewports(left_viewport_dir)
        right_imgs = load_viewports(right_viewport_dir)
        return left_imgs, right_imgs, mos, img_id

# ==============================
# Advanced Modules
# ==============================
class ViewportAttention(nn.Module):
    """Learns to weight viewports based on their content (Quality-aware pooling)"""
    def __init__(self, feature_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        # x: [B, N, C]
        # mask: [B, N] (True for valid, False for padding)
        
        scores = self.attn(x).squeeze(-1) # [B, N]
        
        # Mask out padding (set to -inf before softmax)
        scores = scores.masked_fill(~mask, float('-inf'))
        
        weights = torch.softmax(scores, dim=1) # [B, N]
        
        # Weighted sum
        # x: [B, N, C], weights: [B, N, 1]
        out = torch.sum(x * weights.unsqueeze(-1), dim=1) # [B, C]
        return out

class ResNetMultiLevel(nn.Module):
    """Extracts features from Layer 3 and Layer 4 of ResNet"""
    def __init__(self, freeze_backbone=False):
        super().__init__()
        base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.layer0_2 = nn.Sequential(*list(base.children())[:6]) # Up to layer 2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        
        if freeze_backbone:
            for p in self.parameters():
                p.requires_grad = False
        
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Layer 3 out: 1024 channels, Layer 4 out: 2048 channels
        self.out_dim = 1024 + 2048 

    def forward(self, x):
        x = self.layer0_2(x)
        l3 = self.layer3(x)
        l4 = self.layer4(l3)
        
        l3_g = self.gap(l3).flatten(1)
        l4_g = self.gap(l4).flatten(1)
        
        return torch.cat([l3_g, l4_g], dim=1) # Concat multi-scale features

class StereoImageRegressorAdvanced(nn.Module):
    def __init__(self, freeze_backbone=False):
        super().__init__()
        print("🔄 Initialize Advanced Model (Multi-scale + Attention Pooling)")

        self.backbone = ResNetMultiLevel(freeze_backbone=freeze_backbone)
        feature_dim = self.backbone.out_dim # 3072

        # Viewport Attention Pooling
        self.vp_attn_l = ViewportAttention(feature_dim)
        self.vp_attn_r = ViewportAttention(feature_dim)

        # Binocular Gating (Sum branch weights)
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2),
            nn.Sigmoid()
        )

        # Spatial Attention (Channel-wise refinement for Diff branch)
        self.channel_attn = nn.Sequential(
             nn.Linear(feature_dim, feature_dim // 4),
             nn.ReLU(),
             nn.Linear(feature_dim // 4, feature_dim),
             nn.Sigmoid()
        )

        # Regressor
        # Input: Sum (3072) + Diff (3072) = 6144
        fusion_dim = feature_dim * 2
        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, left_imgs, left_mask, right_imgs, right_mask):
        """
        left_imgs: [B, Nl, 3, H, W]
        left_mask: [B, Nl]
        """
        B, Nl, _, H, W = left_imgs.shape
        _, Nr, _, _, _ = right_imgs.shape

        # 1. Feature Extraction (Backbone)
        # Flatten batch and viewports -> [B*N, 3, H, W]
        left_feats = self.backbone(left_imgs.view(-1, 3, H, W)) # [B*Nl, C]
        right_feats = self.backbone(right_imgs.view(-1, 3, H, W)) # [B*Nr, C]

        # Reshape back -> [B, N, C]
        left_feats = left_feats.view(B, Nl, -1)
        right_feats = right_feats.view(B, Nr, -1)

        # 2. Viewport Aggregation (Attention Pooling)
        # This learns to focus on the 'worst' parts or most salient parts
        FL = self.vp_attn_l(left_feats, left_mask) # [B, C]
        FR = self.vp_attn_r(right_feats, right_mask) # [B, C]

        # 3. Binocular Fusion
        # Gating weights
        concat = torch.cat([FL, FR], dim=1)
        weights = self.gate(concat)
        w_l, w_r = weights[:, 0:1], weights[:, 1:2]
        denom = w_l + w_r + 1e-6
        
        # Weighted Sum Branch
        feat_sum = FL * (w_l / denom) + FR * (w_r / denom)

        # Enhanced Difference Branch
        # Apply channel attention to emphasize specific distortion channels
        FL_enhanced = FL * self.channel_attn(FL)
        feat_diff = torch.abs(FL_enhanced - FR)

        # 4. Regression
        fusion = torch.cat([feat_sum, feat_diff], dim=1)
        return self.regressor(fusion).squeeze(1)

# ==============================
# Training Setup
# ==============================
class EarlyStopping:
    def __init__(self, patience=10, path='checkpoint.pth'):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.path = path

    def __call__(self, val_metric, model):
        # Assuming higher metric (PLCC) is better. 
        # If using Loss, flip logic. Here we use PLCC as primary or Loss.
        # Let's use Loss (min) logic for safety.
        score = -val_metric 

        if self.best_score is None:
            self.best_score = score
            torch.save(model.state_dict(), self.path)
        elif score < self.best_score:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            torch.save(model.state_dict(), self.path)
            print("🔥 Model saved (improved metric)")
            self.counter = 0

def calculate_metrics(preds, labels):
    preds, labels = np.array(preds), np.array(labels)
    try:
        plcc, _ = pearsonr(preds, labels)
        srcc, _ = spearmanr(preds, labels)
        rmse = np.sqrt(mean_squared_error(labels, preds))
        mae = np.mean(np.abs(preds - labels))
    except:
        plcc, srcc, rmse, mae = 0.0, 0.0, float('inf'), float('inf')
    return dict(PLCC=plcc, SRCC=srcc, RMSE=rmse, MAE=mae)

def train_stereo_model(args):
    print("🚀 Starting Advanced Training...")
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = StereoViewportMOSDataset(mos_path, view_path, is_train=True)
    
    # Read Split
    with open(args.train_ids) as f: train_ids = [x.strip() for x in f if x.strip()]
    with open(args.test_ids) as f: test_ids = [x.strip() for x in f if x.strip()]

    all_ids = dataset.img_ids
    train_idx = [i for i, id in enumerate(all_ids) if id in train_ids]
    val_idx = [i for i, id in enumerate(all_ids) if id in test_ids]

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True, 
                              num_workers=4, pin_memory=True, collate_fn=collate_fn)
    
    # Validation set shouldn't have random augmentations
    val_dataset = StereoViewportMOSDataset(mos_path, view_path, is_train=False)
    val_loader = DataLoader(Subset(val_dataset, val_idx), batch_size=args.batch_size, shuffle=False, 
                            num_workers=4, pin_memory=True, collate_fn=collate_fn)

    # Init Model with Unfrozen backbone option
    model = StereoImageRegressorAdvanced(freeze_backbone=args.freeze_backbone).to(device)

    # Differential Learning Rates
    # Backbone: Low LR, Head: High LR
    backbone_params = list(map(id, model.backbone.parameters()))
    head_params = filter(lambda p: id(p) not in backbone_params, model.parameters())
    
    optimizer = optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': args.lr * 0.1}, # 10x smaller LR for ResNet
        {'params': head_params, 'lr': args.lr}
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.SmoothL1Loss() # More robust than MSE

    os.makedirs(args.output_dir, exist_ok=True)
    best_model_path = os.path.join(args.output_dir, "best_model.pth")
    early_stopping = EarlyStopping(patience=args.patience, path=best_model_path)

    results = {'train_loss': [], 'val_loss': []}

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        
        for l, lm, r, rm, mos, _ in loop:
            l, lm = l.to(device), lm.to(device)
            r, rm = r.to(device), rm.to(device)
            mos = mos.to(device)

            optimizer.zero_grad()
            pred = model(l, lm, r, rm)
            loss = criterion(pred, mos)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_preds, val_mos = [], []
        epoch_val_loss = 0
        
        with torch.no_grad():
            for l, lm, r, rm, mos, _ in val_loader:
                l, lm = l.to(device), lm.to(device)
                r, rm = r.to(device), rm.to(device)
                mos = mos.to(device)
                
                pred = model(l, lm, r, rm)
                loss = criterion(pred, mos)
                epoch_val_loss += loss.item()
                
                val_preds.extend(pred.cpu().numpy())
                val_mos.extend(mos.cpu().numpy())

        metrics = calculate_metrics(val_preds, val_mos)
        avg_val_loss = epoch_val_loss / len(val_loader)
        
        print(f"End Epoch {epoch+1}: Train Loss={train_loss/len(train_loader):.4f} | "
              f"Val Loss={avg_val_loss:.4f} | PLCC={metrics['PLCC']:.4f} | SRCC={metrics['SRCC']:.4f} | RMSE={metrics['RMSE']:.4f}")
        
        results['train_loss'].append(train_loss/len(train_loader))
        results['val_loss'].append(avg_val_loss)

        # Early Stopping based on Validation Loss
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    save_results(results, args.output_dir)

def save_results(data, dir):
    with open(os.path.join(dir, 'log.json'), 'w') as f:
        json.dump(data, f, indent=4)

def evaluate_model(args):
    print("🧪 Evaluation Mode")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    dataset = StereoViewportMOSDataset(mos_path, view_path, is_train=False)
    with open(args.test_ids) as f: test_ids = [x.strip() for x in f if x.strip()]
    test_idx = [i for i, id in enumerate(dataset.img_ids) if id in test_ids]
    
    loader = DataLoader(Subset(dataset, test_idx), batch_size=args.batch_size, shuffle=False, 
                        collate_fn=collate_fn, num_workers=4)
    
    model = StereoImageRegressorAdvanced(freeze_backbone=args.freeze_backbone).to(device)
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pth"), map_location=device))
    model.eval()
    
    preds, gts = [], []
    with torch.no_grad():
        for l, lm, r, rm, mos, _ in tqdm(loader):
            l, lm, r, rm = l.to(device), lm.to(device), r.to(device), rm.to(device)
            out = model(l, lm, r, rm)
            preds.extend(out.cpu().numpy())
            gts.extend(mos.numpy())
            
    metrics = calculate_metrics(preds, gts)
    print(f"🏆 Final Test Results: PLCC={metrics['PLCC']:.4f} | SRCC={metrics['SRCC']:.4f} | RMSE={metrics['RMSE']:.4f}")
    
    # Plotting
    plt.figure(figsize=(6,6))
    plt.scatter(gts, preds, alpha=0.5)
    plt.plot([min(gts), max(gts)], [min(gts), max(gts)], 'r--')
    plt.xlabel('Ground Truth')
    plt.ylabel('Prediction')
    plt.title(f'PLCC: {metrics["PLCC"]:.4f}')
    plt.savefig(os.path.join(args.output_dir, 'scatter.png'))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_ids', required=True)
    parser.add_argument('--test_ids', required=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--freeze_backbone', action='store_true', help="Default is False (Unfrozen)")
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--mode', default='train', choices=['train', 'eval'])
    args = parser.parse_args()

    if args.mode == 'train':
        train_stereo_model(args)
    else:
        evaluate_model(args)

if __name__ == "__main__":
    main()

