#!/usr/bin/env python3
# train_robust.py
"""
麻雀AI学習スクリプト（堅牢版）

新しいHDF5スキーマ（X_hand, X_river, X_dora, X_meta, y, mask）に対応。
SSH接続が切れても継続可能な設計。

特徴:
- 1 epoch ごとに学習率、accuracy、loss をログ
- 5 epoch ごとに学習曲線をプロット
- train/val accuracy, top-3 accuracy, loss, learning rate を記録
- チェックポイントからのレジューム対応
- nohup/screen/tmux 対応

使用方法:
    # 通常実行
    python train_robust.py --h5 ./dataset/mahjong.h5 --epochs 100

    # SSH切断しても継続（nohup）
    nohup python train_robust.py --h5 ./dataset/mahjong.h5 --epochs 100 > train.log 2>&1 &

    # screenで実行
    screen -S mahjong_train
    python train_robust.py --h5 ./dataset/mahjong.h5 --epochs 100
    # Ctrl+A, D でデタッチ

    # レジューム
    python train_robust.py --h5 ./dataset/mahjong.h5 --epochs 100 --resume
"""

import sys
import os
import json
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import time
import random
import traceback

import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

try:
    import matplotlib
    matplotlib.use('Agg')  # 非対話モード
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[WARN] matplotlib not available, plots will be skipped")

# パス設定
_script_dir = Path(__file__).parent
for path in [str(_script_dir)]:
    if path not in sys.path:
        sys.path.insert(0, path)


# =============================================================================
# 設定
# =============================================================================

@dataclass
class TrainConfig:
    """学習設定"""
    # データ
    h5_path: str = ""
    
    # 学習パラメータ
    epochs: int = 100
    batch_size: int = 512
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    
    # モデル
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    
    # 学習オプション
    use_amp: bool = True
    label_smoothing: float = 0.1
    early_stopping_patience: int = 10
    
    # 保存
    output_dir: str = "./output/train_run"
    save_every: int = 1
    plot_every: int = 5
    
    # その他
    seed: int = 42
    num_workers: int = 4
    resume: bool = False


# =============================================================================
# データセット
# =============================================================================

class MahjongHDF5Dataset(Dataset):
    """HDF5データセット（ファイルハンドルを維持して高速化）"""
    
    def __init__(self, h5_path: str, split: str = "train"):
        self.h5_path = h5_path
        self.split = split
        self._file = None
        
        with h5py.File(h5_path, "r") as f:
            if split not in f:
                raise ValueError(f"Split '{split}' not found")
            
            grp = f[split]
            self.n_samples = grp["y"].shape[0]
            
            # 形状を取得
            self.hand_dim = grp["X_hand"].shape[1] if len(grp["X_hand"].shape) > 1 else 37
            self.river_shape = grp["X_river"].shape[1:] if "X_river" in grp else (4, 24)
            self.dora_dim = grp["X_dora"].shape[1] if "X_dora" in grp else 5
            self.meta_dim = grp["X_meta"].shape[1] if "X_meta" in grp else 8
            self.num_classes = 37
        
        # ファイルハンドルを維持（ワーカー数0で使う場合のみ）
        self._open_file()
        
        logging.info(f"Dataset {split}: {self.n_samples:,} samples")
    
    def _open_file(self):
        """HDF5ファイルをオープン"""
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r", swmr=True)
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        self._open_file()
        grp = self._file[self.split]
        
        X_hand = grp["X_hand"][idx].astype(np.float32)
        X_river = np.clip(grp["X_river"][idx], 0, 36).astype(np.float32)
        X_dora = np.clip(grp["X_dora"][idx], 0, 36).astype(np.float32)
        X_meta = grp["X_meta"][idx].astype(np.float32)
        y = int(grp["y"][idx])
        mask = grp["mask"][idx].astype(np.float32)
        
        return {
            "X_hand": torch.from_numpy(X_hand),
            "X_river": torch.from_numpy(X_river),
            "X_dora": torch.from_numpy(X_dora),
            "X_meta": torch.from_numpy(X_meta),
            "y": torch.tensor(y, dtype=torch.long),
            "mask": torch.from_numpy(mask),
        }
    
    def __del__(self):
        if self._file is not None:
            self._file.close()


# =============================================================================
# モデル
# =============================================================================

class PositionalEncoding(nn.Module):
    """位置エンコーディング"""
    
    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MahjongTransformer(nn.Module):
    """麻雀打牌予測Transformer"""
    
    def __init__(
        self,
        hand_dim: int = 37,
        river_shape: Tuple[int, int] = (4, 24),
        dora_dim: int = 5,
        meta_dim: int = 8,
        num_classes: int = 37,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.river_len = river_shape[0] * river_shape[1]
        
        # Embeddings
        self.hand_encoder = nn.Sequential(
            nn.Linear(hand_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.river_embed = nn.Embedding(38, 32)  # 37 + 1 for padding
        self.river_encoder = nn.Sequential(
            nn.Linear(self.river_len * 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.dora_embed = nn.Embedding(38, 32)
        self.dora_encoder = nn.Sequential(
            nn.Linear(dora_dim * 32, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU()
        )
        
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU()
        )
        
        # 特徴結合
        self.feature_combiner = nn.Sequential(
            nn.Linear(d_model * 2 + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # 出力ヘッド
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, X_hand, X_river, X_dora, X_meta):
        batch_size = X_hand.shape[0]
        
        # Hand encoding
        hand_feat = self.hand_encoder(X_hand)  # [B, d_model]
        
        # River encoding
        river_idx = X_river.long().clamp(0, 37)  # [B, 4, R]
        river_emb = self.river_embed(river_idx)  # [B, 4, R, 32]
        river_flat = river_emb.view(batch_size, -1)  # [B, 4*R*32]
        river_feat = self.river_encoder(river_flat)  # [B, d_model]
        
        # Dora encoding
        dora_idx = X_dora.long().clamp(0, 37)  # [B, D]
        dora_emb = self.dora_embed(dora_idx)  # [B, D, 32]
        dora_flat = dora_emb.view(batch_size, -1)  # [B, D*32]
        dora_feat = self.dora_encoder(dora_flat)  # [B, d_model//2]
        
        # Meta encoding
        meta_feat = self.meta_encoder(X_meta)  # [B, d_model//2]
        
        # Combine all features
        aux_feat = torch.cat([dora_feat, meta_feat], dim=1)  # [B, d_model]
        combined = torch.cat([hand_feat, river_feat, aux_feat], dim=1)  # [B, d_model*3]
        combined = self.feature_combiner(combined)  # [B, d_model]
        
        # Transformer (single token, self-attention over features)
        x = combined.unsqueeze(1)  # [B, 1, d_model]
        x = self.transformer(x)  # [B, 1, d_model]
        x = x.squeeze(1)  # [B, d_model]
        
        # Output
        logits = self.output_head(x)  # [B, num_classes]
        
        return logits


# =============================================================================
# 損失関数
# =============================================================================

class MaskedLabelSmoothingLoss(nn.Module):
    """マスク対応ラベルスムージング損失"""
    
    def __init__(self, smoothing: float = 0.1, num_classes: int = 37):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
    
    def forward(self, logits, targets, mask):
        # マスク適用 (Float16対応: -1e4を使用)
        masked_logits = logits.clone()
        masked_logits[mask == 0] = -1e4
        
        # Log softmax
        log_probs = torch.log_softmax(masked_logits, dim=-1)
        log_probs = torch.clamp(log_probs, min=-100)
        
        # ラベルスムージング
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            n_valid = mask.sum(dim=1, keepdim=True).clamp(min=1)
            smooth_value = self.smoothing / (n_valid - 1).clamp(min=1)
            true_dist = mask * smooth_value
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
            true_dist = true_dist * mask  # マスク外は0
            true_dist = true_dist / true_dist.sum(dim=1, keepdim=True).clamp(min=1e-8)
        
        loss = (-true_dist * log_probs).sum(dim=1)
        return loss.mean()


# =============================================================================
# メトリクス
# =============================================================================

def calculate_metrics(logits, targets, mask):
    """精度を計算"""
    with torch.no_grad():
        # マスク適用
        masked_logits = logits.clone()
        masked_logits[mask == 0] = -1e4
        
        # Top-1
        preds = masked_logits.argmax(dim=1)
        top1_correct = (preds == targets).float()
        top1_acc = top1_correct.mean().item()
        
        # Top-3
        _, top3_preds = masked_logits.topk(min(3, logits.size(1)), dim=1)
        top3_correct = (top3_preds == targets.unsqueeze(1)).any(dim=1).float()
        top3_acc = top3_correct.mean().item()
    
    return top1_acc, top3_acc


# =============================================================================
# 学習ログ
# =============================================================================

@dataclass
class TrainMetrics:
    """学習メトリクス"""
    epoch: int = 0
    train_loss: float = 0.0
    train_acc: float = 0.0
    train_top3: float = 0.0
    val_loss: float = 0.0
    val_acc: float = 0.0
    val_top3: float = 0.0
    lr: float = 0.0
    epoch_time: float = 0.0


class TrainLogger:
    """学習ログ管理"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.history: List[TrainMetrics] = []
        self.log_file = self.output_dir / "train_log.jsonl"
        
        # ファイルハンドラ
        file_handler = logging.FileHandler(self.output_dir / "train.log")
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logging.getLogger().addHandler(file_handler)
    
    def log_epoch(self, metrics: TrainMetrics):
        """エポックログ"""
        self.history.append(metrics)
        
        # コンソール出力
        logging.info(
            f"Epoch {metrics.epoch:3d} | "
            f"Train L:{metrics.train_loss:.4f} A:{metrics.train_acc:.4f} T3:{metrics.train_top3:.4f} | "
            f"Val L:{metrics.val_loss:.4f} A:{metrics.val_acc:.4f} T3:{metrics.val_top3:.4f} | "
            f"LR:{metrics.lr:.2e} | Time:{metrics.epoch_time:.1f}s"
        )
        
        # JSONLに追記
        with open(self.log_file, "a") as f:
            f.write(json.dumps(asdict(metrics)) + "\n")
    
    def plot_curves(self, save_path: Optional[str] = None):
        """学習曲線をプロット"""
        if not HAS_MATPLOTLIB or len(self.history) == 0:
            return
        
        epochs = [m.epoch for m in self.history]
        
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss
        axs[0, 0].plot(epochs, [m.train_loss for m in self.history], 'b-', label='Train', linewidth=2)
        axs[0, 0].plot(epochs, [m.val_loss for m in self.history], 'r-', label='Val', linewidth=2)
        axs[0, 0].set_title('Loss', fontsize=14)
        axs[0, 0].set_xlabel('Epoch')
        axs[0, 0].legend()
        axs[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axs[0, 1].plot(epochs, [m.train_acc for m in self.history], 'b-', label='Train', linewidth=2)
        axs[0, 1].plot(epochs, [m.val_acc for m in self.history], 'r-', label='Val', linewidth=2)
        axs[0, 1].set_title('Accuracy', fontsize=14)
        axs[0, 1].set_xlabel('Epoch')
        axs[0, 1].legend()
        axs[0, 1].grid(True, alpha=0.3)
        
        # Top-3 Accuracy
        axs[1, 0].plot(epochs, [m.train_top3 for m in self.history], 'b-', label='Train', linewidth=2)
        axs[1, 0].plot(epochs, [m.val_top3 for m in self.history], 'r-', label='Val', linewidth=2)
        axs[1, 0].set_title('Top-3 Accuracy', fontsize=14)
        axs[1, 0].set_xlabel('Epoch')
        axs[1, 0].legend()
        axs[1, 0].grid(True, alpha=0.3)
        
        # Learning Rate
        axs[1, 1].plot(epochs, [m.lr for m in self.history], 'g-', linewidth=2)
        axs[1, 1].set_title('Learning Rate', fontsize=14)
        axs[1, 1].set_xlabel('Epoch')
        axs[1, 1].set_yscale('log')
        axs[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = save_path or str(self.output_dir / "learning_curves.png")
        plt.savefig(save_path, dpi=150)
        plt.savefig(str(self.output_dir / f"learning_curves_epoch{self.history[-1].epoch}.png"), dpi=150)
        plt.close()
        
        logging.info(f"Learning curves saved to {save_path}")
    
    def save_history(self):
        """履歴をJSONで保存"""
        with open(self.output_dir / "history.json", "w") as f:
            json.dump([asdict(m) for m in self.history], f, indent=2)
    
    def load_history(self):
        """履歴をロード"""
        history_file = self.output_dir / "history.json"
        if history_file.exists():
            with open(history_file) as f:
                data = json.load(f)
                self.history = [TrainMetrics(**m) for m in data]
            logging.info(f"Loaded {len(self.history)} epochs from history")


# =============================================================================
# 学習ループ
# =============================================================================

class Trainer:
    """学習器"""
    
    def __init__(self, config: TrainConfig):
        self.config = config
        
        # 出力ディレクトリ
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 設定保存
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(asdict(config), f, indent=2)
        
        # ロガー
        self.logger = TrainLogger(config.output_dir)
        
        # デバイス
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Device: {self.device}")
        if self.device.type == "cuda":
            logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
        
        # シード設定
        self._set_seed(config.seed)
        
        # データセット
        self._setup_data()
        
        # モデル
        self._setup_model()
        
        # 学習コンポーネント
        self._setup_training()
        
        # 状態
        self.start_epoch = 0
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        
        # レジューム
        if config.resume:
            self._load_checkpoint()
    
    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _setup_data(self):
        logging.info("Setting up datasets...")
        
        self.train_dataset = MahjongHDF5Dataset(self.config.h5_path, split="train")
        self.val_dataset = MahjongHDF5Dataset(self.config.h5_path, split="valid")
        
        # HDF5ファイルハンドルを維持するためnum_workers=0
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size * 2,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        logging.info(f"Train: {len(self.train_dataset):,} samples, {len(self.train_loader)} batches")
        logging.info(f"Valid: {len(self.val_dataset):,} samples, {len(self.val_loader)} batches")
    
    def _setup_model(self):
        logging.info("Setting up model...")
        
        self.model = MahjongTransformer(
            hand_dim=self.train_dataset.hand_dim,
            river_shape=self.train_dataset.river_shape,
            dora_dim=self.train_dataset.dora_dim,
            meta_dim=self.train_dataset.meta_dim,
            num_classes=37,
            d_model=self.config.d_model,
            n_heads=self.config.n_heads,
            n_layers=self.config.n_layers,
            d_ff=self.config.d_ff,
            dropout=self.config.dropout
        ).to(self.device)
        
        param_count = sum(p.numel() for p in self.model.parameters())
        logging.info(f"Model parameters: {param_count:,}")
    
    def _setup_training(self):
        self.criterion = MaskedLabelSmoothingLoss(
            smoothing=self.config.label_smoothing,
            num_classes=37
        )
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.98)
        )
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.epochs,
            eta_min=self.config.learning_rate / 100
        )
        
        self.scaler = GradScaler(enabled=self.config.use_amp and self.device.type == "cuda")
    
    def _load_checkpoint(self):
        """チェックポイントをロード"""
        checkpoint_path = self.output_dir / "checkpoint_latest.pth"
        if not checkpoint_path.exists():
            logging.info("No checkpoint found, starting from scratch")
            return
        
        logging.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        
        self.start_epoch = checkpoint["epoch"]
        self.best_val_acc = checkpoint.get("best_val_acc", 0.0)
        self.best_epoch = checkpoint.get("best_epoch", 0)
        self.epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
        
        self.logger.load_history()
        
        logging.info(f"Resumed from epoch {self.start_epoch}, best_val_acc={self.best_val_acc:.4f}")
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """チェックポイントを保存"""
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
            "config": asdict(self.config)
        }
        
        # 最新チェックポイント
        torch.save(checkpoint, self.output_dir / "checkpoint_latest.pth")
        
        # エポックチェックポイント
        if (epoch + 1) % self.config.save_every == 0:
            torch.save(checkpoint, self.output_dir / f"checkpoint_epoch{epoch+1}.pth")
        
        # ベストモデル
        if is_best:
            torch.save(checkpoint, self.output_dir / "checkpoint_best.pth")
            logging.info(f"*** Best model saved (val_acc={self.best_val_acc:.4f}) ***")
    
    def train_epoch(self, epoch: int) -> Tuple[float, float, float]:
        """1エポック学習"""
        self.model.train()
        
        total_loss = 0.0
        total_acc = 0.0
        total_top3 = 0.0
        n_batches = 0
        
        total_batches = len(self.train_loader)
        log_every = max(1, min(100, total_batches // 100))  # 100バッチまたは1%ごとにログ
        
        for batch_idx, batch in enumerate(self.train_loader):
            # データ転送
            X_hand = batch["X_hand"].to(self.device, non_blocking=True)
            X_river = batch["X_river"].to(self.device, non_blocking=True)
            X_dora = batch["X_dora"].to(self.device, non_blocking=True)
            X_meta = batch["X_meta"].to(self.device, non_blocking=True)
            y = batch["y"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)
            
            # Forward
            self.optimizer.zero_grad()
            
            with autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(X_hand, X_river, X_dora, X_meta)
                loss = self.criterion(logits, y, mask)
            
            # Backward
            self.scaler.scale(loss).backward()
            
            if self.config.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Metrics
            acc, top3 = calculate_metrics(logits, y, mask)
            
            total_loss += loss.item()
            total_acc += acc
            total_top3 += top3
            n_batches += 1
            
            # バッチ進捗ログ
            if (batch_idx + 1) % log_every == 0 or batch_idx == 0:
                pct = 100 * (batch_idx + 1) / total_batches
                avg_loss = total_loss / n_batches
                avg_acc = total_acc / n_batches
                logging.info(f"  Epoch {epoch+1} [{batch_idx+1}/{total_batches}] ({pct:.1f}%) - loss: {avg_loss:.4f}, acc: {avg_acc:.4f}")
        
        return total_loss / n_batches, total_acc / n_batches, total_top3 / n_batches
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float, float]:
        """検証"""
        self.model.eval()
        
        total_loss = 0.0
        total_acc = 0.0
        total_top3 = 0.0
        n_samples = 0
        
        for batch in self.val_loader:
            X_hand = batch["X_hand"].to(self.device, non_blocking=True)
            X_river = batch["X_river"].to(self.device, non_blocking=True)
            X_dora = batch["X_dora"].to(self.device, non_blocking=True)
            X_meta = batch["X_meta"].to(self.device, non_blocking=True)
            y = batch["y"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)
            
            with autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(X_hand, X_river, X_dora, X_meta)
                loss = self.criterion(logits, y, mask)
            
            acc, top3 = calculate_metrics(logits, y, mask)
            
            bs = y.size(0)
            total_loss += loss.item() * bs
            total_acc += acc * bs
            total_top3 += top3 * bs
            n_samples += bs
        
        return total_loss / n_samples, total_acc / n_samples, total_top3 / n_samples
    
    def train(self):
        """学習ループ"""
        logging.info("=" * 60)
        logging.info("Training started")
        logging.info("=" * 60)
        
        for epoch in range(self.start_epoch, self.config.epochs):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc, train_top3 = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc, val_top3 = self.validate()
            
            # LR step
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()
            
            epoch_time = time.time() - epoch_start
            
            # Log
            metrics = TrainMetrics(
                epoch=epoch + 1,
                train_loss=train_loss,
                train_acc=train_acc,
                train_top3=train_top3,
                val_loss=val_loss,
                val_acc=val_acc,
                val_top3=val_top3,
                lr=current_lr,
                epoch_time=epoch_time
            )
            self.logger.log_epoch(metrics)
            
            # Best model check
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch + 1
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            
            # Save checkpoint
            self._save_checkpoint(epoch, is_best=is_best)
            
            # Plot curves
            if (epoch + 1) % self.config.plot_every == 0:
                self.logger.plot_curves()
            
            # Save history
            self.logger.save_history()
            
            # Early stopping
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                logging.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        # Final plot
        self.logger.plot_curves()
        
        logging.info("=" * 60)
        logging.info(f"Training completed!")
        logging.info(f"Best val_acc: {self.best_val_acc:.4f} at epoch {self.best_epoch}")
        logging.info(f"Checkpoints saved to: {self.output_dir}")
        logging.info("=" * 60)


# =============================================================================
# メイン
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="麻雀AI学習スクリプト（堅牢版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  # 基本的な学習
  python train_robust.py --h5 ./dataset/mahjong.h5

  # パラメータ調整
  python train_robust.py --h5 ./dataset/mahjong.h5 --epochs 200 --batch_size 1024 --lr 5e-5

  # SSH切断対応（nohup）
  nohup python train_robust.py --h5 ./dataset/mahjong.h5 > train.log 2>&1 &

  # レジューム
  python train_robust.py --h5 ./dataset/mahjong.h5 --resume

  # 進捗確認
  tail -f output/train_run/train.log
        """
    )
    
    # データ
    parser.add_argument("--h5", required=True, help="HDF5データセットパス")
    
    # 学習パラメータ
    parser.add_argument("--epochs", type=int, default=100, help="エポック数")
    parser.add_argument("--batch_size", type=int, default=512, help="バッチサイズ")
    parser.add_argument("--lr", type=float, default=1e-4, help="学習率")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    
    # モデル
    parser.add_argument("--d_model", type=int, default=256, help="モデル次元")
    parser.add_argument("--n_heads", type=int, default=4, help="Attention heads")
    parser.add_argument("--n_layers", type=int, default=4, help="Transformer layers")
    
    # 保存
    parser.add_argument("--output_dir", default="./output/train_run", help="出力ディレクトリ")
    parser.add_argument("--plot_every", type=int, default=5, help="プロット間隔")
    
    # その他
    parser.add_argument("--resume", action="store_true", help="チェックポイントからレジューム")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    
    args = parser.parse_args()
    
    # ロギング設定
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()]
    )
    
    # 設定作成
    config = TrainConfig(
        h5_path=args.h5,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        output_dir=args.output_dir,
        plot_every=args.plot_every,
        resume=args.resume,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    
    # 学習実行
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()


