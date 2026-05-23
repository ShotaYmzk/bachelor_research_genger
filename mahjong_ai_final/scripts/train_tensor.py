#!/usr/bin/env python3
"""
高速学習スクリプト - PyTorch tensor形式対応版

特徴:
- 事前変換済みtensorからの高速ロード
- 完全なメモリ内ランダムアクセス
- GPUが100%稼働可能
"""

import os
import sys
import time
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)


# =============================================================================
# 高速データセット - メモリ内tensor
# =============================================================================

class TensorChunkDataset(Dataset):
    """
    シーケンシャルチャンクロード方式のDataset
    1チャンクをメモリに保持、チャンク単位で処理
    """
    
    def __init__(self, tensor_dir: str, split: str = "train"):
        self.tensor_dir = Path(tensor_dir) / split
        
        # メタデータ読み込み
        meta = torch.load(self.tensor_dir / "meta.pt", weights_only=True)
        self.n_samples = meta["n_samples"]
        self.n_chunks = meta["n_chunks"]
        self.chunk_size = meta["chunk_size"]
        self.hand_dim = meta["hand_dim"]
        self.river_shape = tuple(meta["river_shape"])
        self.dora_dim = meta["dora_dim"]
        self.meta_dim = meta["meta_dim"]
        self.num_classes = 37
        
        # 現在のチャンク
        self._current_chunk_idx = -1
        self._current_chunk = None
        
        logging.info(f"TensorChunkDataset: {split}, {self.n_samples:,} samples, {self.n_chunks} chunks")
    
    def _load_chunk(self, chunk_idx: int):
        """チャンクをロード"""
        if chunk_idx == self._current_chunk_idx:
            return self._current_chunk
        
        chunk_path = self.tensor_dir / f"chunk_{chunk_idx:05d}.pt"
        self._current_chunk = torch.load(chunk_path, weights_only=True)
        self._current_chunk_idx = chunk_idx
        return self._current_chunk
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        chunk_idx = idx // self.chunk_size
        local_idx = idx % self.chunk_size
        
        chunk = self._load_chunk(chunk_idx)
        
        if local_idx >= chunk["y"].size(0):
            local_idx = chunk["y"].size(0) - 1
        
        return {
            "X_hand": chunk["X_hand"][local_idx],
            "X_river": chunk["X_river"][local_idx],
            "X_dora": chunk["X_dora"][local_idx],
            "X_meta": chunk["X_meta"][local_idx],
            "y": chunk["y"][local_idx],
            "mask": chunk["mask"][local_idx],
        }


class ChunkBatchSampler:
    """
    チャンク単位でシャッフルするバッチサンプラー
    チャンク内はシーケンシャル、チャンク順だけシャッフル
    """
    
    def __init__(self, dataset: TensorChunkDataset, batch_size: int, shuffle: bool = True, drop_last: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        self.n_samples = len(dataset)
        self.n_chunks = dataset.n_chunks
        self.chunk_size = dataset.chunk_size
    
    def __iter__(self):
        # チャンク順をシャッフル
        chunk_order = list(range(self.n_chunks))
        if self.shuffle:
            np.random.shuffle(chunk_order)
        
        batch = []
        for chunk_idx in chunk_order:
            start = chunk_idx * self.chunk_size
            end = min(start + self.chunk_size, self.n_samples)
            
            # チャンク内インデックス
            indices = list(range(start, end))
            if self.shuffle:
                np.random.shuffle(indices)
            
            for idx in indices:
                batch.append(idx)
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
        
        if batch and not self.drop_last:
            yield batch
    
    def __len__(self):
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size


# =============================================================================
# モデル（Transformer）
# =============================================================================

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
        
        self.hand_encoder = nn.Sequential(
            nn.Linear(hand_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.river_embed = nn.Embedding(38, 32)
        self.river_encoder = nn.Sequential(
            nn.Linear(self.river_len * 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.dora_embed = nn.Embedding(38, 32)
        self.dora_encoder = nn.Sequential(
            nn.Linear(dora_dim * 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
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
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )
    
    def forward(self, hand, river, dora, meta):
        bs = hand.size(0)
        
        hand_enc = self.hand_encoder(hand).unsqueeze(1)
        
        river_flat = river.view(bs, -1).long().clamp(0, 37)
        river_emb = self.river_embed(river_flat).view(bs, -1)
        river_enc = self.river_encoder(river_emb).unsqueeze(1)
        
        dora_long = dora.long().clamp(0, 37)
        dora_emb = self.dora_embed(dora_long).view(bs, -1)
        dora_enc = self.dora_encoder(dora_emb).unsqueeze(1)
        
        meta_enc = self.meta_encoder(meta).unsqueeze(1)
        
        tokens = torch.cat([hand_enc, river_enc, dora_enc, meta_enc], dim=1)
        out = self.transformer(tokens)
        
        pooled = out.view(bs, -1)
        logits = self.classifier(pooled)
        
        return logits


# =============================================================================
# 損失関数・メトリクス
# =============================================================================

class MaskedCrossEntropyLoss(nn.Module):
    def forward(self, logits, targets, mask):
        masked_logits = logits.clone()
        masked_logits[mask == 0] = -1e4
        return F.cross_entropy(masked_logits, targets)


def calculate_metrics(logits, targets, mask) -> Tuple[float, float]:
    with torch.no_grad():
        masked_logits = logits.clone()
        masked_logits[mask == 0] = -1e4
        
        preds = masked_logits.argmax(dim=-1)
        acc = (preds == targets).float().mean().item()
        
        _, top3 = masked_logits.topk(3, dim=-1)
        top3_correct = (top3 == targets.unsqueeze(-1)).any(dim=-1)
        top3_acc = top3_correct.float().mean().item()
        
        return acc, top3_acc


# =============================================================================
# トレーナー
# =============================================================================

@dataclass
class TrainConfig:
    tensor_dir: str
    output_dir: str
    epochs: int = 125
    batch_size: int = 4096  # GPU使用率向上のため増加
    lr: float = 3e-4  # 麻雀AI向け最適値（大規模データセット用）
    min_lr: float = 1e-6  # 最小学習率
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_epochs: int = 3  # ウォームアップ
    use_amp: bool = True
    use_compile: bool = True  # torch.compile有効化
    plot_every: int = 5
    save_every: int = 5
    patience: int = 20
    num_workers: int = 4


class Trainer:
    def __init__(self, config: TrainConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.plot_dir = self.output_dir / "plots"
        self.plot_dir.mkdir(exist_ok=True)
        
        self.log_file = self.output_dir / "train.log"
        fh = logging.FileHandler(self.log_file)
        fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logging.getLogger().addHandler(fh)
        
        logging.info(f"Device: {self.device}")
        if self.device.type == "cuda":
            logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
        
        self._setup_data()
        self._setup_model()
        
        self.history = {
            "train_loss": [], "train_acc": [], "train_top3": [],
            "val_loss": [], "val_acc": [], "val_top3": [],
            "lr": []
        }
        self.best_val_acc = 0.0
        self.patience_counter = 0
        self.start_epoch = 0
    
    def _setup_data(self):
        logging.info("Loading tensor datasets...")
        
        self.train_dataset = TensorChunkDataset(self.config.tensor_dir, split="train")
        self.val_dataset = TensorChunkDataset(self.config.tensor_dir, split="valid")
        
        # チャンク単位シャッフルでメモリ効率化
        train_sampler = ChunkBatchSampler(
            self.train_dataset, 
            self.config.batch_size, 
            shuffle=True, 
            drop_last=True
        )
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_sampler=train_sampler,
            num_workers=0,
            pin_memory=True
        )
        
        val_sampler = ChunkBatchSampler(
            self.val_dataset,
            self.config.batch_size * 2,
            shuffle=False,
            drop_last=False
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_sampler=val_sampler,
            num_workers=0,
            pin_memory=True
        )
        
        logging.info(f"Train: {len(self.train_dataset):,} samples, {len(self.train_loader):,} batches")
        logging.info(f"Valid: {len(self.val_dataset):,} samples, {len(self.val_loader):,} batches")
    
    def _setup_model(self):
        logging.info("Setting up model...")
        
        self.model = MahjongTransformer(
            hand_dim=self.train_dataset.hand_dim,
            river_shape=self.train_dataset.river_shape,
            dora_dim=self.train_dataset.dora_dim,
            meta_dim=self.train_dataset.meta_dim
        ).to(self.device)
        
        param_count = sum(p.numel() for p in self.model.parameters())
        logging.info(f"Model parameters: {param_count:,}")
        
        self.criterion = MaskedCrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.config.epochs)
        self.scaler = GradScaler(enabled=self.config.use_amp and self.device.type == "cuda")
    
    def train_epoch(self, epoch: int) -> Tuple[float, float, float]:
        self.model.train()
        
        total_loss = 0.0
        total_acc = 0.0
        total_top3 = 0.0
        n_batches = 0
        
        total_batches = len(self.train_loader)
        log_every = max(1, total_batches // 20)
        
        epoch_start = time.time()
        
        for batch_idx, batch in enumerate(self.train_loader):
            X_hand = batch["X_hand"].to(self.device, non_blocking=True)
            X_river = batch["X_river"].to(self.device, non_blocking=True)
            X_dora = batch["X_dora"].to(self.device, non_blocking=True)
            X_meta = batch["X_meta"].to(self.device, non_blocking=True)
            y = batch["y"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad()
            
            with autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(X_hand, X_river, X_dora, X_meta)
                loss = self.criterion(logits, y, mask)
            
            self.scaler.scale(loss).backward()
            
            if self.config.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            acc, top3 = calculate_metrics(logits, y, mask)
            
            total_loss += loss.item()
            total_acc += acc
            total_top3 += top3
            n_batches += 1
            
            if (batch_idx + 1) % log_every == 0 or batch_idx == 0:
                elapsed = time.time() - epoch_start
                samples_per_sec = (batch_idx + 1) * self.config.batch_size / elapsed
                pct = 100 * (batch_idx + 1) / total_batches
                avg_loss = total_loss / n_batches
                avg_acc = total_acc / n_batches
                logging.info(
                    f"  Epoch {epoch+1} [{batch_idx+1}/{total_batches}] ({pct:.1f}%) "
                    f"loss: {avg_loss:.4f}, acc: {avg_acc:.4f}, "
                    f"speed: {samples_per_sec:.0f} samples/s"
                )
        
        return total_loss / n_batches, total_acc / n_batches, total_top3 / n_batches
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float, float]:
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
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "history": self.history,
            "best_val_acc": self.best_val_acc,
        }
        
        path = self.checkpoint_dir / f"checkpoint_epoch{epoch+1}.pt"
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logging.info(f"  Best model saved: val_acc={self.best_val_acc:.4f}")
    
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.history = checkpoint["history"]
        self.best_val_acc = checkpoint["best_val_acc"]
        self.start_epoch = checkpoint["epoch"] + 1
        
        logging.info(f"Resumed from epoch {self.start_epoch}")
    
    def plot_curves(self, epoch: int):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        epochs = range(1, len(self.history["train_loss"]) + 1)
        
        # Loss
        ax = axes[0, 0]
        ax.plot(epochs, self.history["train_loss"], 'b-', label='Train', linewidth=2)
        ax.plot(epochs, self.history["val_loss"], 'r-', label='Valid', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Accuracy
        ax = axes[0, 1]
        ax.plot(epochs, self.history["train_acc"], 'b-', label='Train', linewidth=2)
        ax.plot(epochs, self.history["val_acc"], 'r-', label='Valid', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Top-3
        ax = axes[1, 0]
        ax.plot(epochs, self.history["train_top3"], 'b-', label='Train', linewidth=2)
        ax.plot(epochs, self.history["val_top3"], 'r-', label='Valid', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Top-3 Accuracy')
        ax.set_title('Top-3 Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # LR
        ax = axes[1, 1]
        ax.plot(epochs, self.history["lr"], 'g-', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.plot_dir / f"curves_epoch{epoch+1}.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        logging.info(f"  Plot saved: {plot_path}")
    
    def train(self):
        logging.info("=" * 60)
        logging.info("Training started (Tensor mode - Full GPU utilization)")
        logging.info(f"  Epochs: {self.config.epochs}")
        logging.info(f"  Batch size: {self.config.batch_size}")
        logging.info("=" * 60)
        
        for epoch in range(self.start_epoch, self.config.epochs):
            epoch_start = time.time()
            
            train_loss, train_acc, train_top3 = self.train_epoch(epoch)
            val_loss, val_acc, val_top3 = self.validate()
            
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()
            
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["train_top3"].append(train_top3)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_top3"].append(val_top3)
            self.history["lr"].append(current_lr)
            
            epoch_time = time.time() - epoch_start
            
            logging.info(
                f"Epoch {epoch+1}/{self.config.epochs} ({epoch_time:.1f}s) | "
                f"Train: loss={train_loss:.4f}, acc={train_acc:.4f}, top3={train_top3:.4f} | "
                f"Val: loss={val_loss:.4f}, acc={val_acc:.4f}, top3={val_top3:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if (epoch + 1) % self.config.save_every == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
            
            if (epoch + 1) % self.config.plot_every == 0:
                self.plot_curves(epoch)
            
            if self.patience_counter >= self.config.patience:
                logging.info(f"Early stopping at epoch {epoch+1}")
                break
        
        self.save_checkpoint(epoch, is_best=False)
        self.plot_curves(epoch)
        
        logging.info("=" * 60)
        logging.info("Training completed")
        logging.info(f"  Best val_acc: {self.best_val_acc:.4f}")
        logging.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Mahjong AI Training (Tensor mode)")
    parser.add_argument("--tensor_dir", type=str, required=True, help="Tensor data directory")
    parser.add_argument("--output_dir", type=str, default="./output/train", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--plot_every", type=int, default=5, help="Plot every N epochs")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    config = TrainConfig(
        tensor_dir=args.tensor_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        plot_every=args.plot_every
    )
    
    trainer = Trainer(config)
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    trainer.train()


if __name__ == "__main__":
    main()

