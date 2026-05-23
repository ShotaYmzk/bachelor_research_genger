#!/usr/bin/env python3
# smoke_train.py
"""
最小学習動作確認スクリプト

データがトレーニングループに乗るかを確認する。
- shape、dtype、maskの動作確認
- lossがNaNにならないか
- 合法手マスクを適用した損失計算

使用方法:
    python smoke_train.py --h5 path/to/dataset.h5 --steps 50 --batch_size 256
"""

import sys
import os
import argparse
import logging
from pathlib import Path
import time
import traceback

import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# パス設定
_script_dir = Path(__file__).parent
_utils_dir = _script_dir / "utils"
for path in [str(_script_dir), str(_utils_dir)]:
    if path not in sys.path:
        sys.path.insert(0, path)


# =============================================================================
# 定数
# =============================================================================

NUM_CLASSES = 37


# =============================================================================
# データセット
# =============================================================================

class MahjongSmokeDataset(Dataset):
    """最小限のデータセット（smoke test用）"""
    
    def __init__(self, h5_path: str, split: str = "train", max_samples: int = 0):
        self.h5_path = h5_path
        self.split = split
        
        with h5py.File(h5_path, "r") as f:
            if split not in f:
                raise ValueError(f"Split '{split}' not found in {h5_path}")
            
            grp = f[split]
            self.n_samples = grp["y"].shape[0]
            
            if max_samples > 0:
                self.n_samples = min(self.n_samples, max_samples)
            
            # 形状を取得
            self.hand_dim = grp["X_hand"].shape[1] if len(grp["X_hand"].shape) > 1 else 37
            self.river_shape = grp["X_river"].shape[1:] if "X_river" in grp else (4, 24)
            self.dora_dim = grp["X_dora"].shape[1] if "X_dora" in grp else 5
            self.meta_dim = grp["X_meta"].shape[1] if "X_meta" in grp else 8
        
        logging.info(f"SmokeDataset: {split}, {self.n_samples} samples")
        logging.info(f"  hand_dim={self.hand_dim}, river_shape={self.river_shape}, dora_dim={self.dora_dim}, meta_dim={self.meta_dim}")
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        with h5py.File(self.h5_path, "r", swmr=True) as f:
            grp = f[self.split]
            
            X_hand = grp["X_hand"][idx].astype(np.float32)
            X_river = grp["X_river"][idx].astype(np.float32)
            X_dora = grp["X_dora"][idx].astype(np.float32)
            X_meta = grp["X_meta"][idx].astype(np.float32)
            y = int(grp["y"][idx])
            mask = grp["mask"][idx].astype(np.float32)
            
            # PAD=-1 を 0 に変換（埋め込み用）
            X_river = np.clip(X_river, 0, 36)
            X_dora = np.clip(X_dora, 0, 36)
        
        return {
            "X_hand": torch.from_numpy(X_hand),
            "X_river": torch.from_numpy(X_river),
            "X_dora": torch.from_numpy(X_dora),
            "X_meta": torch.from_numpy(X_meta),
            "y": torch.tensor(y, dtype=torch.long),
            "mask": torch.from_numpy(mask),
        }


# =============================================================================
# 最小モデル
# =============================================================================

class MinimalMLP(nn.Module):
    """最小限のMLPモデル"""
    
    def __init__(self, hand_dim=37, river_shape=(4, 24), dora_dim=5, meta_dim=8, num_classes=37):
        super().__init__()
        
        self.hand_dim = hand_dim
        self.river_flat = river_shape[0] * river_shape[1]
        self.dora_dim = dora_dim
        self.meta_dim = meta_dim
        
        # 河とドラのembedding
        self.river_embed = nn.Embedding(38, 8)  # 37 classes + 1 for padding
        self.dora_embed = nn.Embedding(38, 8)
        
        # 入力次元の計算
        input_dim = hand_dim + self.river_flat * 8 + dora_dim * 8 + meta_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes),
        )
    
    def forward(self, X_hand, X_river, X_dora, X_meta):
        batch_size = X_hand.shape[0]
        
        # 河の処理
        river_idx = X_river.long().clamp(0, 37)  # [B, 4, R]
        river_emb = self.river_embed(river_idx)  # [B, 4, R, 8]
        river_flat = river_emb.view(batch_size, -1)  # [B, 4*R*8]
        
        # ドラの処理
        dora_idx = X_dora.long().clamp(0, 37)  # [B, D]
        dora_emb = self.dora_embed(dora_idx)  # [B, D, 8]
        dora_flat = dora_emb.view(batch_size, -1)  # [B, D*8]
        
        # 結合
        x = torch.cat([X_hand, river_flat, dora_flat, X_meta], dim=1)
        
        logits = self.mlp(x)
        return logits


# =============================================================================
# 損失関数（マスク対応）
# =============================================================================

class MaskedCrossEntropyLoss(nn.Module):
    """合法手マスク対応のクロスエントロピー損失"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, logits, targets, mask):
        """
        Args:
            logits: [B, C] 生のlogits
            targets: [B] 正解ラベル
            mask: [B, C] 合法手マスク (1=合法, 0=非合法)
        """
        # 非合法手のlogitsを-infにする
        masked_logits = logits.clone()
        masked_logits[mask == 0] = -float('inf')
        
        # log_softmax
        log_probs = torch.log_softmax(masked_logits, dim=-1)
        
        # NaNを避けるためのクリップ
        log_probs = torch.clamp(log_probs, min=-100)
        
        # 正解ラベルのlog確率を取得
        loss = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        return loss.mean()


# =============================================================================
# Smoke Test
# =============================================================================

def run_smoke_test(
    h5_path: str,
    steps: int = 50,
    batch_size: int = 256,
    device: str = "cuda"
):
    """
    Smoke testを実行
    
    Returns:
        bool: 成功した場合True
    """
    logging.info("=" * 60)
    logging.info("Smoke Test 開始")
    logging.info("=" * 60)
    
    # デバイス設定
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        logging.warning("CUDAが利用不可、CPUを使用")
    
    device = torch.device(device)
    logging.info(f"Device: {device}")
    
    # データセット
    logging.info(f"\n1. データセット読み込み: {h5_path}")
    try:
        dataset = MahjongSmokeDataset(h5_path, split="train", max_samples=batch_size * steps * 2)
        logging.info(f"   サンプル数: {len(dataset)}")
    except Exception as e:
        logging.error(f"データセット読み込み失敗: {e}")
        traceback.print_exc()
        return False
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,  # smoke testなので0
        drop_last=True
    )
    
    # モデル
    logging.info(f"\n2. モデル初期化")
    try:
        model = MinimalMLP(
            hand_dim=dataset.hand_dim,
            river_shape=dataset.river_shape,
            dora_dim=dataset.dora_dim,
            meta_dim=dataset.meta_dim,
            num_classes=NUM_CLASSES
        ).to(device)
        
        param_count = sum(p.numel() for p in model.parameters())
        logging.info(f"   パラメータ数: {param_count:,}")
    except Exception as e:
        logging.error(f"モデル初期化失敗: {e}")
        traceback.print_exc()
        return False
    
    # 損失関数・オプティマイザ
    criterion = MaskedCrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 学習ループ
    logging.info(f"\n3. 学習ループ ({steps} steps)")
    model.train()
    
    losses = []
    logits_stats = []
    
    step = 0
    for batch in dataloader:
        if step >= steps:
            break
        
        try:
            # デバイスへ転送
            X_hand = batch["X_hand"].to(device)
            X_river = batch["X_river"].to(device)
            X_dora = batch["X_dora"].to(device)
            X_meta = batch["X_meta"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            
            # Forward
            optimizer.zero_grad()
            logits = model(X_hand, X_river, X_dora, X_meta)
            
            # 統計
            logits_min = logits.min().item()
            logits_max = logits.max().item()
            logits_mean = logits.mean().item()
            logits_stats.append({
                "step": step,
                "min": logits_min,
                "max": logits_max,
                "mean": logits_mean
            })
            
            # マスク適用後のlogits
            masked_logits = logits.clone()
            masked_logits[mask == 0] = -float('inf')
            
            # Loss
            loss = criterion(logits, y, mask)
            
            # NaNチェック
            if torch.isnan(loss):
                logging.error(f"Step {step}: Loss is NaN!")
                logging.error(f"  logits stats: min={logits_min:.4f}, max={logits_max:.4f}, mean={logits_mean:.4f}")
                logging.error(f"  mask sum: {mask.sum(dim=1).float().mean().item():.2f}")
                return False
            
            losses.append(loss.item())
            
            # Backward
            loss.backward()
            optimizer.step()
            
            if (step + 1) % 10 == 0:
                logging.info(f"   Step {step+1}/{steps}: loss={loss.item():.4f}, logits=[{logits_min:.2f}, {logits_max:.2f}]")
            
            step += 1
            
        except Exception as e:
            logging.error(f"Step {step}: エラー発生: {e}")
            traceback.print_exc()
            return False
    
    # 結果サマリー
    logging.info(f"\n4. 結果サマリー")
    logging.info(f"   完了ステップ: {step}/{steps}")
    logging.info(f"   最終Loss: {losses[-1]:.4f}")
    logging.info(f"   平均Loss: {np.mean(losses):.4f}")
    logging.info(f"   Loss推移: {[f'{l:.4f}' for l in losses[::max(1, len(losses)//10)]]}")
    
    # logits統計
    logging.info(f"\n   Logits統計:")
    for stat in logits_stats[::max(1, len(logits_stats)//5)]:
        logging.info(f"     Step {stat['step']}: min={stat['min']:.2f}, max={stat['max']:.2f}, mean={stat['mean']:.2f}")
    
    # 成功判定
    if any(np.isnan(losses)):
        logging.error("NaN Lossが発生しました")
        return False
    
    if losses[-1] > 10:
        logging.warning("Lossが収束していません（最終値 > 10）")
    
    logging.info("\n" + "=" * 60)
    logging.info("RESULT: OK（Smoke Test 成功）")
    logging.info("=" * 60)
    
    return True


# =============================================================================
# メイン
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="最小学習動作確認スクリプト (Smoke Test)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  python smoke_train.py --h5 ./dataset/mahjong.h5
  python smoke_train.py --h5 ./dataset/mahjong.h5 --steps 100 --batch_size 512
  python smoke_train.py --h5 ./dataset/mahjong.h5 --device cpu
        """
    )
    
    parser.add_argument("--h5", required=True, help="HDF5データセットパス")
    parser.add_argument("--steps", type=int, default=50, help="トレーニングステップ数")
    parser.add_argument("--batch_size", type=int, default=256, help="バッチサイズ")
    parser.add_argument("--device", default="cuda", help="デバイス (cuda/cpu)")
    
    args = parser.parse_args()
    
    # ロギング設定
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    
    # 実行
    success = run_smoke_test(
        h5_path=args.h5,
        steps=args.steps,
        batch_size=args.batch_size,
        device=args.device
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()


