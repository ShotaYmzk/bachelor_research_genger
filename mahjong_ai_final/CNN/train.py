"""
Suphx論文に基づくCNNモデルの学習スクリプト

【特徴】
- 既存のtensorデータパイプラインを使用
- PyTorchによる学習ループ
- GPU対応（CUDA）
- 論文記載に従った設定（記載がない部分は推測し明示）

【使用方法】
    python train.py                     # 通常学習
    python train.py --light             # 軽量版モデルで学習（デバッグ用）
    python train.py --epochs 50         # エポック数指定
    python train.py --resume checkpoint.pth  # チェックポイントから再開
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from tqdm import tqdm

# プロジェクトルートをパスに追加
_script_dir = Path(__file__).parent
_project_root = _script_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# モデルのインポート
from CNN.model import SuphxCNN, SuphxCNNLight, get_model_info


# =============================================================================
# 設定
# =============================================================================

class Config:
    """学習設定"""
    
    # データパス
    DATA_DIR = _project_root / "dataset" / "tensor_data"
    TRAIN_DIR = DATA_DIR / "train"
    VALID_DIR = DATA_DIR / "valid"
    TEST_DIR = DATA_DIR / "test"
    
    # 出力パス
    OUTPUT_DIR = _project_root / "output" / "cnn"
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
    LOG_DIR = _project_root / "logs"
    
    # 学習ハイパーパラメータ
    # 論文に記載がないため推測: 標準的な設定を使用
    BATCH_SIZE = 256           # バッチサイズ
    NUM_EPOCHS = 30            # エポック数
    LEARNING_RATE = 1e-3       # 論文に記載がないため推測: Adam標準
    WEIGHT_DECAY = 1e-4        # L2正則化
    
    # Optimizer
    # 論文に記載がないため推測: Adamを使用（一般的な選択）
    OPTIMIZER = "adam"
    
    # 学習率スケジューラ
    # 論文に記載がないため推測: ステップ減衰
    LR_SCHEDULER = "step"
    LR_STEP_SIZE = 10
    LR_GAMMA = 0.5
    
    # その他
    NUM_WORKERS = 4            # データローダーのワーカー数
    USE_AMP = True             # 混合精度学習
    CLIP_GRAD_NORM = 1.0       # 勾配クリッピング
    SAVE_EVERY = 5             # N エポックごとにチェックポイント保存
    VAL_EVERY = 1              # N エポックごとに検証
    SEED = 42                  # 乱数シード
    
    @classmethod
    def setup_dirs(cls):
        """ディレクトリ作成"""
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        cls.LOG_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# データセット
# =============================================================================

class MahjongTensorDataset(Dataset):
    """
    既存のtensorデータを読み込むDataset
    
    既存の tensor_data フォルダ構造:
        - train/chunk_00000.pt, chunk_00001.pt, ...
        - train/meta.pt
    
    各chunkの内容:
        - X_hand: (N, 37) 手牌
        - X_river: (N, 4, 24) 河
        - X_dora: (N, 5) ドラ
        - X_meta: (N, 8) メタ情報
        - y: (N,) ラベル
        - mask: (N, 37) 合法手マスク
    """
    
    def __init__(self, data_dir: Path, max_chunks: Optional[int] = None):
        """
        Args:
            data_dir: データディレクトリ（train/, valid/, test/）
            max_chunks: 読み込む最大チャンク数（デバッグ用）
        """
        self.data_dir = Path(data_dir)
        
        # チャンクファイルを列挙
        chunk_files = sorted(self.data_dir.glob("chunk_*.pt"))
        if max_chunks is not None:
            chunk_files = chunk_files[:max_chunks]
        
        if not chunk_files:
            raise FileNotFoundError(f"No chunk files found in {data_dir}")
        
        # 全チャンクを読み込んで結合
        all_hand = []
        all_river = []
        all_dora = []
        all_meta = []
        all_y = []
        all_mask = []
        
        for chunk_file in tqdm(chunk_files, desc=f"Loading {data_dir.name}", leave=False):
            chunk = torch.load(chunk_file, weights_only=True)
            all_hand.append(chunk['X_hand'])
            all_river.append(chunk['X_river'])
            all_dora.append(chunk['X_dora'])
            all_meta.append(chunk['X_meta'])
            all_y.append(chunk['y'])
            all_mask.append(chunk['mask'])
        
        self.hand = torch.cat(all_hand, dim=0)
        self.river = torch.cat(all_river, dim=0)
        self.dora = torch.cat(all_dora, dim=0)
        self.meta = torch.cat(all_meta, dim=0)
        self.y = torch.cat(all_y, dim=0)
        self.mask = torch.cat(all_mask, dim=0)
        
        self.n_samples = len(self.y)
        logging.info(f"Loaded {self.n_samples:,} samples from {len(chunk_files)} chunks")
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            self.hand[idx],
            self.river[idx],
            self.dora[idx],
            self.meta[idx],
            self.mask[idx],
            self.y[idx],
        )


# =============================================================================
# 学習関数
# =============================================================================

def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    clip_grad_norm: float = 0.0,
) -> Dict[str, float]:
    """1エポックの学習を実行"""
    model.train()
    
    total_loss = 0.0
    total_correct = 0
    total_top3_correct = 0
    total_samples = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    
    for batch in pbar:
        hand, river, dora, meta, mask, labels = [b.to(device) for b in batch]
        
        optimizer.zero_grad()
        
        # 混合精度学習
        if scaler is not None:
            with autocast(device_type='cuda', dtype=torch.float16):
                logits = model(hand, river, dora, meta, mask)
                loss = criterion(logits, labels)
            
            scaler.scale(loss).backward()
            
            if clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(hand, river, dora, meta, mask)
            loss = criterion(logits, labels)
            loss.backward()
            
            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            
            optimizer.step()
        
        # メトリクス計算
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        
        # Top-1 accuracy
        _, predicted = torch.max(logits, 1)
        total_correct += (predicted == labels).sum().item()
        
        # Top-3 accuracy
        _, top3_pred = torch.topk(logits, min(3, logits.size(1)), dim=1)
        top3_correct = (top3_pred == labels.unsqueeze(1)).any(dim=1).sum().item()
        total_top3_correct += top3_correct
        
        total_samples += batch_size
        
        # プログレスバー更新
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{total_correct / total_samples:.4f}'
        })
    
    return {
        'loss': total_loss / total_samples,
        'accuracy': total_correct / total_samples,
        'top3_accuracy': total_top3_correct / total_samples,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """検証を実行"""
    model.eval()
    
    total_loss = 0.0
    total_correct = 0
    total_top3_correct = 0
    total_samples = 0
    
    pbar = tqdm(val_loader, desc="Validation", leave=False)
    
    for batch in pbar:
        hand, river, dora, meta, mask, labels = [b.to(device) for b in batch]
        
        logits = model(hand, river, dora, meta, mask)
        loss = criterion(logits, labels)
        
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        
        # Top-1 accuracy
        _, predicted = torch.max(logits, 1)
        total_correct += (predicted == labels).sum().item()
        
        # Top-3 accuracy
        _, top3_pred = torch.topk(logits, min(3, logits.size(1)), dim=1)
        top3_correct = (top3_pred == labels.unsqueeze(1)).any(dim=1).sum().item()
        total_top3_correct += top3_correct
        
        total_samples += batch_size
    
    return {
        'loss': total_loss / total_samples,
        'accuracy': total_correct / total_samples,
        'top3_accuracy': total_top3_correct / total_samples,
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Optional[object],
    scaler: Optional[GradScaler],
    epoch: int,
    metrics: Dict,
    path: Path,
):
    """チェックポイントを保存"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    if scaler is not None:
        checkpoint['scaler_state_dict'] = scaler.state_dict()
    
    torch.save(checkpoint, path)
    logging.info(f"Checkpoint saved: {path}")


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[object] = None,
    scaler: Optional[GradScaler] = None,
) -> int:
    """チェックポイントを読み込み"""
    checkpoint = torch.load(path, weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    logging.info(f"Checkpoint loaded: {path}")
    return checkpoint.get('epoch', 0)


# =============================================================================
# メイン学習関数
# =============================================================================

def train(
    use_light_model: bool = False,
    num_epochs: int = None,
    batch_size: int = None,
    learning_rate: float = None,
    resume_path: Optional[str] = None,
    max_train_chunks: Optional[int] = None,
    max_valid_chunks: Optional[int] = None,
):
    """
    メイン学習関数
    
    Args:
        use_light_model: 軽量版モデルを使用するか
        num_epochs: エポック数（Noneの場合はConfig使用）
        batch_size: バッチサイズ
        learning_rate: 学習率
        resume_path: チェックポイントパス
        max_train_chunks: 訓練データの最大チャンク数（デバッグ用）
        max_valid_chunks: 検証データの最大チャンク数
    """
    # 設定の適用
    epochs = num_epochs or Config.NUM_EPOCHS
    bs = batch_size or Config.BATCH_SIZE
    lr = learning_rate or Config.LEARNING_RATE
    
    Config.setup_dirs()
    
    # ログ設定
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Config.LOG_DIR / f"cnn_train_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logging.info("=" * 60)
    logging.info("Suphx CNN Training Started")
    logging.info("=" * 60)
    
    # デバイス設定
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Device: {device}")
    if device.type == 'cuda':
        logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # データセット読み込み
    logging.info("Loading datasets...")
    
    train_dataset = MahjongTensorDataset(Config.TRAIN_DIR, max_chunks=max_train_chunks)
    valid_dataset = MahjongTensorDataset(Config.VALID_DIR, max_chunks=max_valid_chunks)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=(device.type == 'cuda'),
        drop_last=True,
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=bs * 2,  # 検証時は大きめ
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=(device.type == 'cuda'),
    )
    
    logging.info(f"Train samples: {len(train_dataset):,}")
    logging.info(f"Valid samples: {len(valid_dataset):,}")
    logging.info(f"Train batches: {len(train_loader):,}")
    logging.info(f"Valid batches: {len(valid_loader):,}")
    
    # モデル作成
    logging.info("Creating model...")
    
    if use_light_model:
        model = SuphxCNNLight()
        logging.info("Using SuphxCNNLight (10 ResBlocks, 128 channels)")
    else:
        model = SuphxCNN()
        logging.info("Using SuphxCNN (50 ResBlocks, 256 channels)")
    
    model = model.to(device)
    
    model_info = get_model_info(model)
    logging.info(f"Model parameters: {model_info['total_params_human']}")
    
    # 損失関数
    # 論文に記載がないため推測: CrossEntropyLoss（分類タスクの標準）
    criterion = nn.CrossEntropyLoss()
    logging.info("Loss: CrossEntropyLoss (論文に記載がないため推測)")
    
    # オプティマイザ
    # 論文に記載がないため推測: Adam
    if Config.OPTIMIZER == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=Config.WEIGHT_DECAY)
        logging.info(f"Optimizer: Adam (lr={lr}, weight_decay={Config.WEIGHT_DECAY}) (論文に記載がないため推測)")
    elif Config.OPTIMIZER == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=Config.WEIGHT_DECAY)
        logging.info(f"Optimizer: SGD (lr={lr})")
    
    # 学習率スケジューラ
    # 論文に記載がないため推測: StepLR
    if Config.LR_SCHEDULER == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=Config.LR_STEP_SIZE, gamma=Config.LR_GAMMA)
        logging.info(f"LR Scheduler: StepLR (step={Config.LR_STEP_SIZE}, gamma={Config.LR_GAMMA}) (論文に記載がないため推測)")
    elif Config.LR_SCHEDULER == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        logging.info(f"LR Scheduler: CosineAnnealingLR")
    else:
        scheduler = None
    
    # 混合精度学習
    scaler = GradScaler() if Config.USE_AMP and device.type == 'cuda' else None
    if scaler:
        logging.info("Using Automatic Mixed Precision (AMP)")
    
    # チェックポイントから再開
    start_epoch = 0
    if resume_path:
        start_epoch = load_checkpoint(
            Path(resume_path), model, optimizer, scheduler, scaler
        )
        logging.info(f"Resuming from epoch {start_epoch}")
    
    # 学習履歴
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_top3': [],
        'val_loss': [],
        'val_acc': [],
        'val_top3': [],
        'lr': [],
    }
    
    best_val_acc = 0.0
    best_epoch = 0
    
    # 学習ループ
    logging.info(f"Starting training for {epochs} epochs...")
    logging.info(f"Batch size: {bs}")
    
    total_start_time = time.time()
    
    for epoch in range(start_epoch, epochs):
        epoch_start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        
        logging.info(f"=== Epoch {epoch + 1}/{epochs} (LR: {current_lr:.2e}) ===")
        
        # 学習
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, clip_grad_norm=Config.CLIP_GRAD_NORM
        )
        
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_top3'].append(train_metrics['top3_accuracy'])
        history['lr'].append(current_lr)
        
        # 検証
        if (epoch + 1) % Config.VAL_EVERY == 0:
            val_metrics = validate(model, valid_loader, criterion, device)
            
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc'].append(val_metrics['accuracy'])
            history['val_top3'].append(val_metrics['top3_accuracy'])
            
            # ベストモデル保存
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                best_epoch = epoch + 1
                
                best_path = Config.OUTPUT_DIR / "best_model.pth"
                save_checkpoint(
                    model, optimizer, scheduler, scaler,
                    epoch + 1, val_metrics, best_path
                )
                logging.info(f"*** New best model! Val Acc: {best_val_acc:.4f} ***")
        else:
            val_metrics = {'loss': 0, 'accuracy': 0, 'top3_accuracy': 0}
        
        # 学習率更新
        if scheduler:
            scheduler.step()
        
        # チェックポイント保存
        if (epoch + 1) % Config.SAVE_EVERY == 0:
            ckpt_path = Config.CHECKPOINT_DIR / f"checkpoint_epoch_{epoch + 1:03d}.pth"
            save_checkpoint(model, optimizer, scheduler, scaler, epoch + 1, val_metrics, ckpt_path)
        
        # エポック結果表示
        epoch_time = time.time() - epoch_start_time
        logging.info(
            f"Epoch {epoch + 1} [{epoch_time:.1f}s] | "
            f"Train: Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.4f}, Top3={train_metrics['top3_accuracy']:.4f} | "
            f"Val: Loss={val_metrics['loss']:.4f}, Acc={val_metrics['accuracy']:.4f}, Top3={val_metrics['top3_accuracy']:.4f}"
        )
    
    # 学習終了
    total_time = time.time() - total_start_time
    
    logging.info("=" * 60)
    logging.info("Training completed!")
    logging.info(f"Total time: {total_time / 60:.1f} minutes")
    logging.info(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    logging.info(f"Best model saved: {Config.OUTPUT_DIR / 'best_model.pth'}")
    logging.info(f"Log file: {log_file}")
    logging.info("=" * 60)
    
    # 最終モデル保存
    final_path = Config.OUTPUT_DIR / "final_model.pth"
    save_checkpoint(model, optimizer, scheduler, scaler, epochs, val_metrics, final_path)
    
    return history


# =============================================================================
# エントリーポイント
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Suphx CNN Training")
    parser.add_argument('--light', action='store_true', help="Use lightweight model (10 ResBlocks)")
    parser.add_argument('--epochs', type=int, default=None, help="Number of epochs")
    parser.add_argument('--batch-size', type=int, default=None, help="Batch size")
    parser.add_argument('--lr', type=float, default=None, help="Learning rate")
    parser.add_argument('--resume', type=str, default=None, help="Resume from checkpoint")
    parser.add_argument('--max-train-chunks', type=int, default=None, help="Max training chunks (debug)")
    parser.add_argument('--max-valid-chunks', type=int, default=None, help="Max validation chunks (debug)")
    
    args = parser.parse_args()
    
    # 乱数シード設定
    torch.manual_seed(Config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(Config.SEED)
    
    train(
        use_light_model=args.light,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume_path=args.resume,
        max_train_chunks=args.max_train_chunks,
        max_valid_chunks=args.max_valid_chunks,
    )


if __name__ == "__main__":
    main()


