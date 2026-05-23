# 麻雀AI学習ガイド

このドキュメントでは、SSH切断後も継続する学習パイプラインの使い方を説明します。

## 📁 作成されたスクリプト

| スクリプト | 説明 |
|-----------|------|
| `verify_dataset.py` | HDF5データセット検証（リーク検出、整合性チェック） |
| `smoke_train.py` | 最小学習動作確認（数十ステップで動作チェック） |
| `train_robust.py` | 本学習スクリプト（SSH切断対応、学習曲線保存） |
| `run_training.sh` | 全パイプライン自動実行スクリプト |

## 🚀 クイックスタート

### 1. 一括実行（推奨）

```bash
cd /home/ubuntu/Documents/mahjong_ai_final

# SSH切断しても継続（nohup）
nohup ./run_training.sh > pipeline.log 2>&1 &

# 進捗確認
tail -f pipeline.log
```

### 2. 個別実行

```bash
# Step 1: データセット生成
python generate_dataset.py \
    --input_dir /home/ubuntu/Documents/xml_logs_2023 \
    --out_path ./dataset/mahjong_2023.h5 \
    --validate

# Step 2: データセット検証
python verify_dataset.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --max_samples 100000 \
    --report ./dataset/verify_report.json

# Step 3: Smoke Test
python smoke_train.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --steps 50 \
    --batch_size 256

# Step 4: 本学習
nohup python train_robust.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --epochs 100 \
    --output_dir ./output/train_2023 \
    > train.log 2>&1 &
```

## 📊 学習中の監視

### ログ確認
```bash
# リアルタイムログ
tail -f ./output/train_2023/train.log

# 最新のメトリクス
tail -20 ./output/train_2023/train_log.jsonl
```

### 学習曲線
5エポックごとに `./output/train_2023/learning_curves.png` が更新されます。

```bash
# 画像を確認（ローカルにコピー）
scp user@server:~/Documents/mahjong_ai_final/output/train_2023/learning_curves.png ./
```

### プロセス確認
```bash
# 実行中か確認
pgrep -f "train_robust.py"

# GPUの使用状況
nvidia-smi -l 1
```

## 🔄 学習の再開（レジューム）

SSH切断後に再開する場合：

```bash
python train_robust.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --epochs 100 \
    --output_dir ./output/train_2023 \
    --resume
```

## 📋 検証レポートの読み方

`verify_dataset.py` が出力するレポート：

| チェック項目 | 説明 |
|------------|------|
| A_Structure | HDF5構造、shape、dtypeの検証 |
| B_ValueRange | 値域の検証（X_hand: 0-4、y: 0-36など） |
| C1_MaskLabel | mask[y]==1 の検証（最重要） |
| C2_EmptyMask | mask全0がないことの検証 |
| D_ObservationLeak | リーク疑いの検出 |
| E_SplitLeak | train/valid/testのgame_id重複検出 |
| F_Viewpoint | 4視点生成の妥当性 |
| G_Sanity | サンプル健全性 |

**RESULT: OK** → 学習可能
**RESULT: NG** → 学習不可（理由を確認）

## ⚙️ パラメータ調整

### train_robust.py のオプション

```bash
python train_robust.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --epochs 100 \           # エポック数
    --batch_size 512 \       # バッチサイズ（メモリに応じて調整）
    --lr 1e-4 \              # 学習率
    --d_model 256 \          # モデル次元
    --n_heads 4 \            # Attention heads
    --n_layers 4 \           # Transformer層数
    --output_dir ./output/exp1 \
    --plot_every 5           # プロット間隔
```

### メモリ不足の場合

```bash
# バッチサイズを小さくする
--batch_size 256

# ワーカー数を減らす
--num_workers 2
```

## 📈 出力ファイル

```
./output/train_2023/
├── checkpoint_best.pth      # ベストモデル
├── checkpoint_latest.pth    # 最新チェックポイント
├── checkpoint_epoch10.pth   # エポックごとのチェックポイント
├── learning_curves.png      # 学習曲線（最新）
├── learning_curves_epoch10.png  # 各エポックの学習曲線
├── train.log                # 詳細ログ
├── train_log.jsonl          # エポックメトリクス（JSON Lines）
├── history.json             # 履歴（JSON）
└── config.json              # 使用した設定
```

## 🔧 トラブルシューティング

### CUDAメモリ不足
```bash
# バッチサイズを減らす
--batch_size 256

# 混合精度を無効化（通常は有効のまま）
# train_robust.py の config で use_amp=False
```

### データセット検証でNG
- `mask[y]!=1` → generate_dataset.py のバグ（ラベルが手牌にない）
- `split leak` → 同じgame_idが複数splitに存在
- レポートのng_samplesで具体的なサンプルを確認

### 学習が収束しない
- 学習率を下げる: `--lr 5e-5`
- エポック数を増やす: `--epochs 200`
- モデルを大きくする: `--d_model 512 --n_layers 6`

## 📝 現在の状況

データセット生成が進行中です：

```bash
# 進捗確認
tail -5 /home/ubuntu/Documents/mahjong_ai_final/generate_dataset.log
```

推定完了時間: 約60-70分（194,369ファイル）

生成完了後、自動的に検証・学習を開始するには：
```bash
./run_training.sh
```


