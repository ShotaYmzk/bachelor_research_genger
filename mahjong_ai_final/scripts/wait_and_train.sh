#!/bin/bash
# wait_and_train.sh
# データセット生成完了を待ち、検証・学習を自動開始するスクリプト
#
# 使用方法（SSH切断対応）:
#   nohup ./wait_and_train.sh > wait_and_train.log 2>&1 &

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

H5_PATH="./dataset/mahjong_2023.h5"
OUTPUT_DIR="./output/train_2023"
EPOCHS=100
BATCH_SIZE=512

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

log "=== データセット生成完了を待機中 ==="

# generate_dataset.py プロセスを待機
while pgrep -f "generate_dataset.py" > /dev/null 2>&1; do
    LATEST=$(tail -1 generate_dataset.log 2>/dev/null | grep -o "Processing [0-9]*/[0-9]*" || echo "...")
    log "生成中... $LATEST"
    sleep 60
done

log "データセット生成完了を検出"

# HDF5ファイルの存在確認
if [ ! -f "$H5_PATH" ]; then
    log "ERROR: HDF5ファイルが見つかりません: $H5_PATH"
    exit 1
fi

log "=== Step 2: データセット検証 ==="
python verify_dataset.py \
    --h5 "$H5_PATH" \
    --max_samples 100000 \
    --report "${H5_PATH%.h5}_verify_report.json"

if [ $? -ne 0 ]; then
    log "ERROR: データセット検証に失敗しました"
    exit 1
fi

log "=== Step 3: Smoke Test ==="
python smoke_train.py \
    --h5 "$H5_PATH" \
    --steps 50 \
    --batch_size 256

if [ $? -ne 0 ]; then
    log "ERROR: Smoke Testに失敗しました"
    exit 1
fi

log "=== Step 4: 本学習開始 ==="
log "進捗確認: tail -f $OUTPUT_DIR/train.log"
log "学習曲線: $OUTPUT_DIR/learning_curves.png"

python train_robust.py \
    --h5 "$H5_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --plot_every 5

log "=== 学習パイプライン完了 ==="
log "ベストモデル: $OUTPUT_DIR/checkpoint_best.pth"


