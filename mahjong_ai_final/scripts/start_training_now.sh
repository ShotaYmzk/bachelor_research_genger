#!/bin/bash
set -e
cd /home/ubuntu/Documents/mahjong_ai_final

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

log "=== 検証開始 ==="
python verify_dataset.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --max_samples 50000 \
    --report ./dataset/mahjong_2023_verify_report.json

if [ $? -ne 0 ]; then
    log "検証に警告がありましたが、学習を続行します"
fi

log "=== Smoke Test ==="
python smoke_train.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --steps 30 \
    --batch_size 256

if [ $? -ne 0 ]; then
    log "Smoke Test失敗"
    exit 1
fi

log "=== 本学習開始 ==="
python train_robust.py \
    --h5 ./dataset/mahjong_2023.h5 \
    --output_dir ./output/train_2023 \
    --epochs 100 \
    --batch_size 512 \
    --plot_every 5

log "=== 学習完了 ==="
