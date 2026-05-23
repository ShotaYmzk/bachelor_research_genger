#!/bin/bash
# 高速学習開始（Tensor形式）
# SSHが切れても継続

set -e
cd "$(dirname "$0")/.."

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="./output/train_${TIMESTAMP}"
LOG_FILE="./logs/train_${TIMESTAMP}.log"

echo "=============================================="
echo "麻雀AI高速学習開始 (Tensor形式)"
echo "=============================================="
echo "出力先: $OUTPUT_DIR"
echo "ログ: $LOG_FILE"
echo ""

nohup python scripts/train_tensor.py \
    --tensor_dir ./dataset/tensor_data \
    --output_dir "$OUTPUT_DIR" \
    --epochs 100 \
    --batch_size 2048 \
    --num_workers 4 \
    --plot_every 5 \
    > "$LOG_FILE" 2>&1 &

TRAIN_PID=$!

echo "学習開始: PID $TRAIN_PID"
echo ""
echo "SSHが切れても学習は継続します"
echo ""
echo "=============================================="
echo "監視コマンド:"
echo "  tail -f $LOG_FILE"
echo "  nvidia-smi -l 5  # GPU使用率確認"
echo "=============================================="

sleep 15
tail -50 "$LOG_FILE"

