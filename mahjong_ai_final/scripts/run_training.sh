#!/bin/bash
# run_training.sh
# 麻雀AI学習パイプライン実行スクリプト
#
# 使用方法:
#   chmod +x run_training.sh
#   ./run_training.sh
#
# SSH切断対応:
#   nohup ./run_training.sh > pipeline.log 2>&1 &
#   または
#   screen -S mahjong_train
#   ./run_training.sh

set -e  # エラーで停止

# 色付き出力
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

echo_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

echo_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# ディレクトリ設定
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# パラメータ
XML_DIR="${XML_DIR:-/home/ubuntu/Documents/xml_logs_2023}"
OUTPUT_H5="${OUTPUT_H5:-./dataset/mahjong_2023.h5}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/train_2023}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-512}"

echo "========================================"
echo "麻雀AI学習パイプライン"
echo "========================================"
echo "XML入力: $XML_DIR"
echo "HDF5出力: $OUTPUT_H5"
echo "学習出力: $OUTPUT_DIR"
echo "エポック数: $EPOCHS"
echo "バッチサイズ: $BATCH_SIZE"
echo "========================================"

# ステップ1: データセット生成
echo ""
echo_info "Step 1: データセット生成"
if [ -f "$OUTPUT_H5" ]; then
    echo_warn "HDF5ファイルが既に存在します: $OUTPUT_H5"
    echo_warn "スキップします（再生成する場合は削除してください）"
else
    python generate_dataset.py \
        --input_dir "$XML_DIR" \
        --out_path "$OUTPUT_H5" \
        --validate \
        --verbose
    
    if [ $? -ne 0 ]; then
        echo_error "データセット生成に失敗しました"
        exit 1
    fi
fi

# ステップ2: データセット検証
echo ""
echo_info "Step 2: データセット検証"
python verify_dataset.py \
    --h5 "$OUTPUT_H5" \
    --max_samples 100000 \
    --report "${OUTPUT_H5%.h5}_verify_report.json"

if [ $? -ne 0 ]; then
    echo_error "データセット検証に失敗しました（学習不可）"
    exit 1
fi

# ステップ3: Smoke Test
echo ""
echo_info "Step 3: Smoke Test（最小学習動作確認）"
python smoke_train.py \
    --h5 "$OUTPUT_H5" \
    --steps 50 \
    --batch_size 256

if [ $? -ne 0 ]; then
    echo_error "Smoke Testに失敗しました"
    exit 1
fi

# ステップ4: 本学習
echo ""
echo_info "Step 4: 本学習開始"
echo_info "進捗確認: tail -f $OUTPUT_DIR/train.log"
echo_info "学習曲線: $OUTPUT_DIR/learning_curves.png"

python train_robust.py \
    --h5 "$OUTPUT_H5" \
    --output_dir "$OUTPUT_DIR" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --plot_every 5

echo ""
echo "========================================"
echo_info "学習パイプライン完了！"
echo "========================================"
echo "出力ディレクトリ: $OUTPUT_DIR"
echo "ベストモデル: $OUTPUT_DIR/checkpoint_best.pth"
echo "学習曲線: $OUTPUT_DIR/learning_curves.png"
echo "========================================"


