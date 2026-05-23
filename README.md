# bachelor_research_genger

天鳳（Tenhou）牌譜から麻雀の打牌予測AIを構築する卒業研究プロジェクト。

## ドキュメント

- **[卒業研究_プロジェクト全体マップ.md](./卒業研究_プロジェクト全体マップ.md)** — フォルダ構成・データパイプライン・モデル一覧の完全ガイド

## プロジェクト本体

- **[mahjong_ai_final/](./mahjong_ai_final/)** — ソースコード（データ取得・前処理・学習・分析）

## クイックスタート

```bash
cd mahjong_ai_final

# 1. HDF5学習データ生成（xml_logs_2023 が必要）
python generate_dataset.py \
    --input_dir /path/to/xml_logs_2023 \
    --out_path ./dataset/mahjong_2023.h5 \
    --validate

# 2. Transformer学習
./scripts/start_train_fast.sh

# 3. 牌譜統計分析
python -m analysis.run_analysis --input-dir /path/to/xml_logs_2023 --year 2023
```

## 含まれないもの（容量の都合）

以下は GitHub には含めていません。ローカルまたは別ストレージに保存してください。

| データ | 想定パス |
|--------|---------|
| XML牌譜（年別） | `~/Documents/xml_logs_20xx/` |
| HDF5学習データ | `mahjong_ai_final/dataset/mahjong_2023.h5`（約6.5GB） |
| PyTorch tensor | `mahjong_ai_final/dataset/tensor_data/` |
| 学習済みモデル | `mahjong_ai_final/output/` |

## ライセンス

Private / 研究用途
