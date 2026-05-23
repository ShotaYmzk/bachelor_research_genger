# 天鳳XMLログから打牌予測データ生成システム

## 概要

天鳳の牌譜XMLログから「ツモ後14枚の手牌から何を切るか」を予測するための学習データを生成するシステムです。

## ファイル構成

```
麻雀AI/
├── utils/                    # 汎用ユーティリティパッケージ
│   ├── __init__.py          # パッケージ初期化（全エクスポート）
│   ├── tile_utils.py        # 牌ID管理・変換ユーティリティ
│   ├── naki_utils.py        # 副露（鳴き）デコードユーティリティ
│   ├── xml_parser.py        # 天鳳XMLログパーサー
│   ├── feature_utils.py     # 特徴量生成ユーティリティ
│   └── dataset_utils.py     # データセット読み込み・PyTorch対応
├── ver_4.0.0/
│   └── game_state.py        # ゲーム状態管理クラス
├── tests/
│   ├── test_tile_utils.py   # tile_utilsのユニットテスト
│   └── test_game_state.py   # game_stateのユニットテスト
├── generate_dataset.py      # メインのデータ生成CLI
├── dataset/                 # 生成されたデータセット
│   ├── train.npz
│   ├── valid.npz
│   ├── test.npz
│   └── stats.json
└── xml_logs/                # 天鳳XMLログディレクトリ
```

## utilsパッケージの使い方

```python
# 基本的な使い方
from utils import tile_id_to_kind, is_aka_dora, hand_to_string

# 牌変換
kind = tile_id_to_kind(16)  # 赤5m -> kind 4
print(is_aka_dora(16))       # True

# データセット読み込み
from utils.dataset_utils import NpzDataset, create_data_loaders

# NumPy形式
dataset = NpzDataset('./dataset/train.npz')
for batch in dataset.batch_iter(batch_size=32, shuffle=True):
    static = batch['static']
    labels = batch['labels']
    ...

# PyTorch形式
loaders = create_data_loaders(
    train_path='./dataset/train.npz',
    valid_path='./dataset/valid.npz',
    test_path='./dataset/test.npz',
    batch_size=32
)
for batch in loaders['train']:
    static = batch['static']  # torch.Tensor
    labels = batch['label']
    ...

# 特徴量生成
from utils.feature_utils import (
    hand_to_count_with_aka,
    create_valid_action_mask,
    create_full_features
)

hand = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80, 84]
counts, aka_flags = hand_to_count_with_aka(hand)
mask = create_valid_action_mask(hand, is_riichi=False)

# XMLパース
from utils.xml_parser import parse_tenhou_xml, get_xml_summary

meta, rounds = parse_tenhou_xml('./xml_logs/example.xml')
summary = get_xml_summary('./xml_logs/example.xml')
```

## 牌ID体系

天鳳の牌ID体系（0-135）:

```
萬子 (0-35):
  1m: 0-3, 2m: 4-7, 3m: 8-11, 4m: 12-15, 5m: 16-19 (16が赤), 
  6m: 20-23, 7m: 24-27, 8m: 28-31, 9m: 32-35

筒子 (36-71):
  1p: 36-39, ..., 5p: 52-55 (52が赤), ..., 9p: 68-71

索子 (72-107):
  1s: 72-75, ..., 5s: 88-91 (88が赤), ..., 9s: 104-107

字牌 (108-135):
  東: 108-111, 南: 112-115, 西: 116-119, 北: 120-123,
  白: 124-127, 發: 128-131, 中: 132-135
```

### 牌種インデックス (kind: 0-33)

```
萬子: 0-8 (1m-9m)
筒子: 9-17 (1p-9p)
索子: 18-26 (1s-9s)
字牌: 27-33 (東南西北白發中)
```

### 赤牌の扱い

- 赤5萬: ID 16, kind 4
- 赤5筒: ID 52, kind 13
- 赤5索: ID 88, kind 22

ラベル空間は34種（赤牌は通常5にマージ）または37種（赤牌を別ラベル）を選択可能。
特徴量では赤牌を `aka_flags` (3次元) で区別。

## 使用方法

### 基本的な使用

```bash
# プレイヤー0の視点でデータ生成
python generate_dataset.py \
    --input_dir ./xml_logs \
    --out_dir ./dataset \
    --player 0 \
    --seed 42
```

### 全プレイヤーの視点、鳴き後を除外

```bash
python generate_dataset.py \
    --input_dir ./xml_logs \
    --out_dir ./dataset \
    --player all \
    --exclude_calls true
```

### 赤牌を別ラベル（37種）として扱う

```bash
python generate_dataset.py \
    --input_dir ./xml_logs \
    --out_dir ./dataset \
    --use_37_labels true
```

### テスト実行（少数ファイル）

```bash
python generate_dataset.py \
    --input_dir ./xml_logs \
    --out_dir ./dataset \
    --max_files 10 \
    --verbose
```

## CLIオプション

| オプション | 説明 | デフォルト |
|-----------|------|----------|
| `--input_dir` | XMLログのディレクトリ | 必須 |
| `--out_dir` | 出力ディレクトリ | 必須 |
| `--player` | 対象プレイヤー (0-3 or 'all') | 0 |
| `--exclude_calls` | 鳴き後の打牌を除外 | false |
| `--use_37_labels` | 赤牌を別ラベル(34-36)として扱う | false |
| `--seed` | 乱数シード | 42 |
| `--train_ratio` | 訓練データ割合 | 0.8 |
| `--valid_ratio` | 検証データ割合 | 0.1 |
| `--max_files` | 処理する最大ファイル数（テスト用） | None |
| `--verbose` | 詳細ログを出力 | False |
| `--log_file` | ログファイルパス | None |

## 出力データ

### NPZ形式

```
dataset/
├── train.npz    # 訓練データ
├── valid.npz    # 検証データ
├── test.npz     # テストデータ
└── stats.json   # 統計情報
```

### NPZファイルの内容

| キー | 形状 | 説明 |
|-----|------|------|
| `static_features` | (N, 157) | 静的特徴量 |
| `sequence_features` | (N, 60, 6) | イベント系列特徴量 |
| `hand_counts` | (N, 34) | 手牌カウント |
| `aka_flags` | (N, 3) | 赤ドラフラグ |
| `labels` | (N,) | 打牌ラベル |
| `file_ids` | (N,) | ファイルID |
| `round_indices` | (N,) | 局番号 |
| `junmes` | (N,) | 巡目 |
| `player_ids` | (N,) | プレイヤーID |

### データ分割

データ分割は**対局ID（ファイル単位）**で行われます。
これにより、同じ対局のサンプルが訓練/検証/テストに混在することを防ぎます。

## 検証機能

以下の検証を自動で行い、不整合があればスキップしてログに記録:

1. ツモ直後の手牌枚数が14であること
2. 打牌後に13であること
3. ラベル牌がツモ直後の手牌に含まれること
4. splitで同じ対局IDが混ざらないこと

## 統計出力

生成完了時に以下の統計が出力されます:

- 総ログ数、処理成功/失敗数
- 総局数、処理局数
- 総サンプル数、訓練/検証/テスト数
- 破棄数（理由別）
- ラベル分布
- 巡目分布
- スキップされたイベント種別

## テストの実行

```bash
# tile_utilsのテスト
python -m unittest tests.test_tile_utils -v

# game_stateのテスト
python -m unittest tests.test_game_state -v

# 自己検査
python utils/tile_utils.py
python utils/naki_utils.py
python ver_4.0.0/game_state.py
```

## 進め方（推奨手順）

1. **少数ファイルで動作確認**
   ```bash
   python generate_dataset.py --input_dir ./xml_logs --out_dir ./test_dataset --max_files 10 --verbose
   ```

2. **統計を確認**
   - 破棄理由の分布を確認
   - ラベル分布が偏っていないか確認

3. **全件実行**
   ```bash
   python generate_dataset.py --input_dir ./xml_logs --out_dir ./dataset --player all
   ```

## 注意事項

- XMLファイルが壊れていても全体処理は止まらず、スキップしてログに記録
- 未来情報（局結果、次ツモ、他家手牌、山）は特徴量に含まれない
- 鳴き/立直は状態として保持しつつ、必要に応じてサンプル対象外にできる

## 改善点（既存コードからの変更）

### tile_utils.py
- 赤牌の表現を統一（tile_id, kind, is_akaの明確な関係）
- 検証関数の追加（validate_hand）
- デバッグ用ヘルパー関数の追加
- 型ヒントの追加

### naki_utils.py
- インポートパスの修正
- NakiInfo データクラスの導入
- エラーハンドリングの改善

### game_state.py
- 状態検証機能（validate_state, validate_discard_legal）
- 詳細なロギング（debug/warning/error）
- 赤牌対応の特徴量生成（get_hand_features_with_aka）
- 自己検査関数（run_self_tests）

