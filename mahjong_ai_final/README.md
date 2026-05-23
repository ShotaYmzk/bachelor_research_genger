# 麻雀AI - 天鳳牌譜解析プロジェクト

天鳳の牌譜XMLログから**打牌予測AI**の学習データを生成し、**詳細な統計分析**を行うプロジェクト。

## 🎯 プロジェクト概要

### 機能1: 打牌予測AIの学習データ生成
- **予測対象**: ツモ直後（手牌14枚）に、次に何を切るか（37クラス分類）
- **データ形式**: HDF5（.h5）形式で出力
- **4視点対応**: 1つの対局ログから4人分（4視点）のサンプルを生成
- **観測マスキング**: 各視点では「そのプレイヤーが見えている情報だけ」で特徴量を作成（リーク防止）

### 機能2: 牌譜統計分析ツール（NEW!）
- **副露率、リーチ率、和了率**などの基本統計
- **配牌〜14巡目までのシャンテン数推移**
- **役出現率（全役・小数第6位まで）**
- **和了牌（待ち牌）のランキング**
- **放銃打点分布と倍満以上の詳細分析**
- **役満の内訳**

## 📁 フォルダ構造

```
mahjong_ai_final/
├── generate_dataset.py    # メイン: HDF5学習データ生成スクリプト
├── xml_logs/              # 入力: 天鳳XMLログファイル
│
├── analysis/              # 📊 統計分析モジュール（NEW!）
│   ├── __init__.py
│   ├── constants.py       # 役番号・牌番号などの定数定義
│   ├── meld_parser.py     # 副露コード（面子コード）解析
│   ├── statistics.py      # 統計データクラス
│   ├── analyzer.py        # 分析ロジック
│   ├── report.py          # レポート生成
│   └── run_analysis.py    # 実行スクリプト
│
├── utils/                 # ユーティリティモジュール
│   ├── __init__.py
│   ├── tile_utils.py      # 牌ID変換、37クラス体系
│   ├── naki_utils.py      # 鳴きデコード
│   ├── xml_parser.py      # XMLパーサー
│   ├── feature_utils.py   # 特徴量生成
│   └── dataset_utils.py   # データセット操作
│
├── ver_4.0.0/             # モデル・学習関連
│   ├── game_state.py      # ゲーム状態管理（観測マスキング対応）
│   ├── train.py           # 学習スクリプト
│   └── predict.py         # 推論スクリプト
│
├── tests/                 # テスト
├── tools/                 # 牌譜ビューアなどのツール
├── output/                # 出力フォルダ
├── logs/                  # ログファイル（.log）
├── reports/               # 分析レポート（.txt, .csv）
└── docs/                  # ドキュメント
```

---

## 📊 牌譜統計分析ツール（analysis モジュール）

天鳳の牌譜XMLを解析し、詳細な統計レポートを生成します。

### クイックスタート

```bash
# 基本的な使用方法
python -m analysis.run_analysis --input-dir /path/to/xml_logs --year 2023

# ファイル数を制限してテスト
python -m analysis.run_analysis --input-dir /path/to/xml_logs --limit 100

# バックグラウンドで実行（SSH切断対応）
nohup python -m analysis.run_analysis --input-dir /path/to/xml_logs > logs/analysis.out 2>&1 &
```

### コマンドラインオプション

| オプション | 説明 | デフォルト |
|-----------|------|-----------|
| `--input-dir`, `-i` | XMLファイルのディレクトリ | `/home/ubuntu/Documents/xml_logs_2023` |
| `--log-dir` | ログ出力先ディレクトリ | `./logs` |
| `--report-dir` | レポート出力先ディレクトリ | `./reports` |
| `--limit`, `-l` | 処理ファイル数上限（テスト用） | なし（全ファイル） |
| `--year`, `-y` | 分析年（レポートタイトル用） | `2023` |

### 出力ファイル

分析完了後、以下のファイルが生成されます：

| ファイル | ディレクトリ | 内容 |
|---------|------------|------|
| `analysis_YYYY_TIMESTAMP.txt` | `reports/` | テキスト形式の詳細レポート |
| `analysis_YYYY_TIMESTAMP.csv` | `reports/` | CSV形式の基本統計 |
| `analysis_YYYY_TIMESTAMP.log` | `logs/` | 処理ログ（進捗・エラー） |

### レポート内容

#### 【基本統計】
- 総対局数、総局数、総配牌数
- 和了数（ツモ/ロン別）
- 流局数

#### 【副露統計】
- 副露率
- 副露タイプ別内訳（チー、ポン、大明槓、加槓、暗槓）

#### 【リーチ統計】
- リーチ回数、リーチ和了率
- リーチ巡目分布（何巡目にリーチが多いか）

#### 【シャンテン数分析】
- 配牌時シャンテン分布
- 巡目別平均シャンテン数（配牌〜14巡目）

#### 【打点分析】
- 和了打点分布（詳細な点数帯別）
- 放銃打点分布
- ツモ/ロン別平均打点

#### 【倍満以上詳細】
- 倍満、三倍満、役満の回数
- 役満の役内訳（天和、四暗刻など）

#### 【和了牌（待ち牌）統計】
- 全34種類の和了牌ランキング
- 出現率（小数第4位まで）

#### 【和了役出現率】
- 主要役カテゴリ別（リーチ系、役牌、断幺九など）
- **全役出現ランキング（小数第6位まで）**
- 各役の平均翻数

#### 【ドラ統計】
- ドラ、裏ドラ、赤ドラの合計枚数
- 和了あたりの平均枚数

#### 【和了巡目分布】
- 何巡目に和了が多いか

---

## 🔧 analysis モジュール詳細

### constants.py - 定数定義

天鳳公式の役番号マッピング（参考: [m77.hatenablog.com](https://m77.hatenablog.com/entry/2017/05/21/214529)）

```python
YAKU_NAMES = {
    0: "門前清自摸和",
    1: "立直",
    2: "一発",
    # ... 
    10: "自風 東",  # 役牌は自風・場風・三元牌で分離
    11: "自風 南",
    # ...
    18: "役牌 白",
    19: "役牌 發",
    20: "役牌 中",
    21: "両立直",
    22: "七対子",
    # ...
    37: "天和",
    38: "地和",
    39: "大三元",
    40: "四暗刻",
    # ... 役満系
    52: "ドラ",
    53: "裏ドラ",
    54: "赤ドラ",
}
```

### meld_parser.py - 副露コード解析

天鳳XMLの`<N>`タグの`m`属性（16ビット面子コード）を解析（参考: [kobalab blog](https://blog.kobalab.net/entry/20170720/1500479235)）

```python
from analysis.meld_parser import parse_meld, Meld

m_value = 51307  # XMLのm属性値
meld = parse_meld(m_value)

print(meld.meld_type)  # 'chi', 'pon', 'kakan', 'daiminkan', 'ankan'
print(meld.tiles)      # 牌番号リスト（136形式）
print(meld.from_who)   # 誰から鳴いたか（相対位置）
print(meld.has_aka)    # 赤牌を含むか
```

### statistics.py - 統計データクラス

```python
from analysis.statistics import AnalysisResult

result = AnalysisResult()

# 基本統計
result.total_rounds      # 総局数
result.total_agari       # 和了数
result.total_tsumo       # ツモ和了数
result.total_ron         # ロン和了数

# 役統計
result.yaku_counts       # {役番号: 出現回数}
result.yaku_han_total    # {役番号: 合計翻数}

# 和了牌統計
result.machi_counts      # {牌番号(34形式): 回数}

# 高打点詳細
result.high_value_agari  # [{points, yaku, is_tsumo, ...}, ...]
```

### analyzer.py - 分析ロジック

```python
from analysis.analyzer import analyze_xml_files

def progress_callback(current, total, message):
    print(f"{message} ({current}/{total})")

result = analyze_xml_files(
    xml_dir="/path/to/xml_logs",
    limit=1000,  # オプション
    progress_callback=progress_callback
)
```

### report.py - レポート生成

```python
from analysis.report import generate_report, generate_csv_report

# テキストレポート
text = generate_report(result, year="2023")
with open("report.txt", "w") as f:
    f.write(text)

# CSVレポート
csv = generate_csv_report(result)
with open("report.csv", "w") as f:
    f.write(csv)
```

---

## 🚀 学習データ生成（HDF5形式）

### 基本的な使い方

```bash
# 基本的な使用方法（全プレイヤー視点）
python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5

# 鳴き発生局を除外
python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --exclude_calls true

# 少数ファイルでテスト実行
python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --max_files 10 --verbose

# 分割比率を指定
python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --splits 0.7 0.15 0.15

# 生成後に検証
python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --validate
```

### CLIオプション

| オプション | 説明 | デフォルト |
|-----------|------|-----------|
| `--input_dir` | XMLログのディレクトリ | 必須 |
| `--out_path` | 出力HDF5ファイルパス | 必須 |
| `--exclude_calls` | 鳴き発生局を除外 (true/false) | false |
| `--river_len` | 河の最大長 | 24 |
| `--dora_len` | ドラ表示牌の最大数 | 5 |
| `--seed` | 乱数シード | 42 |
| `--splits` | train/valid/test分割比率 | 0.8 0.1 0.1 |
| `--max_files` | 処理する最大ファイル数 | 全て |
| `--verbose` | 詳細ログを出力 | - |
| `--validate` | 生成後に検証 | - |

---

## 📊 HDF5出力スキーマ

生成されるHDF5ファイルの構造：

```
/train/                    # 訓練データ
  X_hand       [N, 37]     int8    手牌カウント（37クラス）
  X_river      [N, 4, 24]  int16   河（相対席順×最大長）
  X_dora       [N, 5]      int16   ドラ表示牌
  X_riichi     [N, 4]      uint8   リーチフラグ（相対席順）
  X_scores     [N, 4]      int32   点数（相対席順）
  X_meta       [N, 8]      float32 メタ情報
  y            [N]         int16   ラベル（37クラスID）
  mask         [N, 37]     uint8   合法手マスク
  meta_game_id [N]         str     対局ID
  meta_player  [N]         uint8   プレイヤーID（0-3）
  meta_turn    [N]         uint16  手番インデックス

/valid/...   # 検証データ（同構造）
/test/...    # テストデータ（同構造）
```

---

## 🀄 37クラス体系

赤牌を区別した37種類のクラス：

| クラスID | 牌 | 説明 |
|----------|-----|------|
| 0-8 | 1m-9m | 萬子 |
| 9-17 | 1p-9p | 筒子 |
| 18-26 | 1s-9s | 索子 |
| 27-33 | 東南西北白發中 | 字牌 |
| **34** | **0m** | **赤5萬** |
| **35** | **0p** | **赤5筒** |
| **36** | **0s** | **赤5索** |

※ クラス4, 13, 22は「通常の5」（非赤）を表す

---

## 🔒 観測マスキング（リーク防止）

**最重要**: 各視点プレイヤーが実際に観測できる公開情報のみを特徴量に含める。

### ✅ 使用可能（公開情報）

| 情報 | 説明 |
|------|------|
| 自分の手牌 | ツモ後14枚 |
| 4人の河 | 捨て牌の順序つき |
| 4人の副露 | 鳴き情報（誰から鳴いたかも含む）|
| リーチフラグ | 誰がリーチしたか |
| ドラ表示牌 | 表ドラのみ |
| 点数 | 4人の現在点数 |
| 局情報 | 場風、本場、供託、局番号 |

### ❌ 使用禁止（リーク）

| 情報 | なぜ禁止か |
|------|-----------|
| 他家の手牌 | 非公開情報 |
| 他家のツモ牌 | 非公開情報 |
| 山牌の内容 | 非公開情報 |
| 裏ドラ | 和了まで非公開 |
| 局結果 | 未来情報 |
| 未来のイベント | 未来情報 |

---

## 🧪 テスト実行

```bash
# 全テスト実行
pytest tests/ -v

# 特定のテスト
pytest tests/test_tile_utils.py -v
pytest tests/test_game_state.py -v
pytest tests/test_dataset_generation.py -v

# 自己検査（各モジュール）
python -m utils.tile_utils
python -m ver_4.0.0.game_state
python -m dataset.hdf5_writer
```

---

## 📚 参考資料

### 天鳳牌譜フォーマット
- [天鳳牌譜の形式を解析する (kobalab)](https://blog.kobalab.net/entry/20170225/1488036549)
- [天鳳牌譜のAGARIタグ (kobalab)](https://blog.kobalab.net/entry/20170312/1489315432)
- [天鳳牌譜の面子コード (kobalab)](https://blog.kobalab.net/entry/20170720/1500479235)
- [天鳳の役番号一覧 (m77)](https://m77.hatenablog.com/entry/2017/05/21/214529)

### majiang-core (kobalab)
- [GitHub Wiki - 牌譜フォーマット](https://github.com/kobalab/majiang-core/wiki/%E7%89%8C%E8%AD%9C)

---

## 📜 ライセンス

Private

## 🙏 謝辞

- [天鳳](https://tenhou.net/) - 牌譜データ提供元
- [gimite/tenhou-log](https://github.com/gimite/tenhou-log) - 牌譜フォーマット参考
- [kobalab](https://blog.kobalab.net/) - 牌譜フォーマット詳細解説
