#!/usr/bin/env python3
# generate_dataset.py
"""
天鳳XMLログから打牌予測学習データを生成するスクリプト（HDF5対応版）

【ゴール】
- 天鳳XML牌譜から打牌予測（分類）の学習データを生成
- 予測対象：ツモ直後（手牌14枚）に、次に何を切るか
- 1つの対局ログから4人分（4視点）のサンプルを生成
- 各視点では「そのプレイヤーが見えている情報だけ」で特徴量を作る（リーク防止）

【観測マスキング（リーク防止）】
使ってよい（公開情報）：
- 自分の手牌（ツモ後14枚）
- 4人全員の河（捨て牌の順序つき）
- 4人全員の副露（鳴き：公開情報）
- 立直宣言フラグ
- ドラ表示牌（表ドラのみ）
- 点数、本場、供託、局番号、場風、親

絶対禁止（リーク）：
- 他家の手牌、他家のツモ牌、山牌、裏ドラ、局結果、未来イベント

【37クラス体系】
- 0-33: 通常牌種
- 34: 赤5萬 (0m)
- 35: 赤5筒 (0p)
- 36: 赤5索 (0s)

【HDF5出力スキーマ】
/train/X_hand       : shape [N, 37]    int8    手牌カウント
/train/X_river      : shape [N, 4, R]  int16   河（相対席順）
/train/X_dora       : shape [N, D]     int16   ドラ表示牌
/train/X_riichi     : shape [N, 4]     uint8   リーチフラグ
/train/X_scores     : shape [N, 4]     int32   点数
/train/X_meta       : shape [N, M]     float32 メタ情報
/train/y            : shape [N]        int16   ラベル（37クラス）
/train/mask         : shape [N, 37]    uint8   合法手マスク
/train/meta_game_id : shape [N]        str     対局ID
/train/meta_player  : shape [N]        uint8   プレイヤーID
/train/meta_turn    : shape [N]        uint16  手番インデックス
/valid/...  /test/... も同様

使用例:
    # 全プレイヤー視点でデータ生成
    python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5

    # 鳴き発生局を除外
    python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --exclude_calls true

    # 少数ファイルでテスト
    python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --max_files 10 --verbose
"""

import sys
import os
from pathlib import Path
import argparse
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set, Any
from collections import defaultdict
import glob
import random
import time
import json
import traceback

import numpy as np

# パス設定
_script_dir = Path(__file__).parent
_utils_dir = _script_dir / "utils"
_ver_dir = _script_dir / "ver_4.0.0"
_dataset_dir = _script_dir / "dataset"
for path in [str(_script_dir), str(_utils_dir), str(_ver_dir), str(_dataset_dir)]:
    if path not in sys.path:
        sys.path.insert(0, path)

# モジュールインポート
try:
    from utils.tile_utils import (
        tile_id_to_kind, tile_id_to_class37, tile_id_to_string,
        is_aka_dora, is_valid_tile_id,
        NUM_TILE_TYPES, NUM_CLASSES_37, PAD_CLASS_ID,
        hand_to_string, validate_hand, class37_to_string,
        hand_to_37_array, create_legal_mask_37,
    )
    from utils.naki_utils import decode_naki, NakiType
    from utils.xml_parser import parse_full_mahjong_log
    from game_state import GameState, NUM_PLAYERS, MAX_RIVER_LENGTH, MAX_DORA_INDICATORS
    from dataset.hdf5_writer import (
        DatasetSchema, DiscardSample, HDF5StreamWriter, GameSplitter,
        verify_hdf5_file
    )
except ImportError as e:
    print(f"[FATAL] Failed to import modules: {e}")
    print("Make sure all required modules are available.")
    traceback.print_exc()
    sys.exit(1)


# =============================================================================
# 定数
# =============================================================================

# デフォルト設定
DEFAULT_RIVER_LEN = 24
DEFAULT_DORA_LEN = 5
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_VALID_RATIO = 0.1
DEFAULT_SEED = 42


# =============================================================================
# 統計情報クラス
# =============================================================================

@dataclass
class DatasetStats:
    """データセット生成の統計情報"""
    # 処理数
    total_files: int = 0
    processed_files: int = 0
    failed_files: int = 0
    total_rounds: int = 0
    processed_rounds: int = 0
    
    # サンプル数
    total_samples: int = 0
    train_samples: int = 0
    valid_samples: int = 0
    test_samples: int = 0
    
    # 破棄理由
    discard_reasons: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # ラベル分布（37クラス）
    label_distribution: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    
    # 巡目分布
    junme_distribution: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    
    # スキップしたイベント種別
    skipped_events: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # エラーログ
    error_logs: List[str] = field(default_factory=list)
    
    def add_discard_reason(self, reason: str):
        self.discard_reasons[reason] += 1
    
    def add_label(self, label: int):
        self.label_distribution[label] += 1
    
    def add_junme(self, junme: float):
        self.junme_distribution[int(junme)] += 1
    
    def add_error(self, msg: str):
        self.error_logs.append(msg)
        if len(self.error_logs) > 1000:  # メモリ保護
            self.error_logs = self.error_logs[-500:]
    
    def print_summary(self):
        """統計サマリーを表示"""
        print("\n" + "=" * 70)
        print("データセット生成統計")
        print("=" * 70)
        
        print(f"\n【ファイル処理】")
        print(f"  総ファイル数: {self.total_files}")
        print(f"  処理成功: {self.processed_files}")
        print(f"  処理失敗: {self.failed_files}")
        print(f"  総局数: {self.total_rounds}")
        print(f"  処理局数: {self.processed_rounds}")
        
        print(f"\n【サンプル数】")
        print(f"  総サンプル: {self.total_samples}")
        print(f"  訓練: {self.train_samples}")
        print(f"  検証: {self.valid_samples}")
        print(f"  テスト: {self.test_samples}")
        
        if self.discard_reasons:
            print(f"\n【破棄理由】")
            for reason, count in sorted(self.discard_reasons.items(), key=lambda x: -x[1]):
                print(f"  {reason}: {count}")
        
        print(f"\n【ラベル分布 (37クラス、上位15)】")
        sorted_labels = sorted(self.label_distribution.items(), key=lambda x: -x[1])[:15]
        for label, count in sorted_labels:
            pct = 100.0 * count / self.total_samples if self.total_samples > 0 else 0
            label_str = class37_to_string(label)
            print(f"  {label_str} (class {label}): {count} ({pct:.2f}%)")
        
        print(f"\n【巡目分布】")
        for junme in sorted(self.junme_distribution.keys()):
            count = self.junme_distribution[junme]
            pct = 100.0 * count / self.total_samples if self.total_samples > 0 else 0
            print(f"  {junme}巡目: {count} ({pct:.2f}%)")
        
        if self.skipped_events:
            print(f"\n【スキップされたイベント種別】")
            for event, count in sorted(self.skipped_events.items(), key=lambda x: -x[1]):
                print(f"  {event}: {count}")
        
        print("=" * 70)
    
    def to_dict(self) -> Dict:
        """辞書形式に変換"""
        return {
            "total_files": self.total_files,
            "processed_files": self.processed_files,
            "failed_files": self.failed_files,
            "total_rounds": self.total_rounds,
            "processed_rounds": self.processed_rounds,
            "total_samples": self.total_samples,
            "train_samples": self.train_samples,
            "valid_samples": self.valid_samples,
            "test_samples": self.test_samples,
            "discard_reasons": dict(self.discard_reasons),
            "label_distribution": dict(self.label_distribution),
            "junme_distribution": dict(self.junme_distribution),
            "skipped_events": dict(self.skipped_events),
            "error_count": len(self.error_logs),
        }


# =============================================================================
# サンプル抽出クラス
# =============================================================================

class SampleExtractor:
    """
    サンプル抽出器
    
    天鳳XMLログから打牌予測サンプルを抽出する。
    観測マスキング（リーク防止）と37クラス体系に対応。
    """
    
    def __init__(
        self,
        exclude_calls: bool = False,
        river_len: int = DEFAULT_RIVER_LEN,
        dora_len: int = DEFAULT_DORA_LEN,
        debug: bool = False
    ):
        """
        Args:
            exclude_calls: 鳴き発生局のサンプルを除外するか
            river_len: 河の最大長
            dora_len: ドラ表示牌の最大数
            debug: デバッグモード
        """
        self.exclude_calls = exclude_calls
        self.river_len = river_len
        self.dora_len = dora_len
        self.debug = debug
        
        self.game_state = GameState(debug=debug)
        self.stats = DatasetStats()
        
        # ツモ後の状態を保持（プレイヤーID -> 決定ポイント情報）
        self._pending_decisions: Dict[int, Dict] = {}
        
        # 手番カウンタ
        self._turn_counter: int = 0
    
    def extract_from_file(self, xml_path: str, game_id: str) -> List[DiscardSample]:
        """
        XMLファイルからサンプルを抽出
        
        Args:
            xml_path: XMLファイルパス
            game_id: 対局ID
        
        Returns:
            抽出されたサンプルのリスト
        """
        samples = []
        
        try:
            meta, rounds = parse_full_mahjong_log(xml_path)
            
            if not rounds:
                self.stats.add_discard_reason("empty_log")
                return []
            
            self.stats.total_rounds += len(rounds)
            
            for round_data in rounds:
                round_samples = self._extract_from_round(round_data, game_id)
                samples.extend(round_samples)
                self.stats.processed_rounds += 1
            
            self.stats.processed_files += 1
            
        except Exception as e:
            self.stats.failed_files += 1
            self.stats.add_error(f"File {game_id}: {str(e)}")
            if self.debug:
                traceback.print_exc()
        
        return samples
    
    def _extract_from_round(self, round_data: Dict, game_id: str) -> List[DiscardSample]:
        """局からサンプルを抽出（4人分）"""
        samples = []
        self._pending_decisions.clear()
        self._turn_counter = 0
        
        try:
            self.game_state.init_round(round_data)
            events = round_data.get("events", [])
            
            for event in events:
                tag = event["tag"]
                attrib = event["attrib"]
                
                # ツモイベント
                tsumo_result = self._process_tsumo_event(tag)
                if tsumo_result:
                    player_id, tile_id = tsumo_result
                    self.game_state.process_tsumo(player_id, tile_id)
                    
                    # 鳴き除外チェック（局単位）
                    if self.exclude_calls and self.game_state.naki_occurred_in_round:
                        continue
                    
                    # 手牌14枚チェック
                    hand_count = self.game_state.get_hand_count(player_id)
                    if hand_count != 14:
                        self.stats.add_discard_reason(f"invalid_hand_count_{hand_count}")
                        continue
                    
                    # 決定ポイントを保存（4人全員）
                    self._save_decision_point(player_id)
                    continue
                
                # 打牌イベント
                discard_result = self._process_discard_event(tag)
                if discard_result:
                    player_id, tile_id, tsumogiri = discard_result
                    
                    # サンプル生成
                    if player_id in self._pending_decisions:
                        sample = self._create_sample(player_id, tile_id, game_id)
                        if sample:
                            samples.append(sample)
                    
                    self.game_state.process_discard(player_id, tile_id, tsumogiri)
                    continue
                
                # 鳴きイベント
                if tag == "N":
                    who = int(attrib.get("who", -1))
                    m = int(attrib.get("m", 0))
                    if who != -1:
                        self.game_state.process_naki(who, m)
                        self._pending_decisions.clear()  # 鳴きで決定ポイントをクリア
                    continue
                
                # リーチイベント
                if tag == "REACH":
                    who = int(attrib.get("who", -1))
                    step = int(attrib.get("step", -1))
                    if who != -1 and step == 1:
                        self.game_state.process_reach(who, step)
                    continue
                
                # ドライベント
                if tag == "DORA":
                    hai = attrib.get("hai")
                    if hai and hai.isdigit():
                        self.game_state.process_dora(int(hai))
                    continue
                
                # 局終了イベント
                if tag == "AGARI":
                    self.game_state.process_agari(attrib)
                    break
                if tag == "RYUUKYOKU":
                    self.game_state.process_ryuukyoku(attrib)
                    break
                
                # 未対応イベント
                self.stats.skipped_events[tag] += 1
        
        except Exception as e:
            self.stats.add_error(f"Round {round_data.get('round_index', '?')}: {str(e)}")
            if self.debug:
                traceback.print_exc()
        
        return samples
    
    def _process_tsumo_event(self, tag: str) -> Optional[Tuple[int, int]]:
        """ツモイベントを解析"""
        for t_tag, player_id in GameState.TSUMO_TAGS.items():
            if tag.startswith(t_tag) and len(tag) > 1:
                try:
                    tile_id = int(tag[1:])
                    if is_valid_tile_id(tile_id):
                        return player_id, tile_id
                except ValueError:
                    pass
        return None
    
    def _process_discard_event(self, tag: str) -> Optional[Tuple[int, int, bool]]:
        """打牌イベントを解析"""
        # 大文字: 手出し
        for d_tag, player_id in GameState.DISCARD_TAGS.items():
            if tag.startswith(d_tag) and len(tag) > 1:
                try:
                    tile_id = int(tag[1:])
                    if is_valid_tile_id(tile_id):
                        return player_id, tile_id, False
                except ValueError:
                    pass
        
        # 小文字: ツモ切り
        for d_tag, player_id in GameState.DISCARD_TAGS_LOWER.items():
            if tag.startswith(d_tag) and len(tag) > 1:
                try:
                    tile_id = int(tag[1:])
                    if is_valid_tile_id(tile_id):
                        return player_id, tile_id, True
                except ValueError:
                    pass
        
        return None
    
    def _save_decision_point(self, player_id: int):
        """
        決定ポイント（ツモ後の状態）を保存
        
        観測マスキングを適用して、視点プレイヤーが見える情報のみを保存。
        """
        features = self.game_state.get_observable_features(
            viewpoint=player_id,
            river_len=self.river_len,
            dora_len=self.dora_len
        )
        
        self._pending_decisions[player_id] = {
            "features": features,
            "junme": self.game_state.junme,
            "round_index": self.game_state.round_index,
            "turn_idx": self._turn_counter,
        }
        self._turn_counter += 1
    
    def _create_sample(self, player_id: int, discard_tile_id: int, game_id: str) -> Optional[DiscardSample]:
        """
        サンプルを生成
        
        ラベルが手牌に含まれることを検証し、含まれない場合は破棄。
        """
        decision = self._pending_decisions.pop(player_id, None)
        if not decision:
            return None
        
        features = decision["features"]
        
        # ラベル生成（37クラス）
        label = tile_id_to_class37(discard_tile_id)
        
        if label == -1:
            self.stats.add_discard_reason("invalid_label")
            return None
        
        # ラベルが手牌に含まれるか検証（マスクで確認）
        mask = features["mask"]
        if mask[label] != 1:
            self.stats.add_discard_reason("label_not_in_hand")
            if self.debug:
                print(f"  [WARN] label {class37_to_string(label)} not in hand mask")
            return None
        
        sample = DiscardSample(
            X_hand=features["X_hand"],
            X_river=features["X_river"],
            X_dora=features["X_dora"],
            X_riichi=features["X_riichi"],
            X_scores=features["X_scores"],
            X_meta=features["X_meta"],
            y=label,
            mask=mask,
            game_id=game_id,
            player_id=player_id,
            turn_idx=decision["turn_idx"],
        )
        
        self.stats.total_samples += 1
        self.stats.add_label(label)
        self.stats.add_junme(decision["junme"])
        
        return sample


# =============================================================================
# 検証関数
# =============================================================================

def validate_samples_integrity(samples: List[DiscardSample], sample_limit: int = 100) -> Tuple[bool, List[str]]:
    """
    サンプルの整合性を検証
    
    Args:
        samples: サンプルリスト
        sample_limit: 検証するサンプル数の上限
    
    Returns:
        (is_valid, errors)
    """
    errors = []
    
    for i, sample in enumerate(samples[:sample_limit]):
        # 手牌の合計枚数チェック（14枚であるべき）
        hand_sum = sample.X_hand.sum()
        if hand_sum != 14:
            errors.append(f"Sample {i}: hand count {hand_sum} != 14")
        
        # ラベルがマスク内にあるかチェック
        if sample.mask[sample.y] != 1:
            errors.append(f"Sample {i}: label {sample.y} not in mask")
        
        # マスクの合計が1以上
        if sample.mask.sum() == 0:
            errors.append(f"Sample {i}: empty mask")
    
    return len(errors) == 0, errors


def validate_no_split_leak(samples: List[DiscardSample], splitter: GameSplitter) -> Tuple[bool, List[str]]:
    """
    同一対局IDが複数splitに分散していないか検証
    
    Args:
        samples: サンプルリスト
        splitter: GameSplitter
    
    Returns:
        (is_valid, errors)
    """
    # 対局IDごとにsplitを収集
    game_splits: Dict[str, Set[str]] = defaultdict(set)
    
    for sample in samples:
        split = splitter.get_split(sample.game_id)
        game_splits[sample.game_id].add(split)
    
    errors = []
    for game_id, splits in game_splits.items():
        if len(splits) > 1:
            errors.append(f"Game {game_id} appears in multiple splits: {splits}")
    
    return len(errors) == 0, errors


# =============================================================================
# メイン処理
# =============================================================================

def setup_logging(log_file: Optional[str] = None, verbose: bool = False):
    """ロギング設定"""
    level = logging.DEBUG if verbose else logging.INFO
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, mode='w', encoding='utf-8'))
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers
    )


def main():
    parser = argparse.ArgumentParser(
        description="天鳳XMLログから打牌予測学習データを生成（HDF5形式）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
例:
  # 基本的な使用方法（全プレイヤー視点）
  python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5

  # 鳴き発生局を除外
  python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --exclude_calls true

  # 少数ファイルでテスト
  python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --max_files 10 --verbose

  # 分割比率を指定
  python generate_dataset.py --input_dir ./xml_logs --out_path ./dataset/mahjong.h5 --splits 0.7 0.15 0.15

観測マスキング（リーク防止）:
  - 各視点プレイヤーが実際に観測できる公開情報のみを特徴量に含める
  - 他家の手牌、ツモ牌、山牌、裏ドラ、未来イベントは含まない

37クラス体系:
  - 0-33: 通常牌種
  - 34: 赤5萬 (0m)
  - 35: 赤5筒 (0p)
  - 36: 赤5索 (0s)
        """
    )
    
    parser.add_argument("--input_dir", required=True, help="XMLログのディレクトリ")
    parser.add_argument("--out_path", required=True, help="出力HDF5ファイルパス (.h5)")
    parser.add_argument("--exclude_calls", type=str, default="false", 
                       help="鳴き発生局のサンプルを除外 (true/false)")
    parser.add_argument("--river_len", type=int, default=DEFAULT_RIVER_LEN, 
                       help=f"河の最大長 (default: {DEFAULT_RIVER_LEN})")
    parser.add_argument("--dora_len", type=int, default=DEFAULT_DORA_LEN, 
                       help=f"ドラ表示牌の最大数 (default: {DEFAULT_DORA_LEN})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="乱数シード")
    parser.add_argument("--splits", type=float, nargs=3, default=[0.8, 0.1, 0.1],
                       metavar=("TRAIN", "VALID", "TEST"),
                       help="train/valid/test分割比率 (default: 0.8 0.1 0.1)")
    parser.add_argument("--max_files", type=int, default=None, 
                       help="処理する最大ファイル数（テスト用）")
    parser.add_argument("--verbose", action="store_true", help="詳細ログを出力")
    parser.add_argument("--log_file", default=None, help="ログファイルパス")
    parser.add_argument("--validate", action="store_true", help="生成後に検証を実行")
    
    args = parser.parse_args()
    
    # ロギング設定
    setup_logging(args.log_file, args.verbose)
    logger = logging.getLogger(__name__)
    
    # パラメータ解析
    input_dir = Path(args.input_dir)
    out_path = Path(args.out_path)
    exclude_calls = args.exclude_calls.lower() == "true"
    train_ratio, valid_ratio, test_ratio = args.splits
    
    # 入力ディレクトリ確認
    if not input_dir.is_dir():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)
    
    # XMLファイル一覧取得
    xml_files = sorted(glob.glob(str(input_dir / "*.xml")))
    
    if not xml_files:
        logger.error(f"No XML files found in {input_dir}")
        sys.exit(1)
    
    if args.max_files:
        xml_files = xml_files[:args.max_files]
    
    logger.info("=" * 70)
    logger.info("天鳳XMLログ → HDF5データセット生成")
    logger.info("=" * 70)
    logger.info(f"入力ディレクトリ: {input_dir}")
    logger.info(f"出力ファイル: {out_path}")
    logger.info(f"XMLファイル数: {len(xml_files)}")
    logger.info(f"鳴き除外: {exclude_calls}")
    logger.info(f"河の長さ: {args.river_len}")
    logger.info(f"ドラ表示数: {args.dora_len}")
    logger.info(f"分割比率: train={train_ratio}, valid={valid_ratio}, test={test_ratio}")
    logger.info(f"乱数シード: {args.seed}")
    logger.info("=" * 70)
    
    # スキーマとSplitterの準備
    schema = DatasetSchema(
        river_len=args.river_len,
        dora_len=args.dora_len,
    )
    splitter = GameSplitter(
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
        seed=args.seed,
    )
    
    # 出力ディレクトリ作成
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # サンプル抽出器
    extractor = SampleExtractor(
        exclude_calls=exclude_calls,
        river_len=args.river_len,
        dora_len=args.dora_len,
        debug=args.verbose
    )
    extractor.stats.total_files = len(xml_files)
    
    # HDF5ストリーミング書き込み
    start_time = time.time()
    
    with HDF5StreamWriter(str(out_path), schema) as writer:
        for i, xml_path in enumerate(xml_files):
            if (i + 1) % 10 == 0 or i == 0:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                logger.info(f"Processing {i+1}/{len(xml_files)}: {Path(xml_path).name} ({rate:.1f} files/sec)")
            
            game_id = Path(xml_path).stem
            samples = extractor.extract_from_file(xml_path, game_id)
            
            for sample in samples:
                split = splitter.get_split(sample.game_id)
                writer.add_sample(sample, split)
        
        # 最終フラッシュ
        writer.flush_all()
        counts = writer.get_counts()
    
    elapsed = time.time() - start_time
    
    # 統計更新
    extractor.stats.train_samples = counts["train"]
    extractor.stats.valid_samples = counts["valid"]
    extractor.stats.test_samples = counts["test"]
    
    logger.info(f"\n生成完了: {elapsed:.2f}秒")
    logger.info(f"  Train: {counts['train']} samples")
    logger.info(f"  Valid: {counts['valid']} samples")
    logger.info(f"  Test: {counts['test']} samples")
    logger.info(f"  Total: {sum(counts.values())} samples")
    
    # 検証
    if args.validate:
        logger.info("\nHDF5ファイル検証中...")
        result = verify_hdf5_file(str(out_path))
        if result["valid"]:
            logger.info("  検証OK")
        else:
            logger.error(f"  検証失敗: {result['errors']}")
    
    # 統計情報保存
    stats_path = out_path.with_suffix(".stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(extractor.stats.to_dict(), f, indent=2, ensure_ascii=False)
    logger.info(f"統計情報を保存: {stats_path}")
    
    # 統計サマリー表示
    extractor.stats.print_summary()
    
    logger.info("\n完了!")


if __name__ == "__main__":
    main()
