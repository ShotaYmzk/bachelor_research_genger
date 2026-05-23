# game_state.py
"""
麻雀ゲーム状態管理クラス（観測マスキング・相対席順対応版）

天鳳XMLログのイベントを処理し、ゲーム状態を管理する。
学習データ生成のための特徴量抽出機能も提供。

【重要：観測マスキング】
特徴量生成時には、視点プレイヤーが実際に観測できる公開情報のみを使用する。

公開情報（使用可）：
- 自分の手牌（ツモ後14枚）
- 4人全員の河（捨て牌の順序つき）
- 4人全員の副露（鳴き：公開情報、誰から鳴いたかも公開）
- 立直宣言フラグ（誰が立直したか）
- ドラ表示牌（表ドラ。裏ドラは禁止）
- 点数、本場、供託、局番号、場風、誰が親か

非公開情報（リーク：使用禁止）：
- 他家の手牌
- 他家のツモ牌
- 山牌の内容
- 裏ドラ
- 局結果（和了/流局結果）
- 未来のイベント

【相対席順】
特徴量内のプレイヤー順序は以下の相対順序で固定：
- 0: SELF（視点プレイヤー）
- 1: SHIMOCHA（下家）
- 2: TOIMEN（対面）
- 3: KAMICHA（上家）
"""

import sys
import os
from pathlib import Path
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any, Set
from enum import IntEnum
import numpy as np

# パス設定
_script_dir = Path(__file__).parent
_utils_dir = _script_dir.parent / "utils"
for path in [str(_script_dir), str(_utils_dir)]:
    if path not in sys.path:
        sys.path.insert(0, path)

# ユーティリティのインポート
try:
    from tile_utils import (
        tile_id_to_kind, tile_id_to_class37, tile_id_to_string,
        is_aka_dora, is_valid_tile_id,
        tile_kind_to_id, count_tiles_by_kind, count_tiles_by_class37,
        hand_to_string, validate_hand,
        dora_indicator_to_dora,
        hand_to_34_array, hand_to_37_array, hand_to_34_with_aka,
        create_legal_mask_37, tiles_to_class37_sequence,
        AKA_MAN_ID, AKA_PIN_ID, AKA_SOU_ID,
        NUM_TILE_TYPES, NUM_CLASSES_37, PAD_CLASS_ID
    )
    from naki_utils import decode_naki, NakiInfo, NakiType, NAKI_TYPES, is_kan
except ImportError as e:
    print(f"[FATAL ERROR] Failed to import utilities: {e}")
    sys.exit(1)


# =============================================================================
# 定数
# =============================================================================

NUM_PLAYERS = 4
MAX_EVENT_HISTORY = 60       # イベント履歴の最大長
MAX_RIVER_LENGTH = 24        # 河の最大長（特徴量用）
MAX_DORA_INDICATORS = 5      # ドラ表示牌の最大数

# 相対席順インデックス
REL_SELF = 0       # 自分
REL_SHIMOCHA = 1   # 下家
REL_TOIMEN = 2     # 対面
REL_KAMICHA = 3    # 上家

# イベントタイプ
class EventType(IntEnum):
    INIT = 0
    TSUMO = 1
    DISCARD = 2
    NAKI = 3
    REACH = 4
    DORA = 5
    AGARI = 6
    RYUUKYOKU = 7
    PADDING = 8

# 互換性のための辞書
EVENT_TYPES = {
    "INIT": 0, "TSUMO": 1, "DISCARD": 2, "N": 3, "REACH": 4,
    "DORA": 5, "AGARI": 6, "RYUUKYOKU": 7, "PADDING": 8
}


# =============================================================================
# 検証結果クラス
# =============================================================================

@dataclass
class ValidationResult:
    """状態検証の結果"""
    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def add_error(self, msg: str):
        self.errors.append(msg)
        self.is_valid = False
    
    def add_warning(self, msg: str):
        self.warnings.append(msg)
    
    def __str__(self) -> str:
        if self.is_valid and not self.warnings:
            return "Valid"
        lines = []
        if self.errors:
            lines.append(f"Errors: {self.errors}")
        if self.warnings:
            lines.append(f"Warnings: {self.warnings}")
        return "; ".join(lines)


# =============================================================================
# ゲーム状態クラス
# =============================================================================

class GameState:
    """
    麻雀ゲームの局状態を管理するクラス
    
    主な責務:
    - XMLイベントの処理（ツモ、打牌、鳴き、リーチなど）
    - 手牌・河・副露の状態管理
    - 特徴量抽出（観測マスキング付き）
    - 状態の検証
    """
    
    # ツモ/打牌タグのマッピング
    TSUMO_TAGS = {"T": 0, "U": 1, "V": 2, "W": 3}
    DISCARD_TAGS = {"D": 0, "E": 1, "F": 2, "G": 3}
    DISCARD_TAGS_LOWER = {"d": 0, "e": 1, "f": 2, "g": 3}  # ツモ切り
    
    def __init__(self, debug: bool = False):
        """
        Args:
            debug: デバッグモード（詳細ログを出力）
        """
        self.debug = debug
        self.reset_state()
    
    def reset_state(self):
        """状態を初期化"""
        # 局情報
        self.round_index: int = 0          # 局番号（1-based）
        self.round_wind: int = 0           # 場風 (0:東, 1:南, 2:西)
        self.round_num: int = 0            # 何局目 (0-3)
        self.honba: int = 0                # 本場
        self.kyotaku: int = 0              # 供託（リーチ棒）
        self.dealer: int = -1              # 親のプレイヤーID
        
        # 点数
        self.initial_scores: List[int] = [25000] * NUM_PLAYERS
        self.current_scores: List[int] = [25000] * NUM_PLAYERS
        
        # ドラ
        self.dora_indicators: List[int] = []  # ドラ表示牌ID
        
        # プレイヤー状態
        self.player_hands: List[List[int]] = [[] for _ in range(NUM_PLAYERS)]
        self.player_discards: List[List[Tuple[int, bool]]] = [[] for _ in range(NUM_PLAYERS)]  # (tile_id, tsumogiri)
        self.player_melds: List[List[Dict]] = [[] for _ in range(NUM_PLAYERS)]
        self.player_reach_status: List[int] = [0] * NUM_PLAYERS  # 0:なし, 1:宣言, 2:確定
        self.player_reach_junme: List[float] = [-1.0] * NUM_PLAYERS
        self.player_reach_discard_idx: List[int] = [-1] * NUM_PLAYERS
        
        # ターン情報
        self.current_player: int = -1
        self.junme: float = 0.0            # 巡目
        self.wall_tile_count: int = 70     # 残り山牌
        
        # 直前のイベント情報
        self.last_discard_player: int = -1
        self.last_discard_tile_id: int = -1
        self.last_discard_tsumogiri: bool = False
        self.last_tsumo_tile_id: int = -1
        
        # フラグ
        self.is_rinshan: bool = False      # 嶺上ツモフラグ
        self.naki_occurred_in_round: bool = False   # この局で鳴きが発生したか
        self.can_ron: bool = False         # ロン可能フラグ
        
        # イベント履歴
        self.event_history: deque = deque(maxlen=MAX_EVENT_HISTORY)
        
        # 統計・デバッグ用
        self._event_count: int = 0
        self._errors: List[str] = []
        self._warnings: List[str] = []
    
    # =========================================================================
    # ログ出力
    # =========================================================================
    
    def _log_debug(self, msg: str):
        """デバッグログ"""
        if self.debug:
            print(f"[DEBUG] {msg}")
    
    def _log_warning(self, msg: str):
        """警告ログ"""
        self._warnings.append(msg)
        if self.debug:
            print(f"[WARN] {msg}")
    
    def _log_error(self, msg: str):
        """エラーログ"""
        self._errors.append(msg)
        print(f"[ERROR] {msg}")
    
    # =========================================================================
    # 相対席順変換
    # =========================================================================
    
    def _abs_to_rel(self, abs_player: int, viewpoint: int) -> int:
        """
        絶対プレイヤーIDを相対席順に変換
        
        Args:
            abs_player: 絶対プレイヤーID (0-3)
            viewpoint: 視点プレイヤーID (0-3)
        
        Returns:
            相対席順 (0=自分, 1=下家, 2=対面, 3=上家)
        """
        return (abs_player - viewpoint) % NUM_PLAYERS
    
    def _rel_to_abs(self, rel_player: int, viewpoint: int) -> int:
        """
        相対席順を絶対プレイヤーIDに変換
        
        Args:
            rel_player: 相対席順 (0-3)
            viewpoint: 視点プレイヤーID (0-3)
        
        Returns:
            絶対プレイヤーID (0-3)
        """
        return (viewpoint + rel_player) % NUM_PLAYERS
    
    def _get_rel_player_order(self, viewpoint: int) -> List[int]:
        """
        相対席順での絶対プレイヤーIDリストを取得
        
        Args:
            viewpoint: 視点プレイヤーID
        
        Returns:
            [自分, 下家, 対面, 上家] の絶対ID
        """
        return [(viewpoint + i) % NUM_PLAYERS for i in range(NUM_PLAYERS)]
    
    # =========================================================================
    # イベント処理
    # =========================================================================
    
    def init_round(self, round_data: Dict):
        """
        局を初期化
        
        Args:
            round_data: パーサーから受け取った局データ
        """
        self.reset_state()
        
        init_info = round_data.get("init", {})
        if not init_info:
            self._log_error("init_round: No init info")
            return
        
        self.round_index = round_data.get("round_index", 1)
        
        # seed解析: round_wind, round_num, honba, kyotaku, dice1, dice2, dora_indicator
        seed_str = init_info.get("seed", "0,0,0,0,0,0")
        try:
            seed_parts = [int(x) for x in seed_str.split(",")]
            if len(seed_parts) >= 6:
                seed_value = seed_parts[0]
                self.round_wind = seed_value // 4  # 0:東場, 1:南場
                self.round_num = seed_value % 4    # 0-3局目
                self.honba = seed_parts[1]
                self.kyotaku = seed_parts[2]
                dora_indicator = seed_parts[5]
                if is_valid_tile_id(dora_indicator):
                    self.dora_indicators = [dora_indicator]
                    self._add_event(EventType.DORA, player=-1, tile=dora_indicator)
        except (ValueError, IndexError) as e:
            self._log_warning(f"seed解析エラー: {e}")
        
        # 親
        self.dealer = int(init_info.get("oya", 0))
        if not (0 <= self.dealer < NUM_PLAYERS):
            self._log_warning(f"Invalid dealer: {self.dealer}")
            self.dealer = 0
        self.current_player = self.dealer
        
        # 点数
        try:
            ten_str = init_info.get("ten", "250,250,250,250")
            scores = [int(float(x)) * 100 for x in ten_str.split(",")]
            if len(scores) == NUM_PLAYERS:
                self.initial_scores = scores
                self.current_scores = list(scores)
        except (ValueError, TypeError) as e:
            self._log_warning(f"点数解析エラー: {e}")
        
        # 配牌
        for p in range(NUM_PLAYERS):
            hand_str = init_info.get(f"hai{p}", "")
            if hand_str:
                try:
                    tile_ids = [int(x) for x in hand_str.split(",") if x.strip()]
                    valid_tiles = [t for t in tile_ids if is_valid_tile_id(t)]
                    if len(valid_tiles) != len(tile_ids):
                        self._log_warning(f"P{p} 配牌に無効な牌ID")
                    self.player_hands[p] = valid_tiles
                    self._sort_hand(p)
                except ValueError as e:
                    self._log_warning(f"P{p} 配牌解析エラー: {e}")
        
        # 山牌計算
        total_dealt = sum(len(h) for h in self.player_hands)
        self.wall_tile_count = 136 - 14 - total_dealt  # 王牌14枚を除く
        
        self._add_event(EventType.INIT, player=self.dealer, data={
            "round_wind": self.round_wind,
            "round_num": self.round_num,
            "honba": self.honba
        })
        
        self._log_debug(f"init_round: 局{self.round_index}, 場風{self.round_wind}, 親P{self.dealer}")
    
    def process_tsumo(self, player_id: int, tile_id: int) -> bool:
        """
        ツモを処理
        
        Args:
            player_id: プレイヤーID (0-3)
            tile_id: ツモった牌ID
        
        Returns:
            処理成功した場合True
        """
        if not (0 <= player_id < NUM_PLAYERS):
            self._log_error(f"process_tsumo: Invalid player_id {player_id}")
            return False
        if not is_valid_tile_id(tile_id):
            self._log_error(f"process_tsumo: Invalid tile_id {tile_id}")
            return False
        
        self.current_player = player_id
        
        # 巡目更新
        if not self.is_rinshan:
            if self.junme == 0.0 and player_id == self.dealer:
                self.junme = 0.1  # 親の第一ツモ
            elif player_id == 0 and self.junme >= 0.1:
                self.junme = int(self.junme) + 1.0
        
        # 嶺上フラグ処理
        is_rinshan_draw = self.is_rinshan
        if is_rinshan_draw:
            self.is_rinshan = False
        else:
            if self.wall_tile_count > 0:
                self.wall_tile_count -= 1
        
        # 手牌に追加
        self.player_hands[player_id].append(tile_id)
        self._sort_hand(player_id)
        
        self.last_tsumo_tile_id = tile_id
        
        self._add_event(EventType.TSUMO, player=player_id, tile=tile_id, data={
            "rinshan": is_rinshan_draw
        })
        
        self.can_ron = False
        self._event_count += 1
        
        self._log_debug(f"process_tsumo: P{player_id} ツモ {tile_id_to_string(tile_id)}, 手牌{len(self.player_hands[player_id])}枚")
        return True
    
    def process_discard(self, player_id: int, tile_id: int, tsumogiri: bool) -> bool:
        """
        打牌を処理
        
        Args:
            player_id: プレイヤーID
            tile_id: 捨てる牌ID
            tsumogiri: ツモ切りかどうか
        
        Returns:
            処理成功した場合True
        """
        if not (0 <= player_id < NUM_PLAYERS):
            self._log_error(f"process_discard: Invalid player_id {player_id}")
            return False
        if not is_valid_tile_id(tile_id):
            self._log_error(f"process_discard: Invalid tile_id {tile_id}")
            return False
        
        # リーチ宣言後の打牌処理
        reach_declared = self.player_reach_status[player_id] == 1
        
        # 手牌から削除
        hand = self.player_hands[player_id]
        if tile_id in hand:
            hand.remove(tile_id)
            self._sort_hand(player_id)
        else:
            # 赤牌の同種牌で代替を試みる
            tile_kind = tile_id_to_kind(tile_id)
            same_kind_tiles = [t for t in hand if tile_id_to_kind(t) == tile_kind]
            if same_kind_tiles:
                # 最初に見つかった同種牌を削除
                hand.remove(same_kind_tiles[0])
                self._sort_hand(player_id)
                self._log_warning(f"P{player_id} 打牌 {tile_id_to_string(tile_id)} を同種牌で代替")
            else:
                self._log_error(f"P{player_id} 打牌 {tile_id_to_string(tile_id)} が手牌にない")
                self._log_debug(f"  手牌: {hand_to_string(hand)}")
                return False
        
        # 河に追加
        self.player_discards[player_id].append((tile_id, tsumogiri))
        
        # 直前打牌情報を更新
        self.last_discard_player = player_id
        self.last_discard_tile_id = tile_id
        self.last_discard_tsumogiri = tsumogiri
        
        self._add_event(EventType.DISCARD, player=player_id, tile=tile_id, data={
            "tsumogiri": tsumogiri
        })
        
        self.can_ron = True
        self._event_count += 1
        
        # リーチ確定処理
        if reach_declared:
            self.player_reach_status[player_id] = 2
            self.player_reach_discard_idx[player_id] = len(self.player_discards[player_id]) - 1
            self.player_reach_junme[player_id] = self.junme
            
            if self.current_scores[player_id] >= 1000:
                self.kyotaku += 1
                self.current_scores[player_id] -= 1000
            
            self._add_event(EventType.REACH, player=player_id, data={
                "step": 2,
                "junme": int(self.junme)
            })
        
        self._log_debug(f"process_discard: P{player_id} 打 {tile_id_to_string(tile_id)}, 手牌{len(hand)}枚")
        return True
    
    def process_naki(self, naki_player_id: int, meld_code: int) -> bool:
        """
        鳴きを処理
        
        Args:
            naki_player_id: 鳴いたプレイヤーID
            meld_code: 鳴きコード（m属性の値）
        
        Returns:
            処理成功した場合True
        """
        if not (0 <= naki_player_id < NUM_PLAYERS):
            self._log_error(f"process_naki: Invalid naki_player_id {naki_player_id}")
            return False
        
        naki_info = decode_naki(meld_code)
        naki_type = naki_info.naki_type
        
        if naki_type == NakiType.UNKNOWN:
            self._log_warning(f"decode_naki failed: m={meld_code}")
            return False
        
        self._log_debug(f"process_naki: P{naki_player_id} {naki_type.value}, m={meld_code}")
        
        called_tile_id = -1
        from_who_abs = -1
        tiles_to_remove = []
        actual_meld_tiles = []
        
        # チー・ポン・大明槓
        if naki_type in {NakiType.CHI, NakiType.PON, NakiType.DAIMINKAN}:
            called_tile_id = self.last_discard_tile_id
            from_who_abs = self.last_discard_player
            
            if from_who_abs == -1 or called_tile_id == -1:
                self._log_error(f"鳴き: 直前の打牌情報がない")
                return False
            if from_who_abs == naki_player_id:
                self._log_error(f"鳴き: 自分の打牌を鳴こうとしている")
                return False
            
            called_kind = tile_id_to_kind(called_tile_id)
            hand = self.player_hands[naki_player_id]
            
            if naki_type == NakiType.CHI:
                # チーの処理
                tiles_to_remove = self._find_chi_tiles(hand, called_kind, naki_info)
                if not tiles_to_remove:
                    self._log_error(f"チー: 必要な牌が手牌にない")
                    return False
                actual_meld_tiles = sorted([called_tile_id] + tiles_to_remove)
            
            elif naki_type in {NakiType.PON, NakiType.DAIMINKAN}:
                needed_count = 2 if naki_type == NakiType.PON else 3
                matching = [t for t in hand if tile_id_to_kind(t) == called_kind]
                
                if len(matching) < needed_count:
                    self._log_error(f"{naki_type.value}: 必要な牌が足りない (need {needed_count}, have {len(matching)})")
                    return False
                
                tiles_to_remove = matching[:needed_count]
                actual_meld_tiles = sorted([called_tile_id] + tiles_to_remove)
                
                if naki_type == NakiType.DAIMINKAN:
                    self.is_rinshan = True
        
        # 加槓
        elif naki_type == NakiType.KAKAN:
            # 追加する牌を特定
            kakan_kind = tile_id_to_kind(naki_info.consumed[0]) if naki_info.consumed else -1
            if kakan_kind == -1:
                t = meld_code >> 9
                t //= 3
                kakan_kind = t if 0 <= t <= 33 else -1
            
            if kakan_kind == -1:
                self._log_error(f"加槓: 牌種を特定できない")
                return False
            
            hand = self.player_hands[naki_player_id]
            matching = [t for t in hand if tile_id_to_kind(t) == kakan_kind]
            
            if not matching:
                self._log_error(f"加槓: 追加牌が手牌にない")
                return False
            
            added_tile = matching[0]
            tiles_to_remove = [added_tile]
            
            # 既存のポンを更新
            updated = False
            for meld in self.player_melds[naki_player_id]:
                if meld["type"] == "ポン" and tile_id_to_kind(meld["tiles"][0]) == kakan_kind:
                    meld["type"] = "加槓"
                    meld["tiles"] = sorted(meld["tiles"] + [added_tile])
                    meld["jun"] = self.junme
                    actual_meld_tiles = meld["tiles"]
                    updated = True
                    break
            
            if not updated:
                self._log_error(f"加槓: 対応するポンが見つからない")
                return False
            
            from_who_abs = naki_player_id
            self.is_rinshan = True
        
        # 暗槓
        elif naki_type == NakiType.ANKAN:
            tile_id_raw = meld_code >> 8
            ankan_kind = tile_id_raw // 4
            
            if not (0 <= ankan_kind <= 33):
                self._log_error(f"暗槓: 無効な牌種 {ankan_kind}")
                return False
            
            hand = self.player_hands[naki_player_id]
            matching = [t for t in hand if tile_id_to_kind(t) == ankan_kind]
            
            if len(matching) < 4:
                self._log_error(f"暗槓: 4枚揃っていない (have {len(matching)})")
                return False
            
            tiles_to_remove = matching[:4]
            actual_meld_tiles = sorted(tiles_to_remove)
            from_who_abs = naki_player_id
            self.is_rinshan = True
        
        # 手牌から牌を削除
        hand = self.player_hands[naki_player_id]
        for tile in tiles_to_remove:
            if tile in hand:
                hand.remove(tile)
            else:
                self._log_warning(f"鳴き: 削除対象の牌 {tile_id_to_string(tile)} が手牌にない")
        self._sort_hand(naki_player_id)
        
        # 副露情報を追加（加槓以外）
        if naki_type != NakiType.KAKAN:
            new_meld = {
                "type": naki_type.value,
                "tiles": actual_meld_tiles,
                "from_who": from_who_abs,
                "called_tile": called_tile_id,
                "m": meld_code,
                "jun": self.junme
            }
            self.player_melds[naki_player_id].append(new_meld)
        
        # 状態更新
        self.current_player = naki_player_id
        self.naki_occurred_in_round = True
        self.can_ron = False
        self.last_discard_player = -1
        self.last_discard_tile_id = -1
        
        self._add_event(EventType.NAKI, player=naki_player_id, 
                       tile=called_tile_id if called_tile_id != -1 else actual_meld_tiles[0],
                       data={"naki_type": NAKI_TYPES.get(naki_type.value, -1), "from_who": from_who_abs})
        
        self._event_count += 1
        
        self._log_debug(f"process_naki: 完了, 手牌{len(hand)}枚")
        return True
    
    def _find_chi_tiles(self, hand: List[int], called_kind: int, naki_info: NakiInfo) -> List[int]:
        """チーで消費する牌を特定"""
        # 数牌でない場合はチー不可
        if called_kind >= 27:
            return []
        
        suit = called_kind // 9
        num = called_kind % 9  # 0-8
        
        # 可能な順子パターン
        possible_seqs = []
        if num >= 2:  # X-2, X-1, X
            possible_seqs.append([called_kind - 2, called_kind - 1])
        if num >= 1 and num <= 7:  # X-1, X, X+1
            possible_seqs.append([called_kind - 1, called_kind + 1])
        if num <= 6:  # X, X+1, X+2
            possible_seqs.append([called_kind + 1, called_kind + 2])
        
        # 手牌から必要な牌を探す
        hand_by_kind = defaultdict(list)
        for t in hand:
            hand_by_kind[tile_id_to_kind(t)].append(t)
        
        for needed_kinds in possible_seqs:
            if all(k in hand_by_kind and hand_by_kind[k] for k in needed_kinds):
                return [hand_by_kind[k][0] for k in needed_kinds]
        
        return []
    
    def process_reach(self, player_id: int, step: int) -> bool:
        """
        リーチを処理
        
        Args:
            player_id: プレイヤーID
            step: リーチステップ (1: 宣言, 2: 確定)
        """
        if not (0 <= player_id < NUM_PLAYERS):
            return False
        
        if step == 1:
            if self.player_reach_status[player_id] != 0:
                return False
            if self.current_scores[player_id] < 1000:
                return False
            
            self.player_reach_status[player_id] = 1
            self._add_event(EventType.REACH, player=player_id, data={"step": 1})
        
        return True
    
    def process_dora(self, tile_id: int) -> bool:
        """新ドラを処理"""
        if not is_valid_tile_id(tile_id):
            return False
        
        self.dora_indicators.append(tile_id)
        self._add_event(EventType.DORA, player=-1, tile=tile_id)
        return True
    
    def process_agari(self, attrib: Dict):
        """和了を処理"""
        try:
            winner = int(attrib.get("who", -1))
            if 0 <= winner < NUM_PLAYERS:
                # 点数更新
                sc_str = attrib.get("sc")
                if sc_str:
                    sc_values = [int(float(s)) for s in sc_str.split(",")]
                    if len(sc_values) == 8:
                        self.current_scores = [v * 100 for v in sc_values[0::2]]
                
                machi_tile = int(attrib.get("machi", -1))
                self._add_event(EventType.AGARI, player=winner, tile=machi_tile, data=dict(attrib))
        except (ValueError, TypeError) as e:
            self._log_warning(f"process_agari error: {e}")
    
    def process_ryuukyoku(self, attrib: Dict):
        """流局を処理"""
        try:
            sc_str = attrib.get("sc", attrib.get("owari"))
            if sc_str:
                sc_values = [int(float(s)) for s in sc_str.split(",")]
                if len(sc_values) == 8:
                    self.current_scores = [v * 100 for v in sc_values[0::2]]
            
            self._add_event(EventType.RYUUKYOKU, player=-1, data=dict(attrib))
        except (ValueError, TypeError) as e:
            self._log_warning(f"process_ryuukyoku error: {e}")
    
    # =========================================================================
    # 状態検証
    # =========================================================================
    
    def validate_state(self, expected_hand_count: Optional[int] = None) -> ValidationResult:
        """
        現在の状態を検証
        
        Args:
            expected_hand_count: 期待する手牌枚数
        
        Returns:
            ValidationResult
        """
        result = ValidationResult()
        
        for p in range(NUM_PLAYERS):
            hand = self.player_hands[p]
            
            # 牌IDの有効性
            for tile in hand:
                if not is_valid_tile_id(tile):
                    result.add_error(f"P{p}: 無効な牌ID {tile} in hand")
            
            # 同一牌の枚数チェック
            kind_counts = count_tiles_by_kind(hand)
            for kind, count in kind_counts.items():
                if count > 4:
                    result.add_error(f"P{p}: 牌種{kind}が{count}枚（4枚超）")
        
        # 指定された枚数チェック
        if expected_hand_count is not None:
            hand_count = len(self.player_hands[self.current_player])
            if hand_count != expected_hand_count:
                result.add_error(f"P{self.current_player}: 手牌{hand_count}枚 (期待値{expected_hand_count})")
        
        return result
    
    def validate_discard_legal(self, player_id: int, tile_id: int) -> Tuple[bool, str]:
        """
        打牌が合法かチェック
        
        Args:
            player_id: プレイヤーID
            tile_id: 打牌候補
        
        Returns:
            (is_legal, reason)
        """
        if not (0 <= player_id < NUM_PLAYERS):
            return False, "Invalid player_id"
        
        hand = self.player_hands[player_id]
        
        # 牌IDが手牌にあるか
        if tile_id in hand:
            return True, ""
        
        # 同種牌があるか（赤と通常の違い）
        tile_kind = tile_id_to_kind(tile_id)
        if any(tile_id_to_kind(t) == tile_kind for t in hand):
            return True, "同種牌で代替可能"
        
        return False, f"{tile_id_to_string(tile_id)} は手牌にない"
    
    def validate_label_in_hand(self, player_id: int, label_class37: int) -> Tuple[bool, str]:
        """
        ラベル（37クラスID）が手牌に存在するか検証
        
        Args:
            player_id: プレイヤーID
            label_class37: ラベルの37クラスID
        
        Returns:
            (is_valid, reason)
        """
        if not (0 <= player_id < NUM_PLAYERS):
            return False, "Invalid player_id"
        
        hand = self.player_hands[player_id]
        
        # 手牌の37クラスを取得
        hand_classes = set(tile_id_to_class37(t) for t in hand)
        
        if label_class37 in hand_classes:
            return True, ""
        
        return False, f"class {label_class37} not in hand"
    
    # =========================================================================
    # ヘルパーメソッド
    # =========================================================================
    
    def _sort_hand(self, player_id: int):
        """手牌をソート"""
        if 0 <= player_id < NUM_PLAYERS:
            self.player_hands[player_id].sort(key=lambda t: (tile_id_to_kind(t), t))
    
    def _add_event(self, event_type: EventType, player: int, tile: int = -1, data: Dict = None):
        """イベント履歴に追加"""
        if data is None:
            data = {}
        
        event_info = {
            "type": int(event_type),
            "player": player,
            "tile_kind": tile_id_to_kind(tile) if tile >= 0 else -1,
            "junme": int(self.junme),
            "data": data
        }
        self.event_history.append(event_info)
    
    def get_hand_count(self, player_id: int) -> int:
        """手牌枚数を取得"""
        if 0 <= player_id < NUM_PLAYERS:
            return len(self.player_hands[player_id])
        return 0
    
    def get_current_dora_kinds(self) -> List[int]:
        """現在のドラ牌種リストを取得"""
        dora_kinds = []
        for ind_id in self.dora_indicators:
            dora_kind = dora_indicator_to_dora(ind_id)
            if dora_kind != -1:
                dora_kinds.append(dora_kind)
        return dora_kinds
    
    # =========================================================================
    # 特徴量抽出（観測マスキング対応・相対席順）
    # =========================================================================
    
    def get_observable_features(
        self,
        viewpoint: int,
        river_len: int = MAX_RIVER_LENGTH,
        dora_len: int = MAX_DORA_INDICATORS
    ) -> Dict[str, np.ndarray]:
        """
        視点プレイヤーが観測可能な特徴量のみを抽出
        
        【重要：観測マスキング】
        この関数は視点プレイヤーが実際に見える情報だけを返す。
        他家の手牌やツモ牌、山牌、裏ドラ、未来イベントは含まない。
        
        Args:
            viewpoint: 視点プレイヤーID (0-3)
            river_len: 河の最大長
            dora_len: ドラ表示牌の最大数
        
        Returns:
            特徴量の辞書：
            - X_hand: 手牌 (37,) int8
            - X_river: 河 (4, river_len) int16, 相対席順
            - X_dora: ドラ表示 (dora_len,) int16
            - X_riichi: リーチフラグ (4,) uint8, 相対席順
            - X_scores: 点数 (4,) int32, 相対席順
            - X_meta: メタ情報 (8,) float32
            - mask: 合法手マスク (37,) uint8
        """
        if not (0 <= viewpoint < NUM_PLAYERS):
            raise ValueError(f"Invalid viewpoint: {viewpoint}")
        
        # 相対席順を取得
        rel_order = self._get_rel_player_order(viewpoint)
        
        # === 自分の手牌（公開情報：自分だけ見える） ===
        hand = self.player_hands[viewpoint]
        X_hand = hand_to_37_array(hand)
        
        # === 河（公開情報：4人分全て見える） ===
        X_river = np.full((NUM_PLAYERS, river_len), PAD_CLASS_ID, dtype=np.int16)
        for rel_idx, abs_player in enumerate(rel_order):
            discards = self.player_discards[abs_player]
            for i, (tile_id, _) in enumerate(discards[:river_len]):
                X_river[rel_idx, i] = tile_id_to_class37(tile_id)
        
        # === ドラ表示牌（公開情報：表ドラのみ） ===
        X_dora = np.full(dora_len, PAD_CLASS_ID, dtype=np.int16)
        for i, dora_id in enumerate(self.dora_indicators[:dora_len]):
            X_dora[i] = tile_id_to_class37(dora_id)
        
        # === リーチフラグ（公開情報：誰がリーチしたか） ===
        X_riichi = np.zeros(NUM_PLAYERS, dtype=np.uint8)
        for rel_idx, abs_player in enumerate(rel_order):
            X_riichi[rel_idx] = 1 if self.player_reach_status[abs_player] == 2 else 0
        
        # === 点数（公開情報） ===
        X_scores = np.zeros(NUM_PLAYERS, dtype=np.int32)
        for rel_idx, abs_player in enumerate(rel_order):
            X_scores[rel_idx] = self.current_scores[abs_player]
        
        # === メタ情報 ===
        # 自風の計算：親からの相対位置
        self_wind = (viewpoint - self.dealer) % NUM_PLAYERS  # 0=東,1=南,2=西,3=北
        # 親の相対位置
        dealer_rel = self._abs_to_rel(self.dealer, viewpoint)
        
        X_meta = np.array([
            self.round_wind,     # 場風 (0=東, 1=南, 2=西)
            self_wind,           # 自風 (0=東, 1=南, 2=西, 3=北)
            self.round_num,      # 局番号 (0-3)
            self.honba,          # 本場
            self.kyotaku,        # 供託
            dealer_rel,          # 親の相対位置 (0=自分, 1=下家, 2=対面, 3=上家)
            self.junme,          # 巡目
            len(self.dora_indicators),  # ドラ表示牌数
        ], dtype=np.float32)
        
        # === 合法手マスク ===
        mask = create_legal_mask_37(hand)
        
        return {
            "X_hand": X_hand,
            "X_river": X_river,
            "X_dora": X_dora,
            "X_riichi": X_riichi,
            "X_scores": X_scores,
            "X_meta": X_meta,
            "mask": mask,
        }
    
    def get_observable_melds(self, viewpoint: int) -> List[List[Dict]]:
        """
        視点プレイヤーから見える副露情報を取得（公開情報）
        
        Args:
            viewpoint: 視点プレイヤーID
        
        Returns:
            相対席順での副露リスト [自分の副露, 下家の副露, 対面の副露, 上家の副露]
        """
        rel_order = self._get_rel_player_order(viewpoint)
        
        result = []
        for abs_player in rel_order:
            melds = []
            for meld in self.player_melds[abs_player]:
                # 鳴き元も相対席順に変換
                from_who_abs = meld.get("from_who", -1)
                from_who_rel = self._abs_to_rel(from_who_abs, viewpoint) if from_who_abs >= 0 else -1
                
                observable_meld = {
                    "type": meld["type"],
                    "tiles": meld["tiles"],
                    "from_who_rel": from_who_rel,
                    "jun": meld.get("jun", -1),
                }
                melds.append(observable_meld)
            result.append(melds)
        
        return result
    
    # =========================================================================
    # デバッグ・統計
    # =========================================================================
    
    def get_debug_info(self) -> Dict:
        """デバッグ情報を取得"""
        return {
            "round_index": self.round_index,
            "junme": self.junme,
            "current_player": self.current_player,
            "hands": [len(h) for h in self.player_hands],
            "discards": [len(d) for d in self.player_discards],
            "melds": [len(m) for m in self.player_melds],
            "reach": self.player_reach_status,
            "wall": self.wall_tile_count,
            "event_count": self._event_count,
            "naki_occurred": self.naki_occurred_in_round,
            "errors": self._errors,
            "warnings": self._warnings
        }
    
    def print_state(self, player_id: Optional[int] = None):
        """状態を表示"""
        print(f"=== GameState (局{self.round_index}, 巡目{self.junme:.1f}) ===")
        print(f"場風: {['東', '南', '西'][self.round_wind]}, 本場: {self.honba}, 供託: {self.kyotaku}")
        print(f"親: P{self.dealer}, 現在手番: P{self.current_player}")
        print(f"ドラ表示: {[tile_id_to_string(t) for t in self.dora_indicators]}")
        
        players_to_show = [player_id] if player_id is not None else range(NUM_PLAYERS)
        for p in players_to_show:
            reach_mark = "🀄" if self.player_reach_status[p] == 2 else ""
            print(f"P{p}{reach_mark}: 手牌{len(self.player_hands[p])}枚 {hand_to_string(self.player_hands[p])}")
            if self.player_melds[p]:
                melds_str = ", ".join(f"{m['type']}[{' '.join(tile_id_to_string(t) for t in m['tiles'])}]" 
                                     for m in self.player_melds[p])
                print(f"    副露: {melds_str}")


# =============================================================================
# テスト
# =============================================================================

def run_self_tests() -> bool:
    """自己検査を実行"""
    print("[GameState] 自己検査開始...")
    
    gs = GameState(debug=False)
    
    # 初期化テスト
    gs.reset_state()
    assert len(gs.player_hands) == 4
    assert all(len(h) == 0 for h in gs.player_hands)
    
    # ツモ処理テスト
    gs.player_hands[0] = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80]
    gs.dealer = 0
    gs.current_player = 0
    assert gs.process_tsumo(0, 84)
    assert len(gs.player_hands[0]) == 14
    
    # 打牌処理テスト
    assert gs.process_discard(0, 84, True)
    assert len(gs.player_hands[0]) == 13
    
    # 検証テスト
    result = gs.validate_state()
    assert result.is_valid, f"Validation failed: {result}"
    
    # 相対席順テスト
    assert gs._abs_to_rel(0, 0) == 0, "自分→自分"
    assert gs._abs_to_rel(1, 0) == 1, "下家"
    assert gs._abs_to_rel(2, 0) == 2, "対面"
    assert gs._abs_to_rel(3, 0) == 3, "上家"
    assert gs._abs_to_rel(0, 1) == 3, "P0はP1から見て上家"
    assert gs._abs_to_rel(2, 1) == 1, "P2はP1から見て下家"
    
    # 観測可能特徴量テスト
    gs.player_hands[0] = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80]  # 13枚
    gs.process_tsumo(0, 84)  # 14枚
    
    features = gs.get_observable_features(0)
    assert features["X_hand"].shape == (37,), f"手牌形状: {features['X_hand'].shape}"
    assert features["X_river"].shape == (4, MAX_RIVER_LENGTH), f"河形状: {features['X_river'].shape}"
    assert features["X_dora"].shape == (MAX_DORA_INDICATORS,), f"ドラ形状: {features['X_dora'].shape}"
    assert features["X_riichi"].shape == (4,), f"リーチ形状: {features['X_riichi'].shape}"
    assert features["X_scores"].shape == (4,), f"点数形状: {features['X_scores'].shape}"
    assert features["X_meta"].shape == (8,), f"メタ形状: {features['X_meta'].shape}"
    assert features["mask"].shape == (37,), f"マスク形状: {features['mask'].shape}"
    
    # 合法手マスクテスト
    mask = features["mask"]
    assert mask.sum() > 0, "合法手が1つ以上あるはず"
    
    # ラベル検証テスト
    is_valid, _ = gs.validate_label_in_hand(0, 0)  # 1m
    assert is_valid, "1mは手牌にあるはず"
    
    print("[GameState] 全テスト通過（観測マスキング・相対席順対応版）")
    return True


if __name__ == "__main__":
    run_self_tests()
