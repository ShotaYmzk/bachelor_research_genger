# tests/test_game_state.py
"""
game_state モジュールのテスト（観測マスキング・相対席順対応版）
"""

import pytest
import sys
from pathlib import Path
import numpy as np

# パス設定
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))
sys.path.insert(0, str(Path(__file__).parent.parent / "ver_4.0.0"))

from ver_4_0_0.game_state import (
    GameState, NUM_PLAYERS,
    MAX_RIVER_LENGTH, MAX_DORA_INDICATORS,
    REL_SELF, REL_SHIMOCHA, REL_TOIMEN, REL_KAMICHA,
)
from utils.tile_utils import (
    AKA_MAN_ID, AKA_PIN_ID, AKA_SOU_ID,
    NUM_CLASSES_37,
    tile_id_to_string, hand_to_string,
)


class TestGameStateInit:
    """GameState初期化のテスト"""
    
    def test_reset_state(self):
        """状態リセット"""
        gs = GameState()
        gs.reset_state()
        
        assert len(gs.player_hands) == NUM_PLAYERS
        assert all(len(h) == 0 for h in gs.player_hands)
        assert len(gs.player_discards) == NUM_PLAYERS
        assert len(gs.player_melds) == NUM_PLAYERS
        assert gs.junme == 0.0
        assert gs.dealer == -1


class TestRelativeSeat:
    """相対席順変換のテスト"""
    
    def test_abs_to_rel(self):
        """絶対→相対変換"""
        gs = GameState()
        
        # P0視点
        assert gs._abs_to_rel(0, 0) == REL_SELF       # 自分
        assert gs._abs_to_rel(1, 0) == REL_SHIMOCHA   # 下家
        assert gs._abs_to_rel(2, 0) == REL_TOIMEN     # 対面
        assert gs._abs_to_rel(3, 0) == REL_KAMICHA    # 上家
        
        # P1視点
        assert gs._abs_to_rel(1, 1) == REL_SELF
        assert gs._abs_to_rel(2, 1) == REL_SHIMOCHA
        assert gs._abs_to_rel(3, 1) == REL_TOIMEN
        assert gs._abs_to_rel(0, 1) == REL_KAMICHA
        
        # P2視点
        assert gs._abs_to_rel(2, 2) == REL_SELF
        assert gs._abs_to_rel(3, 2) == REL_SHIMOCHA
        assert gs._abs_to_rel(0, 2) == REL_TOIMEN
        assert gs._abs_to_rel(1, 2) == REL_KAMICHA
    
    def test_rel_to_abs(self):
        """相対→絶対変換"""
        gs = GameState()
        
        # P0視点
        assert gs._rel_to_abs(REL_SELF, 0) == 0
        assert gs._rel_to_abs(REL_SHIMOCHA, 0) == 1
        assert gs._rel_to_abs(REL_TOIMEN, 0) == 2
        assert gs._rel_to_abs(REL_KAMICHA, 0) == 3
        
        # P2視点
        assert gs._rel_to_abs(REL_SELF, 2) == 2
        assert gs._rel_to_abs(REL_SHIMOCHA, 2) == 3
        assert gs._rel_to_abs(REL_TOIMEN, 2) == 0
        assert gs._rel_to_abs(REL_KAMICHA, 2) == 1
    
    def test_get_rel_player_order(self):
        """相対席順リスト取得"""
        gs = GameState()
        
        assert gs._get_rel_player_order(0) == [0, 1, 2, 3]
        assert gs._get_rel_player_order(1) == [1, 2, 3, 0]
        assert gs._get_rel_player_order(2) == [2, 3, 0, 1]
        assert gs._get_rel_player_order(3) == [3, 0, 1, 2]


class TestTsumoDiscard:
    """ツモ・打牌処理のテスト"""
    
    def test_process_tsumo(self):
        """ツモ処理"""
        gs = GameState()
        gs.reset_state()
        gs.dealer = 0
        gs.current_player = 0
        gs.player_hands[0] = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80]  # 13枚
        
        assert gs.process_tsumo(0, 84) == True
        assert len(gs.player_hands[0]) == 14
        assert 84 in gs.player_hands[0]
    
    def test_process_discard(self):
        """打牌処理"""
        gs = GameState()
        gs.reset_state()
        gs.dealer = 0
        gs.current_player = 0
        gs.player_hands[0] = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80, 84]  # 14枚
        
        assert gs.process_discard(0, 84, True) == True
        assert len(gs.player_hands[0]) == 13
        assert 84 not in gs.player_hands[0]
        assert len(gs.player_discards[0]) == 1
        assert gs.player_discards[0][0] == (84, True)
    
    def test_hand_count_after_tsumo_discard(self):
        """ツモ後14枚、打牌後13枚の検証"""
        gs = GameState()
        gs.reset_state()
        gs.dealer = 0
        gs.player_hands[0] = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80]
        
        # ツモ
        gs.process_tsumo(0, 84)
        assert gs.get_hand_count(0) == 14, "ツモ後は14枚"
        
        # 打牌
        gs.process_discard(0, 84, False)
        assert gs.get_hand_count(0) == 13, "打牌後は13枚"


class TestObservableFeatures:
    """観測可能特徴量のテスト"""
    
    def setup_method(self):
        """テストセットアップ"""
        self.gs = GameState()
        self.gs.reset_state()
        self.gs.dealer = 0
        self.gs.round_wind = 0  # 東場
        self.gs.round_num = 0   # 1局
        self.gs.honba = 0
        self.gs.kyotaku = 0
        self.gs.current_scores = [25000, 25000, 25000, 25000]
        self.gs.dora_indicators = [0]  # 1m表示
        
        # P0の手牌（14枚）
        self.gs.player_hands[0] = [0, 4, 8, 12, AKA_MAN_ID, 17, 36, 40, 44, 48, AKA_PIN_ID, 72, 76, 80]
    
    def test_get_observable_features_shapes(self):
        """特徴量の形状確認"""
        features = self.gs.get_observable_features(0)
        
        assert features["X_hand"].shape == (NUM_CLASSES_37,)
        assert features["X_river"].shape == (NUM_PLAYERS, MAX_RIVER_LENGTH)
        assert features["X_dora"].shape == (MAX_DORA_INDICATORS,)
        assert features["X_riichi"].shape == (NUM_PLAYERS,)
        assert features["X_scores"].shape == (NUM_PLAYERS,)
        assert features["X_meta"].shape == (8,)
        assert features["mask"].shape == (NUM_CLASSES_37,)
    
    def test_get_observable_features_hand(self):
        """手牌特徴量"""
        features = self.gs.get_observable_features(0)
        X_hand = features["X_hand"]
        
        # 手牌の合計は14枚
        assert X_hand.sum() == 14
        
        # 赤牌が正しくカウントされている
        assert X_hand[34] == 1  # 赤5m
        assert X_hand[35] == 1  # 赤5p
    
    def test_get_observable_features_mask(self):
        """合法手マスク"""
        features = self.gs.get_observable_features(0)
        mask = features["mask"]
        
        # マスクには手牌にある牌のみ1が立つ
        assert mask[0] == 1   # 1m
        assert mask[34] == 1  # 赤5m
        assert mask[35] == 1  # 赤5p
        assert mask[36] == 0  # 赤5s（手牌にない）
    
    def test_get_observable_features_meta(self):
        """メタ情報"""
        features = self.gs.get_observable_features(0)
        X_meta = features["X_meta"]
        
        assert X_meta[0] == 0  # 場風: 東
        assert X_meta[1] == 0  # 自風: 東（親）
        assert X_meta[2] == 0  # 局番号: 0
        assert X_meta[5] == 0  # 親の相対位置: 自分
    
    def test_observable_features_no_leak(self):
        """
        観測マスキング: 他家の手牌情報がリークしていないことを確認
        """
        # 他家に手牌をセット
        self.gs.player_hands[1] = [100, 101, 102]  # P1の手牌
        self.gs.player_hands[2] = [103, 104, 105]  # P2の手牌
        
        # P0視点で特徴量取得
        features = self.gs.get_observable_features(0)
        
        # 手牌特徴量には自分の情報のみ
        X_hand = features["X_hand"]
        assert X_hand.sum() == 14  # P0の14枚のみ


class TestValidation:
    """状態検証のテスト"""
    
    def test_validate_state(self):
        """状態検証"""
        gs = GameState()
        gs.reset_state()
        gs.current_player = 0
        gs.player_hands[0] = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80]
        
        result = gs.validate_state()
        assert result.is_valid == True
    
    def test_validate_label_in_hand(self):
        """ラベル検証"""
        gs = GameState()
        gs.reset_state()
        gs.player_hands[0] = [0, 4, AKA_MAN_ID]  # 1m, 2m, 赤5m
        
        # 手牌にある牌
        is_valid, _ = gs.validate_label_in_hand(0, 0)   # 1m
        assert is_valid == True
        
        is_valid, _ = gs.validate_label_in_hand(0, 34)  # 赤5m
        assert is_valid == True
        
        # 手牌にない牌
        is_valid, _ = gs.validate_label_in_hand(0, 5)   # 6m
        assert is_valid == False


class TestSelfCheck:
    """game_stateの自己検査テスト"""
    
    def test_run_self_tests(self):
        """自己検査が通ること"""
        from ver_4_0_0.game_state import run_self_tests
        assert run_self_tests() == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
