# tests/test_tile_utils.py
"""
tile_utils モジュールのテスト（37クラス体系対応版）
"""

import pytest
import sys
from pathlib import Path

# パス設定
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from utils.tile_utils import (
    # 定数
    AKA_MAN_ID, AKA_PIN_ID, AKA_SOU_ID,
    NUM_TILE_TYPES, NUM_CLASSES_37,
    CLASS_AKA_MAN, CLASS_AKA_PIN, CLASS_AKA_SOU,
    KIND_5M, KIND_5P, KIND_5S,
    # 関数
    is_valid_tile_id, is_valid_tile_kind, is_valid_class_id,
    is_aka_dora,
    tile_id_to_kind, tile_id_to_class37,
    class37_to_kind, class37_to_tile_id,
    tile_kind_to_id,
    tile_id_to_string, class37_to_string, tile_kind_to_string,
    hand_to_37_array, create_legal_mask_37,
    validate_hand, dora_indicator_to_dora,
)
import numpy as np


class TestConstants:
    """定数のテスト"""
    
    def test_aka_dora_ids(self):
        """赤ドラIDの確認"""
        assert AKA_MAN_ID == 16
        assert AKA_PIN_ID == 52
        assert AKA_SOU_ID == 88
    
    def test_num_classes(self):
        """クラス数の確認"""
        assert NUM_TILE_TYPES == 34
        assert NUM_CLASSES_37 == 37
    
    def test_class_ids(self):
        """赤牌クラスIDの確認"""
        assert CLASS_AKA_MAN == 34
        assert CLASS_AKA_PIN == 35
        assert CLASS_AKA_SOU == 36


class TestValidation:
    """検証関数のテスト"""
    
    def test_is_valid_tile_id(self):
        """牌ID検証"""
        assert is_valid_tile_id(0) == True
        assert is_valid_tile_id(135) == True
        assert is_valid_tile_id(-1) == False
        assert is_valid_tile_id(136) == False
        assert is_valid_tile_id("0") == False
    
    def test_is_valid_tile_kind(self):
        """牌種検証"""
        assert is_valid_tile_kind(0) == True
        assert is_valid_tile_kind(33) == True
        assert is_valid_tile_kind(-1) == False
        assert is_valid_tile_kind(34) == False
    
    def test_is_valid_class_id(self):
        """37クラスID検証"""
        assert is_valid_class_id(0) == True
        assert is_valid_class_id(36) == True
        assert is_valid_class_id(-1) == False
        assert is_valid_class_id(37) == False


class TestAkaDora:
    """赤ドラ判定のテスト"""
    
    def test_is_aka_dora_positive(self):
        """赤ドラの正判定"""
        assert is_aka_dora(AKA_MAN_ID) == True
        assert is_aka_dora(AKA_PIN_ID) == True
        assert is_aka_dora(AKA_SOU_ID) == True
    
    def test_is_aka_dora_negative(self):
        """通常牌の負判定"""
        assert is_aka_dora(0) == False
        assert is_aka_dora(17) == False  # 通常5m
        assert is_aka_dora(53) == False  # 通常5p
        assert is_aka_dora(89) == False  # 通常5s


class TestTileIdConversion:
    """牌ID変換のテスト"""
    
    def test_tile_id_to_kind_suuhai(self):
        """数牌の変換"""
        # 萬子
        assert tile_id_to_kind(0) == 0   # 1m
        assert tile_id_to_kind(4) == 1   # 2m
        assert tile_id_to_kind(16) == 4  # 赤5m -> 5m
        assert tile_id_to_kind(17) == 4  # 通常5m
        assert tile_id_to_kind(32) == 8  # 9m
        
        # 筒子
        assert tile_id_to_kind(36) == 9   # 1p
        assert tile_id_to_kind(52) == 13  # 赤5p -> 5p
        assert tile_id_to_kind(68) == 17  # 9p
        
        # 索子
        assert tile_id_to_kind(72) == 18  # 1s
        assert tile_id_to_kind(88) == 22  # 赤5s -> 5s
        assert tile_id_to_kind(104) == 26  # 9s
    
    def test_tile_id_to_kind_jihai(self):
        """字牌の変換"""
        assert tile_id_to_kind(108) == 27  # 東
        assert tile_id_to_kind(112) == 28  # 南
        assert tile_id_to_kind(116) == 29  # 西
        assert tile_id_to_kind(120) == 30  # 北
        assert tile_id_to_kind(124) == 31  # 白
        assert tile_id_to_kind(128) == 32  # 發
        assert tile_id_to_kind(132) == 33  # 中
    
    def test_tile_id_to_kind_invalid(self):
        """無効IDの変換"""
        assert tile_id_to_kind(-1) == -1
        assert tile_id_to_kind(136) == -1


class TestClass37Conversion:
    """37クラス変換のテスト"""
    
    def test_tile_id_to_class37_normal(self):
        """通常牌の37クラス変換"""
        assert tile_id_to_class37(0) == 0    # 1m -> class 0
        assert tile_id_to_class37(17) == 4   # 通常5m -> class 4
        assert tile_id_to_class37(108) == 27  # 東 -> class 27
    
    def test_tile_id_to_class37_aka(self):
        """赤ドラの37クラス変換"""
        assert tile_id_to_class37(AKA_MAN_ID) == 34  # 赤5m -> class 34
        assert tile_id_to_class37(AKA_PIN_ID) == 35  # 赤5p -> class 35
        assert tile_id_to_class37(AKA_SOU_ID) == 36  # 赤5s -> class 36
    
    def test_class37_to_kind(self):
        """37クラス→kindの変換"""
        assert class37_to_kind(0) == 0
        assert class37_to_kind(4) == 4
        assert class37_to_kind(34) == KIND_5M  # 赤5mクラス -> 5mのkind
        assert class37_to_kind(35) == KIND_5P
        assert class37_to_kind(36) == KIND_5S
    
    def test_class37_to_tile_id(self):
        """37クラス→牌IDの変換"""
        assert class37_to_tile_id(0) == 0
        assert class37_to_tile_id(34) == AKA_MAN_ID
        assert class37_to_tile_id(35) == AKA_PIN_ID
        assert class37_to_tile_id(36) == AKA_SOU_ID


class TestStringConversion:
    """文字列変換のテスト"""
    
    def test_tile_id_to_string(self):
        """牌ID→文字列"""
        assert tile_id_to_string(0) == "1m"
        assert tile_id_to_string(AKA_MAN_ID) == "0m"
        assert tile_id_to_string(17) == "5m"
        assert tile_id_to_string(108) == "東"
        assert tile_id_to_string(-1) == "?"
    
    def test_class37_to_string(self):
        """37クラスID→文字列"""
        assert class37_to_string(0) == "1m"
        assert class37_to_string(4) == "5m"
        assert class37_to_string(34) == "0m"
        assert class37_to_string(35) == "0p"
        assert class37_to_string(36) == "0s"
        assert class37_to_string(27) == "東"


class TestHandArray:
    """手牌配列変換のテスト"""
    
    def test_hand_to_37_array(self):
        """手牌→37次元配列"""
        # 1m, 2m, 3m, 4m, 赤5m, 通常5m
        hand = [0, 4, 8, 12, AKA_MAN_ID, 17]
        arr = hand_to_37_array(hand)
        
        assert arr.shape == (37,)
        assert arr[0] == 1   # 1m
        assert arr[1] == 1   # 2m
        assert arr[2] == 1   # 3m
        assert arr[3] == 1   # 4m
        assert arr[4] == 1   # 通常5m
        assert arr[34] == 1  # 赤5m
    
    def test_hand_to_37_array_empty(self):
        """空手牌"""
        arr = hand_to_37_array([])
        assert arr.shape == (37,)
        assert arr.sum() == 0


class TestLegalMask:
    """合法手マスクのテスト"""
    
    def test_create_legal_mask_37(self):
        """合法手マスク生成"""
        hand = [0, 4, AKA_MAN_ID, 108]  # 1m, 2m, 赤5m, 東
        mask = create_legal_mask_37(hand)
        
        assert mask.shape == (37,)
        assert mask[0] == 1   # 1m: 切れる
        assert mask[1] == 1   # 2m: 切れる
        assert mask[34] == 1  # 赤5m: 切れる
        assert mask[27] == 1  # 東: 切れる
        assert mask[4] == 0   # 通常5m: 手牌にない
        assert mask[5] == 0   # 6m: 手牌にない


class TestDoraCalculation:
    """ドラ計算のテスト"""
    
    def test_dora_indicator_to_dora(self):
        """ドラ表示→ドラ"""
        # 数牌: 次の牌
        assert dora_indicator_to_dora(0) == 1    # 1m表示 -> 2mドラ
        assert dora_indicator_to_dora(32) == 0   # 9m表示 -> 1mドラ
        
        # 風牌: 次の風
        assert dora_indicator_to_dora(108) == 28  # 東表示 -> 南ドラ
        assert dora_indicator_to_dora(120) == 27  # 北表示 -> 東ドラ
        
        # 三元牌: 次の三元牌
        assert dora_indicator_to_dora(132) == 31  # 中表示 -> 白ドラ


class TestHandValidation:
    """手牌検証のテスト"""
    
    def test_validate_hand_valid(self):
        """有効な手牌"""
        hand = [0, 4, 8, 12, 16, 36, 40, 44, 48, 52, 72, 76, 80]  # 13枚
        is_valid, errors = validate_hand(hand, expected_count=13)
        assert is_valid == True
        assert len(errors) == 0
    
    def test_validate_hand_wrong_count(self):
        """枚数不正"""
        hand = [0, 4, 8]  # 3枚
        is_valid, errors = validate_hand(hand, expected_count=13)
        assert is_valid == False
        assert len(errors) > 0
    
    def test_validate_hand_invalid_id(self):
        """無効ID"""
        hand = [0, 4, 200]  # 200は無効
        is_valid, errors = validate_hand(hand)
        assert is_valid == False


class TestSelfCheck:
    """tile_utilsの自己検査テスト"""
    
    def test_run_self_tests(self):
        """自己検査が通ること"""
        from utils.tile_utils import run_self_tests
        assert run_self_tests() == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
