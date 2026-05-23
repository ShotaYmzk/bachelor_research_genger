# tests/test_dataset_generation.py
"""
データセット生成のテスト
"""

import pytest
import sys
import os
import tempfile
from pathlib import Path
import numpy as np

# パス設定
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))
sys.path.insert(0, str(Path(__file__).parent.parent / "ver_4.0.0"))
sys.path.insert(0, str(Path(__file__).parent.parent / "dataset"))

from dataset.hdf5_writer import (
    DatasetSchema, DiscardSample, HDF5StreamWriter, GameSplitter,
    verify_hdf5_file, read_hdf5_sample,
)
from utils.tile_utils import NUM_CLASSES_37


class TestDatasetSchema:
    """DatasetSchemaのテスト"""
    
    def test_default_schema(self):
        """デフォルトスキーマ"""
        schema = DatasetSchema()
        
        assert schema.river_len == 24
        assert schema.dora_len == 5
        assert schema.meta_dim == 8
        assert schema.num_classes == 37
        assert schema.num_players == 4
    
    def test_get_shapes(self):
        """形状取得"""
        schema = DatasetSchema()
        shapes = schema.get_shapes()
        
        assert shapes["X_hand"] == (37,)
        assert shapes["X_river"] == (4, 24)
        assert shapes["X_dora"] == (5,)
        assert shapes["X_riichi"] == (4,)
        assert shapes["X_scores"] == (4,)
        assert shapes["X_meta"] == (8,)
        assert shapes["y"] == ()
        assert shapes["mask"] == (37,)


class TestDiscardSample:
    """DiscardSampleのテスト"""
    
    def test_create_sample(self):
        """サンプル作成"""
        sample = DiscardSample(
            X_hand=np.zeros(37, dtype=np.int8),
            X_river=np.zeros((4, 24), dtype=np.int16),
            X_dora=np.zeros(5, dtype=np.int16),
            X_riichi=np.zeros(4, dtype=np.uint8),
            X_scores=np.zeros(4, dtype=np.int32),
            X_meta=np.zeros(8, dtype=np.float32),
            y=0,
            mask=np.zeros(37, dtype=np.uint8),
            game_id="test_game",
            player_id=0,
            turn_idx=0,
        )
        
        assert sample.X_hand.shape == (37,)
        assert sample.game_id == "test_game"
        assert sample.player_id == 0


class TestGameSplitter:
    """GameSplitterのテスト"""
    
    def test_deterministic_split(self):
        """決定論的分割"""
        splitter1 = GameSplitter(train_ratio=0.8, valid_ratio=0.1, seed=42)
        splitter2 = GameSplitter(train_ratio=0.8, valid_ratio=0.1, seed=42)
        
        # 同じseedなら同じ結果
        for i in range(100):
            game_id = f"game_{i}"
            assert splitter1.get_split(game_id) == splitter2.get_split(game_id)
    
    def test_different_seed_different_split(self):
        """異なるseedで異なる結果"""
        splitter1 = GameSplitter(seed=42)
        splitter2 = GameSplitter(seed=123)
        
        # 少なくとも一部は異なるはず
        different_count = 0
        for i in range(100):
            game_id = f"game_{i}"
            if splitter1.get_split(game_id) != splitter2.get_split(game_id):
                different_count += 1
        
        assert different_count > 0
    
    def test_split_ratios(self):
        """分割比率の確認"""
        splitter = GameSplitter(train_ratio=0.6, valid_ratio=0.2, seed=42)
        
        counts = {"train": 0, "valid": 0, "test": 0}
        for i in range(1000):
            split = splitter.get_split(f"game_{i}")
            counts[split] += 1
        
        # 許容誤差10%で確認
        assert 500 < counts["train"] < 700  # 約60%
        assert 150 < counts["valid"] < 250  # 約20%
        assert 150 < counts["test"] < 250   # 約20%


class TestHDF5StreamWriter:
    """HDF5StreamWriterのテスト"""
    
    def test_write_and_read(self):
        """書き込みと読み込み"""
        schema = DatasetSchema()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test.h5")
            
            with HDF5StreamWriter(output_path, schema, chunk_size=10) as writer:
                for i in range(25):
                    sample = DiscardSample(
                        X_hand=np.random.randint(0, 5, 37, dtype=np.int8),
                        X_river=np.random.randint(-1, 37, (4, 24), dtype=np.int16),
                        X_dora=np.random.randint(-1, 37, 5, dtype=np.int16),
                        X_riichi=np.random.randint(0, 2, 4, dtype=np.uint8),
                        X_scores=np.random.randint(0, 50000, 4, dtype=np.int32),
                        X_meta=np.random.rand(8).astype(np.float32),
                        y=i % 37,
                        mask=np.random.randint(0, 2, 37, dtype=np.uint8),
                        game_id=f"game_{i % 3}",
                        player_id=i % 4,
                        turn_idx=i,
                    )
                    writer.add_sample(sample, "train")
            
            # 検証
            result = verify_hdf5_file(output_path)
            assert result["valid"] == True
            assert result["splits"]["train"]["n_samples"] == 25
            
            # 読み込みテスト
            sample = read_hdf5_sample(output_path, "train", 0)
            assert sample["X_hand"].shape == (37,)
            assert "meta_game_id" in sample
    
    def test_multi_split_write(self):
        """複数splitへの書き込み"""
        schema = DatasetSchema()
        splitter = GameSplitter(train_ratio=0.6, valid_ratio=0.2, seed=42)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test.h5")
            
            with HDF5StreamWriter(output_path, schema, chunk_size=10) as writer:
                for i in range(100):
                    game_id = f"game_{i}"
                    split = splitter.get_split(game_id)
                    
                    sample = DiscardSample(
                        X_hand=np.zeros(37, dtype=np.int8),
                        X_river=np.zeros((4, 24), dtype=np.int16),
                        X_dora=np.zeros(5, dtype=np.int16),
                        X_riichi=np.zeros(4, dtype=np.uint8),
                        X_scores=np.zeros(4, dtype=np.int32),
                        X_meta=np.zeros(8, dtype=np.float32),
                        y=0,
                        mask=np.zeros(37, dtype=np.uint8),
                        game_id=game_id,
                        player_id=0,
                        turn_idx=i,
                    )
                    writer.add_sample(sample, split)
                
                counts = writer.get_counts()
            
            # 各splitにサンプルがある
            assert counts["train"] > 0
            assert counts["valid"] > 0
            assert counts["test"] > 0
            assert counts["train"] + counts["valid"] + counts["test"] == 100


class TestNoSplitLeak:
    """分割リーク防止のテスト"""
    
    def test_same_game_same_split(self):
        """同一対局は同一splitに入る"""
        splitter = GameSplitter(seed=42)
        
        # 同じgame_idからのサンプルは同じsplitに入る
        game_id = "test_game_001"
        splits = set()
        
        for player_id in range(4):
            for turn in range(10):
                splits.add(splitter.get_split(game_id))
        
        assert len(splits) == 1, "同一game_idは同一splitに入るべき"


class TestSelfCheck:
    """hdf5_writerの自己検査テスト"""
    
    def test_run_self_tests(self):
        """自己検査が通ること"""
        from dataset.hdf5_writer import run_self_tests
        assert run_self_tests() == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

