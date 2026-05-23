# dataset/hdf5_writer.py
"""
HDF5ストリーミング書き込みモジュール

大規模データセットを効率的にHDF5形式で書き込む。
- チャンク圧縮（gzip）
- ストリーミング書き込み（全件をRAMに載せない）
- train/valid/testの分割書き込み

HDF5出力スキーマ:
/train/X_hand       : shape [N, 37]    int8    手牌カウント（37クラス）
/train/X_river      : shape [N, 4, R]  int16   河（相対席順×最大長）
/train/X_dora       : shape [N, D]     int16   ドラ表示牌
/train/X_riichi     : shape [N, 4]     uint8   リーチフラグ（相対席順）
/train/X_scores     : shape [N, 4]     int32   点数（相対席順）
/train/X_meta       : shape [N, M]     float32 メタ情報
/train/y            : shape [N]        int16   ラベル（37クラスID）
/train/mask         : shape [N, 37]    uint8   合法手マスク
/train/meta_game_id : shape [N]        可変長  対局ID
/train/meta_player  : shape [N]        uint8   プレイヤーID（0-3）
/train/meta_turn    : shape [N]        uint16  手番インデックス
"""

import h5py
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


# =============================================================================
# 定数
# =============================================================================

DEFAULT_CHUNK_SIZE = 1024       # チャンクサイズ（サンプル数）
DEFAULT_COMPRESSION = "gzip"    # 圧縮方式
DEFAULT_COMPRESSION_OPTS = 4    # 圧縮レベル（1-9）


# =============================================================================
# データセットスキーマ
# =============================================================================

@dataclass
class DatasetSchema:
    """HDF5データセットのスキーマ定義"""
    river_len: int = 24           # 河の最大長
    dora_len: int = 5             # ドラ表示牌の最大数
    meta_dim: int = 8             # メタ情報の次元
    num_classes: int = 37         # クラス数
    num_players: int = 4          # プレイヤー数
    
    def get_shapes(self) -> Dict[str, Tuple]:
        """各データセットの形状（バッチ次元なし）を返す"""
        return {
            "X_hand": (self.num_classes,),
            "X_river": (self.num_players, self.river_len),
            "X_dora": (self.dora_len,),
            "X_riichi": (self.num_players,),
            "X_scores": (self.num_players,),
            "X_meta": (self.meta_dim,),
            "y": (),
            "mask": (self.num_classes,),
            "meta_player": (),
            "meta_turn": (),
        }
    
    def get_dtypes(self) -> Dict[str, np.dtype]:
        """各データセットのデータ型を返す"""
        return {
            "X_hand": np.int8,
            "X_river": np.int16,
            "X_dora": np.int16,
            "X_riichi": np.uint8,
            "X_scores": np.int32,
            "X_meta": np.float32,
            "y": np.int16,
            "mask": np.uint8,
            "meta_player": np.uint8,
            "meta_turn": np.uint16,
        }


# =============================================================================
# サンプルデータクラス
# =============================================================================

@dataclass
class DiscardSample:
    """打牌サンプル"""
    # 特徴量
    X_hand: np.ndarray      # 手牌カウント (37,)
    X_river: np.ndarray     # 河 (4, river_len)
    X_dora: np.ndarray      # ドラ表示 (dora_len,)
    X_riichi: np.ndarray    # リーチフラグ (4,)
    X_scores: np.ndarray    # 点数 (4,)
    X_meta: np.ndarray      # メタ情報 (meta_dim,)
    
    # ラベル
    y: int                  # 打牌クラス（37クラスID）
    
    # マスク
    mask: np.ndarray        # 合法手マスク (37,)
    
    # メタデータ
    game_id: str            # 対局ID
    player_id: int          # プレイヤーID (0-3)
    turn_idx: int           # 手番インデックス


# =============================================================================
# HDF5ストリーミングライター
# =============================================================================

class HDF5StreamWriter:
    """
    HDF5ストリーミング書き込みクラス
    
    大規模データを効率的に書き込むため、以下の特徴を持つ：
    - バッファリングによるバッチ書き込み
    - チャンク圧縮
    - 可変長文字列（game_id）対応
    """
    
    def __init__(
        self,
        output_path: str,
        schema: DatasetSchema,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        compression: str = DEFAULT_COMPRESSION,
        compression_opts: int = DEFAULT_COMPRESSION_OPTS,
    ):
        """
        Args:
            output_path: 出力HDF5ファイルパス
            schema: データセットスキーマ
            chunk_size: チャンクサイズ
            compression: 圧縮方式
            compression_opts: 圧縮オプション
        """
        self.output_path = Path(output_path)
        self.schema = schema
        self.chunk_size = chunk_size
        self.compression = compression
        self.compression_opts = compression_opts
        
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # splitごとのバッファ
        self._buffers: Dict[str, List[DiscardSample]] = {
            "train": [],
            "valid": [],
            "test": [],
        }
        
        # 書き込み済みサンプル数
        self._written_counts: Dict[str, int] = {
            "train": 0,
            "valid": 0,
            "test": 0,
        }
        
        # HDF5ファイル
        self._h5file: Optional[h5py.File] = None
        self._datasets: Dict[str, Dict[str, h5py.Dataset]] = {}
        
        # game_id用の特殊型
        self._str_dtype = h5py.special_dtype(vlen=str)
    
    def open(self):
        """HDF5ファイルを開く"""
        self._h5file = h5py.File(self.output_path, "w")
        
        # 各splitのグループとデータセットを作成
        for split in ["train", "valid", "test"]:
            self._create_split_datasets(split)
    
    def _create_split_datasets(self, split: str):
        """splitのデータセットを作成"""
        grp = self._h5file.create_group(split)
        self._datasets[split] = {}
        
        shapes = self.schema.get_shapes()
        dtypes = self.schema.get_dtypes()
        
        for name, shape in shapes.items():
            full_shape = (0,) + shape  # 初期サイズ0
            maxshape = (None,) + shape  # 拡張可能
            chunks = (self.chunk_size,) + shape
            
            ds = grp.create_dataset(
                name,
                shape=full_shape,
                maxshape=maxshape,
                chunks=chunks,
                dtype=dtypes[name],
                compression=self.compression,
                compression_opts=self.compression_opts,
            )
            self._datasets[split][name] = ds
        
        # game_id は可変長文字列
        grp.create_dataset(
            "meta_game_id",
            shape=(0,),
            maxshape=(None,),
            chunks=(self.chunk_size,),
            dtype=self._str_dtype,
        )
        self._datasets[split]["meta_game_id"] = grp["meta_game_id"]
    
    def add_sample(self, sample: DiscardSample, split: str):
        """
        サンプルをバッファに追加
        
        Args:
            sample: DiscardSample
            split: "train", "valid", or "test"
        """
        if split not in self._buffers:
            raise ValueError(f"Invalid split: {split}")
        
        self._buffers[split].append(sample)
        
        # バッファがチャンクサイズに達したらフラッシュ
        if len(self._buffers[split]) >= self.chunk_size:
            self._flush_buffer(split)
    
    def _flush_buffer(self, split: str):
        """バッファをHDF5に書き込み"""
        buffer = self._buffers[split]
        if not buffer:
            return
        
        n = len(buffer)
        
        # 配列に変換
        data = {
            "X_hand": np.stack([s.X_hand for s in buffer]),
            "X_river": np.stack([s.X_river for s in buffer]),
            "X_dora": np.stack([s.X_dora for s in buffer]),
            "X_riichi": np.stack([s.X_riichi for s in buffer]),
            "X_scores": np.stack([s.X_scores for s in buffer]),
            "X_meta": np.stack([s.X_meta for s in buffer]),
            "y": np.array([s.y for s in buffer], dtype=np.int16),
            "mask": np.stack([s.mask for s in buffer]),
            "meta_player": np.array([s.player_id for s in buffer], dtype=np.uint8),
            "meta_turn": np.array([s.turn_idx for s in buffer], dtype=np.uint16),
        }
        game_ids = [s.game_id for s in buffer]
        
        # データセットを拡張して書き込み
        start_idx = self._written_counts[split]
        end_idx = start_idx + n
        
        for name, arr in data.items():
            ds = self._datasets[split][name]
            ds.resize(end_idx, axis=0)
            ds[start_idx:end_idx] = arr
        
        # game_id
        ds_game_id = self._datasets[split]["meta_game_id"]
        ds_game_id.resize(end_idx, axis=0)
        ds_game_id[start_idx:end_idx] = game_ids
        
        self._written_counts[split] = end_idx
        self._buffers[split] = []
        
        logger.debug(f"Flushed {n} samples to {split} (total: {end_idx})")
    
    def flush_all(self):
        """全バッファをフラッシュ"""
        for split in ["train", "valid", "test"]:
            self._flush_buffer(split)
    
    def close(self):
        """ファイルを閉じる"""
        self.flush_all()
        if self._h5file:
            self._h5file.close()
            self._h5file = None
    
    def get_counts(self) -> Dict[str, int]:
        """各splitのサンプル数を返す"""
        return dict(self._written_counts)
    
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


# =============================================================================
# 分割判定
# =============================================================================

class GameSplitter:
    """
    対局ID単位でtrain/valid/testに分割するクラス
    
    同一対局由来のサンプルが異なるsplitに入らないようにする。
    """
    
    def __init__(
        self,
        train_ratio: float = 0.8,
        valid_ratio: float = 0.1,
        seed: int = 42,
    ):
        """
        Args:
            train_ratio: 訓練データの割合
            valid_ratio: 検証データの割合
            seed: 乱数シード
        """
        self.train_ratio = train_ratio
        self.valid_ratio = valid_ratio
        self.test_ratio = 1.0 - train_ratio - valid_ratio
        self.seed = seed
        
        # 対局IDからsplitへのマッピング（キャッシュ）
        self._game_splits: Dict[str, str] = {}
        
        # 乱数生成器
        self._rng = np.random.default_rng(seed)
    
    def get_split(self, game_id: str) -> str:
        """
        対局IDのsplitを取得
        
        Args:
            game_id: 対局ID
        
        Returns:
            "train", "valid", or "test"
        """
        if game_id not in self._game_splits:
            # 対局IDをハッシュ化して決定論的に分割
            # これにより同じseedで同じ結果が得られる
            hash_val = hash(f"{game_id}_{self.seed}") % 10000
            threshold_train = int(self.train_ratio * 10000)
            threshold_valid = threshold_train + int(self.valid_ratio * 10000)
            
            if hash_val < threshold_train:
                self._game_splits[game_id] = "train"
            elif hash_val < threshold_valid:
                self._game_splits[game_id] = "valid"
            else:
                self._game_splits[game_id] = "test"
        
        return self._game_splits[game_id]
    
    def get_stats(self) -> Dict[str, int]:
        """分割統計を返す"""
        stats = {"train": 0, "valid": 0, "test": 0}
        for split in self._game_splits.values():
            stats[split] += 1
        return stats


# =============================================================================
# ユーティリティ
# =============================================================================

def verify_hdf5_file(path: str) -> Dict:
    """
    HDF5ファイルの検証
    
    Args:
        path: HDF5ファイルパス
    
    Returns:
        検証結果の辞書
    """
    result = {
        "valid": True,
        "splits": {},
        "errors": [],
    }
    
    try:
        with h5py.File(path, "r") as f:
            for split in ["train", "valid", "test"]:
                if split in f:
                    grp = f[split]
                    n_samples = grp["y"].shape[0] if "y" in grp else 0
                    
                    split_info = {
                        "n_samples": n_samples,
                        "datasets": list(grp.keys()),
                    }
                    
                    # 全データセットのサイズ整合性チェック
                    for ds_name, ds in grp.items():
                        if ds.shape[0] != n_samples:
                            result["errors"].append(
                                f"{split}/{ds_name}: size mismatch ({ds.shape[0]} != {n_samples})"
                            )
                            result["valid"] = False
                    
                    result["splits"][split] = split_info
                else:
                    result["splits"][split] = {"n_samples": 0, "datasets": []}
    
    except Exception as e:
        result["valid"] = False
        result["errors"].append(str(e))
    
    return result


def read_hdf5_sample(path: str, split: str, idx: int) -> Dict:
    """
    HDF5から特定のサンプルを読み込む（デバッグ用）
    
    Args:
        path: HDF5ファイルパス
        split: "train", "valid", or "test"
        idx: サンプルインデックス
    
    Returns:
        サンプルの辞書
    """
    with h5py.File(path, "r") as f:
        grp = f[split]
        return {
            "X_hand": grp["X_hand"][idx],
            "X_river": grp["X_river"][idx],
            "X_dora": grp["X_dora"][idx],
            "X_riichi": grp["X_riichi"][idx],
            "X_scores": grp["X_scores"][idx],
            "X_meta": grp["X_meta"][idx],
            "y": grp["y"][idx],
            "mask": grp["mask"][idx],
            "meta_game_id": grp["meta_game_id"][idx],
            "meta_player": grp["meta_player"][idx],
            "meta_turn": grp["meta_turn"][idx],
        }


# =============================================================================
# テスト
# =============================================================================

def run_self_tests():
    """自己検査"""
    import tempfile
    import os
    
    print("[hdf5_writer] 自己検査開始...")
    
    schema = DatasetSchema()
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "test.h5")
        
        # 書き込みテスト
        splitter = GameSplitter(train_ratio=0.6, valid_ratio=0.2, seed=42)
        
        with HDF5StreamWriter(output_path, schema, chunk_size=10) as writer:
            for i in range(50):
                game_id = f"game_{i % 5}"  # 5種類の対局ID
                split = splitter.get_split(game_id)
                
                sample = DiscardSample(
                    X_hand=np.random.randint(0, 5, 37, dtype=np.int8),
                    X_river=np.random.randint(-1, 37, (4, 24), dtype=np.int16),
                    X_dora=np.random.randint(-1, 37, 5, dtype=np.int16),
                    X_riichi=np.random.randint(0, 2, 4, dtype=np.uint8),
                    X_scores=np.random.randint(0, 50000, 4, dtype=np.int32),
                    X_meta=np.random.rand(8).astype(np.float32),
                    y=np.random.randint(0, 37),
                    mask=np.random.randint(0, 2, 37, dtype=np.uint8),
                    game_id=game_id,
                    player_id=i % 4,
                    turn_idx=i,
                )
                writer.add_sample(sample, split)
        
        # 検証
        result = verify_hdf5_file(output_path)
        assert result["valid"], f"検証失敗: {result['errors']}"
        
        total = sum(s["n_samples"] for s in result["splits"].values())
        assert total == 50, f"サンプル数不一致: {total}"
        
        # 読み込みテスト
        sample = read_hdf5_sample(output_path, "train", 0)
        assert sample["X_hand"].shape == (37,), "手牌形状エラー"
    
    print("[hdf5_writer] 全テスト通過")
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    run_self_tests()

