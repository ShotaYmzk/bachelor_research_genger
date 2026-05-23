#!/usr/bin/env python3
# verify_dataset.py
"""
HDF5データセット検証スクリプト

学習前にデータセットの品質・整合性・リーク有無を検証する。

検証項目:
A. HDF5構造・型・shape検査
B. 値域・整合性検査  
C. 合法手マスク検査（最重要）
D. 観測リーク検査
E. splitリーク検査
F. 4視点生成の妥当性検査
G. サンプル基本健全性

使用方法:
    python verify_dataset.py --h5 path/to/dataset.h5 --max_samples 200000 --report out_report.json
"""

import sys
import os
import json
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Set, Optional, Tuple, Any
from collections import defaultdict
import time
import traceback

import numpy as np
import h5py

# パス設定
_script_dir = Path(__file__).parent
_utils_dir = _script_dir / "utils"
for path in [str(_script_dir), str(_utils_dir)]:
    if path not in sys.path:
        sys.path.insert(0, path)

# モジュールインポート
try:
    from utils.tile_utils import (
        NUM_CLASSES_37, PAD_CLASS_ID,
        class37_to_string, is_valid_class_id
    )
except ImportError as e:
    print(f"[WARN] Failed to import tile_utils: {e}")
    NUM_CLASSES_37 = 37
    PAD_CLASS_ID = -1


# =============================================================================
# 定数
# =============================================================================

# 期待されるデータセット名
EXPECTED_SPLITS = ["train", "valid", "test"]

EXPECTED_DATASETS = [
    "X_hand", "X_river", "X_dora", "X_riichi", "X_scores",
    "X_meta", "y", "mask", "meta_game_id", "meta_player", "meta_turn"
]

EXPECTED_SHAPES = {
    "X_hand": (37,),
    "X_riichi": (4,),
    "X_scores": (4,),
    "y": (),
    "mask": (37,),
    "meta_player": (),
    "meta_turn": (),
}

EXPECTED_DTYPES = {
    "X_hand": ["int8"],
    "X_river": ["int16"],
    "X_dora": ["int16"],
    "X_riichi": ["uint8"],
    "X_scores": ["int32"],
    "X_meta": ["float32"],
    "y": ["int16"],
    "mask": ["uint8"],
    "meta_player": ["uint8"],
    "meta_turn": ["uint16"],
}


# =============================================================================
# 検証結果クラス
# =============================================================================

@dataclass
class CheckResult:
    """個別チェックの結果"""
    name: str
    status: str  # "OK", "NG", "WARN"
    message: str
    details: Dict = field(default_factory=dict)


@dataclass
class VerificationReport:
    """検証レポート"""
    result: str = "NG"  # "OK" or "NG"
    timestamp: str = ""
    h5_path: str = ""
    total_samples: int = 0
    split_counts: Dict[str, int] = field(default_factory=dict)
    checks: List[CheckResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ng_samples: List[Dict] = field(default_factory=list)  # NGサンプルの識別情報
    
    def add_check(self, check: CheckResult):
        self.checks.append(check)
        if check.status == "NG":
            self.errors.append(f"[{check.name}] {check.message}")
        elif check.status == "WARN":
            self.warnings.append(f"[{check.name}] {check.message}")
    
    def finalize(self):
        """最終結果を決定"""
        has_ng = any(c.status == "NG" for c in self.checks)
        self.result = "NG" if has_ng else "OK"
    
    def to_dict(self) -> Dict:
        return {
            "result": self.result,
            "timestamp": self.timestamp,
            "h5_path": self.h5_path,
            "total_samples": self.total_samples,
            "split_counts": self.split_counts,
            "checks": [asdict(c) for c in self.checks],
            "errors": self.errors,
            "warnings": self.warnings,
            "ng_samples": self.ng_samples[:100],  # 最大100件
        }
    
    def print_summary(self):
        """サマリーを出力"""
        print("\n" + "=" * 70)
        print("検証結果サマリー")
        print("=" * 70)
        print(f"\nファイル: {self.h5_path}")
        print(f"総サンプル数: {self.total_samples:,}")
        print(f"  Train: {self.split_counts.get('train', 0):,}")
        print(f"  Valid: {self.split_counts.get('valid', 0):,}")
        print(f"  Test: {self.split_counts.get('test', 0):,}")
        
        print(f"\n【チェック結果】")
        for check in self.checks:
            status_mark = "✓" if check.status == "OK" else ("⚠" if check.status == "WARN" else "✗")
            print(f"  [{status_mark}] {check.name}: {check.status} - {check.message}")
        
        if self.errors:
            print(f"\n【エラー】({len(self.errors)}件)")
            for e in self.errors[:10]:
                print(f"  - {e}")
            if len(self.errors) > 10:
                print(f"  ... and {len(self.errors) - 10} more")
        
        if self.warnings:
            print(f"\n【警告】({len(self.warnings)}件)")
            for w in self.warnings[:10]:
                print(f"  - {w}")
            if len(self.warnings) > 10:
                print(f"  ... and {len(self.warnings) - 10} more")
        
        if self.ng_samples:
            print(f"\n【NGサンプル例】({len(self.ng_samples)}件)")
            for s in self.ng_samples[:5]:
                print(f"  - game_id={s.get('game_id', '?')}, player={s.get('player', '?')}, turn={s.get('turn', '?')}: {s.get('reason', '?')}")
        
        print("\n" + "=" * 70)
        if self.result == "OK":
            print("RESULT: OK（学習に進める）")
        else:
            print("RESULT: NG（学習不可）")
            print("\nNG理由:")
            for e in self.errors:
                print(f"  - {e}")
        print("=" * 70 + "\n")


# =============================================================================
# 検証クラス
# =============================================================================

class DatasetVerifier:
    """データセット検証クラス"""
    
    def __init__(
        self,
        h5_path: str,
        max_samples: int = 0,  # 0 = all
        fail_fast: bool = False,
        verbose: bool = False
    ):
        self.h5_path = Path(h5_path)
        self.max_samples = max_samples
        self.fail_fast = fail_fast
        self.verbose = verbose
        
        self.report = VerificationReport()
        self.report.h5_path = str(h5_path)
        self.report.timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        
        self._h5file: Optional[h5py.File] = None
    
    def verify(self) -> VerificationReport:
        """検証を実行"""
        logging.info(f"検証開始: {self.h5_path}")
        
        # ファイル存在チェック
        if not self.h5_path.exists():
            self.report.add_check(CheckResult(
                name="FileExists",
                status="NG",
                message=f"ファイルが存在しません: {self.h5_path}"
            ))
            self.report.finalize()
            return self.report
        
        try:
            with h5py.File(self.h5_path, "r") as f:
                self._h5file = f
                
                # A. HDF5構造検査
                self._check_structure()
                
                # B. 値域・整合性検査
                self._check_value_ranges()
                
                # C. 合法手マスク検査
                self._check_mask_validity()
                
                # D. 観測リーク検査
                self._check_observation_leak()
                
                # E. splitリーク検査
                self._check_split_leak()
                
                # F. 4視点生成の妥当性検査
                self._check_viewpoint_validity()
                
                # G. サンプル健全性検査
                self._check_sample_sanity()
                
                self._h5file = None
        
        except Exception as e:
            self.report.add_check(CheckResult(
                name="FileOpen",
                status="NG",
                message=f"ファイル読み込みエラー: {str(e)}"
            ))
            traceback.print_exc()
        
        self.report.finalize()
        return self.report
    
    # =========================================================================
    # A. HDF5構造・型・shape検査
    # =========================================================================
    
    def _check_structure(self):
        """HDF5構造検査"""
        logging.info("A. HDF5構造検査...")
        
        f = self._h5file
        errors = []
        details = {}
        
        # split存在チェック
        for split in EXPECTED_SPLITS:
            if split not in f:
                errors.append(f"splitグループ '{split}' が存在しません")
        
        if errors:
            self.report.add_check(CheckResult(
                name="A1_SplitExists",
                status="NG",
                message="; ".join(errors)
            ))
            return
        
        # 各splitのデータセットチェック
        for split in EXPECTED_SPLITS:
            grp = f[split]
            n_samples = grp["y"].shape[0] if "y" in grp else 0
            self.report.split_counts[split] = n_samples
            self.report.total_samples += n_samples
            
            # データセット存在チェック
            for ds_name in EXPECTED_DATASETS:
                if ds_name not in grp:
                    errors.append(f"{split}/{ds_name} が存在しません")
                    continue
                
                ds = grp[ds_name]
                
                # サイズ整合性
                if ds.shape[0] != n_samples:
                    errors.append(f"{split}/{ds_name}: サイズ不一致 ({ds.shape[0]} != {n_samples})")
                
                # shape検査（バッチ次元以外）
                if ds_name in EXPECTED_SHAPES:
                    expected = EXPECTED_SHAPES[ds_name]
                    actual = ds.shape[1:] if len(ds.shape) > 1 else ()
                    if actual != expected:
                        errors.append(f"{split}/{ds_name}: shape不一致 (actual={actual}, expected={expected})")
                
                # dtype検査
                if ds_name in EXPECTED_DTYPES:
                    if str(ds.dtype) not in EXPECTED_DTYPES[ds_name]:
                        errors.append(f"{split}/{ds_name}: dtype不正 ({ds.dtype}, expected={EXPECTED_DTYPES[ds_name]})")
            
            # X_river, X_dora の次元をレポート
            if "X_river" in grp:
                details[f"{split}_X_river_shape"] = str(grp["X_river"].shape)
            if "X_dora" in grp:
                details[f"{split}_X_dora_shape"] = str(grp["X_dora"].shape)
            if "X_meta" in grp:
                details[f"{split}_X_meta_shape"] = str(grp["X_meta"].shape)
            
            # chunk/圧縮情報
            for ds_name in ["X_hand", "y"]:
                if ds_name in grp:
                    ds = grp[ds_name]
                    details[f"{split}_{ds_name}_chunks"] = str(ds.chunks)
                    details[f"{split}_{ds_name}_compression"] = str(ds.compression)
        
        if errors:
            self.report.add_check(CheckResult(
                name="A_Structure",
                status="NG",
                message=f"{len(errors)}個のエラー",
                details={"errors": errors, **details}
            ))
        else:
            self.report.add_check(CheckResult(
                name="A_Structure",
                status="OK",
                message="構造検査OK",
                details=details
            ))
    
    # =========================================================================
    # B. 値域・整合性検査
    # =========================================================================
    
    def _check_value_ranges(self):
        """値域検査"""
        logging.info("B. 値域検査...")
        
        f = self._h5file
        errors = []
        warnings = []
        
        for split in EXPECTED_SPLITS:
            if split not in f:
                continue
            
            grp = f[split]
            n = grp["y"].shape[0]
            if n == 0:
                continue
            
            # サンプリング数
            check_n = min(n, self.max_samples) if self.max_samples > 0 else n
            indices = np.sort(np.random.choice(n, check_n, replace=False)) if check_n < n else np.arange(n)
            
            # X_hand: 0-4
            if "X_hand" in grp:
                X_hand = grp["X_hand"][indices]
                min_val, max_val = X_hand.min(), X_hand.max()
                if min_val < 0 or max_val > 4:
                    errors.append(f"{split}/X_hand: 値域異常 (min={min_val}, max={max_val})")
            
            # mask: 0/1のみ
            if "mask" in grp:
                mask = grp["mask"][indices]
                unique_vals = np.unique(mask)
                invalid = [v for v in unique_vals if v not in [0, 1]]
                if invalid:
                    errors.append(f"{split}/mask: 0/1以外の値 ({invalid})")
            
            # y: 0-36
            if "y" in grp:
                y = grp["y"][indices]
                min_val, max_val = y.min(), y.max()
                if min_val < 0 or max_val > 36:
                    errors.append(f"{split}/y: 値域異常 (min={min_val}, max={max_val})")
            
            # X_river: class_id または PAD=-1
            if "X_river" in grp:
                X_river = grp["X_river"][indices]
                min_val, max_val = X_river.min(), X_river.max()
                if min_val < -1 or max_val > 36:
                    errors.append(f"{split}/X_river: 値域異常 (min={min_val}, max={max_val})")
            
            # X_dora: class_id または PAD=-1
            if "X_dora" in grp:
                X_dora = grp["X_dora"][indices]
                min_val, max_val = X_dora.min(), X_dora.max()
                if min_val < -1 or max_val > 36:
                    errors.append(f"{split}/X_dora: 値域異常 (min={min_val}, max={max_val})")
            
            # meta_player: 0-3
            if "meta_player" in grp:
                meta_player = grp["meta_player"][indices]
                min_val, max_val = meta_player.min(), meta_player.max()
                if min_val < 0 or max_val > 3:
                    errors.append(f"{split}/meta_player: 値域異常 (min={min_val}, max={max_val})")
        
        if errors:
            self.report.add_check(CheckResult(
                name="B_ValueRange",
                status="NG",
                message=f"{len(errors)}個のエラー",
                details={"errors": errors}
            ))
        else:
            self.report.add_check(CheckResult(
                name="B_ValueRange",
                status="OK",
                message="値域検査OK"
            ))
    
    # =========================================================================
    # C. 合法手マスク検査（最重要）
    # =========================================================================
    
    def _check_mask_validity(self):
        """合法手マスク検査"""
        logging.info("C. 合法手マスク検査...")
        
        f = self._h5file
        errors = []
        ng_samples = []
        total_checked = 0
        mask_y_mismatch = 0
        mask_hand_mismatch = 0
        empty_mask = 0
        
        for split in EXPECTED_SPLITS:
            if split not in f:
                continue
            
            grp = f[split]
            n = grp["y"].shape[0]
            if n == 0:
                continue
            
            # サンプリング
            check_n = min(n, self.max_samples) if self.max_samples > 0 else n
            indices = np.sort(np.random.choice(n, check_n, replace=False)) if check_n < n else np.arange(n)
            
            # データ読み込み
            X_hand = grp["X_hand"][indices]
            y = grp["y"][indices]
            mask = grp["mask"][indices]
            
            # メタデータ（NGサンプル特定用）
            meta_game_id = grp["meta_game_id"][indices] if "meta_game_id" in grp else [f"idx_{i}" for i in indices]
            meta_player = grp["meta_player"][indices] if "meta_player" in grp else [0] * len(indices)
            meta_turn = grp["meta_turn"][indices] if "meta_turn" in grp else [0] * len(indices)
            
            for i in range(len(indices)):
                total_checked += 1
                
                # 1. mask[y] == 1 チェック（ラベルは必ず合法手）
                label = y[i]
                if mask[i, label] != 1:
                    mask_y_mismatch += 1
                    ng_samples.append({
                        "split": split,
                        "game_id": str(meta_game_id[i]),
                        "player": int(meta_player[i]),
                        "turn": int(meta_turn[i]),
                        "reason": f"mask[y={label}] != 1"
                    })
                    if self.fail_fast:
                        break
                
                # 2. mask == (X_hand > 0) チェック
                expected_mask = (X_hand[i] > 0).astype(np.uint8)
                if not np.array_equal(mask[i], expected_mask):
                    mask_hand_mismatch += 1
                    diff_indices = np.where(mask[i] != expected_mask)[0]
                    if len(ng_samples) < 100:  # 最大100件
                        ng_samples.append({
                            "split": split,
                            "game_id": str(meta_game_id[i]),
                            "player": int(meta_player[i]),
                            "turn": int(meta_turn[i]),
                            "reason": f"mask != (X_hand > 0) at indices {diff_indices[:5].tolist()}"
                        })
                
                # 3. mask全0チェック
                if mask[i].sum() == 0:
                    empty_mask += 1
                    ng_samples.append({
                        "split": split,
                        "game_id": str(meta_game_id[i]),
                        "player": int(meta_player[i]),
                        "turn": int(meta_turn[i]),
                        "reason": "mask is all zeros"
                    })
        
        self.report.ng_samples.extend(ng_samples)
        
        details = {
            "total_checked": total_checked,
            "mask_y_mismatch": mask_y_mismatch,
            "mask_hand_mismatch": mask_hand_mismatch,
            "empty_mask": empty_mask
        }
        
        if mask_y_mismatch > 0:
            self.report.add_check(CheckResult(
                name="C1_MaskLabel",
                status="NG",
                message=f"mask[y]!=1 が {mask_y_mismatch} 件",
                details=details
            ))
        else:
            self.report.add_check(CheckResult(
                name="C1_MaskLabel",
                status="OK",
                message="mask[y]==1 検査OK",
                details=details
            ))
        
        if empty_mask > 0:
            self.report.add_check(CheckResult(
                name="C2_EmptyMask",
                status="NG",
                message=f"mask全0 が {empty_mask} 件",
                details=details
            ))
        else:
            self.report.add_check(CheckResult(
                name="C2_EmptyMask",
                status="OK",
                message="mask全0なし"
            ))
        
        # mask != (X_hand > 0) はWARN（仕様によっては正当な場合がある）
        if mask_hand_mismatch > 0:
            self.report.add_check(CheckResult(
                name="C3_MaskHandConsistency",
                status="WARN",
                message=f"mask != (X_hand > 0) が {mask_hand_mismatch} 件",
                details=details
            ))
        else:
            self.report.add_check(CheckResult(
                name="C3_MaskHandConsistency",
                status="OK",
                message="mask == (X_hand > 0)"
            ))
    
    # =========================================================================
    # D. 観測リーク検査
    # =========================================================================
    
    def _check_observation_leak(self):
        """観測リーク検査（ヒューリスティック）"""
        logging.info("D. 観測リーク検査...")
        
        f = self._h5file
        warnings = []
        details = {}
        
        for split in EXPECTED_SPLITS:
            if split not in f:
                continue
            
            grp = f[split]
            n = grp["y"].shape[0]
            if n == 0:
                continue
            
            # 1. X_hand が37次元であることを確認（4人分混入していない）
            if "X_hand" in grp:
                shape = grp["X_hand"].shape
                if len(shape) != 2 or shape[1] != 37:
                    warnings.append(f"{split}/X_hand: 予期しないshape {shape}（他家手牌混入の可能性）")
            
            # 2. 簡易統計検査（ラベル分布の異常チェック）
            if "y" in grp:
                check_n = min(n, 100000)
                indices = np.sort(np.random.choice(n, check_n, replace=False)) if check_n < n else np.arange(n)
                y = grp["y"][indices]
                
                # 頻度分布
                unique, counts = np.unique(y, return_counts=True)
                top_freq = counts.max() / len(y)
                details[f"{split}_label_top_freq"] = float(top_freq)
                
                # 異常に高い一致率の警告（30%以上は異常）
                if top_freq > 0.3:
                    warnings.append(f"{split}: ラベル最頻値の割合が異常に高い ({top_freq:.2%})。リーク疑い。")
        
        if warnings:
            self.report.add_check(CheckResult(
                name="D_ObservationLeak",
                status="WARN",
                message="; ".join(warnings),
                details=details
            ))
        else:
            self.report.add_check(CheckResult(
                name="D_ObservationLeak",
                status="OK",
                message="リーク検出なし",
                details=details
            ))
    
    # =========================================================================
    # E. splitリーク検査
    # =========================================================================
    
    def _check_split_leak(self):
        """splitリーク検査（game_idがsplit間で重複していないか）"""
        logging.info("E. splitリーク検査...")
        
        f = self._h5file
        
        # 各splitのgame_id集合を取得
        game_ids_by_split = {}
        missing_meta = False
        
        for split in EXPECTED_SPLITS:
            if split not in f:
                continue
            
            grp = f[split]
            if "meta_game_id" not in grp:
                missing_meta = True
                continue
            
            game_ids = set(grp["meta_game_id"][:])
            game_ids_by_split[split] = game_ids
        
        if missing_meta:
            self.report.add_check(CheckResult(
                name="E_SplitLeak",
                status="WARN",
                message="meta_game_id が存在しないため完全な検査不可"
            ))
            return
        
        # 重複チェック
        leaks = []
        splits = list(game_ids_by_split.keys())
        for i, s1 in enumerate(splits):
            for s2 in splits[i+1:]:
                intersection = game_ids_by_split[s1] & game_ids_by_split[s2]
                if intersection:
                    leaks.append(f"{s1}∩{s2}: {len(intersection)}件 (例: {list(intersection)[:3]})")
        
        if leaks:
            self.report.add_check(CheckResult(
                name="E_SplitLeak",
                status="NG",
                message=f"game_id重複あり: {'; '.join(leaks)}"
            ))
        else:
            self.report.add_check(CheckResult(
                name="E_SplitLeak",
                status="OK",
                message="split間のgame_id重複なし",
                details={s: len(ids) for s, ids in game_ids_by_split.items()}
            ))
    
    # =========================================================================
    # F. 4視点生成の妥当性検査
    # =========================================================================
    
    def _check_viewpoint_validity(self):
        """4視点生成の妥当性検査"""
        logging.info("F. 4視点検査...")
        
        f = self._h5file
        warnings = []
        details = {}
        
        for split in EXPECTED_SPLITS:
            if split not in f:
                continue
            
            grp = f[split]
            
            # meta_player分布チェック
            if "meta_player" in grp:
                meta_player = grp["meta_player"][:]
                unique, counts = np.unique(meta_player, return_counts=True)
                
                details[f"{split}_player_dist"] = {int(u): int(c) for u, c in zip(unique, counts)}
                
                # 範囲チェック
                if unique.min() < 0 or unique.max() > 3:
                    warnings.append(f"{split}/meta_player: 範囲外の値あり (min={unique.min()}, max={unique.max()})")
                
                # 偏りチェック
                if len(counts) > 1:
                    ratio = counts.max() / counts.min()
                    if ratio > 2.0:
                        warnings.append(f"{split}: player分布に偏りあり (ratio={ratio:.2f})")
            
            # X_river が [4, R] を持つことの確認
            if "X_river" in grp:
                shape = grp["X_river"].shape
                if len(shape) != 3 or shape[1] != 4:
                    warnings.append(f"{split}/X_river: shape異常 {shape}（4席順でない可能性）")
        
        if warnings:
            self.report.add_check(CheckResult(
                name="F_Viewpoint",
                status="WARN",
                message="; ".join(warnings),
                details=details
            ))
        else:
            self.report.add_check(CheckResult(
                name="F_Viewpoint",
                status="OK",
                message="4視点検査OK",
                details=details
            ))
    
    # =========================================================================
    # G. サンプル健全性検査
    # =========================================================================
    
    def _check_sample_sanity(self):
        """サンプル健全性検査"""
        logging.info("G. サンプル健全性検査...")
        
        f = self._h5file
        errors = []
        warnings = []
        ng_samples = []
        
        for split in EXPECTED_SPLITS:
            if split not in f:
                continue
            
            grp = f[split]
            n = grp["y"].shape[0]
            if n == 0:
                continue
            
            # ランダムサンプリング
            check_n = min(n, 10000, self.max_samples if self.max_samples > 0 else n)
            indices = np.sort(np.random.choice(n, check_n, replace=False))
            
            X_hand = grp["X_hand"][indices]
            
            # メタデータ
            meta_game_id = grp["meta_game_id"][indices] if "meta_game_id" in grp else [f"idx_{i}" for i in indices]
            meta_player = grp["meta_player"][indices] if "meta_player" in grp else [0] * len(indices)
            meta_turn = grp["meta_turn"][indices] if "meta_turn" in grp else [0] * len(indices)
            
            hand_count_issues = 0
            for i in range(len(indices)):
                # 手牌枚数チェック（14枚が期待値）
                hand_sum = X_hand[i].sum()
                if hand_sum != 14:
                    hand_count_issues += 1
                    if hand_sum < 10 or hand_sum > 18:
                        ng_samples.append({
                            "split": split,
                            "game_id": str(meta_game_id[i]),
                            "player": int(meta_player[i]),
                            "turn": int(meta_turn[i]),
                            "reason": f"hand_count={hand_sum} (expected 14)"
                        })
            
            if hand_count_issues > 0:
                warnings.append(f"{split}: 手牌枚数!=14 が {hand_count_issues}/{check_n} 件")
        
        self.report.ng_samples.extend(ng_samples)
        
        if ng_samples:
            self.report.add_check(CheckResult(
                name="G_Sanity",
                status="WARN",
                message=f"手牌枚数異常あり ({len(ng_samples)}件)",
                details={"issues": [w for w in warnings]}
            ))
        else:
            self.report.add_check(CheckResult(
                name="G_Sanity",
                status="OK",
                message="サンプル健全性OK"
            ))
    
    # =========================================================================
    # 同一サンプル重複検査（オプション）
    # =========================================================================
    
    def _check_duplicates(self):
        """(game_id, player, turn) 重複検査"""
        logging.info("追加検査: 重複サンプル検査...")
        
        f = self._h5file
        
        for split in EXPECTED_SPLITS:
            if split not in f:
                continue
            
            grp = f[split]
            
            if not all(k in grp for k in ["meta_game_id", "meta_player", "meta_turn"]):
                continue
            
            game_ids = grp["meta_game_id"][:]
            players = grp["meta_player"][:]
            turns = grp["meta_turn"][:]
            
            # 重複チェック
            keys = set()
            duplicates = 0
            for i in range(len(game_ids)):
                key = (str(game_ids[i]), int(players[i]), int(turns[i]))
                if key in keys:
                    duplicates += 1
                else:
                    keys.add(key)
            
            if duplicates > 0:
                self.report.add_check(CheckResult(
                    name=f"Dup_{split}",
                    status="WARN",
                    message=f"{split}: 重複サンプル {duplicates} 件"
                ))


# =============================================================================
# メイン
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="HDF5データセット検証スクリプト",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  python verify_dataset.py --h5 ./dataset/mahjong.h5
  python verify_dataset.py --h5 ./dataset/mahjong.h5 --max_samples 100000 --report report.json
  python verify_dataset.py --h5 ./dataset/mahjong.h5 --fail_fast --verbose
        """
    )
    
    parser.add_argument("--h5", required=True, help="検証するHDF5ファイルパス")
    parser.add_argument("--max_samples", type=int, default=0, help="検査するサンプル数上限 (0=全件)")
    parser.add_argument("--report", default=None, help="レポート出力JSONパス")
    parser.add_argument("--fail_fast", action="store_true", help="最初のエラーで停止")
    parser.add_argument("--verbose", action="store_true", help="詳細ログを出力")
    
    args = parser.parse_args()
    
    # ロギング設定
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    
    # 検証実行
    verifier = DatasetVerifier(
        h5_path=args.h5,
        max_samples=args.max_samples,
        fail_fast=args.fail_fast,
        verbose=args.verbose
    )
    
    report = verifier.verify()
    
    # レポート出力
    report.print_summary()
    
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
        logging.info(f"レポートを保存: {args.report}")
    
    # 終了コード
    sys.exit(0 if report.result == "OK" else 1)


if __name__ == "__main__":
    main()


