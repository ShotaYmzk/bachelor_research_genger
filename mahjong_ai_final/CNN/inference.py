"""
Suphx CNNモデルの推論インターフェース

【機能】
- 学習済みモデルの読み込み
- 局面入力から打牌確率を予測
- 既存のGameStateクラスとの連携

【使用方法】
    from CNN.inference import SuphxPredictor
    
    predictor = SuphxPredictor("path/to/model.pth")
    proba = predictor.predict(hand, river, dora, meta, mask)
    discard = predictor.get_best_discard(hand, river, dora, meta, mask)
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np

import torch
import torch.nn.functional as F

# プロジェクトルートをパスに追加
_script_dir = Path(__file__).parent
_project_root = _script_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# モデルのインポート
from CNN.model import SuphxCNN, SuphxCNNLight, NUM_CLASSES_37


# =============================================================================
# 推論クラス
# =============================================================================

class SuphxPredictor:
    """
    Suphx CNNモデルによる打牌予測
    
    【使用例】
    ```python
    # モデル読み込み
    predictor = SuphxPredictor("output/cnn/best_model.pth")
    
    # テンソル入力から予測
    hand = torch.tensor([[1, 0, 1, ...]])  # (1, 37)
    river = torch.zeros(1, 4, 24)
    dora = torch.zeros(1, 5)
    meta = torch.zeros(1, 8)
    mask = torch.ones(1, 37)
    
    proba = predictor.predict(hand, river, dora, meta, mask)
    best_discard = predictor.get_best_discard(hand, river, dora, meta, mask)
    
    # GameStateからの予測
    from ver_4.0.0.game_state import GameState
    gs = GameState()
    # ... gs を設定 ...
    proba = predictor.predict_from_game_state(gs, player_id=0)
    ```
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        device: Optional[str] = None,
        use_light_model: bool = False,
    ):
        """
        Args:
            model_path: 学習済みモデルのパス
            device: 使用デバイス ('cuda', 'cpu', None=自動)
            use_light_model: 軽量版モデルを使用するか
        """
        self.model_path = Path(model_path)
        
        # デバイス設定
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # モデル作成
        if use_light_model:
            self.model = SuphxCNNLight()
        else:
            self.model = SuphxCNN()
        
        # 重み読み込み
        self._load_model()
        
        self.model.to(self.device)
        self.model.eval()
    
    def _load_model(self):
        """モデルの重みを読み込み"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # 直接state_dictの場合
            self.model.load_state_dict(checkpoint)
        
        print(f"Model loaded from {self.model_path}")
    
    @torch.no_grad()
    def predict(
        self,
        hand: torch.Tensor,
        river: torch.Tensor,
        dora: torch.Tensor,
        meta: torch.Tensor,
        mask: torch.Tensor,
        apply_mask: bool = True,
    ) -> torch.Tensor:
        """
        打牌確率を予測
        
        Args:
            hand: 手牌 (batch, 37) または (37,)
            river: 河 (batch, 4, 24) または (4, 24)
            dora: ドラ (batch, 5) または (5,)
            meta: メタ情報 (batch, 8) または (8,)
            mask: 合法手マスク (batch, 37) または (37,)
            apply_mask: 合法手マスクを適用するか
        
        Returns:
            打牌確率 (batch, 37)
        """
        # バッチ次元の追加
        if hand.dim() == 1:
            hand = hand.unsqueeze(0)
            river = river.unsqueeze(0)
            dora = dora.unsqueeze(0)
            meta = meta.unsqueeze(0)
            mask = mask.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # デバイスに転送
        hand = hand.to(self.device).float()
        river = river.to(self.device).float()
        dora = dora.to(self.device).float()
        meta = meta.to(self.device).float()
        mask = mask.to(self.device).float()
        
        # 推論
        proba = self.model.predict_proba(hand, river, dora, meta, mask, apply_mask=apply_mask)
        
        if squeeze_output:
            proba = proba.squeeze(0)
        
        return proba
    
    @torch.no_grad()
    def get_best_discard(
        self,
        hand: torch.Tensor,
        river: torch.Tensor,
        dora: torch.Tensor,
        meta: torch.Tensor,
        mask: torch.Tensor,
    ) -> int:
        """
        最も確率の高い打牌を取得
        
        Returns:
            打牌クラスID (0-36)
        """
        proba = self.predict(hand, river, dora, meta, mask, apply_mask=True)
        
        if proba.dim() == 2:
            return proba.argmax(dim=1).cpu().tolist()
        else:
            return proba.argmax().item()
    
    @torch.no_grad()
    def get_top_k_discards(
        self,
        hand: torch.Tensor,
        river: torch.Tensor,
        dora: torch.Tensor,
        meta: torch.Tensor,
        mask: torch.Tensor,
        k: int = 5,
    ) -> List[Tuple[int, float]]:
        """
        確率上位k個の打牌を取得
        
        Returns:
            [(class_id, probability), ...] のリスト
        """
        proba = self.predict(hand, river, dora, meta, mask, apply_mask=True)
        
        if proba.dim() == 2:
            proba = proba[0]
        
        proba_np = proba.cpu().numpy()
        top_indices = np.argsort(proba_np)[::-1][:k]
        
        return [(int(idx), float(proba_np[idx])) for idx in top_indices]
    
    def predict_from_game_state(
        self,
        game_state,  # GameState インスタンス
        player_id: int,
    ) -> torch.Tensor:
        """
        GameStateオブジェクトから打牌確率を予測
        
        Args:
            game_state: GameState インスタンス
            player_id: 視点プレイヤーID (0-3)
        
        Returns:
            打牌確率 (37,)
        """
        # GameStateから特徴量を取得
        features = game_state.get_observable_features(player_id)
        
        hand = torch.from_numpy(features['X_hand'].astype(np.float32))
        river = torch.from_numpy(features['X_river'].astype(np.float32))
        dora = torch.from_numpy(features['X_dora'].astype(np.float32))
        meta = torch.from_numpy(features['X_meta'].astype(np.float32))
        mask = torch.from_numpy(features['mask'].astype(np.float32))
        
        return self.predict(hand, river, dora, meta, mask)
    
    def predict_from_dict(
        self,
        features: Dict[str, np.ndarray],
    ) -> torch.Tensor:
        """
        辞書形式の特徴量から打牌確率を予測
        
        Args:
            features: get_observable_features() の戻り値
        
        Returns:
            打牌確率 (37,)
        """
        hand = torch.from_numpy(features['X_hand'].astype(np.float32))
        river = torch.from_numpy(features['X_river'].astype(np.float32))
        dora = torch.from_numpy(features['X_dora'].astype(np.float32))
        meta = torch.from_numpy(features['X_meta'].astype(np.float32))
        mask = torch.from_numpy(features['mask'].astype(np.float32))
        
        return self.predict(hand, river, dora, meta, mask)


# =============================================================================
# ユーティリティ関数
# =============================================================================

def class37_to_tile_name(class_id: int) -> str:
    """
    37クラスIDを牌名に変換
    
    Args:
        class_id: 0-36
    
    Returns:
        牌名文字列
    """
    TILE_NAMES = [
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",  # 0-8
        "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",  # 9-17
        "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",  # 18-26
        "東", "南", "西", "北", "白", "發", "中",              # 27-33
        "0m", "0p", "0s",                                       # 34-36 (赤牌)
    ]
    
    if 0 <= class_id < len(TILE_NAMES):
        return TILE_NAMES[class_id]
    return "?"


def format_prediction(
    top_k: List[Tuple[int, float]],
    include_proba: bool = True,
) -> str:
    """
    予測結果を文字列フォーマット
    
    Args:
        top_k: get_top_k_discards() の戻り値
        include_proba: 確率を含めるか
    
    Returns:
        フォーマットされた文字列
    """
    if include_proba:
        parts = [f"{class37_to_tile_name(c)}({p:.1%})" for c, p in top_k]
    else:
        parts = [class37_to_tile_name(c) for c, _ in top_k]
    
    return " > ".join(parts)


# =============================================================================
# テスト
# =============================================================================

def run_self_tests():
    """自己検査を実行"""
    print("[SuphxPredictor] 自己検査開始...")
    
    # ダミーモデルでテスト（モデルファイルがなくても動作確認）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # テストデータ作成
    batch_size = 2
    hand = torch.randn(batch_size, 37)
    river = torch.randn(batch_size, 4, 24)
    dora = torch.randn(batch_size, 5)
    meta = torch.randn(batch_size, 8)
    mask = torch.ones(batch_size, 37)
    
    # 軽量モデルで直接テスト
    model = SuphxCNNLight().to(device)
    model.eval()
    
    with torch.no_grad():
        hand_d = hand.to(device)
        river_d = river.to(device)
        dora_d = dora.to(device)
        meta_d = meta.to(device)
        mask_d = mask.to(device)
        
        proba = model.predict_proba(hand_d, river_d, dora_d, meta_d, mask_d)
    
    assert proba.shape == (batch_size, 37), f"Shape mismatch: {proba.shape}"
    assert torch.allclose(proba.sum(dim=1), torch.ones(batch_size, device=device), atol=1e-5)
    
    print(f"  Proba shape: {proba.shape}")
    print(f"  Proba sum: {proba.sum(dim=1)}")
    
    # 単一サンプルテスト
    hand_single = torch.randn(37)
    river_single = torch.randn(4, 24)
    dora_single = torch.randn(5)
    meta_single = torch.randn(8)
    mask_single = torch.ones(37)
    
    with torch.no_grad():
        proba_single = model.predict_proba(
            hand_single.unsqueeze(0).to(device),
            river_single.unsqueeze(0).to(device),
            dora_single.unsqueeze(0).to(device),
            meta_single.unsqueeze(0).to(device),
            mask_single.unsqueeze(0).to(device),
        )
    
    assert proba_single.shape == (1, 37)
    print(f"  Single sample proba shape: {proba_single.shape}")
    
    # 牌名変換テスト
    assert class37_to_tile_name(0) == "1m"
    assert class37_to_tile_name(34) == "0m"
    assert class37_to_tile_name(27) == "東"
    print("  ✓ Tile name conversion test passed")
    
    print("[SuphxPredictor] 全テスト通過")
    return True


if __name__ == "__main__":
    run_self_tests()


