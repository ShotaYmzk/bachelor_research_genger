"""
Suphx論文に基づくCNN打牌予測モデル

論文: "Suphx: Mastering Mahjong with Deep Reinforcement Learning" (Microsoft Research Asia)

【アーキテクチャの特徴】
- 50個のResidual Blocks（論文Section 3.1）
- プーリング層なし（各列は牌種を表すため、プーリングで情報を失う可能性がある）
- 入力: 手牌、河、ドラ表示牌、メタ情報を2D特徴マップに変換
- 出力: 37クラス（34牌種 + 赤5萬/5筒/5索）の打牌確率分布

【注意事項】
- Transformer/Attention/LSTMは一切使用しない
- 論文に記載がない部分は推測で補い、コメントで明示する
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
import math


# =============================================================================
# 定数
# =============================================================================

NUM_TILE_KINDS = 34      # 牌種数（赤を統合した場合）
NUM_CLASSES_37 = 37      # 出力クラス数（赤ドラを区別）
MAX_RIVER_LEN = 24       # 河の最大長
NUM_PLAYERS = 4          # プレイヤー数
MAX_DORA = 5             # ドラ表示牌の最大数
META_DIM = 8             # メタ情報の次元


# =============================================================================
# Residual Block
# =============================================================================

class ResidualBlock(nn.Module):
    """
    Residual Block（論文Section 3.1）
    
    標準的なResidual Block構造を使用。
    プーリングなし、stride=1で空間サイズを維持。
    
    # 論文に記載がないため推測:
    # - カーネルサイズ: 3x3（ResNetの標準）
    # - BatchNorm使用（安定した学習のため）
    # - 活性化関数: ReLU
    """
    
    def __init__(self, channels: int):
        """
        Args:
            channels: 入出力チャンネル数（ブロック内で変化しない）
        """
        super().__init__()
        
        # 論文に記載がないため推測: 標準的なResNet構造を採用
        self.conv1 = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,  # same padding
            bias=False  # BatchNormがバイアスを持つため
        )
        self.bn1 = nn.BatchNorm2d(channels)
        
        self.conv2 = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 入力テンソル (batch, channels, height, width)
        
        Returns:
            出力テンソル (batch, channels, height, width)
        """
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Residual connection
        out = out + identity
        out = F.relu(out)
        
        return out


# =============================================================================
# 入力エンコーダー
# =============================================================================

class FeatureEncoder(nn.Module):
    """
    入力特徴量を2D特徴マップに変換するエンコーダー
    
    論文では34×4の2D入力形式が使用されている。
    既存データ形式（37クラス）に合わせて変換する。
    
    入力:
        - 手牌: (batch, 37) - 各牌種の枚数
        - 河: (batch, 4, 24) - 4人×24巡の捨て牌
        - ドラ: (batch, 5) - ドラ表示牌
        - メタ: (batch, 8) - 場風、自風、巡目など
        - マスク: (batch, 37) - 合法手マスク
    
    出力:
        - 2D特徴マップ: (batch, channels, height, width)
    """
    
    def __init__(self, output_channels: int = 256):
        """
        Args:
            output_channels: 出力チャンネル数
        """
        super().__init__()
        
        self.output_channels = output_channels
        
        # === 入力特徴量の次元計算 ===
        # 手牌: 37次元 → 37×4の2D形式に展開（各牌種につき4枚分のone-hot的表現）
        self.hand_height = NUM_CLASSES_37
        self.hand_width = 4  # 最大枚数
        
        # 河: 4人×24巡 = 各プレイヤーの河を縦に並べる
        self.river_channels = NUM_PLAYERS  # 4チャンネル（プレイヤーごと）
        
        # ドラ: 5枚分
        self.dora_dim = MAX_DORA
        
        # メタ情報
        self.meta_dim = META_DIM
        
        # マスク
        self.mask_dim = NUM_CLASSES_37
        
        # === 手牌エンコーダー ===
        # 手牌を37×4の2D形式に変換し、畳み込みで処理
        # 論文に記載がないため推測: 初期チャンネル数を調整
        hand_input_channels = 1
        self.hand_encoder = nn.Sequential(
            nn.Conv2d(hand_input_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        
        # === 河エンコーダー ===
        # 河は(4, 24)→(4, 37, 24)のone-hot形式に変換後、畳み込み
        river_input_channels = NUM_PLAYERS  # 4プレイヤー
        self.river_encoder = nn.Sequential(
            nn.Conv2d(river_input_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        
        # === コンテキストエンコーダー ===
        # ドラ、メタ、マスクを結合して処理
        context_input_dim = self.dora_dim + self.meta_dim + self.mask_dim  # 5 + 8 + 37 = 50
        context_hidden = 128
        self.context_encoder = nn.Sequential(
            nn.Linear(context_input_dim, context_hidden),
            nn.ReLU(),
            nn.Linear(context_hidden, context_hidden),
            nn.ReLU(),
        )
        
        # === 特徴統合層 ===
        # 手牌特徴(128ch, 37x4) + 河特徴(128ch, 37x24)をリサイズして統合
        # + コンテキスト特徴をブロードキャスト
        # 論文に記載がないため推測: 最終的に統一した形状に変換
        
        # 固定サイズに変換（37 x 9 の特徴マップ）
        self.feature_height = NUM_CLASSES_37  # 37
        self.feature_width = 9  # 論文に記載がないため推測
        
        # 手牌特徴を変換（37x4 → 37x9）
        self.hand_resize = nn.Sequential(
            nn.Conv2d(128, output_channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_channels // 2),
            nn.ReLU(),
        )
        
        # 河特徴を変換（37x24 → 37x9）
        self.river_resize = nn.Sequential(
            nn.Conv2d(128, output_channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_channels // 2),
            nn.ReLU(),
        )
        
        # コンテキスト特徴を空間次元に拡張
        self.context_expand = nn.Linear(context_hidden, output_channels)
        
        # 最終統合
        # 手牌(128ch) + 河(128ch) + コンテキスト(256ch) = 512ch → output_channels
        self.fusion = nn.Sequential(
            nn.Conv2d(output_channels // 2 + output_channels // 2 + output_channels, 
                     output_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
        )
    
    def forward(
        self, 
        hand: torch.Tensor,      # (batch, 37)
        river: torch.Tensor,     # (batch, 4, 24)
        dora: torch.Tensor,      # (batch, 5)
        meta: torch.Tensor,      # (batch, 8)
        mask: torch.Tensor,      # (batch, 37)
    ) -> torch.Tensor:
        """
        特徴量を2D特徴マップに変換
        
        Returns:
            特徴マップ (batch, channels, 37, 9)
        """
        batch_size = hand.size(0)
        device = hand.device
        
        # === 手牌の2D変換 ===
        # 37次元のカウント → 37×4のone-hot的表現
        hand_2d = self._hand_to_2d(hand)  # (batch, 1, 37, 4)
        hand_feat = self.hand_encoder(hand_2d)  # (batch, 128, 37, 4)
        
        # 37x4 → 37x9 にリサイズ
        hand_feat = F.interpolate(hand_feat, size=(self.feature_height, self.feature_width), 
                                  mode='bilinear', align_corners=False)
        hand_feat = self.hand_resize(hand_feat)  # (batch, 128, 37, 9)
        
        # === 河の2D変換 ===
        # (batch, 4, 24) → (batch, 4, 37, 24) の埋め込み
        river_2d = self._river_to_2d(river)  # (batch, 4, 37, 24)
        river_feat = self.river_encoder(river_2d)  # (batch, 128, 37, 24)
        
        # 37x24 → 37x9 にリサイズ
        river_feat = F.interpolate(river_feat, size=(self.feature_height, self.feature_width),
                                   mode='bilinear', align_corners=False)
        river_feat = self.river_resize(river_feat)  # (batch, 128, 37, 9)
        
        # === コンテキスト特徴 ===
        context = torch.cat([dora, meta, mask], dim=1)  # (batch, 50)
        context_feat = self.context_encoder(context)  # (batch, 128)
        context_feat = self.context_expand(context_feat)  # (batch, 256)
        
        # 空間次元に拡張 (batch, 256) → (batch, 256, 37, 9)
        context_feat = context_feat.unsqueeze(-1).unsqueeze(-1)
        context_feat = context_feat.expand(-1, -1, self.feature_height, self.feature_width)
        
        # === 特徴統合 ===
        combined = torch.cat([hand_feat, river_feat, context_feat], dim=1)  # (batch, 512, 37, 9)
        output = self.fusion(combined)  # (batch, 256, 37, 9)
        
        return output
    
    def _hand_to_2d(self, hand: torch.Tensor) -> torch.Tensor:
        """
        手牌のカウントベクトルを2D形式に変換
        
        Args:
            hand: (batch, 37) 各牌種の枚数
        
        Returns:
            (batch, 1, 37, 4) の2D表現（各牌種の4枚分）
        """
        batch_size = hand.size(0)
        device = hand.device
        
        # 37×4の2D表現を作成
        hand_2d = torch.zeros(batch_size, 1, NUM_CLASSES_37, 4, device=device)
        
        # 各牌種の枚数をone-hot的に展開
        # 例: 枚数3 → [1, 1, 1, 0]
        for i in range(4):
            hand_2d[:, 0, :, i] = (hand > i).float()
        
        return hand_2d
    
    def _river_to_2d(self, river: torch.Tensor) -> torch.Tensor:
        """
        河のID列を2D埋め込み形式に変換
        
        Args:
            river: (batch, 4, 24) 4人の河（牌のクラスID、-1はパディング）
        
        Returns:
            (batch, 4, 37, 24) の2D表現
        """
        batch_size = river.size(0)
        device = river.device
        
        # 4人×37牌種×24巡の3Dテンソル
        river_2d = torch.zeros(batch_size, NUM_PLAYERS, NUM_CLASSES_37, MAX_RIVER_LEN, device=device)
        
        # 各位置の牌IDをone-hotに変換
        # river の値が 0-36 の場合にその位置を1にする
        river_long = river.long()
        
        for p in range(NUM_PLAYERS):
            for t in range(MAX_RIVER_LEN):
                # 有効な牌ID（0-36）のみ処理
                valid_mask = (river_long[:, p, t] >= 0) & (river_long[:, p, t] < NUM_CLASSES_37)
                if valid_mask.any():
                    valid_indices = valid_mask.nonzero(as_tuple=True)[0]
                    tile_ids = river_long[valid_mask, p, t]
                    river_2d[valid_indices, p, tile_ids, t] = 1.0
        
        return river_2d


# =============================================================================
# メインモデル: SuphxCNN
# =============================================================================

class SuphxCNN(nn.Module):
    """
    Suphx論文に基づくCNN打牌予測モデル
    
    【アーキテクチャ】
    1. 入力エンコーダー: 手牌/河/ドラ/メタ → 2D特徴マップ
    2. 50個のResidual Blocks（論文Section 3.1）
    3. 出力ヘッド: 37クラスの打牌確率分布
    
    【論文に記載がないため推測した項目】
    - チャンネル数: 256（一般的なResNet構造を参考）
    - カーネルサイズ: 3×3
    - 活性化関数: ReLU
    - 正規化: BatchNorm
    """
    
    def __init__(
        self,
        num_res_blocks: int = 50,    # 論文どおり50ブロック
        channels: int = 256,         # 論文に記載がないため推測
        num_classes: int = NUM_CLASSES_37,  # 出力クラス数
    ):
        """
        Args:
            num_res_blocks: Residual Blockの数（論文では50）
            channels: 畳み込み層のチャンネル数
            num_classes: 出力クラス数（37: 34牌種+赤3種）
        """
        super().__init__()
        
        self.num_res_blocks = num_res_blocks
        self.channels = channels
        self.num_classes = num_classes
        
        # === 入力エンコーダー ===
        self.encoder = FeatureEncoder(output_channels=channels)
        
        # === Residual Blocks ===
        # 論文: 50個のResidual Blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(channels) for _ in range(num_res_blocks)
        ])
        
        # === 出力ヘッド ===
        # プーリングなし（論文記載: 各列は意味を持つためプーリングしない）
        # 特徴マップを直接全結合層に接続
        
        # 特徴マップサイズ: (batch, 256, 37, 9)
        feature_size = channels * 37 * 9  # 256 * 37 * 9 = 85,248
        
        # 論文に記載がないため推測: 段階的に次元削減
        self.output_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_size, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),  # 論文に記載がないため推測
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        
        # 重みの初期化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """重みの初期化（論文に記載がないため標準的な初期化を使用）"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # He初期化（ReLU用）
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        hand: torch.Tensor,      # (batch, 37)
        river: torch.Tensor,     # (batch, 4, 24)
        dora: torch.Tensor,      # (batch, 5)
        meta: torch.Tensor,      # (batch, 8)
        mask: torch.Tensor,      # (batch, 37)
    ) -> torch.Tensor:
        """
        順伝播
        
        Args:
            hand: 手牌 (batch, 37)
            river: 河 (batch, 4, 24)
            dora: ドラ表示牌 (batch, 5)
            meta: メタ情報 (batch, 8)
            mask: 合法手マスク (batch, 37)
        
        Returns:
            打牌確率のlogits (batch, 37)
        """
        # 入力エンコード
        x = self.encoder(hand, river, dora, meta, mask)  # (batch, 256, 37, 9)
        
        # Residual Blocks
        for res_block in self.res_blocks:
            x = res_block(x)
        
        # 出力ヘッド
        logits = self.output_head(x)  # (batch, 37)
        
        return logits
    
    def predict_proba(
        self,
        hand: torch.Tensor,
        river: torch.Tensor,
        dora: torch.Tensor,
        meta: torch.Tensor,
        mask: torch.Tensor,
        apply_mask: bool = True,
    ) -> torch.Tensor:
        """
        打牌確率を予測（ソフトマックス適用済み）
        
        Args:
            hand, river, dora, meta, mask: 入力特徴量
            apply_mask: Trueの場合、合法手以外の確率を0にする
        
        Returns:
            打牌確率 (batch, 37)
        """
        logits = self.forward(hand, river, dora, meta, mask)
        
        if apply_mask:
            # 不正な手の確率を極小値に設定
            logits = logits.masked_fill(mask == 0, float('-inf'))
        
        proba = F.softmax(logits, dim=-1)
        return proba
    
    def get_discard(
        self,
        hand: torch.Tensor,
        river: torch.Tensor,
        dora: torch.Tensor,
        meta: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        最も確率の高い打牌を予測
        
        Returns:
            打牌クラスID (batch,)
        """
        proba = self.predict_proba(hand, river, dora, meta, mask, apply_mask=True)
        return proba.argmax(dim=-1)


# =============================================================================
# 軽量版モデル（デバッグ・検証用）
# =============================================================================

class SuphxCNNLight(SuphxCNN):
    """
    軽量版SuphxCNN（デバッグ・高速実験用）
    
    Residual Blockの数を削減し、高速に動作する。
    """
    
    def __init__(
        self,
        num_res_blocks: int = 10,    # 50→10に削減
        channels: int = 128,         # 256→128に削減
        num_classes: int = NUM_CLASSES_37,
    ):
        # 親クラスの__init__を呼ばずに独自に構築
        nn.Module.__init__(self)
        
        self.num_res_blocks = num_res_blocks
        self.channels = channels
        self.num_classes = num_classes
        
        # 入力エンコーダー
        self.encoder = FeatureEncoder(output_channels=channels)
        
        # Residual Blocks（削減版）
        self.res_blocks = nn.ModuleList([
            ResidualBlock(channels) for _ in range(num_res_blocks)
        ])
        
        # 出力ヘッド
        feature_size = channels * 37 * 9
        self.output_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        
        self._initialize_weights()


# =============================================================================
# モデル情報・ユーティリティ
# =============================================================================

def count_parameters(model: nn.Module) -> int:
    """モデルのパラメータ数をカウント"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: nn.Module) -> Dict:
    """モデルの情報を取得"""
    total_params = count_parameters(model)
    
    info = {
        'total_params': total_params,
        'total_params_human': f'{total_params:,}',
    }
    
    if hasattr(model, 'num_res_blocks'):
        info['num_res_blocks'] = model.num_res_blocks
    if hasattr(model, 'channels'):
        info['channels'] = model.channels
    if hasattr(model, 'num_classes'):
        info['num_classes'] = model.num_classes
    
    return info


# =============================================================================
# テスト
# =============================================================================

def run_self_tests():
    """自己検査を実行"""
    print("[SuphxCNN] 自己検査開始...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # テストデータ作成
    batch_size = 4
    hand = torch.randn(batch_size, 37).to(device)
    river = torch.randn(batch_size, 4, 24).to(device)
    dora = torch.randn(batch_size, 5).to(device)
    meta = torch.randn(batch_size, 8).to(device)
    mask = torch.ones(batch_size, 37).to(device)
    
    # 軽量版モデルでテスト
    print("Testing SuphxCNNLight...")
    model_light = SuphxCNNLight().to(device)
    info = get_model_info(model_light)
    print(f"  Parameters: {info['total_params_human']}")
    print(f"  ResBlocks: {info['num_res_blocks']}, Channels: {info['channels']}")
    
    # フォワードパス
    with torch.no_grad():
        logits = model_light(hand, river, dora, meta, mask)
        proba = model_light.predict_proba(hand, river, dora, meta, mask)
        discard = model_light.get_discard(hand, river, dora, meta, mask)
    
    assert logits.shape == (batch_size, 37), f"Logits shape: {logits.shape}"
    assert proba.shape == (batch_size, 37), f"Proba shape: {proba.shape}"
    assert discard.shape == (batch_size,), f"Discard shape: {discard.shape}"
    assert torch.allclose(proba.sum(dim=1), torch.ones(batch_size, device=device), atol=1e-5), "Proba sum != 1"
    
    print(f"  Logits shape: {logits.shape}")
    print(f"  Proba shape: {proba.shape}")
    print(f"  Discard shape: {discard.shape}")
    print("  ✓ SuphxCNNLight test passed")
    
    # フルモデルの情報（メモリ確認のため作成のみ）
    print("\nTesting SuphxCNN (full model)...")
    model_full = SuphxCNN().to(device)
    info_full = get_model_info(model_full)
    print(f"  Parameters: {info_full['total_params_human']}")
    print(f"  ResBlocks: {info_full['num_res_blocks']}, Channels: {info_full['channels']}")
    
    with torch.no_grad():
        logits_full = model_full(hand, river, dora, meta, mask)
    
    assert logits_full.shape == (batch_size, 37), f"Full model logits shape: {logits_full.shape}"
    print(f"  Logits shape: {logits_full.shape}")
    print("  ✓ SuphxCNN (full) test passed")
    
    print("\n[SuphxCNN] 全テスト通過")
    return True


if __name__ == "__main__":
    run_self_tests()


