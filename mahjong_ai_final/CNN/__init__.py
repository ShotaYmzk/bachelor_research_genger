"""
Suphx論文に基づくCNN打牌予測モデル

【モジュール構成】
- model.py: SuphxCNN, SuphxCNNLight モデル定義
- train.py: 学習スクリプト
- inference.py: 推論インターフェース

【使用例】
    # モデル作成
    from CNN.model import SuphxCNN, SuphxCNNLight
    model = SuphxCNN()  # 論文通りの50 ResBlocks
    model = SuphxCNNLight()  # 軽量版 10 ResBlocks
    
    # 学習
    python -m CNN.train --epochs 30
    python -m CNN.train --light --epochs 10  # 軽量版
    
    # 推論
    from CNN.inference import SuphxPredictor
    predictor = SuphxPredictor("output/cnn/best_model.pth")
    proba = predictor.predict(hand, river, dora, meta, mask)
"""

from CNN.model import SuphxCNN, SuphxCNNLight, ResidualBlock, get_model_info
from CNN.inference import SuphxPredictor, class37_to_tile_name, format_prediction

__all__ = [
    'SuphxCNN',
    'SuphxCNNLight',
    'ResidualBlock',
    'get_model_info',
    'SuphxPredictor',
    'class37_to_tile_name',
    'format_prediction',
]


