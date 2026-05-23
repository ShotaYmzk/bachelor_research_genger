"""
統計データクラス

分析結果を格納するためのデータクラスを定義。
"""

from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, List, Tuple


@dataclass
class AnalysisResult:
    """分析結果を格納するクラス"""
    
    # =========================
    # 基本統計
    # =========================
    total_games: int = 0  # 総対局数（半荘数）
    total_rounds: int = 0  # 総局数
    total_hands: int = 0  # 延べ配牌数 (4人×局数)
    
    # =========================
    # 和了統計
    # =========================
    total_agari: int = 0  # 和了回数
    total_tsumo: int = 0  # ツモ和了
    total_ron: int = 0  # ロン和了
    
    # =========================
    # 放銃統計
    # =========================
    total_houjuu: int = 0  # 放銃回数
    houjuu_points: List[int] = field(default_factory=list)  # 放銃打点リスト
    houjuu_details: List[Dict] = field(default_factory=list)  # 放銃詳細（役満など）
    
    # =========================
    # 流局統計
    # =========================
    total_ryuukyoku: int = 0  # 流局回数
    ryuukyoku_types: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # =========================
    # リーチ統計
    # =========================
    total_reach: int = 0  # リーチ回数
    total_reach_agari: int = 0  # リーチ和了回数
    reach_turn_distribution: Dict[int, int] = field(default_factory=lambda: defaultdict(int))  # リーチ巡目分布
    
    # =========================
    # 副露統計
    # =========================
    total_naki_opportunities: int = 0  # 配牌を受けた回数
    total_naki_players: int = 0  # 鳴いたプレイヤー延べ数
    naki_type_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))  # 副露タイプ別
    
    # =========================
    # シャンテン統計
    # =========================
    haipai_shanten: Dict[int, int] = field(default_factory=lambda: defaultdict(int))  # 配牌シャンテン分布
    junme_shanten_sum: Dict[int, float] = field(default_factory=lambda: defaultdict(float))  # 巡目別シャンテン合計
    junme_shanten_count: Dict[int, int] = field(default_factory=lambda: defaultdict(int))  # 巡目別サンプル数
    
    # =========================
    # 役統計
    # =========================
    yaku_counts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))  # 役番号→出現回数
    yaku_han_total: Dict[int, int] = field(default_factory=lambda: defaultdict(int))  # 役番号→合計翻数
    
    # =========================
    # 和了牌（待ち）統計
    # =========================
    machi_counts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))  # 和了牌（34形式）→回数
    
    # =========================
    # 打点統計
    # =========================
    agari_points: List[int] = field(default_factory=list)  # 和了打点リスト
    agari_points_tsumo: List[int] = field(default_factory=list)  # ツモ和了打点
    agari_points_ron: List[int] = field(default_factory=list)  # ロン和了打点
    
    # =========================
    # 高打点詳細（倍満以上）
    # =========================
    high_value_agari: List[Dict] = field(default_factory=list)  # 高打点和了の詳細
    
    # =========================
    # ドラ統計
    # =========================
    dora_total: int = 0  # ドラ合計枚数
    uradora_total: int = 0  # 裏ドラ合計枚数
    akadora_total: int = 0  # 赤ドラ合計枚数
    
    # =========================
    # 親子別統計
    # =========================
    dealer_agari: int = 0  # 親の和了回数
    non_dealer_agari: int = 0  # 子の和了回数
    
    # =========================
    # 巡目別統計
    # =========================
    agari_turn_distribution: Dict[int, int] = field(default_factory=lambda: defaultdict(int))  # 和了巡目分布
    
    def merge(self, other: 'AnalysisResult') -> None:
        """別の結果をマージ"""
        self.total_games += other.total_games
        self.total_rounds += other.total_rounds
        self.total_hands += other.total_hands
        
        self.total_agari += other.total_agari
        self.total_tsumo += other.total_tsumo
        self.total_ron += other.total_ron
        
        self.total_houjuu += other.total_houjuu
        self.houjuu_points.extend(other.houjuu_points)
        self.houjuu_details.extend(other.houjuu_details)
        
        self.total_ryuukyoku += other.total_ryuukyoku
        for k, v in other.ryuukyoku_types.items():
            self.ryuukyoku_types[k] += v
        
        self.total_reach += other.total_reach
        self.total_reach_agari += other.total_reach_agari
        for k, v in other.reach_turn_distribution.items():
            self.reach_turn_distribution[k] += v
        
        self.total_naki_opportunities += other.total_naki_opportunities
        self.total_naki_players += other.total_naki_players
        for k, v in other.naki_type_counts.items():
            self.naki_type_counts[k] += v
        
        for k, v in other.haipai_shanten.items():
            self.haipai_shanten[k] += v
        for k, v in other.junme_shanten_sum.items():
            self.junme_shanten_sum[k] += v
        for k, v in other.junme_shanten_count.items():
            self.junme_shanten_count[k] += v
        
        for k, v in other.yaku_counts.items():
            self.yaku_counts[k] += v
        for k, v in other.yaku_han_total.items():
            self.yaku_han_total[k] += v
        
        for k, v in other.machi_counts.items():
            self.machi_counts[k] += v
        
        self.agari_points.extend(other.agari_points)
        self.agari_points_tsumo.extend(other.agari_points_tsumo)
        self.agari_points_ron.extend(other.agari_points_ron)
        
        self.high_value_agari.extend(other.high_value_agari)
        
        self.dora_total += other.dora_total
        self.uradora_total += other.uradora_total
        self.akadora_total += other.akadora_total
        
        self.dealer_agari += other.dealer_agari
        self.non_dealer_agari += other.non_dealer_agari
        
        for k, v in other.agari_turn_distribution.items():
            self.agari_turn_distribution[k] += v


@dataclass
class RoundStatistics:
    """局ごとの統計（一時的なデータ）"""
    round_wind: int = 0  # 場風（0=東, 1=南）
    round_num: int = 0  # 局番号（0-3）
    honba: int = 0  # 本場
    dealer: int = 0  # 親
    
    # 各プレイヤーの状態
    player_hands: Dict[int, List[int]] = field(default_factory=dict)  # 手牌
    player_melds: Dict[int, List] = field(default_factory=dict)  # 副露
    player_discards: Dict[int, List[int]] = field(default_factory=dict)  # 捨て牌
    player_reached: Dict[int, bool] = field(default_factory=dict)  # リーチ状態
    player_reach_turn: Dict[int, int] = field(default_factory=dict)  # リーチ巡目
    
    current_turn: Dict[int, int] = field(default_factory=dict)  # 各プレイヤーの巡目



