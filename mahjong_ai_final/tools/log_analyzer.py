#!/usr/bin/env python3
"""
天鳳牌譜ログ分析スクリプト

2023年の牌譜データを分析し、以下の統計を出力:
- 副露率
- 配牌時シャンテン数
- 放銃打点分布
- 和了役出現率
- 巡目ごとのシャンテン数推移
"""

import os
import sys
import glob
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from pathlib import Path

# 親ディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))

from mahjong.shanten import Shanten
from mahjong.tile import TilesConverter
from utils.xml_parser import parse_tenhou_xml, GameMeta, RoundData

# =============================================================================
# 天鳳役番号定義
# =============================================================================
YAKU_NAMES = {
    0: "門前清自摸和",
    1: "立直",
    2: "一発",
    3: "槍槓",
    4: "嶺上開花",
    5: "海底摸月",
    6: "河底撈魚",
    7: "平和",
    8: "断么九",
    9: "一盃口",
    10: "役牌(自風)",
    11: "役牌(場風)",
    12: "役牌(白)",
    13: "役牌(發)",
    14: "役牌(中)",
    15: "二盃口",
    16: "七対子",
    17: "混全帯幺九",
    18: "一気通貫",
    19: "三色同順",
    20: "混老頭",
    21: "三色同刻",
    22: "三槓子",
    23: "対々和",
    24: "三暗刻",
    25: "小三元",
    26: "混一色",
    27: "純全帯幺九",
    28: "二盃口",
    29: "清一色",
    30: "人和",
    # 役満
    32: "天和",
    33: "地和",
    34: "大三元",
    35: "四暗刻",
    36: "字一色",
    37: "緑一色",
    38: "清老頭",
    39: "九蓮宝燈",
    40: "国士無双",
    41: "大四喜",
    42: "小四喜",
    43: "四槓子",
    # ダブル役満
    44: "純正九蓮宝燈",
    45: "四暗刻単騎",
    46: "国士無双十三面待ち",
    47: "大四喜",
    # ドラ関連
    52: "ドラ",
    53: "裏ドラ",
    54: "赤ドラ",
}

# 分析対象役カテゴリ
ANALYSIS_YAKU = {
    "一発": [2],
    "断幺": [8],
    "平和": [7],
    "七対": [16],
    "対々": [23],
    "一色": [26, 29],  # 混一色、清一色
    "役牌": [10, 11, 12, 13, 14],
    "ドラ": [52],
    "赤": [54],
}


@dataclass
class AnalysisResult:
    """分析結果を格納するクラス"""
    # 総数
    total_rounds: int = 0
    total_hands: int = 0  # 延べ配牌数 (4人×局数)
    
    # 副露統計
    total_naki_opportunities: int = 0  # 配牌を受けた回数（鳴き機会）
    total_naki_players: int = 0  # 鳴いたプレイヤー延べ数
    
    # 和了統計
    total_agari: int = 0
    total_tsumo: int = 0
    total_ron: int = 0
    total_houjuu: int = 0  # 放銃回数
    
    # 流局統計
    total_ryuukyoku: int = 0
    
    # リーチ統計
    total_reach: int = 0
    total_reach_agari: int = 0
    
    # 配牌シャンテン分布
    haipai_shanten: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    
    # 巡目別シャンテン数（累計用）
    junme_shanten_sum: Dict[int, float] = field(default_factory=lambda: defaultdict(float))
    junme_shanten_count: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    
    # 役出現回数
    yaku_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    
    # 打点分布
    agari_points: List[int] = field(default_factory=list)
    houjuu_points: List[int] = field(default_factory=list)
    
    # ドラ統計
    dora_total: int = 0
    uradora_total: int = 0
    akadora_total: int = 0


def tile136_to_34(tile136: int) -> int:
    """136形式の牌番号を34形式に変換"""
    return tile136 // 4


def hand136_to_34array(hand136: List[int]) -> List[int]:
    """136形式の手牌リストを34形式の配列に変換"""
    tiles34 = [0] * 34
    for tile in hand136:
        tiles34[tile136_to_34(tile)] += 1
    return tiles34


def calculate_shanten(hand136: List[int]) -> int:
    """手牌のシャンテン数を計算"""
    if len(hand136) < 13:
        return 8  # 不正な手牌
    
    shanten_calc = Shanten()
    tiles34 = hand136_to_34array(hand136)
    
    return shanten_calc.calculate_shanten(tiles34)


def parse_naki_meld(m_value: int) -> Dict:
    """
    副露コード(m属性)を解析
    
    副露の種類:
    - チー: (m & 0x0004) != 0
    - ポン: (m & 0x0008) != 0
    - 加槓: (m & 0x0010) != 0
    - 大明槓: (m & 0x0004) == 0 && (m & 0x0008) == 0 && (m & 0x0010) == 0
    - 暗槓: (m & 0x0004) == 0 && (m & 0x0008) == 0 && (m & 0x0010) != 0 の一部
    """
    result = {
        'type': 'unknown',
        'from_player': m_value & 0x0003,  # 誰から鳴いたか (0-2: 相対位置)
    }
    
    if m_value & 0x0004:  # チー
        result['type'] = 'chi'
    elif m_value & 0x0008:  # ポン
        result['type'] = 'pon'
    elif m_value & 0x0010:  # 加槓
        result['type'] = 'kakan'
    else:
        # 大明槓 or 暗槓
        if result['from_player'] == 0:
            result['type'] = 'ankan'
        else:
            result['type'] = 'daiminkan'
    
    return result


def parse_yaku_list(yaku_str: str) -> List[Tuple[int, int]]:
    """
    AGARI要素のyaku属性を解析
    形式: "役番号,翻数,役番号,翻数,..."
    """
    if not yaku_str:
        return []
    
    parts = yaku_str.split(',')
    result = []
    
    for i in range(0, len(parts) - 1, 2):
        try:
            yaku_id = int(parts[i])
            han = int(parts[i + 1])
            result.append((yaku_id, han))
        except (ValueError, IndexError):
            continue
    
    return result


def analyze_round(round_data: RoundData, result: AnalysisResult):
    """
    1局のデータを分析
    """
    # 配牌シャンテン計算
    for player_id in range(4):
        hand = round_data.initial_hands[player_id]
        if hand and len(hand) >= 13:
            shanten = calculate_shanten(hand)
            result.haipai_shanten[shanten] += 1
            result.total_hands += 1
            
            # 配牌時（巡目0）のシャンテン記録
            result.junme_shanten_sum[0] += shanten
            result.junme_shanten_count[0] += 1
    
    # 各プレイヤーの状態追跡
    player_hands = {i: list(round_data.initial_hands[i]) for i in range(4)}
    player_naki = {i: [] for i in range(4)}  # 副露した面子
    player_reached = {i: False for i in range(4)}
    
    # 巡目追跡
    junme = {i: 0 for i in range(4)}  # 各プレイヤーの巡目
    tsumo_tags = {'T': 0, 'U': 1, 'V': 2, 'W': 3}
    discard_tags = {'D': 0, 'E': 1, 'F': 2, 'G': 3}
    
    # イベント処理
    for event in round_data.events:
        tag = event['tag']
        attrib = event['attrib']
        
        # ツモ
        if tag in tsumo_tags:
            player_id = tsumo_tags[tag]
            # タグ名自体が数字を含む場合を処理 (例: T52 → tag='T', 52が含まれている)
            # 実際には event['tag'] には 'T52' などが入っている
            pass  # 単純なツモイベントは追跡のみ
        
        # より正確なツモ・打牌追跡
        for prefix, player_id in tsumo_tags.items():
            if tag.startswith(prefix) and len(tag) > 1:
                try:
                    tile = int(tag[1:])
                    player_hands[player_id].append(tile)
                    junme[player_id] += 1
                    
                    # 巡目シャンテン記録（14巡目まで）
                    current_junme = junme[player_id]
                    if 1 <= current_junme <= 14 and not player_naki[player_id]:
                        # 門前の場合のみシャンテン計算
                        if len(player_hands[player_id]) >= 13:
                            shanten = calculate_shanten(player_hands[player_id][:13])
                            result.junme_shanten_sum[current_junme] += shanten
                            result.junme_shanten_count[current_junme] += 1
                except ValueError:
                    pass
        
        for prefix, player_id in discard_tags.items():
            if tag.startswith(prefix) and len(tag) > 1:
                try:
                    tile = int(tag[1:])
                    # 手牌から削除（同じ牌があれば）
                    tile34 = tile136_to_34(tile)
                    for i, t in enumerate(player_hands[player_id]):
                        if tile136_to_34(t) == tile34:
                            player_hands[player_id].pop(i)
                            break
                except ValueError:
                    pass
        
        # 副露
        if tag == 'N':
            who = int(attrib.get('who', 0))
            m_value = int(attrib.get('m', 0))
            meld = parse_naki_meld(m_value)
            
            if meld['type'] != 'ankan':  # 暗槓以外は鳴き
                player_naki[who].append(meld)
        
        # リーチ
        if tag == 'REACH':
            who = int(attrib.get('who', 0))
            step = int(attrib.get('step', 0))
            if step == 2:  # リーチ成立
                player_reached[who] = True
                result.total_reach += 1
        
        # 和了
        if tag == 'AGARI':
            result.total_agari += 1
            
            who = int(attrib.get('who', 0))
            from_who = int(attrib.get('fromWho', 0))
            
            # ツモ or ロン
            if who == from_who:
                result.total_tsumo += 1
            else:
                result.total_ron += 1
                result.total_houjuu += 1
            
            # 点数
            ten_parts = attrib.get('ten', '0,0,0').split(',')
            if len(ten_parts) >= 2:
                try:
                    points = int(ten_parts[1])
                    result.agari_points.append(points)
                    if who != from_who:
                        result.houjuu_points.append(points)
                except ValueError:
                    pass
            
            # リーチ和了
            if player_reached[who]:
                result.total_reach_agari += 1
            
            # 役解析
            yaku_list = parse_yaku_list(attrib.get('yaku', ''))
            
            for yaku_id, han in yaku_list:
                yaku_name = YAKU_NAMES.get(yaku_id, f"Unknown({yaku_id})")
                result.yaku_counts[yaku_name] += 1
                
                # ドラ枚数
                if yaku_id == 52:
                    result.dora_total += han
                elif yaku_id == 53:
                    result.uradora_total += han
                elif yaku_id == 54:
                    result.akadora_total += han
        
        # 流局
        if tag == 'RYUUKYOKU':
            result.total_ryuukyoku += 1
    
    # 副露率計算用カウント
    result.total_naki_opportunities += 4  # 4人×1局
    for player_id in range(4):
        if player_naki[player_id]:  # 1回でも鳴いていれば
            result.total_naki_players += 1


def analyze_xml_files(xml_dir: str, limit: int = None) -> AnalysisResult:
    """
    ディレクトリ内の全XMLファイルを分析
    """
    result = AnalysisResult()
    
    xml_files = sorted(glob.glob(os.path.join(xml_dir, '*.xml')))
    
    if limit:
        xml_files = xml_files[:limit]
    
    total_files = len(xml_files)
    print(f"分析対象: {total_files} ファイル")
    
    for i, xml_path in enumerate(xml_files):
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  処理中: {i + 1}/{total_files} ({(i+1)/total_files*100:.1f}%)")
        
        try:
            meta, rounds = parse_tenhou_xml(xml_path)
            
            # 三麻は除外（四麻のみ分析）
            if meta.is_sanma:
                continue
            
            for round_data in rounds:
                result.total_rounds += 1
                analyze_round(round_data, result)
                
        except Exception as e:
            print(f"  エラー: {xml_path} - {e}")
            continue
    
    return result


def generate_report_text(result: AnalysisResult) -> str:
    """
    分析結果をレポートテキストとして生成
    """
    lines = []
    
    def p(text=""):
        lines.append(text)
    
    p("=" * 60)
    p("    天鳳牌譜分析レポート (2023年)")
    p("=" * 60)
    
    # 基本統計
    p("\n【基本統計】")
    p(f"  総局数: {result.total_rounds:,} 局")
    p(f"  総配牌数: {result.total_hands:,} 回")
    p(f"  和了数: {result.total_agari:,} 回")
    p(f"    - ツモ: {result.total_tsumo:,} 回 ({result.total_tsumo/max(result.total_agari,1)*100:.1f}%)")
    p(f"    - ロン: {result.total_ron:,} 回 ({result.total_ron/max(result.total_agari,1)*100:.1f}%)")
    p(f"  流局数: {result.total_ryuukyoku:,} 回")
    
    # 副露率
    p("\n【副露率】")
    naki_rate = result.total_naki_players / max(result.total_naki_opportunities, 1) * 100
    p(f"  副露率: {naki_rate:.2f}%")
    p(f"    (鳴いたプレイヤー: {result.total_naki_players:,} / 機会: {result.total_naki_opportunities:,})")
    
    # リーチ統計
    p("\n【リーチ統計】")
    reach_agari_rate = result.total_reach_agari / max(result.total_reach, 1) * 100
    p(f"  リーチ回数: {result.total_reach:,} 回")
    p(f"  リーチ和了率: {reach_agari_rate:.2f}%")
    
    # 配牌シャンテン分布
    p("\n【配牌時シャンテン分布】")
    total_haipai = sum(result.haipai_shanten.values())
    avg_haipai_shanten = sum(s * c for s, c in result.haipai_shanten.items()) / max(total_haipai, 1)
    p(f"  平均シャンテン数: {avg_haipai_shanten:.2f}")
    for shanten in sorted(result.haipai_shanten.keys()):
        count = result.haipai_shanten[shanten]
        pct = count / max(total_haipai, 1) * 100
        bar = "#" * int(pct / 2)
        shanten_str = "聴牌" if shanten == 0 else f"{shanten}向聴"
        p(f"    {shanten_str}: {count:,} ({pct:5.1f}%) {bar}")
    
    # 巡目別シャンテン数
    p("\n【巡目別平均シャンテン数】")
    p("  巡目  |  平均  |  サンプル数")
    p("  " + "-" * 35)
    for junme in range(15):
        if result.junme_shanten_count[junme] > 0:
            avg = result.junme_shanten_sum[junme] / result.junme_shanten_count[junme]
            count = result.junme_shanten_count[junme]
            junme_str = "配牌" if junme == 0 else f"{junme:2d}巡目"
            bar = "=" * int(avg * 5)
            p(f"  {junme_str} |  {avg:.2f}  |  {count:,} {bar}")
    
    # 放銃打点
    p("\n【放銃打点分布】")
    if result.houjuu_points:
        avg_houjuu = sum(result.houjuu_points) / len(result.houjuu_points)
        p(f"  放銃回数: {len(result.houjuu_points):,} 回")
        p(f"  平均放銃打点: {avg_houjuu:,.0f} 点")
        
        # 打点帯分布
        ranges = [
            (0, 2000, "~2000点"),
            (2000, 4000, "2000~4000点"),
            (4000, 8000, "4000~8000点"),
            (8000, 12000, "8000~12000点"),
            (12000, 18000, "満貫"),
            (18000, 24000, "跳満"),
            (24000, float('inf'), "倍満以上"),
        ]
        
        p("  打点分布:")
        for low, high, label in ranges:
            count = sum(1 for pt in result.houjuu_points if low <= pt < high)
            pct = count / max(len(result.houjuu_points), 1) * 100
            bar = "#" * int(pct / 3)
            p(f"    {label:12s}: {count:5,} ({pct:5.1f}%) {bar}")
    
    # 和了役
    p("\n【和了役出現率】")
    p("  ※和了回数に対する出現率")
    
    # カテゴリ別
    p("\n  [主要役カテゴリ]")
    for category, yaku_ids in ANALYSIS_YAKU.items():
        count = 0
        for yid in yaku_ids:
            yaku_name = YAKU_NAMES.get(yid, "")
            count += result.yaku_counts.get(yaku_name, 0)
        rate = count / max(result.total_agari, 1) * 100
        bar = "#" * int(rate / 2)
        p(f"    {category:8s}: {count:6,} ({rate:5.1f}%) {bar}")
    
    # 全役ランキング
    p("\n  [役出現ランキング TOP20]")
    sorted_yaku = sorted(result.yaku_counts.items(), key=lambda x: x[1], reverse=True)
    for i, (yaku_name, count) in enumerate(sorted_yaku[:20], 1):
        rate = count / max(result.total_agari, 1) * 100
        p(f"    {i:2d}. {yaku_name:12s}: {count:6,} ({rate:5.1f}%)")
    
    # ドラ統計
    p("\n【ドラ統計】")
    p(f"  ドラ合計: {result.dora_total:,} 枚 (平均 {result.dora_total/max(result.total_agari,1):.2f}枚/和了)")
    p(f"  裏ドラ合計: {result.uradora_total:,} 枚 (平均 {result.uradora_total/max(result.total_reach_agari,1):.2f}枚/リーチ和了)")
    p(f"  赤ドラ合計: {result.akadora_total:,} 枚 (平均 {result.akadora_total/max(result.total_agari,1):.2f}枚/和了)")
    
    p("\n" + "=" * 60)
    
    return "\n".join(lines)


def main():
    """メイン関数"""
    import datetime
    
    # 2023年のログディレクトリ
    xml_dir = "/home/ubuntu/Documents/xml_logs_2023"
    output_dir = "/home/ubuntu/Documents/mahjong_ai_final/logs"
    
    # 出力ファイル名（タイムスタンプ付き）
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"analysis_2023_{timestamp}.txt")
    log_file = os.path.join(output_dir, f"analysis_2023_{timestamp}.log")
    
    # ログファイルを開く
    os.makedirs(output_dir, exist_ok=True)
    
    def log(msg):
        """進捗ログを出力"""
        timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp_str}] {msg}"
        print(log_line)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(log_line + "\n")
    
    if not os.path.exists(xml_dir):
        log(f"エラー: ディレクトリが見つかりません: {xml_dir}")
        return
    
    log("=" * 50)
    log("天鳳牌譜ログ分析ツール 開始")
    log(f"入力: {xml_dir}")
    log(f"出力: {output_file}")
    log("=" * 50)
    
    # XMLファイル一覧取得
    xml_files = sorted(glob.glob(os.path.join(xml_dir, '*.xml')))
    total_files = len(xml_files)
    log(f"分析対象: {total_files} ファイル")
    
    # 分析実行
    result = AnalysisResult()
    
    for i, xml_path in enumerate(xml_files):
        if (i + 1) % 10 == 0 or i == 0 or (i + 1) == total_files:
            log(f"  処理中: {i + 1}/{total_files} ({(i+1)/total_files*100:.1f}%)")
        
        try:
            meta, rounds = parse_tenhou_xml(xml_path)
            
            # 三麻は除外（四麻のみ分析）
            if meta.is_sanma:
                continue
            
            for round_data in rounds:
                result.total_rounds += 1
                analyze_round(round_data, result)
                
        except Exception as e:
            log(f"  エラー: {os.path.basename(xml_path)} - {e}")
            continue
    
    log("分析完了。レポート生成中...")
    
    # レポート生成・保存
    report_text = generate_report_text(result)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    log(f"レポート保存完了: {output_file}")
    
    # コンソールにも出力
    print("\n" + report_text)
    
    log("全処理完了")


if __name__ == "__main__":
    main()





