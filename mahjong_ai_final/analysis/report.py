"""
レポート生成モジュール

分析結果を各種フォーマットで出力する。
"""

from typing import List, Dict, Any
from collections import defaultdict

from .constants import (
    YAKU_NAMES, YAKU_CATEGORIES, TILE_NAMES,
    POINT_RANGES, POINT_RANGES_SIMPLE, tile34_to_name
)
from .statistics import AnalysisResult


def generate_report(result: AnalysisResult, year: str = "2023") -> str:
    """
    分析結果をテキストレポートとして生成
    """
    lines = []
    
    def p(text=""):
        lines.append(text)
    
    def section(title):
        p("")
        p("=" * 60)
        p(f"  {title}")
        p("=" * 60)
    
    def subsection(title):
        p("")
        p(f"【{title}】")
    
    # ヘッダー
    p("=" * 70)
    p(f"        天鳳牌譜分析レポート ({year}年)")
    p("=" * 70)
    
    # =========================
    # 基本統計
    # =========================
    subsection("基本統計")
    p(f"  総対局数（半荘）: {result.total_games:,} 回")
    p(f"  総局数: {result.total_rounds:,} 局")
    p(f"  総配牌数: {result.total_hands:,} 回")
    
    # 和了率
    agari_rate = result.total_agari / max(result.total_rounds, 1) * 100
    p(f"  和了数: {result.total_agari:,} 回 (局あたり {agari_rate:.2f}%)")
    
    if result.total_agari > 0:
        tsumo_rate = result.total_tsumo / result.total_agari * 100
        ron_rate = result.total_ron / result.total_agari * 100
        p(f"    - ツモ: {result.total_tsumo:,} 回 ({tsumo_rate:.2f}%)")
        p(f"    - ロン: {result.total_ron:,} 回 ({ron_rate:.2f}%)")
    
    # 流局
    ryuukyoku_rate = result.total_ryuukyoku / max(result.total_rounds, 1) * 100
    p(f"  流局数: {result.total_ryuukyoku:,} 回 ({ryuukyoku_rate:.2f}%)")
    
    # =========================
    # 副露統計
    # =========================
    subsection("副露統計")
    naki_rate = result.total_naki_players / max(result.total_naki_opportunities, 1) * 100
    p(f"  副露率: {naki_rate:.2f}%")
    p(f"    (鳴いたプレイヤー: {result.total_naki_players:,} / 機会: {result.total_naki_opportunities:,})")
    
    if result.naki_type_counts:
        p("")
        p("  副露タイプ別:")
        total_naki = sum(result.naki_type_counts.values())
        type_names = {
            'chi': 'チー',
            'pon': 'ポン', 
            'daiminkan': '大明槓',
            'kakan': '加槓',
            'ankan': '暗槓',
        }
        for naki_type in ['chi', 'pon', 'daiminkan', 'kakan', 'ankan']:
            count = result.naki_type_counts.get(naki_type, 0)
            if count > 0:
                pct = count / total_naki * 100
                name = type_names.get(naki_type, naki_type)
                p(f"    {name:8s}: {count:,} ({pct:.2f}%)")
    
    # =========================
    # リーチ統計
    # =========================
    subsection("リーチ統計")
    reach_rate = result.total_reach / max(result.total_rounds, 1) * 100
    p(f"  リーチ回数: {result.total_reach:,} 回 (局あたり {reach_rate:.2f}%)")
    
    reach_agari_rate = result.total_reach_agari / max(result.total_reach, 1) * 100
    p(f"  リーチ和了率: {reach_agari_rate:.2f}%")
    
    if result.reach_turn_distribution:
        p("")
        p("  リーチ巡目分布:")
        total_reach = sum(result.reach_turn_distribution.values())
        for turn in sorted(result.reach_turn_distribution.keys()):
            if turn <= 18:
                count = result.reach_turn_distribution[turn]
                pct = count / total_reach * 100
                bar = "#" * int(pct / 2)
                p(f"    {turn:2d}巡目: {count:7,} ({pct:5.2f}%) {bar}")
    
    # =========================
    # 配牌シャンテン分布
    # =========================
    subsection("配牌時シャンテン分布")
    total_haipai = sum(result.haipai_shanten.values())
    if total_haipai > 0:
        avg_shanten = sum(s * c for s, c in result.haipai_shanten.items()) / total_haipai
        p(f"  平均シャンテン数: {avg_shanten:.4f}")
        p("")
        for shanten in sorted(result.haipai_shanten.keys()):
            count = result.haipai_shanten[shanten]
            pct = count / total_haipai * 100
            bar = "#" * int(pct / 2)
            shanten_str = "聴牌" if shanten == 0 else f"{shanten}向聴"
            p(f"    {shanten_str}: {count:10,} ({pct:6.3f}%) {bar}")
    
    # =========================
    # 巡目別シャンテン数
    # =========================
    subsection("巡目別平均シャンテン数")
    p("  巡目    |  平均   |  サンプル数")
    p("  " + "-" * 45)
    for junme in range(15):
        if result.junme_shanten_count[junme] > 0:
            avg = result.junme_shanten_sum[junme] / result.junme_shanten_count[junme]
            count = result.junme_shanten_count[junme]
            junme_str = "配牌  " if junme == 0 else f"{junme:2d}巡目"
            bar = "=" * int(avg * 5)
            p(f"  {junme_str} |  {avg:.4f} |  {count:10,} {bar}")
    
    # =========================
    # 和了打点分布
    # =========================
    subsection("和了打点分布")
    if result.agari_points:
        avg_points = sum(result.agari_points) / len(result.agari_points)
        p(f"  和了回数: {len(result.agari_points):,} 回")
        p(f"  平均和了打点: {avg_points:,.0f} 点")
        
        if result.agari_points_tsumo:
            avg_tsumo = sum(result.agari_points_tsumo) / len(result.agari_points_tsumo)
            p(f"  平均ツモ打点: {avg_tsumo:,.0f} 点")
        
        if result.agari_points_ron:
            avg_ron = sum(result.agari_points_ron) / len(result.agari_points_ron)
            p(f"  平均ロン打点: {avg_ron:,.0f} 点")
        
        p("")
        p("  詳細打点分布:")
        for low, high, label in POINT_RANGES:
            count = sum(1 for pt in result.agari_points if low <= pt < high)
            pct = count / len(result.agari_points) * 100
            bar = "#" * int(pct / 2)
            p(f"    {label:18s}: {count:8,} ({pct:6.3f}%) {bar}")
    
    # =========================
    # 放銃打点分布
    # =========================
    subsection("放銃打点分布")
    if result.houjuu_points:
        avg_houjuu = sum(result.houjuu_points) / len(result.houjuu_points)
        p(f"  放銃回数: {len(result.houjuu_points):,} 回")
        p(f"  平均放銃打点: {avg_houjuu:,.0f} 点")
        
        p("")
        p("  打点分布:")
        for low, high, label in POINT_RANGES_SIMPLE:
            count = sum(1 for pt in result.houjuu_points if low <= pt < high)
            pct = count / len(result.houjuu_points) * 100
            bar = "#" * int(pct / 2)
            p(f"    {label:14s}: {count:8,} ({pct:6.3f}%) {bar}")
    
    # =========================
    # 倍満以上詳細
    # =========================
    subsection("倍満以上の和了詳細")
    if result.high_value_agari:
        # 点数帯ごとに集計
        baiman = [a for a in result.high_value_agari if 16000 <= a['points'] < 24000]
        sanbaiman = [a for a in result.high_value_agari if 24000 <= a['points'] < 32000]
        yakuman = [a for a in result.high_value_agari if a['points'] >= 32000]
        
        p(f"  倍満: {len(baiman):,} 回")
        p(f"  三倍満: {len(sanbaiman):,} 回")
        p(f"  役満以上: {len(yakuman):,} 回")
        
        if yakuman:
            p("")
            p("  役満の内訳:")
            yakuman_yaku = defaultdict(int)
            for a in yakuman:
                for yaku_name, han in a['yaku']:
                    if '役満' in YAKU_NAMES.get(list(YAKU_NAMES.keys())[list(YAKU_NAMES.values()).index(yaku_name)] if yaku_name in YAKU_NAMES.values() else -1, '') or han >= 13:
                        yakuman_yaku[yaku_name] += 1
            
            # 役満役を集計
            yakuman_role_counts = defaultdict(int)
            for a in yakuman:
                for yaku_name, han in a['yaku']:
                    # 役満役（番号37-51）かどうかチェック
                    for yid, yname in YAKU_NAMES.items():
                        if yname == yaku_name and 37 <= yid <= 51:
                            yakuman_role_counts[yaku_name] += 1
                            break
            
            for yaku_name, count in sorted(yakuman_role_counts.items(), key=lambda x: -x[1]):
                p(f"    {yaku_name}: {count:,} 回")
    
    # =========================
    # 和了牌（待ち牌）統計
    # =========================
    subsection("和了牌（待ち牌）統計")
    if result.machi_counts:
        total_machi = sum(result.machi_counts.values())
        p(f"  総和了回数: {total_machi:,} 回")
        p("")
        p("  和了牌ランキング:")
        
        sorted_machi = sorted(result.machi_counts.items(), key=lambda x: -x[1])
        
        for rank, (tile34, count) in enumerate(sorted_machi, 1):
            tile_name = tile34_to_name(tile34)
            pct = count / total_machi * 100
            bar = "#" * int(pct * 2)
            p(f"    {rank:2d}. {tile_name:4s}: {count:8,} ({pct:6.4f}%) {bar}")
    
    # =========================
    # 和了役統計（全役）
    # =========================
    subsection("和了役出現率（全役）")
    p("  ※和了回数に対する出現率")
    
    # カテゴリ別
    p("")
    p("  [主要役カテゴリ]")
    for category, yaku_ids in YAKU_CATEGORIES.items():
        count = sum(result.yaku_counts.get(yid, 0) for yid in yaku_ids)
        if count > 0:
            rate = count / max(result.total_agari, 1) * 100
            bar = "#" * int(rate / 2)
            p(f"    {category:12s}: {count:8,} ({rate:8.5f}%) {bar}")
    
    # 全役ランキング（TOP50ではなく全て）
    p("")
    p("  [全役出現ランキング]")
    sorted_yaku = sorted(result.yaku_counts.items(), key=lambda x: -x[1])
    
    for rank, (yaku_id, count) in enumerate(sorted_yaku, 1):
        yaku_name = YAKU_NAMES.get(yaku_id, f"Unknown({yaku_id})")
        rate = count / max(result.total_agari, 1) * 100
        
        # 翻数も表示
        avg_han = result.yaku_han_total.get(yaku_id, 0) / max(count, 1)
        
        p(f"    {rank:3d}. {yaku_name:16s}: {count:8,} ({rate:10.6f}%) [平均{avg_han:.2f}翻]")
    
    # =========================
    # ドラ統計
    # =========================
    subsection("ドラ統計")
    p(f"  ドラ合計: {result.dora_total:,} 枚")
    p(f"    平均: {result.dora_total/max(result.total_agari,1):.4f} 枚/和了")
    
    p(f"  裏ドラ合計: {result.uradora_total:,} 枚")
    p(f"    平均: {result.uradora_total/max(result.total_reach_agari,1):.4f} 枚/リーチ和了")
    
    p(f"  赤ドラ合計: {result.akadora_total:,} 枚")
    p(f"    平均: {result.akadora_total/max(result.total_agari,1):.4f} 枚/和了")
    
    # =========================
    # 和了巡目分布
    # =========================
    subsection("和了巡目分布")
    if result.agari_turn_distribution:
        total_agari_turn = sum(result.agari_turn_distribution.values())
        
        for turn in sorted(result.agari_turn_distribution.keys()):
            if turn <= 18:
                count = result.agari_turn_distribution[turn]
                pct = count / total_agari_turn * 100
                bar = "#" * int(pct / 2)
                p(f"    {turn:2d}巡目: {count:7,} ({pct:6.3f}%) {bar}")
    
    # フッター
    p("")
    p("=" * 70)
    p("                    分析完了")
    p("=" * 70)
    
    return "\n".join(lines)


def generate_csv_report(result: AnalysisResult) -> str:
    """
    CSV形式でレポート出力
    """
    lines = []
    
    # 基本統計
    lines.append("項目,値")
    lines.append(f"総対局数,{result.total_games}")
    lines.append(f"総局数,{result.total_rounds}")
    lines.append(f"和了数,{result.total_agari}")
    lines.append(f"ツモ,{result.total_tsumo}")
    lines.append(f"ロン,{result.total_ron}")
    lines.append(f"流局数,{result.total_ryuukyoku}")
    lines.append(f"リーチ回数,{result.total_reach}")
    lines.append(f"リーチ和了,{result.total_reach_agari}")
    lines.append(f"副露率,{result.total_naki_players / max(result.total_naki_opportunities, 1) * 100:.4f}")
    
    return "\n".join(lines)



