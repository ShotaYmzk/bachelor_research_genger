"""
メイン分析ロジック

XMLファイルを解析し、統計データを収集する。
"""

import os
import glob
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict
from pathlib import Path

from .constants import YAKU_NAMES, tile136_to_34, tile136_to_name
from .meld_parser import parse_meld, is_open_meld
from .statistics import AnalysisResult, RoundStatistics


def parse_yaku_list(yaku_str: str) -> List[Tuple[int, int]]:
    """
    AGARI要素のyaku属性を解析
    
    形式: "役番号,翻数,役番号,翻数,..."
    
    Returns:
        [(役番号, 翻数), ...]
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


def parse_init_seed(seed_str: str) -> Dict[str, int]:
    """
    INIT要素のseed属性を解析
    
    形式: "局順,本場,供託,サイコロ1,サイコロ2,ドラ表示牌"
    """
    parts = seed_str.split(',')
    
    if len(parts) < 6:
        return {'round_wind': 0, 'round_num': 0, 'honba': 0, 'kyotaku': 0, 'dora': -1}
    
    try:
        round_value = int(parts[0])
        return {
            'round_wind': round_value // 4,
            'round_num': round_value % 4,
            'honba': int(parts[1]),
            'kyotaku': int(parts[2]),
            'dora': int(parts[5]),
        }
    except ValueError:
        return {'round_wind': 0, 'round_num': 0, 'honba': 0, 'kyotaku': 0, 'dora': -1}


def analyze_agari(attrib: Dict[str, str], result: AnalysisResult, 
                  round_stats: RoundStatistics, current_turn: int) -> None:
    """
    AGARI要素を解析
    """
    who = int(attrib.get('who', 0))
    from_who = int(attrib.get('fromWho', 0))
    
    # ツモ or ロン
    is_tsumo = (who == from_who)
    
    if is_tsumo:
        result.total_tsumo += 1
    else:
        result.total_ron += 1
        result.total_houjuu += 1
    
    result.total_agari += 1
    
    # 親子判定
    if who == round_stats.dealer:
        result.dealer_agari += 1
    else:
        result.non_dealer_agari += 1
    
    # 和了巡目
    turn = round_stats.current_turn.get(who, current_turn)
    result.agari_turn_distribution[turn] += 1
    
    # 点数
    ten_parts = attrib.get('ten', '0,0,0').split(',')
    points = 0
    if len(ten_parts) >= 2:
        try:
            points = int(ten_parts[1])
        except ValueError:
            pass
    
    result.agari_points.append(points)
    if is_tsumo:
        result.agari_points_tsumo.append(points)
    else:
        result.agari_points_ron.append(points)
        result.houjuu_points.append(points)
    
    # 和了牌（待ち）
    machi_str = attrib.get('machi', '')
    if machi_str:
        try:
            machi136 = int(machi_str)
            machi34 = tile136_to_34(machi136)
            result.machi_counts[machi34] += 1
        except ValueError:
            pass
    
    # リーチ和了判定
    if round_stats.player_reached.get(who, False):
        result.total_reach_agari += 1
    
    # 役解析
    yaku_list = parse_yaku_list(attrib.get('yaku', ''))
    
    yaku_details = []
    for yaku_id, han in yaku_list:
        result.yaku_counts[yaku_id] += 1
        result.yaku_han_total[yaku_id] += han
        
        yaku_name = YAKU_NAMES.get(yaku_id, f"Unknown({yaku_id})")
        yaku_details.append((yaku_name, han))
        
        # ドラ枚数
        if yaku_id == 52:
            result.dora_total += han
        elif yaku_id == 53:
            result.uradora_total += han
        elif yaku_id == 54:
            result.akadora_total += han
    
    # 高打点（倍満以上 = 16000点以上）の詳細を保存
    if points >= 16000:
        detail = {
            'points': points,
            'is_tsumo': is_tsumo,
            'yaku': yaku_details,
            'turn': turn,
            'is_dealer': who == round_stats.dealer,
        }
        result.high_value_agari.append(detail)
        
        # 放銃の場合は放銃詳細にも追加
        if not is_tsumo:
            result.houjuu_details.append(detail)


def analyze_round(init_elem: ET.Element, events: List[ET.Element], 
                  result: AnalysisResult) -> None:
    """
    1局のデータを分析
    """
    attrib = init_elem.attrib
    
    # 局情報
    seed_info = parse_init_seed(attrib.get('seed', '0,0,0,0,0,0'))
    
    round_stats = RoundStatistics(
        round_wind=seed_info['round_wind'],
        round_num=seed_info['round_num'],
        honba=seed_info['honba'],
        dealer=int(attrib.get('oya', 0)),
    )
    
    # 配牌
    for i in range(4):
        hai_key = f'hai{i}'
        if hai_key in attrib and attrib[hai_key]:
            try:
                hand = [int(x) for x in attrib[hai_key].split(',')]
                round_stats.player_hands[i] = hand
                round_stats.player_melds[i] = []
                round_stats.player_discards[i] = []
                round_stats.player_reached[i] = False
                round_stats.current_turn[i] = 0
                
                # 配牌シャンテン計算
                if len(hand) >= 13:
                    try:
                        shanten = calculate_shanten_simple(hand)
                        result.haipai_shanten[shanten] += 1
                        result.junme_shanten_sum[0] += shanten
                        result.junme_shanten_count[0] += 1
                    except Exception:
                        pass
                
                result.total_hands += 1
            except ValueError:
                pass
    
    # 副露追跡用
    result.total_naki_opportunities += 4
    player_has_naki = {i: False for i in range(4)}
    
    # ツモ・打牌タグ
    tsumo_tags = {'T': 0, 'U': 1, 'V': 2, 'W': 3}
    discard_tags = {'D': 0, 'E': 1, 'F': 2, 'G': 3}
    discard_tags_lower = {'d': 0, 'e': 1, 'f': 2, 'g': 3}
    
    current_turn = 0
    
    # イベント処理
    for event in events:
        tag = event.tag
        evt_attrib = event.attrib
        
        # ツモ処理
        for prefix, player_id in tsumo_tags.items():
            if tag.startswith(prefix) and len(tag) > 1 and tag[1:].isdigit():
                try:
                    tile = int(tag[1:])
                    if player_id in round_stats.player_hands:
                        round_stats.player_hands[player_id].append(tile)
                        round_stats.current_turn[player_id] += 1
                        current_turn = max(current_turn, round_stats.current_turn[player_id])
                        
                        # 巡目シャンテン記録（門前のみ、14巡目まで）
                        turn = round_stats.current_turn[player_id]
                        if 1 <= turn <= 14 and not round_stats.player_melds[player_id]:
                            hand = round_stats.player_hands[player_id]
                            if len(hand) >= 13:
                                try:
                                    shanten = calculate_shanten_simple(hand[:13])
                                    result.junme_shanten_sum[turn] += shanten
                                    result.junme_shanten_count[turn] += 1
                                except Exception:
                                    pass
                except ValueError:
                    pass
        
        # 打牌処理（手出し）
        for prefix, player_id in discard_tags.items():
            if tag.startswith(prefix) and len(tag) > 1 and tag[1:].isdigit():
                try:
                    tile = int(tag[1:])
                    if player_id in round_stats.player_hands:
                        # 手牌から削除
                        tile34 = tile136_to_34(tile)
                        for i, t in enumerate(round_stats.player_hands[player_id]):
                            if tile136_to_34(t) == tile34:
                                round_stats.player_hands[player_id].pop(i)
                                break
                        round_stats.player_discards[player_id].append(tile)
                except ValueError:
                    pass
        
        # 打牌処理（ツモ切り）
        for prefix, player_id in discard_tags_lower.items():
            if tag.startswith(prefix) and len(tag) > 1 and tag[1:].isdigit():
                try:
                    tile = int(tag[1:])
                    if player_id in round_stats.player_hands:
                        tile34 = tile136_to_34(tile)
                        for i, t in enumerate(round_stats.player_hands[player_id]):
                            if tile136_to_34(t) == tile34:
                                round_stats.player_hands[player_id].pop(i)
                                break
                        round_stats.player_discards[player_id].append(tile)
                except ValueError:
                    pass
        
        # 副露
        if tag == 'N':
            who = int(evt_attrib.get('who', 0))
            m_value = int(evt_attrib.get('m', 0))
            
            try:
                meld = parse_meld(m_value)
                round_stats.player_melds[who].append(meld)
                
                # 副露タイプカウント
                result.naki_type_counts[meld.meld_type] += 1
                
                # 門前を崩す副露かチェック
                if is_open_meld(meld):
                    player_has_naki[who] = True
            except Exception:
                pass
        
        # リーチ
        if tag == 'REACH':
            who = int(evt_attrib.get('who', 0))
            step = int(evt_attrib.get('step', 0))
            if step == 2:  # リーチ成立
                round_stats.player_reached[who] = True
                round_stats.player_reach_turn[who] = round_stats.current_turn.get(who, 0)
                result.total_reach += 1
                result.reach_turn_distribution[round_stats.current_turn.get(who, 0)] += 1
        
        # 和了
        if tag == 'AGARI':
            analyze_agari(evt_attrib, result, round_stats, current_turn)
        
        # 流局
        if tag == 'RYUUKYOKU':
            result.total_ryuukyoku += 1
            # 流局タイプ
            ryuukyoku_type = evt_attrib.get('type', 'normal')
            result.ryuukyoku_types[ryuukyoku_type] += 1
    
    # 副露プレイヤーカウント
    for player_id, has_naki in player_has_naki.items():
        if has_naki:
            result.total_naki_players += 1


def calculate_shanten_simple(hand136: List[int]) -> int:
    """
    シンプルなシャンテン計算（mahjongライブラリ使用）
    """
    try:
        from mahjong.shanten import Shanten
        
        # 136形式を34形式に変換
        tiles34 = [0] * 34
        for tile in hand136[:13]:  # 13枚で計算
            tiles34[tile136_to_34(tile)] += 1
        
        calc = Shanten()
        return calc.calculate_shanten(tiles34)
    except ImportError:
        return 4  # ライブラリがない場合はデフォルト値
    except Exception:
        return 4


def analyze_xml_file(xml_path: str, result: AnalysisResult) -> bool:
    """
    単一XMLファイルを分析
    
    Returns:
        成功したらTrue
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        return False
    
    # 三麻チェック
    for elem in root:
        if elem.tag == 'GO':
            game_type = int(elem.attrib.get('type', 0))
            if game_type & 0x10:  # 三麻フラグ
                return True  # 三麻はスキップ
    
    result.total_games += 1
    
    # 局ごとに処理
    current_init = None
    current_events = []
    
    for elem in root:
        if elem.tag == 'INIT':
            # 前の局を処理
            if current_init is not None:
                result.total_rounds += 1
                analyze_round(current_init, current_events, result)
            
            current_init = elem
            current_events = []
        elif current_init is not None:
            current_events.append(elem)
    
    # 最後の局を処理
    if current_init is not None:
        result.total_rounds += 1
        analyze_round(current_init, current_events, result)
    
    return True


def analyze_xml_files(xml_dir: str, limit: int = None, 
                      progress_callback=None) -> AnalysisResult:
    """
    ディレクトリ内の全XMLファイルを分析
    
    Args:
        xml_dir: XMLファイルのディレクトリ
        limit: 処理ファイル数上限（テスト用）
        progress_callback: 進捗コールバック関数 (current, total, message)
    
    Returns:
        AnalysisResult
    """
    result = AnalysisResult()
    
    xml_files = sorted(glob.glob(os.path.join(xml_dir, '*.xml')))
    
    if limit:
        xml_files = xml_files[:limit]
    
    total_files = len(xml_files)
    
    if progress_callback:
        progress_callback(0, total_files, f"分析対象: {total_files} ファイル")
    
    for i, xml_path in enumerate(xml_files):
        if progress_callback and ((i + 1) % 100 == 0 or i == 0 or (i + 1) == total_files):
            progress_callback(i + 1, total_files, f"処理中: {i + 1}/{total_files}")
        
        try:
            analyze_xml_file(xml_path, result)
        except Exception as e:
            if progress_callback:
                progress_callback(i + 1, total_files, f"エラー: {os.path.basename(xml_path)} - {e}")
    
    return result



