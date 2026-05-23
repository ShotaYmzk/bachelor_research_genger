#!/usr/bin/env python3
"""
天鳳牌譜ビューア
使い方:
  python view_paifu.py xml_logs/ファイル名.xml           # 全局表示
  python view_paifu.py xml_logs/ファイル名.xml -r 1     # 1局目のみ
  python view_paifu.py xml_logs/ファイル名.xml -r 1 -a  # 1局目の全イベント
  python view_paifu.py xml_logs/ファイル名.xml --list   # 局一覧のみ
"""

import xml.etree.ElementTree as ET
import urllib.parse
import argparse
import sys

# 牌ID → 文字列変換（赤ドラ対応）
TILE_NAMES = [
    '1m','1m','1m','1m', '2m','2m','2m','2m', '3m','3m','3m','3m', '4m','4m','4m','4m',
    '赤5m','5m','5m','5m', '6m','6m','6m','6m', '7m','7m','7m','7m', '8m','8m','8m','8m',
    '9m','9m','9m','9m',
    '1p','1p','1p','1p', '2p','2p','2p','2p', '3p','3p','3p','3p', '4p','4p','4p','4p',
    '赤5p','5p','5p','5p', '6p','6p','6p','6p', '7p','7p','7p','7p', '8p','8p','8p','8p',
    '9p','9p','9p','9p',
    '1s','1s','1s','1s', '2s','2s','2s','2s', '3s','3s','3s','3s', '4s','4s','4s','4s',
    '赤5s','5s','5s','5s', '6s','6s','6s','6s', '7s','7s','7s','7s', '8s','8s','8s','8s',
    '9s','9s','9s','9s',
    '東','東','東','東', '南','南','南','南', '西','西','西','西', '北','北','北','北',
    '白','白','白','白', '發','發','發','發', '中','中','中','中'
]

KYOKU_NAMES = ['東1局', '東2局', '東3局', '東4局', '南1局', '南2局', '南3局', '南4局']


def tile_str(tile_id):
    """牌IDを文字列に変換"""
    return TILE_NAMES[tile_id] if 0 <= tile_id < 136 else f'?{tile_id}'


def tile_kind_str(kind):
    """牌種（0-33）を文字列に変換"""
    names = ['1m','2m','3m','4m','5m','6m','7m','8m','9m',
             '1p','2p','3p','4p','5p','6p','7p','8p','9p',
             '1s','2s','3s','4s','5s','6s','7s','8s','9s',
             '東','南','西','北','白','發','中']
    return names[kind] if 0 <= kind < 34 else f'?{kind}'


def tiles_str(tile_ids):
    """複数の牌IDを文字列に変換"""
    return ' '.join(tile_str(t) for t in tile_ids)


def parse_hai(hai_str):
    """カンマ区切りの牌IDリストをパース"""
    return [int(x) for x in hai_str.split(',') if x]


def decode_naki(m, last_discard=None):
    """
    鳴きコードをデコードして詳細情報を返す
    
    Returns:
        dict: {
            'type': 鳴きの種類,
            'tiles': 鳴いた牌のリスト（文字列）,
            'called': 鳴いた牌（他家から取った牌）,
            'from_who': 誰から鳴いたか（相対位置: 1=上家, 2=対面, 3=下家）
        }
    """
    from_who = m & 0x0003
    
    # チー (bit 2)
    if m & 0x0004:
        # チーの詳細デコード
        t = (m & 0xFC00) >> 10
        r = t % 3  # 鳴いた牌の位置（0,1,2）
        t //= 3
        t = (t // 7) * 9 + (t % 7)  # 牌種の開始位置
        
        # 3枚の牌種を取得
        tiles = [t, t+1, t+2]
        tile_strs = [tile_kind_str(tiles[0]), tile_kind_str(tiles[1]), tile_kind_str(tiles[2])]
        called_tile = tile_kind_str(tiles[r])
        
        return {
            'type': 'チー',
            'tiles': tile_strs,
            'called': called_tile,
            'from_who': 3  # チーは常に上家から
        }
    
    # ポン (bit 3)
    elif m & 0x0008:
        t = (m & 0xFE00) >> 9
        r = t % 3  # 未使用牌
        t //= 3
        tile_kind = t
        
        return {
            'type': 'ポン',
            'tiles': [tile_kind_str(tile_kind)] * 3,
            'called': tile_kind_str(tile_kind),
            'from_who': from_who
        }
    
    # 加槓 (bit 4)
    elif m & 0x0010:
        t = (m & 0xFE00) >> 9
        r = t % 3
        t //= 3
        tile_kind = t
        
        return {
            'type': '加槓',
            'tiles': [tile_kind_str(tile_kind)] * 4,
            'called': tile_kind_str(tile_kind),
            'from_who': 0  # 自分
        }
    
    # 暗槓 or 大明槓
    else:
        t = (m & 0xFF00) >> 8
        r = t % 4
        t //= 4
        tile_kind = t
        
        if from_who == 0:
            return {
                'type': '暗槓',
                'tiles': [tile_kind_str(tile_kind)] * 4,
                'called': tile_kind_str(tile_kind),
                'from_who': 0
            }
        else:
            return {
                'type': '大明槓',
                'tiles': [tile_kind_str(tile_kind)] * 4,
                'called': tile_kind_str(tile_kind),
                'from_who': from_who
            }


def format_naki(naki_info):
    """鳴き情報を見やすい文字列に変換"""
    naki_type = naki_info['type']
    tiles = naki_info['tiles']
    called = naki_info['called']
    from_who = naki_info['from_who']
    
    # 誰から
    from_str = {0: '', 1: '←上家', 2: '←対面', 3: '←下家'}.get(from_who, '')
    
    if naki_type == 'チー':
        # チーは順子を表示
        return f'チー [{tiles[0]}{tiles[1]}{tiles[2]}] ({called}{from_str})'
    elif naki_type == 'ポン':
        return f'ポン [{called}{called}{called}] ({called}{from_str})'
    elif naki_type == '加槓':
        return f'加槓 [{called}×4]'
    elif naki_type == '暗槓':
        return f'暗槓 [{called}×4]'
    elif naki_type == '大明槓':
        return f'大明槓 [{called}×4] ({called}{from_str})'
    else:
        return f'{naki_type} {tiles}'


def view_paifu(xml_path, target_round=None, show_all=False, list_only=False, limit=30):
    """牌譜を表示"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    print('=' * 70)
    print(f'📁 {xml_path}')
    print('=' * 70)
    
    # プレイヤー名
    players = []
    for elem in root.iter('UN'):
        for i in range(4):
            name = elem.get(f'n{i}', '')
            if name:
                players.append(urllib.parse.unquote(name))
        if players:
            break
    
    if players:
        print(f'プレイヤー: P0={players[0]}, P1={players[1]}, P2={players[2]}, P3={players[3]}')
    print()
    
    # 局情報を収集
    rounds_info = []
    current_round = None
    
    for elem in root:
        tag = elem.tag
        attrib = elem.attrib
        
        if tag == 'INIT':
            if current_round:
                rounds_info.append(current_round)
            
            seed = attrib.get('seed', '').split(',')
            kyoku = int(seed[0]) if seed else 0
            honba = int(seed[1]) if len(seed) > 1 else 0
            dora_id = int(seed[5]) if len(seed) > 5 else -1
            
            current_round = {
                'kyoku': kyoku,
                'honba': honba,
                'dora': dora_id,
                'haipai': {},
                'events': [],
                'result': None
            }
            
            for i in range(4):
                hai_str = attrib.get(f'hai{i}', '')
                if hai_str:
                    current_round['haipai'][i] = parse_hai(hai_str)
        
        elif current_round:
            current_round['events'].append({'tag': tag, 'attrib': attrib})
            
            if tag == 'AGARI':
                current_round['result'] = {
                    'type': 'AGARI',
                    'who': attrib.get('who'),
                    'from_who': attrib.get('fromWho'),
                    'ten': attrib.get('ten', '').split(','),
                    'hai': attrib.get('hai', ''),
                    'machi': attrib.get('machi', '')
                }
            elif tag == 'RYUUKYOKU':
                current_round['result'] = {'type': 'RYUUKYOKU'}
    
    if current_round:
        rounds_info.append(current_round)
    
    # 局一覧のみ表示
    if list_only:
        print('【局一覧】')
        for i, rd in enumerate(rounds_info, 1):
            kyoku_name = KYOKU_NAMES[rd['kyoku']] if rd['kyoku'] < len(KYOKU_NAMES) else f'{rd["kyoku"]}局'
            result = rd['result']['type'] if rd['result'] else '?'
            num_events = len(rd['events'])
            print(f'  {i}. {kyoku_name} {rd["honba"]}本場 - {result} ({num_events}イベント)')
        return
    
    # 各局を表示
    for round_idx, rd in enumerate(rounds_info, 1):
        # 特定の局のみ表示
        if target_round and round_idx != target_round:
            continue
        
        kyoku_name = KYOKU_NAMES[rd['kyoku']] if rd['kyoku'] < len(KYOKU_NAMES) else f'{rd["kyoku"]}局'
        
        print('=' * 70)
        print(f'【{round_idx}局目: {kyoku_name} {rd["honba"]}本場】 ドラ表示: {tile_str(rd["dora"])}')
        print('=' * 70)
        
        # 配牌
        print('\n◆ 配牌:')
        for i in range(4):
            if i in rd['haipai']:
                hai = sorted(rd['haipai'][i])
                print(f'  P{i}: {tiles_str(hai)} ({len(hai)}枚)')
        
        # イベント
        print('\n◆ イベント:')
        turn = 0
        max_events = len(rd['events']) if show_all else limit
        last_discard = None  # 直前の打牌を追跡
        last_discard_player = None
        
        for ev in rd['events']:
            tag = ev['tag']
            attrib = ev['attrib']
            
            # ツモ
            if len(tag) >= 2 and tag[0] in 'TUVW' and tag[1:].isdigit():
                player = 'TUVW'.index(tag[0])
                tile_id = int(tag[1:])
                turn += 1
                if turn <= max_events:
                    print(f'  {turn:3d}. P{player} ツモ [{tile_str(tile_id)}]')
            
            # 打牌（大文字=手出し）
            elif len(tag) >= 2 and tag[0] in 'DEFG' and tag[1:].isdigit():
                player = 'DEFG'.index(tag[0])
                tile_id = int(tag[1:])
                last_discard = tile_id
                last_discard_player = player
                if turn <= max_events:
                    print(f'       P{player} 打牌 {tile_str(tile_id)} (手出し)')
            
            # 打牌（小文字=ツモ切り）
            elif len(tag) >= 2 and tag[0] in 'defg' and tag[1:].isdigit():
                player = 'defg'.index(tag[0])
                tile_id = int(tag[1:])
                last_discard = tile_id
                last_discard_player = player
                if turn <= max_events:
                    print(f'       P{player} 打牌 {tile_str(tile_id)} (ツモ切り)')
            
            # 鳴き
            elif tag == 'N':
                who = attrib.get('who', '?')
                m = int(attrib.get('m', 0))
                naki_info = decode_naki(m, last_discard)
                naki_str = format_naki(naki_info)
                if turn <= max_events:
                    print(f'       P{who} {naki_str}')
            
            # リーチ
            elif tag == 'REACH':
                who = attrib.get('who', '?')
                step = attrib.get('step', '?')
                if step == '1' and turn <= max_events:
                    print(f'       P{who} 【リーチ宣言!】')
            
            # 新ドラ
            elif tag == 'DORA':
                hai = attrib.get('hai', '')
                if hai.isdigit() and turn <= max_events:
                    print(f'       新ドラ表示: {tile_str(int(hai))}')
        
        if not show_all and turn > max_events:
            print(f'       ... 以降 {turn - max_events} 手省略 (全表示: -a オプション)')
        
        # 結果
        if rd['result']:
            res = rd['result']
            print()
            if res['type'] == 'AGARI':
                who = res['who']
                from_who = res['from_who']
                ten = res['ten']
                
                print('  ★★★ 和了 ★★★')
                if who == from_who:
                    print(f'  P{who} ツモ!')
                else:
                    print(f'  P{who} ロン! (from P{from_who})')
                
                if res['hai']:
                    hai_ids = parse_hai(res['hai'])
                    print(f'  手牌: {tiles_str(sorted(hai_ids))}')
                if res['machi']:
                    print(f'  待ち: {tile_str(int(res["machi"]))}')
                if len(ten) >= 2:
                    print(f'  {ten[0]}符 {ten[1]}点')
            else:
                print('  ★★★ 流局 ★★★')
        
        print()


def main():
    parser = argparse.ArgumentParser(description='天鳳牌譜ビューア')
    parser.add_argument('xml_file', help='XMLファイルパス')
    parser.add_argument('-r', '--round', type=int, help='特定の局のみ表示 (1,2,3...)')
    parser.add_argument('-a', '--all', action='store_true', help='全イベントを表示')
    parser.add_argument('-l', '--limit', type=int, default=30, help='表示する最大巡目 (デフォルト: 30)')
    parser.add_argument('--list', action='store_true', help='局一覧のみ表示')
    
    args = parser.parse_args()
    
    try:
        view_paifu(
            args.xml_file,
            target_round=args.round,
            show_all=args.all,
            list_only=args.list,
            limit=args.limit
        )
    except FileNotFoundError:
        print(f'エラー: ファイルが見つかりません: {args.xml_file}')
        sys.exit(1)
    except ET.ParseError as e:
        print(f'エラー: XMLパースエラー: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()

