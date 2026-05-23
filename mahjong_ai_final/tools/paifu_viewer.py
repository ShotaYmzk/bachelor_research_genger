#!/usr/bin/env python3
"""
天鳳風 牌譜ビューア v2（見やすさ重視）
"""

import xml.etree.ElementTree as ET
import urllib.parse
import argparse
import json
import os
import webbrowser
from pathlib import Path


def parse_hai(hai_str):
    if not hai_str:
        return []
    return [int(x) for x in hai_str.split(',') if x]


def decode_naki(m):
    from_who = m & 0x0003
    
    if m & 0x0004:
        t = (m & 0xFC00) >> 10
        r = t % 3
        t //= 3
        t = (t // 7) * 9 + (t % 7)
        tiles = [t, t+1, t+2]
        return {'type': 'chi', 'tiles': tiles, 'called_idx': r, 'from_who': 3}
    elif m & 0x0008:
        t = (m & 0xFE00) >> 9
        t //= 3
        return {'type': 'pon', 'tile_kind': t, 'from_who': from_who}
    elif m & 0x0010:
        t = (m & 0xFE00) >> 9
        t //= 3
        return {'type': 'kakan', 'tile_kind': t, 'from_who': 0}
    else:
        t = (m & 0xFF00) >> 8
        t //= 4
        if from_who == 0:
            return {'type': 'ankan', 'tile_kind': t, 'from_who': 0}
        else:
            return {'type': 'daiminkan', 'tile_kind': t, 'from_who': from_who}


def parse_xml_to_json(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    players = []
    for elem in root.iter('UN'):
        for i in range(4):
            name = elem.get(f'n{i}', '')
            if name:
                players.append({
                    'name': urllib.parse.unquote(name),
                    'dan': elem.get('dan', '').split(',')[i] if elem.get('dan') else '',
                    'rate': elem.get('rate', '').split(',')[i] if elem.get('rate') else ''
                })
        if players:
            break
    
    rounds = []
    current_round = None
    
    for elem in root:
        tag = elem.tag
        attrib = elem.attrib
        
        if tag == 'INIT':
            if current_round:
                rounds.append(current_round)
            
            seed = attrib.get('seed', '').split(',')
            kyoku = int(seed[0]) if seed else 0
            honba = int(seed[1]) if len(seed) > 1 else 0
            kyotaku = int(seed[2]) if len(seed) > 2 else 0
            dora_id = int(seed[5]) if len(seed) > 5 else -1
            
            ten = attrib.get('ten', '').split(',')
            scores = [int(t) * 100 for t in ten] if ten else [25000] * 4
            
            current_round = {
                'kyoku': kyoku,
                'honba': honba,
                'kyotaku': kyotaku,
                'dora': [dora_id],
                'ura_dora': [],
                'scores': scores,
                'dealer': int(attrib.get('oya', 0)),
                'haipai': [],
                'events': [],
                'result': None
            }
            
            for i in range(4):
                hai_str = attrib.get(f'hai{i}', '')
                if hai_str:
                    current_round['haipai'].append(parse_hai(hai_str))
                else:
                    current_round['haipai'].append([])
        
        elif current_round:
            if len(tag) >= 2 and tag[0] in 'TUVW' and tag[1:].isdigit():
                player = 'TUVW'.index(tag[0])
                tile_id = int(tag[1:])
                current_round['events'].append({
                    'type': 'tsumo', 'player': player, 'tile': tile_id
                })
            
            elif len(tag) >= 2 and tag[0] in 'DEFG' and tag[1:].isdigit():
                player = 'DEFG'.index(tag[0])
                tile_id = int(tag[1:])
                current_round['events'].append({
                    'type': 'dahai', 'player': player, 'tile': tile_id, 'tsumogiri': False
                })
            
            elif len(tag) >= 2 and tag[0] in 'defg' and tag[1:].isdigit():
                player = 'defg'.index(tag[0])
                tile_id = int(tag[1:])
                current_round['events'].append({
                    'type': 'dahai', 'player': player, 'tile': tile_id, 'tsumogiri': True
                })
            
            elif tag == 'N':
                who = int(attrib.get('who', 0))
                m = int(attrib.get('m', 0))
                naki_info = decode_naki(m)
                naki_info['player'] = who
                naki_info['type'] = 'naki_' + naki_info['type']
                current_round['events'].append(naki_info)
            
            elif tag == 'REACH':
                who = int(attrib.get('who', 0))
                step = attrib.get('step', '1')
                current_round['events'].append({
                    'type': 'reach', 'player': who, 'step': int(step)
                })
            
            elif tag == 'DORA':
                hai = attrib.get('hai', '')
                if hai.isdigit():
                    current_round['dora'].append(int(hai))
            
            elif tag == 'AGARI':
                who = int(attrib.get('who', 0))
                from_who = int(attrib.get('fromWho', 0))
                ten = attrib.get('ten', '').split(',')
                hai = parse_hai(attrib.get('hai', ''))
                machi = int(attrib.get('machi', 0))
                
                ura = attrib.get('doraHaiUra', '')
                if ura:
                    current_round['ura_dora'] = parse_hai(ura)
                
                current_round['result'] = {
                    'type': 'agari', 'winner': who, 'from': from_who,
                    'is_tsumo': who == from_who,
                    'fu': int(ten[0]) if ten else 0,
                    'points': int(ten[1]) if len(ten) > 1 else 0,
                    'hand': hai, 'machi': machi
                }
            
            elif tag == 'RYUUKYOKU':
                current_round['result'] = {'type': 'ryuukyoku'}
    
    if current_round:
        rounds.append(current_round)
    
    return {
        'file': os.path.basename(xml_path),
        'players': players,
        'rounds': rounds
    }


def generate_html(data, output_path):
    html = '''<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <title>牌譜ビューア</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            background: #35654d;
            font-family: 'Hiragino Sans', sans-serif;
            color: #fff;
            min-height: 100vh;
        }
        
        .container {
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
        }
        
        /* ヘッダー */
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
            padding: 10px;
            background: rgba(0,0,0,0.3);
            border-radius: 8px;
        }
        
        .kyoku-title {
            font-size: 28px;
            font-weight: bold;
        }
        
        .dora-section {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .dora-label {
            font-size: 14px;
            color: #ccc;
        }
        
        /* 局選択 */
        .round-tabs {
            display: flex;
            gap: 5px;
            margin-bottom: 15px;
        }
        
        .round-tab {
            padding: 8px 16px;
            background: rgba(0,0,0,0.3);
            border: none;
            color: #fff;
            cursor: pointer;
            border-radius: 4px;
            font-size: 14px;
        }
        
        .round-tab:hover { background: rgba(0,0,0,0.5); }
        .round-tab.active { background: #d4a574; color: #000; }
        
        /* プレイヤーエリア */
        .player-area {
            background: rgba(0,0,0,0.2);
            border-radius: 8px;
            padding: 15px;
            margin-bottom: 10px;
        }
        
        .player-area.self {
            background: rgba(0,0,0,0.4);
            border: 2px solid #d4a574;
        }
        
        .player-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }
        
        .player-name {
            font-size: 16px;
            font-weight: bold;
        }
        
        .player-name .wind {
            display: inline-block;
            width: 24px;
            height: 24px;
            background: #c41e3a;
            border-radius: 50%;
            text-align: center;
            line-height: 24px;
            margin-right: 8px;
            font-size: 14px;
        }
        
        .player-name .wind.dealer {
            background: #ffd700;
            color: #000;
        }
        
        .player-score {
            font-size: 20px;
            font-weight: bold;
            color: #ffd700;
        }
        
        .player-reach {
            color: #ff6b6b;
            font-size: 14px;
            margin-left: 10px;
        }
        
        /* 手牌 */
        .hand-section {
            display: flex;
            align-items: flex-end;
            gap: 20px;
        }
        
        .hand {
            display: flex;
            gap: 2px;
        }
        
        .melds {
            display: flex;
            gap: 10px;
        }
        
        .meld {
            display: flex;
            gap: 1px;
        }
        
        /* 河 */
        .river {
            display: grid;
            grid-template-columns: repeat(6, auto);
            gap: 2px;
            margin-top: 8px;
        }
        
        .river-label {
            font-size: 12px;
            color: #aaa;
            margin-top: 5px;
        }
        
        /* 牌 */
        .tile {
            width: 26px;
            height: 36px;
            background: linear-gradient(180deg, #fff 0%, #e0e0e0 100%);
            border: 1px solid #888;
            border-radius: 3px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
            font-weight: bold;
            box-shadow: 1px 2px 3px rgba(0,0,0,0.3);
        }
        
        .tile.large {
            width: 36px;
            height: 50px;
            font-size: 24px;
        }
        
        .tile.small {
            width: 20px;
            height: 28px;
            font-size: 14px;
        }
        
        .tile.man { color: #c41e3a; }
        .tile.pin { color: #1e90ff; }
        .tile.sou { color: #228b22; }
        .tile.honor { color: #333; }
        .tile.red { color: #ff0000; background: linear-gradient(180deg, #fff 0%, #ffe0e0 100%); }
        
        .tile.back {
            background: linear-gradient(135deg, #3d7a37 0%, #2d5a27 100%);
            border-color: #2d5a27;
        }
        
        .tile.tsumo {
            margin-left: 12px;
            border: 2px solid #ffd700;
        }
        
        .tile.sideways {
            transform: rotate(90deg);
            margin: 4px -4px;
        }
        
        .tile.reach-tile {
            transform: rotate(90deg);
            margin: 4px 2px;
        }
        
        /* コントロール */
        .controls {
            display: flex;
            justify-content: center;
            gap: 10px;
            margin: 20px 0;
        }
        
        .control-btn {
            padding: 12px 24px;
            font-size: 18px;
            background: #444;
            border: none;
            color: #fff;
            cursor: pointer;
            border-radius: 6px;
        }
        
        .control-btn:hover { background: #555; }
        .control-btn:active { background: #333; }
        
        /* イベント情報 */
        .event-info {
            text-align: center;
            font-size: 18px;
            padding: 10px;
            background: rgba(0,0,0,0.3);
            border-radius: 6px;
            margin-bottom: 15px;
        }
        
        .event-info .current {
            color: #ffd700;
            font-weight: bold;
        }
        
        /* 結果 */
        .result-box {
            text-align: center;
            padding: 30px;
            background: rgba(0,0,0,0.5);
            border: 3px solid #ffd700;
            border-radius: 10px;
            margin: 20px 0;
            display: none;
        }
        
        .result-box.show { display: block; }
        
        .result-title {
            font-size: 36px;
            color: #ffd700;
            margin-bottom: 10px;
        }
        
        .result-detail {
            font-size: 24px;
        }
        
        /* 設定 */
        .settings {
            display: flex;
            gap: 20px;
            margin-bottom: 15px;
            font-size: 14px;
        }
        
        .settings label {
            display: flex;
            align-items: center;
            gap: 5px;
            cursor: pointer;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="kyoku-title" id="kyoku-title">東1局 0本場</div>
            <div class="dora-section">
                <span class="dora-label">ドラ</span>
                <div id="dora-tiles" style="display:flex;gap:2px;"></div>
            </div>
        </div>
        
        <div class="round-tabs" id="round-tabs"></div>
        
        <div class="settings">
            <label><input type="checkbox" id="show-hands" checked> 他家の手牌を表示</label>
            <label><input type="checkbox" id="auto-sort" checked> 手牌をソート</label>
        </div>
        
        <div class="event-info" id="event-info">
            <span id="turn-count">0</span> / <span id="total-events">0</span> : 
            <span class="current" id="current-event">開始</span>
        </div>
        
        <div id="players-container"></div>
        
        <div class="controls">
            <button class="control-btn" onclick="goStart()">|◀</button>
            <button class="control-btn" onclick="goPrev()">◀</button>
            <button class="control-btn" onclick="goNext()">▶</button>
            <button class="control-btn" onclick="goEnd()">▶|</button>
            <button class="control-btn" id="auto-btn" onclick="toggleAuto()">▶ 再生</button>
        </div>
        
        <div class="result-box" id="result-box">
            <div class="result-title" id="result-title"></div>
            <div class="result-detail" id="result-detail"></div>
        </div>
    </div>
    
    <script>
        const gameData = ''' + json.dumps(data, ensure_ascii=False) + ''';
        
        const TILE_CHARS = {
            man: ['', '一', '二', '三', '四', '五', '六', '七', '八', '九'],
            pin: ['', '①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧', '⑨'],
            sou: ['', '１', '２', '３', '４', '５', '６', '７', '８', '９'],
            honor: ['', '東', '南', '西', '北', '白', '發', '中']
        };
        
        const WIND_CHARS = ['東', '南', '西', '北'];
        
        function getTileInfo(id) {
            if (id < 0 || id >= 136) return { kind: 'unknown', char: '?' };
            const red = [16, 52, 88].includes(id);
            if (id < 36) {
                const n = id === 16 ? 5 : Math.floor(id / 4) + 1;
                return { kind: 'man', num: n, char: TILE_CHARS.man[n], red };
            } else if (id < 72) {
                const n = id === 52 ? 5 : Math.floor((id - 36) / 4) + 1;
                return { kind: 'pin', num: n, char: TILE_CHARS.pin[n], red };
            } else if (id < 108) {
                const n = id === 88 ? 5 : Math.floor((id - 72) / 4) + 1;
                return { kind: 'sou', num: n, char: TILE_CHARS.sou[n], red };
            } else {
                const n = Math.floor((id - 108) / 4) + 1;
                return { kind: 'honor', num: n, char: TILE_CHARS.honor[n], red: false };
            }
        }
        
        function createTile(id, extraClass = '', isBack = false) {
            const div = document.createElement('div');
            if (isBack) {
                div.className = 'tile back ' + extraClass;
            } else {
                const info = getTileInfo(id);
                div.className = 'tile ' + info.kind + (info.red ? ' red' : '') + ' ' + extraClass;
                div.textContent = info.char;
            }
            return div;
        }
        
        let roundIdx = 0;
        let eventIdx = -1;
        let autoInterval = null;
        let showHands = true;
        let autoSort = true;
        
        function initState(rd) {
            return {
                hands: rd.haipai.map(h => [...h]),
                rivers: [[], [], [], []],
                melds: [[], [], [], []],
                reach: [false, false, false, false],
                reachIdx: [-1, -1, -1, -1],
                tsumo: [null, null, null, null],
                scores: [...rd.scores]
            };
        }
        
        function applyEvent(st, ev, idx) {
            const s = JSON.parse(JSON.stringify(st));
            
            if (ev.type === 'tsumo') {
                s.hands[ev.player].push(ev.tile);
                s.tsumo[ev.player] = ev.tile;
            }
            else if (ev.type === 'dahai') {
                const h = s.hands[ev.player];
                const i = h.indexOf(ev.tile);
                if (i !== -1) h.splice(i, 1);
                s.rivers[ev.player].push({
                    tile: ev.tile,
                    tsumogiri: ev.tsumogiri,
                    reach: s.reachIdx[ev.player] === idx
                });
                s.tsumo[ev.player] = null;
            }
            else if (ev.type === 'reach' && ev.step === 1) {
                s.reach[ev.player] = true;
                s.reachIdx[ev.player] = idx + 1;
            }
            else if (ev.type.startsWith('naki_')) {
                const type = ev.type.replace('naki_', '');
                const meld = { type, tiles: [], from: ev.from_who, calledIdx: 0 };
                
                if (type === 'chi') {
                    meld.tiles = ev.tiles.map(k => k * 4);
                    meld.calledIdx = ev.called_idx;
                    ev.tiles.forEach((k, i) => {
                        if (i !== ev.called_idx) {
                            const h = s.hands[ev.player];
                            const idx = h.findIndex(t => Math.floor(t / 4) === k);
                            if (idx !== -1) h.splice(idx, 1);
                        }
                    });
                } else if (type === 'pon') {
                    meld.tiles = [ev.tile_kind * 4, ev.tile_kind * 4 + 1, ev.tile_kind * 4 + 2];
                    for (let i = 0; i < 2; i++) {
                        const h = s.hands[ev.player];
                        const idx = h.findIndex(t => Math.floor(t / 4) === ev.tile_kind);
                        if (idx !== -1) h.splice(idx, 1);
                    }
                } else if (type === 'ankan' || type === 'daiminkan') {
                    meld.tiles = [ev.tile_kind * 4, ev.tile_kind * 4 + 1, ev.tile_kind * 4 + 2, ev.tile_kind * 4 + 3];
                    const cnt = type === 'ankan' ? 4 : 3;
                    for (let i = 0; i < cnt; i++) {
                        const h = s.hands[ev.player];
                        const idx = h.findIndex(t => Math.floor(t / 4) === ev.tile_kind);
                        if (idx !== -1) h.splice(idx, 1);
                    }
                }
                
                s.melds[ev.player].push(meld);
            }
            
            return s;
        }
        
        function render() {
            const rd = gameData.rounds[roundIdx];
            const ba = Math.floor(rd.kyoku / 4);
            const num = (rd.kyoku % 4) + 1;
            
            document.getElementById('kyoku-title').textContent = 
                WIND_CHARS[ba] + num + '局 ' + rd.honba + '本場';
            
            // ドラ
            const doraEl = document.getElementById('dora-tiles');
            doraEl.innerHTML = '';
            rd.dora.forEach(d => doraEl.appendChild(createTile(d, 'small')));
            
            // 状態計算
            let st = initState(rd);
            for (let i = 0; i <= eventIdx && i < rd.events.length; i++) {
                st = applyEvent(st, rd.events[i], i);
            }
            
            // イベント情報
            document.getElementById('turn-count').textContent = eventIdx + 1;
            document.getElementById('total-events').textContent = rd.events.length;
            
            let evText = '配牌';
            if (eventIdx >= 0 && eventIdx < rd.events.length) {
                const ev = rd.events[eventIdx];
                const pname = gameData.players[ev.player]?.name || 'P' + ev.player;
                if (ev.type === 'tsumo') evText = pname + ' ツモ ' + getTileInfo(ev.tile).char;
                else if (ev.type === 'dahai') evText = pname + ' 打 ' + getTileInfo(ev.tile).char + (ev.tsumogiri ? '(ツモ切)' : '');
                else if (ev.type === 'reach') evText = pname + ' リーチ!';
                else if (ev.type.startsWith('naki_')) {
                    const names = {chi:'チー', pon:'ポン', ankan:'暗槓', daiminkan:'大明槓', kakan:'加槓'};
                    evText = pname + ' ' + (names[ev.type.replace('naki_','')] || ev.type);
                }
            }
            document.getElementById('current-event').textContent = evText;
            
            // プレイヤー表示
            const container = document.getElementById('players-container');
            container.innerHTML = '';
            
            for (let p = 0; p < 4; p++) {
                const isSelf = (p === 0);
                const area = document.createElement('div');
                area.className = 'player-area' + (isSelf ? ' self' : '');
                
                const windIdx = (p - rd.dealer + 4) % 4;
                const isDealer = windIdx === 0;
                
                // ヘッダー
                const header = document.createElement('div');
                header.className = 'player-header';
                header.innerHTML = `
                    <div class="player-name">
                        <span class="wind ${isDealer ? 'dealer' : ''}">${WIND_CHARS[windIdx]}</span>
                        ${gameData.players[p]?.name || 'P' + p}
                        ${st.reach[p] ? '<span class="player-reach">リーチ</span>' : ''}
                    </div>
                    <div class="player-score">${st.scores[p]}点</div>
                `;
                area.appendChild(header);
                
                // 手牌セクション
                const handSection = document.createElement('div');
                handSection.className = 'hand-section';
                
                const hand = document.createElement('div');
                hand.className = 'hand';
                
                let tiles = [...st.hands[p]];
                if (autoSort) tiles.sort((a, b) => a - b);
                const tsumoTile = st.tsumo[p];
                
                const shouldShow = isSelf || showHands;
                
                tiles.forEach(t => {
                    const isTsumo = t === tsumoTile;
                    hand.appendChild(createTile(t, (isSelf ? 'large ' : '') + (isTsumo ? 'tsumo' : ''), !shouldShow));
                });
                
                handSection.appendChild(hand);
                
                // 鳴き
                if (st.melds[p].length > 0) {
                    const meldsDiv = document.createElement('div');
                    meldsDiv.className = 'melds';
                    st.melds[p].forEach(m => {
                        const meldDiv = document.createElement('div');
                        meldDiv.className = 'meld';
                        m.tiles.forEach((t, i) => {
                            const isCalled = (m.calledIdx !== undefined && i === m.calledIdx) ||
                                            (m.type === 'pon' && i === m.from);
                            meldDiv.appendChild(createTile(t, isCalled ? 'sideways' : ''));
                        });
                        meldsDiv.appendChild(meldDiv);
                    });
                    handSection.appendChild(meldsDiv);
                }
                
                area.appendChild(handSection);
                
                // 河
                if (st.rivers[p].length > 0) {
                    const riverLabel = document.createElement('div');
                    riverLabel.className = 'river-label';
                    riverLabel.textContent = '河';
                    area.appendChild(riverLabel);
                    
                    const river = document.createElement('div');
                    river.className = 'river';
                    st.rivers[p].forEach(r => {
                        river.appendChild(createTile(r.tile, 'small' + (r.reach ? ' reach-tile' : '')));
                    });
                    area.appendChild(river);
                }
                
                container.appendChild(area);
            }
            
            // 結果
            const resultBox = document.getElementById('result-box');
            if (eventIdx >= rd.events.length - 1 && rd.result) {
                resultBox.classList.add('show');
                const res = rd.result;
                if (res.type === 'agari') {
                    document.getElementById('result-title').textContent = res.is_tsumo ? 'ツモ!' : 'ロン!';
                    const winner = gameData.players[res.winner]?.name || 'P' + res.winner;
                    document.getElementById('result-detail').textContent = 
                        winner + ' ' + res.fu + '符 ' + res.points + '点';
                } else {
                    document.getElementById('result-title').textContent = '流局';
                    document.getElementById('result-detail').textContent = '';
                }
            } else {
                resultBox.classList.remove('show');
            }
        }
        
        function renderTabs() {
            const tabs = document.getElementById('round-tabs');
            tabs.innerHTML = gameData.rounds.map((r, i) => {
                const ba = Math.floor(r.kyoku / 4);
                const num = (r.kyoku % 4) + 1;
                return `<button class="round-tab ${i === roundIdx ? 'active' : ''}" 
                        onclick="selectRound(${i})">${WIND_CHARS[ba]}${num} ${r.honba}本</button>`;
            }).join('');
        }
        
        function selectRound(i) {
            roundIdx = i;
            eventIdx = -1;
            stopAuto();
            renderTabs();
            render();
        }
        
        function goStart() { eventIdx = -1; render(); }
        function goEnd() { eventIdx = gameData.rounds[roundIdx].events.length - 1; render(); }
        function goNext() {
            if (eventIdx < gameData.rounds[roundIdx].events.length - 1) {
                eventIdx++;
                render();
            }
        }
        function goPrev() { if (eventIdx >= 0) { eventIdx--; render(); } }
        
        function toggleAuto() {
            if (autoInterval) stopAuto();
            else startAuto();
        }
        
        function startAuto() {
            document.getElementById('auto-btn').textContent = '⏸ 停止';
            autoInterval = setInterval(() => {
                if (eventIdx < gameData.rounds[roundIdx].events.length - 1) goNext();
                else stopAuto();
            }, 350);
        }
        
        function stopAuto() {
            if (autoInterval) { clearInterval(autoInterval); autoInterval = null; }
            document.getElementById('auto-btn').textContent = '▶ 再生';
        }
        
        document.getElementById('show-hands').onchange = e => { showHands = e.target.checked; render(); };
        document.getElementById('auto-sort').onchange = e => { autoSort = e.target.checked; render(); };
        
        document.addEventListener('keydown', e => {
            if (e.key === 'ArrowRight' || e.key === ' ') { e.preventDefault(); goNext(); }
            if (e.key === 'ArrowLeft') { e.preventDefault(); goPrev(); }
            if (e.key === 'Home') goStart();
            if (e.key === 'End') goEnd();
        });
        
        renderTabs();
        render();
    </script>
</body>
</html>'''
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description='牌譜ビューア')
    parser.add_argument('xml_file', help='XMLファイル')
    parser.add_argument('-o', '--output', help='出力ファイル（デフォルト: output/paifu/）')
    parser.add_argument('--open', action='store_true', help='ブラウザで開く')
    
    args = parser.parse_args()
    
    print(f'📖 読み込み中: {args.xml_file}')
    data = parse_xml_to_json(args.xml_file)
    
    # 出力先をoutput/paifu/に設定
    script_dir = Path(__file__).parent.parent
    output_dir = script_dir / 'output' / 'paifu'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output = args.output or str(output_dir / f'paifu_{Path(args.xml_file).stem}.html')
    generate_html(data, output)
    print(f'✅ 生成: {output}')
    
    if args.open:
        webbrowser.open(f'file://{os.path.abspath(output)}')


if __name__ == '__main__':
    main()

