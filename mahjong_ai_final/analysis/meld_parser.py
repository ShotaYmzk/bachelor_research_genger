"""
副露コード（面子コード）解析モジュール

天鳳の牌譜XMLにおける<N>タグのm属性を解析する。

参考:
- https://blog.kobalab.net/entry/20170228/1488294993
- https://blog.kobalab.net/entry/20170720/1500479235

面子コード（m属性）の構造:
16ビット値を10進数で表現

■ チー (bit2が1)
  - bit 0-1: 鳴いた相手（0=上家、相対位置）
  - bit 2: 1 (チー識別)
  - bit 3-4: どの牌を鳴いたか（順子の中での位置）
  - bit 5-6: 赤牌フラグ（0-2番目の牌が赤か）
  - bit 7-15: 順子の種類

■ ポン (bit3が1、bit2が0)
  - bit 0-1: 鳴いた相手
  - bit 3: 1 (ポン識別)
  - bit 4: 未使用牌の位置
  - bit 5-6: 赤牌フラグ
  - bit 7-8: 未使用牌の位置
  - bit 9-15: 牌種類

■ 加槓 (bit4が1)
  - ポンに1枚追加
  - bit 0-1: ポン時の相手
  - bit 4: 1 (加槓識別)
  - bit 5-6: 赤牌フラグ
  - bit 9-15: 牌種類

■ 大明槓 (bit2,3,4が全て0で、from_who != 0)
  - bit 0-1: 鳴いた相手
  - bit 8-15: 牌種類

■ 暗槓 (bit2,3,4が全て0で、from_who == 0)
  - bit 8-15: 牌種類
"""

from dataclasses import dataclass
from typing import List, Optional
from .constants import tile34_to_name


@dataclass
class Meld:
    """副露情報"""
    meld_type: str  # 'chi', 'pon', 'kakan', 'daiminkan', 'ankan'
    tiles: List[int]  # 牌番号（136形式）のリスト
    from_who: int  # 誰から鳴いたか（相対位置: 0=自分, 1=下家, 2=対面, 3=上家）
    called_tile: Optional[int] = None  # 鳴いた牌（136形式）
    has_aka: bool = False  # 赤牌を含むか
    
    def __str__(self) -> str:
        type_names = {
            'chi': 'チー',
            'pon': 'ポン',
            'kakan': '加槓',
            'daiminkan': '大明槓',
            'ankan': '暗槓',
        }
        return f"{type_names.get(self.meld_type, self.meld_type)}"


def parse_meld(m: int) -> Meld:
    """
    副露コード（m属性）を解析
    
    Args:
        m: 面子コード（16ビット整数）
    
    Returns:
        Meld: 副露情報
    """
    from_who = m & 0x03
    
    # チー判定（bit2が1）
    if m & 0x04:
        return _parse_chi(m)
    
    # ポン判定（bit3が1）
    if m & 0x08:
        return _parse_pon(m)
    
    # 加槓判定（bit4が1）
    if m & 0x10:
        return _parse_kakan(m)
    
    # 大明槓 or 暗槓
    if from_who == 0:
        return _parse_ankan(m)
    else:
        return _parse_daiminkan(m)


def _parse_chi(m: int) -> Meld:
    """チーを解析"""
    from_who = m & 0x03
    
    # 順子の基本牌（0-20の範囲で順子を特定）
    # bit10-15: 順子パターン
    t = (m >> 10) * 3
    
    # 順子の先頭牌（34形式）
    base_tile = t // 3
    if base_tile >= 7:  # 筒子
        base_tile += 2
    if base_tile >= 16:  # 索子
        base_tile += 2
    
    # より正確な解析
    # m >> 10 で順子の種類を取得
    pattern = m >> 10
    suit = pattern // 7  # 0=萬子, 1=筒子, 2=索子
    num = pattern % 7  # 順子開始番号（0-6）
    
    base34 = suit * 9 + num
    
    # どの牌を鳴いたか
    called_pos = (m >> 3) & 0x03
    
    # 136形式の牌番号を計算（簡易版）
    tiles = [
        base34 * 4,
        (base34 + 1) * 4,
        (base34 + 2) * 4,
    ]
    
    # 赤牌フラグ
    aka_flags = (m >> 5) & 0x03
    has_aka = aka_flags != 0
    
    return Meld(
        meld_type='chi',
        tiles=tiles,
        from_who=from_who,
        called_tile=tiles[called_pos] if called_pos < 3 else None,
        has_aka=has_aka,
    )


def _parse_pon(m: int) -> Meld:
    """ポンを解析"""
    from_who = m & 0x03
    
    # 牌の種類（34形式）
    t = (m >> 9) // 3
    
    # 赤牌フラグ
    aka_flags = (m >> 5) & 0x03
    has_aka = aka_flags != 0
    
    # 136形式の牌番号
    tiles = [t * 4, t * 4 + 1, t * 4 + 2]
    
    return Meld(
        meld_type='pon',
        tiles=tiles,
        from_who=from_who,
        has_aka=has_aka,
    )


def _parse_kakan(m: int) -> Meld:
    """加槓を解析"""
    from_who = m & 0x03
    
    # 牌の種類（34形式）
    t = (m >> 9) // 3
    
    # 赤牌フラグ
    aka_flags = (m >> 5) & 0x03
    has_aka = aka_flags != 0
    
    # 136形式の牌番号（4枚）
    tiles = [t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3]
    
    return Meld(
        meld_type='kakan',
        tiles=tiles,
        from_who=from_who,
        has_aka=has_aka,
    )


def _parse_daiminkan(m: int) -> Meld:
    """大明槓を解析"""
    from_who = m & 0x03
    
    # 牌の種類（34形式）
    t = (m >> 8) // 4
    
    # 136形式の牌番号（4枚）
    tiles = [t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3]
    
    # 赤牌チェック（5萬、5筒、5索の場合）
    has_aka = t in [4, 13, 22]  # 5萬、5筒、5索
    
    return Meld(
        meld_type='daiminkan',
        tiles=tiles,
        from_who=from_who,
        has_aka=has_aka,
    )


def _parse_ankan(m: int) -> Meld:
    """暗槓を解析"""
    # 牌の種類（34形式）
    t = (m >> 8) // 4
    
    # 136形式の牌番号（4枚）
    tiles = [t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3]
    
    # 赤牌チェック
    has_aka = t in [4, 13, 22]
    
    return Meld(
        meld_type='ankan',
        tiles=tiles,
        from_who=0,
        has_aka=has_aka,
    )


def get_meld_type_name(meld_type: str) -> str:
    """副露タイプの日本語名を取得"""
    names = {
        'chi': 'チー',
        'pon': 'ポン',
        'kakan': '加槓',
        'daiminkan': '大明槓',
        'ankan': '暗槓',
    }
    return names.get(meld_type, meld_type)


def is_kan(meld: Meld) -> bool:
    """槓かどうか"""
    return meld.meld_type in ('kakan', 'daiminkan', 'ankan')


def is_open_meld(meld: Meld) -> bool:
    """鳴き（門前を崩す副露）かどうか"""
    return meld.meld_type in ('chi', 'pon', 'daiminkan', 'kakan')



