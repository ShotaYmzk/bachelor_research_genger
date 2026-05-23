"""
麻雀牌譜分析パッケージ

天鳳の牌譜XMLファイルを解析し、詳細な統計情報を出力する。
"""

from .constants import YAKU_NAMES, TILE_NAMES
from .statistics import AnalysisResult
from .analyzer import analyze_xml_files
from .report import generate_report

__all__ = [
    'YAKU_NAMES',
    'TILE_NAMES', 
    'AnalysisResult',
    'analyze_xml_files',
    'generate_report',
]



