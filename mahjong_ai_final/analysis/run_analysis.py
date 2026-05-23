#!/usr/bin/env python3
"""
麻雀牌譜分析実行スクリプト

使用方法:
    python -m analysis.run_analysis [options]

オプション:
    --input-dir: XMLファイルのディレクトリ
    --log-dir: ログ出力先ディレクトリ
    --report-dir: レポート出力先ディレクトリ
    --limit: 処理ファイル数上限（テスト用）
    --year: 分析年（レポートタイトル用）
"""

import os
import sys
import argparse
import datetime
from pathlib import Path

# パス設定
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.analyzer import analyze_xml_files
from analysis.report import generate_report, generate_csv_report

# デフォルトパス
BASE_DIR = '/home/ubuntu/Documents/mahjong_ai_final'


def main():
    parser = argparse.ArgumentParser(description='麻雀牌譜分析ツール')
    parser.add_argument('--input-dir', '-i', 
                        default='/home/ubuntu/Documents/xml_logs_2023',
                        help='XMLファイルのディレクトリ')
    parser.add_argument('--log-dir',
                        default=os.path.join(BASE_DIR, 'logs'),
                        help='ログ出力先ディレクトリ')
    parser.add_argument('--report-dir',
                        default=os.path.join(BASE_DIR, 'reports'),
                        help='レポート出力先ディレクトリ')
    parser.add_argument('--limit', '-l', type=int, default=None,
                        help='処理ファイル数上限（テスト用）')
    parser.add_argument('--year', '-y', default='2023',
                        help='分析年')
    
    args = parser.parse_args()
    
    # 出力ディレクトリ作成
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    
    # タイムスタンプ
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # ファイルパス（ログとレポートを分離）
    log_file = os.path.join(args.log_dir, f"analysis_{args.year}_{timestamp}.log")
    report_file = os.path.join(args.report_dir, f"analysis_{args.year}_{timestamp}.txt")
    csv_file = os.path.join(args.report_dir, f"analysis_{args.year}_{timestamp}.csv")
    
    def log(msg):
        """ログ出力"""
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{ts}] {msg}"
        print(log_line)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(log_line + "\n")
    
    def progress_callback(current, total, message):
        """進捗コールバック"""
        log(f"{message} ({current}/{total}, {current/total*100:.1f}%)")
    
    # 開始
    log("=" * 60)
    log("天鳳牌譜分析ツール v2.0")
    log("=" * 60)
    log(f"入力: {args.input_dir}")
    log(f"ログ出力: {log_file}")
    log(f"レポート出力: {report_file}")
    if args.limit:
        log(f"ファイル数上限: {args.limit}")
    log("")
    
    # 入力ディレクトリ確認
    if not os.path.exists(args.input_dir):
        log(f"エラー: 入力ディレクトリが見つかりません: {args.input_dir}")
        return 1
    
    # 分析実行
    log("分析開始...")
    result = analyze_xml_files(
        args.input_dir,
        limit=args.limit,
        progress_callback=progress_callback
    )
    
    log("")
    log("分析完了。レポート生成中...")
    
    # テキストレポート生成・保存
    report_text = generate_report(result, year=args.year)
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    log(f"テキストレポート保存: {report_file}")
    
    # CSVレポート生成・保存
    csv_text = generate_csv_report(result)
    with open(csv_file, 'w', encoding='utf-8') as f:
        f.write(csv_text)
    log(f"CSVレポート保存: {csv_file}")
    
    # コンソール出力
    print("\n" + report_text)
    
    log("")
    log("全処理完了")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())



