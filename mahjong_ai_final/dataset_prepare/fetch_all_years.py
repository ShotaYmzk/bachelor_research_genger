#!/usr/bin/env python3
"""
fetch_all_years.py
天鳳の全年度（2009-2022）のXMLログをダウンロードするスクリプト
各年度ごとに別フォルダに保存する
"""

import re
import os
import glob
import requests
from time import sleep
import html
import argparse
from datetime import datetime

# --- 設定 ---
# 元データのHTMLファイルが入っているディレクトリ
HTML_BASE_DIR = "/home/ubuntu/Documents/Tenhou-dataset"
# XMLファイルを保存するベースディレクトリ
XML_BASE_DIR = "/home/ubuntu/Documents"
# 処理したい年の範囲 (2009-2022, 2023は既に処理済み)
DEFAULT_YEAR_RANGE = range(2009, 2023)  # 2023は含まない
# --- 設定ここまで ---


def download_xml_requests(url, save_dir):
    """
    指定されたURLからrequestsを使い、<mjloggm> タグブロックのみを検出・抽出し、
    HTMLエンティティをデコードしてXMLファイルとして保存する。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # ログID抽出 (ファイル名用)
    log_id_match = re.search(r'\?(\d+gm-[\w-]+)', url)
    if not log_id_match:
        print(f"エラー: URLからログIDを抽出できません: {url}")
        return None
    log_id = log_id_match.group(1)
    file_path = os.path.join(save_dir, f"{log_id}.xml")

    if os.path.exists(file_path):
        # 既存ファイルはスキップ（詳細ログ出力を省略）
        return file_path

    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()

        response.encoding = response.apparent_encoding
        html_text = response.text

        # <mjloggm ...> から </mjloggm> までを抽出
        mjlog_match = re.search(r'(<mjloggm[^>]*>.*?</mjloggm>)', html_text, re.DOTALL | re.IGNORECASE)

        if not mjlog_match:
            print(f"エラー: <mjloggm> タグが見つかりません: {url}")
            return None

        raw_log = mjlog_match.group(1).strip()
        if not raw_log:
            print(f"警告: {url} のログ内容が空です")
            return None

        # HTMLエンティティをデコード
        decoded_log = html.unescape(raw_log)

        # ファイルに書き込む
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(decoded_log)

        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            print(f"ダウンロード成功: {os.path.basename(file_path)}")
            return file_path
        else:
            print(f"エラー: ファイルが生成されなかったか空です: {file_path}")
            return None

    except requests.exceptions.RequestException as e:
        print(f"リクエスト失敗 {url}: {e}")
        return None
    except Exception as e:
        print(f"予期せぬエラー {url}: {e}")
        return None
    finally:
        # サーバー負荷軽減
        sleep(0.3)


def fetch_xml_for_year(year, html_base_dir=HTML_BASE_DIR, xml_base_dir=XML_BASE_DIR):
    """
    指定された年のXMLファイルをダウンロードする。
    """
    year_str = str(year)
    html_dir = os.path.join(html_base_dir, year_str)
    xml_save_dir = os.path.join(xml_base_dir, f"xml_logs_{year_str}")
    
    print(f"\n{'='*60}")
    print(f"年度 {year} の処理を開始")
    print(f"HTMLソース: {html_dir}")
    print(f"XML保存先: {xml_save_dir}")
    print(f"{'='*60}")
    
    if not os.path.exists(html_dir):
        print(f"ディレクトリが見つかりません: {html_dir}")
        return []

    # HTMLファイルを検索
    html_files = glob.glob(os.path.join(html_dir, "scc*.html"))
    print(f"{year}年: {len(html_files)} 個の .html ファイルを発見")

    if not html_files:
        print(f".html ファイルが見つかりません")
        return []

    xml_files_downloaded = []
    total_urls = 0
    
    # 各HTMLファイルを処理
    for i, html_file in enumerate(html_files):
        print(f"\n--- HTML処理中 ({i+1}/{len(html_files)}): {os.path.basename(html_file)} ---")
        try:
            with open(html_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except Exception as e:
            print(f"ファイル読み込みエラー {html_file}: {e}")
            continue

        four_player_urls = []
        for line in lines:
            if '四鳳' in line:
                match = re.search(r'href=["\'](http://tenhou\.net/0/\?log=([^"\']+))["\']', line)
                if match:
                    log_param = match.group(2)
                    display_url = f'http://tenhou.net/0/log/?{log_param}'
                    four_player_urls.append(display_url)

        print(f"四鳳URL数: {len(four_player_urls)}")
        total_urls += len(four_player_urls)

        for url in four_player_urls:
            xml_file = download_xml_requests(url, save_dir=xml_save_dir)
            if xml_file:
                xml_files_downloaded.append(xml_file)

    print(f"\n{year}年の処理完了: {len(xml_files_downloaded)} ファイル (総URL数: {total_urls})")
    return xml_files_downloaded


def main():
    parser = argparse.ArgumentParser(description='天鳳XMLログダウンローダー')
    parser.add_argument('--years', type=str, default=None,
                        help='処理する年をカンマ区切りで指定 (例: 2009,2010,2011) または範囲 (例: 2009-2015)')
    parser.add_argument('--start-year', type=int, default=None,
                        help='開始年')
    parser.add_argument('--end-year', type=int, default=None,
                        help='終了年 (含む)')
    args = parser.parse_args()

    # 年の範囲を決定
    if args.years:
        if '-' in args.years and ',' not in args.years:
            # 範囲指定 (例: 2009-2015)
            start, end = args.years.split('-')
            years = list(range(int(start), int(end) + 1))
        else:
            # カンマ区切り (例: 2009,2010,2011)
            years = [int(y.strip()) for y in args.years.split(',')]
    elif args.start_year and args.end_year:
        years = list(range(args.start_year, args.end_year + 1))
    else:
        years = list(DEFAULT_YEAR_RANGE)

    print("=" * 60)
    print(f"天鳳XMLログダウンローダー")
    print(f"開始時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"処理対象年: {years}")
    print(f"HTMLベースディレクトリ: {HTML_BASE_DIR}")
    print(f"XML保存ベースディレクトリ: {XML_BASE_DIR}")
    print("=" * 60)

    if not os.path.exists(HTML_BASE_DIR):
        print(f"エラー: HTMLベースディレクトリが存在しません: {HTML_BASE_DIR}")
        return

    all_xml_files = []
    for year in years:
        xml_files = fetch_xml_for_year(year)
        all_xml_files.extend(xml_files)

    print("\n" + "=" * 60)
    print(f"全処理完了!")
    print(f"終了時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"総ダウンロードファイル数: {len(all_xml_files)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
