"""
单股买卖信号报告

用法:
    python single_signal_report.py 000625          # 数据2年, 信号360天
    python single_signal_report.py 000625 --days 90 # 数据2年, 信号90天
    python single_signal_report.py 000625 --start 20240101 --days 720   # 指定起始日期, 信号720天

离线模式:
    python single_signal_report.py 000625 --offline                    # 使用默认离线目录
    python single_signal_report.py 000625 --offline --dir ./my_data    # 指定离线目录
    python single_signal_report.py 000625 --offline --start 20240101 --days 720
"""

import argparse
import sys
from datetime import datetime, timedelta

from core import get_stock_name
from data_fetcher import fetch_daily_kline
from chanlun import ChanLunAnalyzer


def main():
    parser = argparse.ArgumentParser(description="单股缠论日线分析报告")
    parser.add_argument("code", type=str, help="股票代码 (如 000625)")
    parser.add_argument("--days", type=int, default=360, help="信号历史回看天数 (默认360)")
    parser.add_argument("--start", type=str, default="", help="数据起始日期 YYYYMMDD (默认2年前，保证MA144)")
    parser.add_argument("--offline", action="store_true", help="离线模式: 从本地pkl读取数据")
    parser.add_argument("--dir", type=str, default="", help="离线数据目录 (默认 offline_data/)")
    args = parser.parse_args()

    code = args.code.zfill(6)
    offline_dir = args.dir if args.dir else "offline_data" if args.offline else ""

    # --start: 数据起始日, 默认2年前 (保证MA144)
    if args.start:
        start_date = args.start
        # --days 从起始日往后算
        end_cut = (datetime.strptime(start_date, "%Y%m%d") + timedelta(days=args.days)).strftime("%Y%m%d")
        lookback_days = args.days
    else:
        start_date = (datetime.now() - timedelta(days=730)).strftime("%Y%m%d")
        end_cut = ""
        lookback_days = args.days

    name = get_stock_name(code)

    # 拉取数据
    mode_tag = f"[离线:{offline_dir}]" if offline_dir else "[在线]"
    print(f"\n  {mode_tag} 正在获取 {code} {name} 数据...", end="", flush=True)

    df = None
    if offline_dir:
        from download_offline import load_offline_data
        df = load_offline_data(code, offline_dir)
        if df is None:
            print(f"\n  [错误] 离线数据不存在: {offline_dir}/{code}.pkl")
            sys.exit(1)
    else:
        try:
            df = fetch_daily_kline(code, start_date=start_date)
        except RuntimeError as e:
            print(f"\n  [错误] {e}")
            sys.exit(1)

    if df is None or len(df) < 20:
        print(f"\n  [错误] 数据不足")
        sys.exit(1)

    # 如果指定了结束日期, 截断数据 (+1天保证底分型确认所需K线不丢失)
    if end_cut:
        import pandas as pd
        ed = pd.to_datetime(end_cut, format="%Y%m%d") + timedelta(days=1)
        df = df[df["date"] <= ed].reset_index(drop=True)
        if len(df) < 20:
            print(f"\n  [错误] 区间数据不足")
            sys.exit(1)

    print(f" OK ({len(df)}K线, {df['date'].iloc[0].strftime('%Y-%m-%d')} ~ {df['date'].iloc[-1].strftime('%Y-%m-%d')})")

    # 分析
    print(f"  正在分析缠论信号...", end="", flush=True)
    analyzer = ChanLunAnalyzer(df, name=name, lookback_days=lookback_days)
    analyzer.analyze()
    print(f" 完成\n")
    print(analyzer.get_summary())


if __name__ == "__main__":
    main()
