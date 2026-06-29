"""
单股回测 — 统一调用 core.py

用法:
    python single_backtest.py 000625
    python single_backtest.py 000625 --capital 20000
    python single_backtest.py 000625 --start 20220101 --end 20231231
    python single_backtest.py 000625 --capital 5000 --start 20240101

离线模式:
    python single_backtest.py 000625 --offline                          # 使用默认离线目录
    python single_backtest.py 000625 --offline --dir ./my_data          # 指定离线目录
    python single_backtest.py 000625 --offline --start 20220101 --end 20231231  # 指定区间
"""

import argparse
import sys
from datetime import datetime, timedelta

from core import (
    get_buy_types, get_sell_types,
    get_stock_name,
    prepare_backtest_data, run_simulation,
    print_single_report,
)

BUY_TYPES = get_buy_types()
SELL_TYPES = get_sell_types()


def main():
    parser = argparse.ArgumentParser(description="单股缠论回测")
    parser.add_argument("code", type=str, help="股票代码")
    parser.add_argument("--capital", type=int, default=10000, help="初始资金(元)")
    parser.add_argument("--start", type=str, default="", help="起始日期 YYYYMMDD")
    parser.add_argument("--end", type=str, default="", help="结束日期 YYYYMMDD")
    parser.add_argument("--offline", action="store_true", help="离线模式: 从本地pkl读取数据")
    parser.add_argument("--dir", type=str, default="", help="离线数据目录 (默认 offline_data/)")
    args = parser.parse_args()

    code = args.code.zfill(6)
    capital = args.capital
    start_date = args.start if args.start else (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
    end_date = args.end if args.end else datetime.now().strftime("%Y%m%d")
    offline_dir = args.dir if args.dir else "offline_data" if args.offline else ""

    name = get_stock_name(code)

    mode_tag = f"[离线:{offline_dir}]" if offline_dir else "[在线]"
    print(f"\n  {mode_tag} 正在获取 {code} {name} 数据...", end="", flush=True)
    df, r, a, signals, start_idx, err = prepare_backtest_data(
        code, name, capital, start_date, end_date,
        max_price=99999, offline_dir=offline_dir, skip_fundamental=True)
    if err:
        print(f"\n  [错误] {err}")
        sys.exit(1)
    print(f" OK ({len(df)}K线)")

    trades, final_cash, final_pos, _ = run_simulation(
        df, signals, r.pivots, a, capital, BUY_TYPES, SELL_TYPES, start_idx)

    print_single_report(code, name, df, r, signals, trades,
                        capital, final_cash, final_pos)


if __name__ == "__main__":
    main()
