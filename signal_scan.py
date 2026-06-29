"""
缠论信号扫描报告 — 支持自定义天数、信号类型过滤

用法:
    python signal_scan.py                        # 默认近5日, 全部信号
    python signal_scan.py --days 10              # 近10日
    python signal_scan.py --buy                  # 仅买点
    python signal_scan.py --sell                 # 仅卖点
    python signal_scan.py --top 20               # 仅显示前20只
    python signal_scan.py --days 7 --buy --output report.txt
"""

import argparse
import sys
import time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

from screener import get_screened_stocks
from data_fetcher import fetch_daily_kline
from chanlun import ChanLunAnalyzer, BuySellType
from config import SCAN_MAX_WORKERS


def main():
    parser = argparse.ArgumentParser(description="缠论信号扫描报告")
    parser.add_argument("--days", type=int, default=5, help="回看交易日数 (默认5)")
    parser.add_argument("--buy", action="store_true", help="仅显示买点")
    parser.add_argument("--sell", action="store_true", help="仅显示卖点")
    parser.add_argument("--top", type=int, default=0, help="仅显示前N只 (0=全部)")
    parser.add_argument("--output", type=str, default="", help="输出到文件")
    parser.add_argument("--workers", type=int, default=SCAN_MAX_WORKERS,
                        help=f"并行线程数 (默认{SCAN_MAX_WORKERS})")
    parser.add_argument("--limit", type=int, default=0, help="限制扫描数量 (0=全部)")
    args = parser.parse_args()

    buy_types = {"一买", "二买", "三买"}
    sell_types = {"一卖", "二卖", "三卖"}

    if args.buy and args.sell:
        show_types = buy_types | sell_types
    elif args.buy:
        show_types = buy_types
    elif args.sell:
        show_types = sell_types
    else:
        show_types = buy_types | sell_types

    pool = get_screened_stocks()
    codes = list(pool.keys())
    if args.limit > 0:
        codes = codes[:args.limit]

    filter_label = "全部" if show_types == buy_types | sell_types else \
                   "仅买点" if show_types == buy_types else "仅卖点"
    print(f"股票池: {len(codes)} 只  近{args.days}日  {filter_label}  并行{args.workers}线程")

    def scan_one(code):
        name = pool.get(code, code)
        try:
            df = fetch_daily_kline(code, start_date="20240101")
            if df is None or len(df) < 100:
                return None
            a = ChanLunAnalyzer(df, name=name, lookback_days=0)
            r = a.analyze()
            n = len(df)
            recent = [p for p in r.buy_sell_points
                      if p.idx >= n - args.days and p.bstype.value in show_types]
            if not recent:
                return None
            return {
                "code": code, "name": name,
                "price": round(df["close"].iloc[-1], 2),
                "signals": [(p.date, p.bstype.value, round(p.price, 2), p.reason[:45])
                            for p in sorted(recent, key=lambda x: x.idx)]
            }
        except Exception:
            return None

    results = []
    done = 0
    total = len(codes)
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(scan_one, c): c for c in codes}
        for f in as_completed(futures):
            done += 1
            code = futures[f]
            elapsed = time.time() - start_time
            eta = elapsed / done * (total - done) if done > 0 else 0
            print(f"\r  分析中 {done}/{total} ({done*100//total}%)  "
                  f"当前:{code}  已发现:{len(results)}个信号  "
                  f"{elapsed:.0f}s/预计{eta:.0f}s", end="", flush=True)
            r = f.result()
            if r:
                results.append(r)
    print()  # 换行

    results.sort(key=lambda x: x["code"])
    if args.top > 0:
        results = results[:args.top]

    # 统计
    buy_total = sum(1 for r in results for s in r["signals"] if s[1] in buy_types)
    sell_total = sum(1 for r in results for s in r["signals"] if s[1] in sell_types)

    lines = []
    w = lines.append
    w(f"{'='*80}")
    w(f"  缠论信号扫描报告")
    w(f"  股票池: {len(pool)}只 | 有信号: {len(results)}只 | 买点: {buy_total} | 卖点: {sell_total}")
    w(f"  近{args.days}日  {filter_label}  生成: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    w(f"{'='*80}")

    for r in results:
        sigs = r["signals"]
        buy = [s for s in sigs if s[1] in buy_types]
        sell = [s for s in sigs if s[1] in sell_types]
        w(f"\n  {r['code']} {r['name']}  最新: {r['price']}  信号: {len(sigs)}个")
        if buy:
            w(f"    买: {' | '.join(f'[{s[0]}] {s[1]} {s[2]}' for s in buy)}")
        if sell:
            w(f"    卖: {' | '.join(f'[{s[0]}] {s[1]} {s[2]}' for s in sell)}")

    w(f"\n{'='*80}")
    w(f"共 {len(results)} 只股票在近{args.days}日触发信号")

    text = "\n".join(lines)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"\n报告已保存: {args.output}")


if __name__ == "__main__":
    main()
