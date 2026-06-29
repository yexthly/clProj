"""
持仓监控工具 — 扫描持有列表的缠论信号和盈亏状态

用法:
    python holdings_monitor.py                     # 全量扫描持有列表
    python holdings_monitor.py --code 600036        # 仅查看指定持仓
    python holdings_monitor.py --summary            # 仅显示汇总
    python holdings_monitor.py --output report.txt  # 保存报告

持有列表配置在 config.py 的 HOLDINGS 变量中。
"""

import argparse
import sys
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional

import pandas as pd

from config import HOLDINGS, SCAN_MAX_WORKERS, BUY_TYPES_CONFIG, SELL_TYPES_CONFIG
from data_fetcher import fetch_daily_kline
from chanlun import ChanLunAnalyzer, BuySellType
from core import get_stock_name


def analyze_holding(code: str, name: str, entry_price: float, entry_date: str,
                    entry_reason: str) -> Optional[Dict]:
    """分析单只持仓的缠论信号和盈亏"""
    try:
        # 拉取足够历史数据 (从入场日往前推约1年确保MA144有效)
        df = fetch_daily_kline(code, start_date="20240101")
        if df is None or len(df) < 100:
            return None

        # 缠论分析
        a = ChanLunAnalyzer(df, name=name, lookback_days=0)
        r = a.analyze()

        # 最新价格
        latest_close = float(df["close"].iloc[-1])
        latest_date = str(df["date"].iloc[-1].strftime("%Y-%m-%d"))
        profit_pct = round((latest_close - entry_price) / entry_price * 100, 2)

        # 最近5日的信号
        n = len(df)
        recent_signals = [p for p in r.buy_sell_points if p.idx >= n - 5]

        # 趋势方向
        trend = r.trend

        # 最新信号类型
        signal_type = r.recent_signal.value if r.recent_signal != BuySellType.NONE else "-"

        return {
            "code": code,
            "name": name,
            "entry_price": entry_price,
            "entry_date": entry_date,
            "entry_reason": entry_reason,
            "latest_price": latest_close,
            "latest_date": latest_date,
            "profit_pct": profit_pct,
            "trend": trend,
            "signal_type": signal_type,
            "recent_signals": [(p.date, p.bstype.value, round(p.price, 2), p.reason[:40])
                               for p in recent_signals],
            "pivot_count": len(r.pivots),
            "stroke_count": len(r.strokes),
        }
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="持仓监控 — 缠论信号与盈亏")
    parser.add_argument("--code", type=str, default="", help="仅查看指定持仓")
    parser.add_argument("--summary", action="store_true", help="仅显示汇总")
    parser.add_argument("--output", type=str, default="", help="保存报告到文件")
    parser.add_argument("--workers", type=int, default=SCAN_MAX_WORKERS,
                        help=f"并行线程数 (默认{SCAN_MAX_WORKERS})")
    args = parser.parse_args()

    if not HOLDINGS:
        print("持有列表为空。请在 config.py 的 HOLDINGS 中添加持仓信息。")
        print("格式: (\"code\", \"名称\", 入场价, \"入场日期\", \"入场理由\")")
        return

    # 过滤
    if args.code:
        holdings = [h for h in HOLDINGS if h[0] == args.code.zfill(6)]
        if not holdings:
            print(f"持仓中未找到 {args.code}")
            return
    else:
        holdings = list(HOLDINGS)

    print(f"\n{'='*80}")
    print(f"  持仓监控扫描 — {len(holdings)} 只持仓")
    print(f"  扫描时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*80}")

    results = []
    done = 0
    total = len(holdings)
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(analyze_holding, code, name, entry, date, reason): code
            for (code, name, entry, date, reason) in holdings
        }
        for f in as_completed(futures):
            done += 1
            code = futures[f]
            elapsed = time.time() - start_time
            eta = elapsed / done * (total - done) if done > 0 else 0
            print(f"\r  分析中 {done}/{total} ({done*100//total}%)  "
                  f"当前:{code}  {elapsed:.0f}s/预计{eta:.0f}s", end="", flush=True)
            r = f.result()
            if r:
                results.append(r)
    print()

    if not results:
        print("  无有效分析结果")
        return

    # 按盈亏排序 (亏损在前)
    results.sort(key=lambda x: x["profit_pct"])

    # ---- 汇总 ----
    total_count = len(results)
    profit_count = sum(1 for r in results if r["profit_pct"] >= 0)
    loss_count = total_count - profit_count
    avg_profit = round(sum(r["profit_pct"] for r in results) / total_count, 2) if total_count else 0
    max_profit = max(r["profit_pct"] for r in results) if results else 0
    max_loss = min(r["profit_pct"] for r in results) if results else 0

    # 统计卖出信号
    sell_signal_count = sum(1 for r in results
                            if r["signal_type"] in SELL_TYPES_CONFIG)
    buy_signal_count = sum(1 for r in results
                           if r["signal_type"] in BUY_TYPES_CONFIG)

    lines = []
    w = lines.append

    w(f"\n{'='*80}")
    w(f"  持仓汇总")
    w(f"  总数: {total_count} | 盈利: {profit_count} | 亏损: {loss_count}")
    w(f"  平均盈亏: {avg_profit:+.2f}% | 最大盈利: {max_profit:+.2f}% | 最大亏损: {max_loss:+.2f}%")
    w(f"  买入信号: {buy_signal_count}只 | 卖出信号: {sell_signal_count}只")
    w(f"{'='*80}")

    if args.summary:
        text = "\n".join(lines)
        print(text)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"\n报告已保存: {args.output}")
        return

    # ---- 逐只明细 ----
    w(f"\n{'代码':<8} {'名称':<10} {'入场价':>8} {'现价':>8} {'盈亏%':>8} "
      f"{'入场日':<12} {'趋势':<6} {'信号':<6} {'中枢':>4}")

    w("-" * 85)
    for r in results:
        pct = r["profit_pct"]
        # 盈亏颜色标记
        mark = "+" if pct > 0 else "-" if pct < 0 else " "
        w(f"{r['code']:<8} {r['name']:<10} {r['entry_price']:>8.2f} {r['latest_price']:>8.2f} "
          f"{mark}{abs(pct):>7.2f}% {r['entry_date']:<12} {r['trend']:<6} {r['signal_type']:<6} "
          f"{r['pivot_count']:>4}")

    w("-" * 85)

    # 近期信号详情
    for r in results:
        sigs = r["recent_signals"]
        if not sigs:
            continue
        w(f"\n  {r['code']} {r['name']} 近5日信号:")
        for d, t, p, reason in sigs:
            w(f"    [{d}] {t} @{p:.2f}  {reason}")

    w(f"\n{'='*80}")
    w(f"  扫描完成, 耗时 {time.time()-start_time:.1f}s")

    text = "\n".join(lines)
    print(text)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"\n报告已保存: {args.output}")


if __name__ == "__main__":
    main()
