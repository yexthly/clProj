"""
缠论批量回测 — 沪深300随机N只
所有公共逻辑统一调用 core.py

用法:
    python backtest.py                                    # 默认 5只/10000元/360天/市值>=100亿
    python backtest.py --samples 10 --capital 5000        # 10只/每只5000元
    python backtest.py --samples 20 --days 180            # 20只/回看180天
    python backtest.py --start 20240101 --end 20251231    # 指定日期区间
    python backtest.py --min-cap 500                      # 市值>=500亿
    python backtest.py --min-cap 0                        # 不限市值
"""

import os
os.environ["TQDM_DISABLE"] = "1"

import argparse
import random
import sys
from datetime import datetime, timedelta

from config import FILTER_MAX_PRICE, FILTER_MIN_MARKET_CAP
from config import DEFAULT_CAPITAL, DEFAULT_SAMPLES, DEFAULT_DAYS
from config import REPORT_FILE, REPORT_DIR

from core import (
    get_buy_types, get_sell_types,
    load_stock_pool,
    prepare_backtest_data, run_simulation,
)

BUY_TYPES = get_buy_types()
SELL_TYPES = get_sell_types()


# ============================================================
#  单只回测
# ============================================================
def backtest_stock(code: str, name: str, capital: float,
                   start_date: str, end_date: str = "", min_cap: int = 0) -> dict:
    """调用 core 完成数据准备+模拟交易"""
    df, r, a, signals, start_idx, err = prepare_backtest_data(
        code, name, capital, start_date, end_date, min_cap, skip_fundamental=True)
    if err:
        return {"code": code, "name": name, "error": err,
                "capital": capital, "trades": [], "pnl": 0, "return_pct": 0}

    trades, final_cash, final_pos, last_price = run_simulation(
        df, signals, r.pivots, a, capital, BUY_TYPES, SELL_TYPES, start_idx)

    final_value = final_cash + final_pos * last_price
    total_pnl = final_value - capital

    return {
        "code": code, "name": name,
        "last_price": round(last_price, 2),
        "capital": round(capital, 2),
        "shares_per": "全仓",
        "trades": trades,
        "pnl": round(total_pnl, 2),
        "return_pct": round((final_value / capital - 1) * 100, 1),
        "final_value": round(final_value, 2),
        "holding": final_pos,
        "error": None,
    }


# ============================================================
#  报告生成
# ============================================================
def generate_report(results: list, output_file: str, start_date: str = ""):
    valid = [r for r in results if not r.get("error")]
    all_trades = []
    for r in valid:
        for t in r["trades"]:
            t["code"] = r["code"]; t["name"] = r["name"]
        all_trades.extend(r["trades"])

    total_capital = sum(r["capital"] for r in valid)
    total_final = sum(r["final_value"] for r in valid)
    total_pnl = total_final - total_capital
    total_ret = (total_final / total_capital - 1) * 100 if total_capital > 0 else 0
    completed = [t for t in all_trades if t["sell_date"] != "-"]
    win_trades = sum(1 for t in completed if t["pnl"] > 0) if completed else 0

    lines = []
    w = lines.append
    s80, s60 = "=" * 80, "-" * 60

    w(s80)
    w("  缠论回测报告")
    w(f"  策略: 二买+三买买入 / 一卖(亏10%)+二卖+三卖卖出 / 中枢破位")
    w(f"  股票池: 沪深300 随机{len(valid)}只 (股价<={FILTER_MAX_PRICE}元)")
    w(f"  每只上限: {results[0]['capital']:,.0f}元 | 总本金: {total_capital:,.0f}元" if valid else "  无有效回测结果")
    w(f"  期间: {start_date or 'N/A'} ~ {datetime.now().strftime('%Y-%m-%d')}")
    w(f"  生成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(s80)

    w(f"\n[个股明细]")
    w(f"  {'代码':<8} {'名称':<10} {'最新':<8} {'投入':<10} {'股数':<6} {'交易':<4} {'盈亏':<10} {'收益率':<8} {'终值':<10}")
    w(f"  {s60}")
    for r in sorted(valid, key=lambda x: x['return_pct'], reverse=True):
        pnl_s = f"+{r['pnl']:,.2f}" if r['pnl'] >= 0 else f"{r['pnl']:,.2f}"
        ret_s = f"+{r['return_pct']:.1f}%" if r['return_pct'] >= 0 else f"{r['return_pct']:.1f}%"
        n_done = len([t for t in r['trades'] if t.get('sell_date', '-') != '-'])
        w(f"  {r['code']:<8} {r['name']:<10} {r['last_price']:<8} "
          f"{r['capital']:<10,.0f} {r['shares_per']:<6} {n_done:<4} "
          f"{pnl_s:<10} {ret_s:<8} {r['final_value']:<10,.2f}")
    w(f"  {s60}")

    w(f"\n[汇总]")
    w(f"  总投入: {total_capital:,.0f}元  终值: {total_final:,.2f}元")
    w(f"  总盈亏: {total_pnl:+,.2f}元  总收益率: {total_ret:+.1f}%")
    if completed:
        w(f"  完成交易: {len(completed)}笔  胜率: {win_trades}/{len(completed)}={win_trades/len(completed)*100:.0f}%")
        w(f"  均笔盈亏: {sum(t['pnl'] for t in completed)/len(completed):+.2f}元")

    if all_trades:
        w(f"\n[交易流水]")
        w(f"  {'代码':<8} {'名称':<10} {'买入':<12} {'卖出':<12} {'买价':<8} {'卖价':<8} {'股数':<6} {'成本':<10} {'盈亏':<10} {'率':<8} {'买':<6} {'卖':<6}")
        w(f"  {s60}")
        for t in sorted(all_trades, key=lambda x: x.get("buy_date", "")):
            pnl_s = f"+{t['pnl']:,.2f}" if t['pnl'] >= 0 else f"{t['pnl']:,.2f}"
            pct_s = f"+{t.get('pnl_pct',0):.1f}%" if t.get('pnl_pct',0) >= 0 else f"{t.get('pnl_pct',0):.1f}%"
            sd = "-" if t.get("sell_date") == '-' else t.get("sell_date", "-")
            sp = "-" if not t.get("sell_price") else f"{t['sell_price']}"
            w(f"  {t['code']:<8} {t['name']:<10} {t.get('buy_date',''):<12} {sd:<12} "
              f"{t.get('buy_price',0):<8} {sp:<8} {t.get('shares',0):<6} "
              f"{t.get('cost',0):<10,.0f} {pnl_s:<10} {pct_s:<8} {t.get('buy_type',''):<6} {t.get('sell_type',''):<6}")

    w(f"\n{s80}")

    text = "\n".join(lines)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\n报告已保存: {output_file}")


# ============================================================
#  主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="缠论批量回测")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES,
                        help=f"样本数 (默认{DEFAULT_SAMPLES})")
    parser.add_argument("--capital", type=int, default=DEFAULT_CAPITAL,
                        help=f"每只买入金额上限 (默认{DEFAULT_CAPITAL})")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS,
                        help=f"回看天数 (默认{DEFAULT_DAYS})")
    parser.add_argument("--start", type=str, default="", help="起始日期 YYYYMMDD")
    parser.add_argument("--end", type=str, default="", help="结束日期 YYYYMMDD")
    parser.add_argument("--min-cap", type=float, default=0,
                        help="市值下限(亿) (0=config默认)")
    args = parser.parse_args()

    if args.start:
        start_date = args.start
        end_date = args.end if args.end else datetime.now().strftime("%Y%m%d")
        days_tag = f"{start_date} ~ {end_date}"
    else:
        start_date = (datetime.now() - timedelta(days=args.days)).strftime("%Y%m%d")
        end_date = ""
        days_tag = f"近{args.days}天"

    pool = load_stock_pool()
    if not pool or len(pool) < 30:
        print("股票池不足")
        sys.exit(1)

    codes = random.sample(list(pool.keys()), min(args.samples * 3, len(pool)))
    min_cap = int(args.min_cap * 1_0000_0000) if args.min_cap > 0 else FILTER_MIN_MARKET_CAP
    min_cap_tag = f"市值>={args.min_cap:.0f}亿" if args.min_cap > 0 else f"市值>={FILTER_MIN_MARKET_CAP//1_0000_0000}亿(默认)"

    print(f"\n抽取 {args.samples} 只, 股价<={FILTER_MAX_PRICE}元, {min_cap_tag}, 每只上限 {args.capital:,}元, 区间: {days_tag}")
    print()

    results = []
    for code in codes:
        name = pool.get(code, code)
        print(f"  [{len(results)+1}/{args.samples}] {code} {name} ...", end="", flush=True)
        r = backtest_stock(code, name, args.capital, start_date, end_date, min_cap)
        if not r.get("error"):
            results.append(r)
            print(f" OK ({r['shares_per']}股 @ {r['last_price']}元)")
        else:
            print(f" 跳过({r['error']})")
        if len(results) >= args.samples:
            break

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), REPORT_DIR, REPORT_FILE)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    generate_report(results, report_path, start_date)


if __name__ == "__main__":
    main()
