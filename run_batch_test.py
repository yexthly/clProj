"""
批量跑测脚本
用法:
    python run_batch_test.py                                    # 运行所有测试股票
    python run_batch_test.py --codes 000338,000625              # 仅指定股票
    python run_batch_test.py --backtest-only                    # 仅跑回测
    python run_batch_test.py --signal-only                      # 仅跑信号报告
    python run_batch_test.py --start 20240101                   # 指定起始日期

对 test_stocks.py 中的每只股票:
  1. 运行回测 (single_backtest 逻辑): 20250101 ~ 今天, 在线数据
  2. 运行信号报告 (single_signal_report 逻辑): 20250101 ~ 今天, 在线数据
  3. 汇总生成综合报告
"""
import argparse
import os
import sys
import warnings
from datetime import datetime, timedelta
from io import StringIO

import pandas as pd

# 导入核心模块
from core import (
    get_buy_types, get_sell_types,
    get_stock_name,
    prepare_backtest_data, run_simulation,
)
from data_fetcher import fetch_daily_kline
from chanlun import ChanLunAnalyzer

from config import TEST_STOCKS

BUY_TYPES = get_buy_types()
SELL_TYPES = get_sell_types()

REPORT_DIR = "reports"


def run_backtest(code, name, start_date, end_date):
    """单只回测"""
    capital = 10000
    df, r, a, signals, start_idx, err = prepare_backtest_data(
        code, name, capital, start_date, end_date,
        max_price=99999, skip_fundamental=True)
    if err:
        return {"code": code, "name": name, "error": err, "pnl": 0, "return_pct": 0,
                "trades": [], "signal_count": 0, "last_price": 0, "kline_count": 0}

    trades, final_cash, final_pos, last_price = run_simulation(
        df, signals, r.pivots, a, capital, BUY_TYPES, SELL_TYPES, start_idx)

    final_value = final_cash + final_pos * last_price
    total_pnl = final_value - capital
    buy_count = len([p for p in signals if p[0] in BUY_TYPES])
    sell_count = len([p for p in signals if p[0] in SELL_TYPES])

    return {
        "code": code, "name": name,
        "last_price": round(last_price, 2),
        "capital": capital,
        "trades": trades,
        "pnl": round(total_pnl, 2),
        "return_pct": round((final_value / capital - 1) * 100, 1),
        "final_value": round(final_value, 2),
        "holding": final_pos,
        "error": None,
        "signal_count": buy_count + sell_count,
        "buy_signals": buy_count,
        "sell_signals": sell_count,
        "kline_count": len(df),
        "data_range": f"{df['date'].iloc[0].strftime('%Y-%m-%d')}~{df['date'].iloc[-1].strftime('%Y-%m-%d')}",
        "analyzer": a,
        "result": r,
    }


def run_signal_report(code, name, start_date, end_date):
    """单只信号报告"""
    try:
        # 拉取数据 (提前300天作为MA缓冲)
        buf_start = (datetime.strptime(start_date, "%Y%m%d") - timedelta(days=300)).strftime("%Y%m%d")
        df = fetch_daily_kline(code, start_date=buf_start)
    except Exception as e:
        return {"code": code, "name": name, "error": str(e)}

    if df is None or len(df) < 20:
        return {"code": code, "name": name, "error": "数据不足"}

    # 按结束日期截断
    ed = pd.to_datetime(end_date, format="%Y%m%d") + timedelta(days=1)
    df = df[df["date"] <= ed].reset_index(drop=True)
    if len(df) < 20:
        return {"code": code, "name": name, "error": "区间数据不足"}

    # 计算 lookback_days
    lookback = (datetime.strptime(end_date, "%Y%m%d") - datetime.strptime(start_date, "%Y%m%d")).days

    analyzer = ChanLunAnalyzer(df, name=name, lookback_days=lookback)
    result = analyzer.analyze()

    # 提取区间内信号
    sd = pd.to_datetime(start_date, format="%Y%m%d")
    ed_ts = pd.to_datetime(end_date, format="%Y%m%d")
    interval_signals = [p for p in result.buy_sell_points
                        if sd <= pd.to_datetime(p.date) <= ed_ts]

    buy_signals = [p for p in interval_signals if '买' in p.bstype.value]
    sell_signals = [p for p in interval_signals if '卖' in p.bstype.value]

    # 当日信号
    today_signals = [p for p in result.buy_sell_points if p.idx == len(df) - 1]

    # 市场状态
    summary = analyzer.get_summary()

    return {
        "code": code, "name": name,
        "error": None,
        "kline_count": len(df),
        "data_range": f"{df['date'].iloc[0].strftime('%Y-%m-%d')}~{df['date'].iloc[-1].strftime('%Y-%m-%d')}",
        "buy_count": len(buy_signals),
        "sell_count": len(sell_signals),
        "buy_signals": buy_signals,
        "sell_signals": sell_signals,
        "today_signals": today_signals,
        "summary": summary,
        "last_price": round(df["close"].iloc[-1], 2),
    }


def generate_report(bt_results, sig_results, start_date, end_date):
    """生成综合报告"""
    lines = []
    w = lines.append
    s = "=" * 90

    w(s)
    w("  缠论批量跑测综合报告")
    w(f"  区间: {start_date} ~ {end_date}")
    w(f"  策略: 二买+三买买入 / 一卖(亏10%)+二卖+三卖卖出")
    w(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(s)

    # ==== 一、回测汇总 ====
    valid_bt = [r for r in bt_results if not r.get("error")]
    w(f"\n{'─' * 90}")
    w(f"  一、回测结果汇总 ({len(valid_bt)}/{len(bt_results)} 只有效)")
    w(f"{'─' * 90}")

    if valid_bt:
        total_cap = sum(r["capital"] for r in valid_bt)
        total_final = sum(r["final_value"] for r in valid_bt)
        total_pnl = total_final - total_cap
        total_ret = (total_final / total_cap - 1) * 100 if total_cap > 0 else 0

        all_trades = []
        for r in valid_bt:
            for t in r["trades"]:
                t["_code"] = r["code"]
                t["_name"] = r["name"]
            all_trades.extend(r["trades"])
        completed = [t for t in all_trades if t.get("sell_date", "-") != "-"]
        win_count = sum(1 for t in completed if t["pnl"] > 0) if completed else 0

        w(f"\n  代码       名称        最新价    信号    K线数   交易   盈亏         收益率")
        w(f"  {'─' * 75}")
        for r in sorted(valid_bt, key=lambda x: x['return_pct'], reverse=True):
            pnl_s = f"+{r['pnl']:,.2f}" if r['pnl'] >= 0 else f"{r['pnl']:,.2f}"
            ret_s = f"+{r['return_pct']:.1f}%" if r['return_pct'] >= 0 else f"{r['return_pct']:.1f}%"
            n_done = len([t for t in r['trades'] if t.get('sell_date', '-') != '-'])
            w(f"  {r['code']:<10} {r['name']:<10} {r['last_price']:<8} "
              f"{r['signal_count']:<6} {r['kline_count']:<6} {n_done:<6} "
              f"{pnl_s:<12} {ret_s:<8}")

        w(f"\n  汇总:")
        w(f"    总投入: {total_cap:,.0f}元  终值: {total_final:,.2f}元")
        w(f"    总盈亏: {total_pnl:+,.2f}元  总收益率: {total_ret:+.1f}%")
        if completed:
            w(f"    完成交易: {len(completed)}笔  胜率: {win_count}/{len(completed)}={win_count/len(completed)*100:.0f}%")
            w(f"    均笔盈亏: {sum(t['pnl'] for t in completed)/len(completed):+.2f}元")

        # 交易流水
        if all_trades:
            w(f"\n  交易流水:")
            w(f"  {'代码':<8} {'名称':<10} {'买入':<12} {'卖出':<12} {'买价':<8} {'卖价':<8} {'盈亏':<10} {'率':<8} {'买':<6} {'卖':<6}")
            w(f"  {'─' * 85}")
            for t in sorted(all_trades, key=lambda x: x.get("buy_date", "")):
                pnl_s = f"+{t['pnl']:,.2f}" if t['pnl'] >= 0 else f"{t['pnl']:,.2f}"
                pct_s = f"+{t.get('pnl_pct',0):.1f}%" if t.get('pnl_pct',0) >= 0 else f"{t.get('pnl_pct',0):.1f}%"
                sd = "-" if t.get("sell_date") == '-' else t.get("sell_date", "-")
                sp = "-" if not t.get("sell_price") else f"{t['sell_price']}"
                w(f"  {t['_code']:<8} {t['_name']:<10} {t.get('buy_date',''):<12} {sd:<12} "
                  f"{t.get('buy_price',0):<8} {sp:<8} {pnl_s:<10} {pct_s:<8} "
                  f"{t.get('buy_type',''):<6} {t.get('sell_type',''):<6}")

    # ==== 二、信号报告 ====
    valid_sig = [r for r in sig_results if not r.get("error")]
    w(f"\n{'─' * 90}")
    w(f"  二、信号分析汇总 ({len(valid_sig)}/{len(sig_results)} 只有效)")
    w(f"{'─' * 90}")

    if valid_sig:
        w(f"\n  代码       名称        最新价    区间买点   区间卖点   当日信号")
        w(f"  {'─' * 70}")
        for r in sorted(valid_sig, key=lambda x: x['buy_count'], reverse=True):
            today_str = ", ".join(f"{p.bstype.value}({p.price:.2f})" for p in r['today_signals']) if r['today_signals'] else "无"
            w(f"  {r['code']:<10} {r['name']:<10} {r['last_price']:<8} "
              f"{r['buy_count']:<10} {r['sell_count']:<10} {today_str}")

        # 每只详细信号
        for r in valid_sig:
            if r['buy_count'] > 0 or r['sell_count'] > 0:
                w(f"\n  [{r['code']} {r['name']}] 区间信号详情:")
                if r['buy_signals']:
                    w(f"    买点 ({len(r['buy_signals'])}个):")
                    for p in sorted(r['buy_signals'], key=lambda x: str(x.date)):
                        conf = "[H]" if p.confidence == "高" else "[M]"
                        sl = f" 止损={p.stop_loss:.2f}" if p.stop_loss > 0 else ""
                        w(f"      {conf} [{p.date}] {p.bstype.value} 价格={p.price:.2f}{sl}")
                if r['sell_signals']:
                    w(f"    卖点 ({len(r['sell_signals'])}个):")
                    for p in sorted(r['sell_signals'], key=lambda x: str(x.date)):
                        conf = "[H]" if p.confidence == "高" else "[M]"
                        w(f"      {conf} [{p.date}] {p.bstype.value} 价格={p.price:.2f}")

    # ==== 三、错误汇总 ====
    bt_errors = [r for r in bt_results if r.get("error")]
    sig_errors = [r for r in sig_results if r.get("error")]
    if bt_errors or sig_errors:
        w(f"\n{'─' * 90}")
        w(f"  三、异常汇总")
        w(f"{'─' * 90}")
        for r in bt_errors:
            w(f"  [回测] {r['code']} {r['name']}: {r['error']}")
        for r in sig_errors:
            w(f"  [信号] {r['code']} {r['name']}: {r['error']}")

    w(f"\n{s}")

    text = "\n".join(lines)
    return text


def main():
    parser = argparse.ArgumentParser(description="批量跑测")
    parser.add_argument("--codes", type=str, default="", help="指定股票代码, 逗号分隔")
    parser.add_argument("--backtest-only", action="store_true", help="仅跑回测")
    parser.add_argument("--signal-only", action="store_true", help="仅跑信号报告")
    parser.add_argument("--start", type=str, default="20250101", help="起始日期 (默认20250101)")
    args = parser.parse_args()

    start_date = args.start
    end_date = datetime.now().strftime("%Y%m%d")

    run_bt = not args.signal_only
    run_sig = not args.backtest_only

    # 确定股票列表
    if args.codes:
        codes_input = [c.strip() for c in args.codes.split(",")]
        stocks = [(c.zfill(6), get_stock_name(c)) for c in codes_input]
    else:
        stocks = TEST_STOCKS

    print(f"\n批量跑测: {len(stocks)} 只股票")
    print(f"  区间: {start_date} ~ {end_date}")
    print(f"  回测: {'是' if run_bt else '否'} | 信号报告: {'是' if run_sig else '否'}")
    print()

    bt_results = []
    sig_results = []

    for i, (code, name) in enumerate(stocks):
        print(f"[{i+1}/{len(stocks)}] {code} {name} ", end="", flush=True)

        if run_bt:
            r = run_backtest(code, name, start_date, end_date)
            if r.get("error"):
                print(f"  回测: 跳过({r['error']})")
            else:
                n_done = len([t for t in r['trades'] if t.get('sell_date', '-') != '-'])
                print(f"  回测: {n_done}笔 {r['return_pct']:+.1f}%", end="")
            bt_results.append(r)

        if run_sig:
            r = run_signal_report(code, name, start_date, end_date)
            if r.get("error"):
                print(f"  信号: 跳过({r['error']})")
            else:
                print(f"  信号: 买{r['buy_count']}/卖{r['sell_count']}", end="")
            sig_results.append(r)

        print()

    # 生成报告
    text = generate_report(bt_results if run_bt else [],
                           sig_results if run_sig else [],
                           start_date, end_date)

    os.makedirs(REPORT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = os.path.join(REPORT_DIR, f"batch_test_{timestamp}.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(text)

    print(text)
    print(f"\n报告已保存: {report_file}")


if __name__ == "__main__":
    main()
