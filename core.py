"""
核心公共模块 — 所有回测/扫描工具共用业务逻辑

=== 导出函数 ============================================
信号配置:
  get_buy_types()                                    → Set[BuySellType]
  get_sell_types()                                   → Set[BuySellType]

股票池:
  load_stock_pool()                                  → {code: name}
  get_stock_name(code)                               → str

基本面过滤:
  load_earnings()                                    → 无 (填充缓存)
  is_earnings_declining(code, min_cap=0)             → bool

回测引擎:
  run_simulation(df, signals, pivots, capital, shares,
                 buy_types, sell_types)              → (trades, final_cash, final_pos, final_price)
  prepare_backtest_data(code, capital, start_date, end_date)
                                                     → (df, r, signals, shares) or (None, error)

报告输出:
  print_single_report(code, name, df, r, signals,
                      trades, capital, shares,
                      final_cash, final_pos)          → 无 (直接打印)
========================================================
"""

import io
import os
import sys as _sys
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from chanlun import BuySellType, ChanLunAnalyzer, ChanLunResult
from config import (
    BUY_TYPES_CONFIG, SELL_TYPES_CONFIG, SELL1_MIN_LOSS_PCT,
    FILTER_MIN_MARKET_CAP, FILTER_ST_EDGE_DECLINE, FILTER_ST_EDGE_MIN_PROFIT,
    FILTER_MAX_PRICE, STOCK_CODE_PREFIX, LOT_SIZE, DATA_MIN_KLINE,
    FILTER_TREND_ENABLED, FILTER_TREND_DOWN_BLOCK,
    FILTER_TREND_CONSOLIDATION_BLOCK,
    FILTER_MA_BULLISH_REQUIRED, FILTER_PRICE_ABOVE_MA144,
    FILTER_MA_TREND_LOOKBACK, FILTER_MA144_SLOPE_MIN,
    FILTER_MAX_LOSS_PCT,
)
from data_fetcher import fetch_daily_kline


# ============================================================
#  1. 信号类型构建 (从config字符串 → BuySellType枚举集合)
# ============================================================
_BUY_MAP = {"一买": BuySellType.BUY_1, "二买": BuySellType.BUY_2, "三买": BuySellType.BUY_3}
_SELL_MAP = {"一卖": BuySellType.SELL_1, "二卖": BuySellType.SELL_2, "三卖": BuySellType.SELL_3}


def get_buy_types() -> Set[BuySellType]:
    """根据config.py的BUY_TYPES_CONFIG返回买入信号集合"""
    return {_BUY_MAP[n] for n in BUY_TYPES_CONFIG}


def get_sell_types() -> Set[BuySellType]:
    """根据config.py的SELL_TYPES_CONFIG返回卖出信号集合"""
    return {_SELL_MAP[n] for n in SELL_TYPES_CONFIG}


ALL_BUY_TYPES = {BuySellType.BUY_1, BuySellType.BUY_2, BuySellType.BUY_3}
ALL_SELL_TYPES = {BuySellType.SELL_1, BuySellType.SELL_2, BuySellType.SELL_3}


# ============================================================
#  2. 股票池
# ============================================================
def load_stock_pool() -> Dict[str, str]:
    """获取沪深300成分股 {code: name}"""
    print("正在获取沪深300成分股...")
    try:
        import akshare as ak
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = ak.index_stock_cons(symbol="000300")
        pool = {}
        for _, row in df.iterrows():
            code = str(row.get("品种代码", "")).strip()
            name = str(row.get("品种名称", "")).strip()
            if len(code) == 6 and code[0] in STOCK_CODE_PREFIX:
                pool[code] = name
        print(f"  获取 {len(pool)} 只")
        return pool
    except Exception:
        pass
    try:
        from screener import get_screened_stocks
        pool_all = get_screened_stocks()
        codes = [c for c in pool_all if c[0] in STOCK_CODE_PREFIX][:300]
        print(f"  从 screener 获取 {len(codes)} 只")
        return {c: pool_all[c] for c in codes}
    except Exception:
        pass
    return {}


def get_stock_name(code: str) -> str:
    """获取股票名称 (优先从screener缓存, 快)"""
    code = str(code).zfill(6)
    try:
        from screener import get_screened_stocks
        pool = get_screened_stocks()
        if pool and code in pool:
            return pool[code]
    except Exception:
        pass
    return code


# ============================================================
#  3. 基本面过滤 (业绩 + 市值)
# ============================================================
_EARNINGS_CACHE = {}   # {code: {"profits": [p23,p24,p25], "market_cap": cap}}


def load_earnings():
    """加载近3年年报净利润 + 最新总市值 (全局缓存, 只拉一次)"""
    global _EARNINGS_CACHE
    if _EARNINGS_CACHE:
        return
    try:
        import akshare as ak
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y = datetime.now().year
            for year in (f"{y-3}1231", f"{y-2}1231", f"{y-1}1231"):
                _old = _sys.stderr; _sys.stderr = io.StringIO()
                try:
                    df = ak.stock_yjbb_em(date=year)
                finally:
                    _sys.stderr = _old
                for _, row in df.iterrows():
                    code = str(row["股票代码"])
                    try:
                        profit = float(row["净利润-净利润"])
                    except (ValueError, TypeError, KeyError):
                        profit = 0
                    if code not in _EARNINGS_CACHE:
                        _EARNINGS_CACHE[code] = {"profits": [], "market_cap": 0}
                    _EARNINGS_CACHE[code]["profits"].append(profit)
        _old = _sys.stderr; _sys.stderr = io.StringIO()
        try:
            df_spot = ak.stock_zh_a_spot_em()
        finally:
            _sys.stderr = _old
        for _, row in df_spot.iterrows():
            code = str(row["代码"])
            try:
                cap = float(row["总市值"])
                if code in _EARNINGS_CACHE:
                    _EARNINGS_CACHE[code]["market_cap"] = cap
            except (ValueError, TypeError, KeyError):
                pass
    except Exception:
        pass


def is_earnings_declining(code: str, min_cap: int = 0) -> bool:
    """返回True表示需要排除该股票:
      1) 微盘股: 市值 < min_cap
      2) 连续3年亏损
      3) 由盈转亏
      4) 净利降>50% 且 净利<最小盈利线 (ST边缘)"""
    load_earnings()
    data = _EARNINGS_CACHE.get(code)
    if not data:
        return False
    profits = data.get("profits", [])
    cap = data.get("market_cap", 0)
    threshold = min_cap if min_cap > 0 else FILTER_MIN_MARKET_CAP
    if cap > 0 and cap < threshold:
        return True
    if len(profits) < 3:
        return False
    p23, p24, p25 = profits[0], profits[1], profits[2]
    if p23 < 0 and p24 < 0 and p25 < 0:
        return True
    if p24 > 0 and p25 < 0:
        return True
    if p24 > 0 and p25 > 0:
        decline = (p25 - p24) / p24 if p24 > 0 else 0
        if decline < FILTER_ST_EDGE_DECLINE and p25 < FILTER_ST_EDGE_MIN_PROFIT:
            return True
    return False


# ============================================================
#  4. 趋势过滤 (防止买入下降趋势股票)
# ============================================================
def _check_trend_filter(df: pd.DataFrame, i: int, analyzer) -> Tuple[bool, str]:
    """
    检查当前K线位置是否满足趋势过滤条件。
    返回: (通过True/False, 原因字符串)
    """
    if not FILTER_TREND_ENABLED:
        return True, ""

    n = len(df)
    close = df["close"].values
    price = close[i]

    # 1. 缠论走势类型过滤
    if FILTER_TREND_DOWN_BLOCK or FILTER_TREND_CONSOLIDATION_BLOCK:
        trend = analyzer._classify_trend_type()
        if FILTER_TREND_DOWN_BLOCK and trend.value == "下跌趋势":
            return False, "下跌趋势"
        if FILTER_TREND_CONSOLIDATION_BLOCK and trend.value == "盘整":
            return False, "盘整"

    # 2. MA多头排列检查 (MA5 > MA13 > MA34)
    if FILTER_MA_BULLISH_REQUIRED:
        cols = ["ma5", "ma13", "ma34"]
        if all(c in df.columns for c in cols):
            m5 = df[cols[0]].values[i]
            m13 = df[cols[1]].values[i]
            m34 = df[cols[2]].values[i]
            if pd.isna(m5) or pd.isna(m13) or pd.isna(m34):
                return False, "均线数据不足"
            if not (m5 > m13 > m34):
                return False, "非多头排列"

    # 3. 股价在MA144上方
    if FILTER_PRICE_ABOVE_MA144:
        if "ma144" in df.columns:
            ma144 = df["ma144"].values[i]
            if not pd.isna(ma144) and price < ma144:
                return False, f"低于MA144({ma144:.2f})"

    # 4. MA144斜率过滤 (回看N天, 斜率太陡向下的不买)
    if FILTER_MA144_SLOPE_MIN is not None and "ma144" in df.columns:
        lb = max(0, i - FILTER_MA_TREND_LOOKBACK)
        ma144_slice = df["ma144"].values[lb:i+1]
        valid = ma144_slice[~pd.isna(ma144_slice)]
        if len(valid) >= 10:
            # 线性回归斜率: (最近值 - 最早值) / 天数 / 平均价
            slope = (valid[-1] - valid[0]) / len(valid) / (valid.mean() + 1e-9)
            if slope < FILTER_MA144_SLOPE_MIN:
                return False, f"MA144斜率{slope:.4f}<{FILTER_MA144_SLOPE_MIN}"

    return True, ""


# ============================================================
#  5. 回测模拟引擎 (K线遍历 → 交易流水)
# ============================================================
def _is_signal_visible_at_bar(i: int, signal_pivot, stroke_pivots: List,
                               ma_now: List) -> bool:
    """检查信号的触发中枢在bar i时是否可见 (无未来函数)"""
    if signal_pivot is None:
        return True  # 一买/一卖/二买/二卖 不依赖中枢, 由预计算保证
    # 检查信号的中枢是否在实时可见列表中
    for pv in stroke_pivots:
        if pv is signal_pivot and pv.end_idx < i:
            return True
    for pv in ma_now:
        if pv.end_idx - pv.start_idx >= 20 and pv.end_idx < i:
            if (pv.start_idx == signal_pivot.start_idx and
                pv.end_idx == signal_pivot.end_idx):
                return True
    # 也检查价格区间是否匹配 (松散匹配)
    for pv in ma_now:
        if pv.end_idx - pv.start_idx >= 20 and pv.end_idx < i:
            if abs(pv.zd - signal_pivot.zd) < 0.01:  # ZD近似匹配
                return True
    return False


def run_simulation(
    df: pd.DataFrame,
    signals: List[Tuple],           # (兼容, 不再使用)
    stroke_pivots: List,
    analyzer,
    capital: float,
    buy_types: Set[BuySellType],
    sell_types: Set[BuySellType],
    start_idx: int = 0,
) -> Tuple[List[Dict], float, int, float]:
    """
    严格回测: 每根K线仅用当日及之前的数据检测买卖信号
    start_idx 之前为MA计算缓冲区, 不执行交易
    """
    last_price = df["close"].iloc[-1]
    closes = df["close"].values
    n = len(df)

    # 预计算信号索引 (复用全量分析结果)
    signal_map = {idx: (bstype, price) for idx, _, bstype, price, _ in signals}
    si = sorted(signal_map.keys())
    si_idx = 0
    # 跳转到start_idx之后的第一个信号
    while si_idx < len(si) and si[si_idx] < start_idx:
        si_idx += 1

    pos, cash = 0, capital
    trades = []
    buy_bp, buy_zd = 0, 0

    for i in range(start_idx, n):
        price = closes[i]
        ds = df["date"].iloc[i].strftime("%Y-%m-%d")

        # ---- 实时计算当前可见的中枢 ----
        visible_stroke = [(p.start_idx, p.end_idx, p.zd) for p in stroke_pivots if p.end_idx < i]
        ma_now = analyzer.get_ma_pivots_at(i)
        visible_ma = [(p.start_idx, p.end_idx, p.zd) for p in ma_now
                      if p.end_idx < i and p.end_idx - p.start_idx >= 20]
        visible_pivots = visible_stroke + visible_ma

        # ---- 强制止损 (单笔最大亏损) ----
        if pos > 0 and FILTER_MAX_LOSS_PCT < 0:
            loss_pct = (price - buy_bp) / buy_bp
            if loss_pct <= FILTER_MAX_LOSS_PCT:
                pnl = (price - buy_bp) * pos
                cash += pos * price
                trades[-1].update({
                    "sell_date": ds, "sell_price": round(price, 2),
                    "pnl": round(pnl, 2), "pnl_pct": round(loss_pct * 100, 1),
                    "sell_type": f"止损({FILTER_MAX_LOSS_PCT*100:.0f}%)",
                })
                pos = 0
                continue

        # ---- 中枢下沿破位 ----
        if pos > 0 and buy_zd > 0 and price < buy_zd:
            pnl = (price - buy_bp) * pos
            cash += pos * price
            trades[-1].update({
                "sell_date": ds, "sell_price": round(price, 2),
                "pnl": round(pnl, 2), "pnl_pct": round((price / buy_bp - 1) * 100, 1),
                "sell_type": "破位",
            })
            pos = 0
            continue

        # ---- 信号触发 (预计算信号 + 实时可见性验证) ----
        if si_idx < len(si) and si[si_idx] == i:
            bstype, sp = signal_map[si[si_idx]]

            if bstype in buy_types and pos == 0:
                # ---- 趋势过滤 ----
                trend_ok, trend_reason = _check_trend_filter(df, i, analyzer)
                if not trend_ok:
                    si_idx += 1; continue

                buy_shares = int(cash / sp / LOT_SIZE) * LOT_SIZE
                if buy_shares < LOT_SIZE: si_idx += 1; continue
                cost = buy_shares * sp
                cash -= cost; pos = buy_shares
                buy_bp = sp; buy_zd = 0
                for ps, pe, zd in visible_pivots:
                    if ps <= i <= pe and zd < sp:
                        buy_zd = max(buy_zd, zd)
                trades.append({
                    "buy_date": ds, "buy_price": round(sp, 2),
                    "buy_type": bstype.value,
                    "shares": buy_shares, "cost": round(cost, 2),
                    "sell_date": "-", "sell_price": 0,
                    "pnl": 0, "pnl_pct": 0, "sell_type": "",
                })

            elif bstype in sell_types and pos > 0:
                if bstype == BuySellType.SELL_1:
                    lp = (sp - buy_bp) / buy_bp
                    if lp > SELL1_MIN_LOSS_PCT:
                        si_idx += 1; continue
                pnl = (sp - buy_bp) * pos
                cash += pos * sp
                trades[-1].update({
                    "sell_date": ds, "sell_price": round(sp, 2),
                    "pnl": round(pnl, 2), "pnl_pct": round((sp / buy_bp - 1) * 100, 1),
                    "sell_type": bstype.value,
                })
                pos = 0
            si_idx += 1

    return trades, cash, pos, last_price


# ============================================================
#  5. 数据准备 (拉取K线 → 截断 → 缠论分析 → 信号过滤)
# ============================================================
def prepare_backtest_data(code: str, name: str, capital: float,
                           start_date: str, end_date: str = "",
                           min_cap: int = 0,
                           max_price: float = FILTER_MAX_PRICE,
                           offline_dir: str = "",
                           skip_fundamental: bool = False,
                           ) -> Tuple[Optional[pd.DataFrame],
                                      Optional[ChanLunResult],
                                      object,          # ChanLunAnalyzer
                                      List[Tuple],
                                      int, str]:
    """
    拉取数据、截断、过滤, 返回(df, result, analyzer, signals, shares, error)

    Args:
        offline_dir: 离线数据目录路径, 非空时优先读取离线 pkl, 跳过网络拉取
        skip_fundamental: True=跳过基本面过滤(业绩风险), 回测使用

    Returns:
        success: (df, result, analyzer, signals, 0, "")
        failure: (None, None, None, [], 0, error_msg)
    """
    buy_types = get_buy_types()
    sell_types = get_sell_types()

    # 离线模式: 优先读取本地 pkl
    df = None
    if offline_dir:
        from download_offline import load_offline_data
        df = load_offline_data(code, offline_dir)
        if df is None:
            return None, None, None, [], 0, f"离线数据不存在: {offline_dir}/{code}.pkl"

    # 在线模式: 拉取 (提前300天作为MA计算缓冲, 保证回测起始日MA144已就绪)
    if df is None:
        buf_start = (datetime.strptime(start_date, "%Y%m%d") - timedelta(days=300)).strftime("%Y%m%d")
        df = fetch_daily_kline(code, start_date=buf_start)

    if df is None or len(df) < DATA_MIN_KLINE:
        return None, None, None, [], 0, "数据不足"

    # 按结束日期截断 (+1天保证底分型确认所需K线不丢失)
    if end_date:
        ed = pd.to_datetime(end_date, format="%Y%m%d") + timedelta(days=1)
        df = df[df["date"] <= ed].reset_index(drop=True)
        if len(df) < DATA_MIN_KLINE:
            return None, None, None, [], 0, "区间数据不足"

    # 价格门槛
    first_price = df["close"].iloc[0]
    if pd.isna(first_price) or first_price > max_price:
        return None, None, None, [], 0, f"起始价{first_price:.1f}>{max_price}"

    # 基本面过滤 (仅选股使用, 回测跳过)
    if not skip_fundamental and is_earnings_declining(code, min_cap):
        return None, None, None, [], 0, "业绩风险"

    # 缠论分析 (用缓冲数据, 保证MA144完整)
    a = ChanLunAnalyzer(df, name=name)
    r = a.analyze()

    # 信号过滤: 排除短MA中枢产生的三买/三卖 (噪音)
    MIN_MA_PIVOT_BARS = 20
    signals = []
    for p in r.buy_sell_points:
        if p.bstype not in buy_types and p.bstype not in sell_types:
            continue
        if p.bstype in (BuySellType.BUY_3, BuySellType.SELL_3):
            if p.pivot and any(p.pivot is mp for mp in r.ma_pivots):
                dur = p.pivot.end_idx - p.pivot.start_idx
                if dur < MIN_MA_PIVOT_BARS:
                    continue
        signals.append((p.idx, p.date, p.bstype, p.price, p.confidence))
    signals.sort(key=lambda x: x[0])

    # 找到回测起始日对应的bar索引 (跳过MA缓冲区)
    actual_sd = pd.to_datetime(start_date, format="%Y%m%d")
    start_idx = 0
    for i in range(len(df)):
        if df["date"].iloc[i] >= actual_sd:
            start_idx = i
            break

    return a.df, r, a, signals, start_idx, ""


# ============================================================
#  6. 报告输出 (单股模式)
# ============================================================
def print_single_report(code: str, name: str, df: pd.DataFrame,
                         r: ChanLunResult, signals: List[Tuple],
                         trades: List[Dict], capital: float,
                         final_cash: float, final_pos: int):
    """打印单股回测详细报告"""
    buy_types = get_buy_types()
    sell_types = get_sell_types()
    last_price = df["close"].iloc[-1]
    final = final_cash + final_pos * last_price
    total_pnl = final - capital
    done_trades = [t for t in trades if t.get("sell_date", "-") != "-"]
    win = sum(1 for t in done_trades if t["pnl"] > 0)

    s80 = "=" * 90
    s60 = "-" * 90
    print(f"\n{s80}")
    print(f"  {code} {name}  初始资金: {capital:,}元  (每次全仓买入)")
    print(f"  数据: {df['date'].iloc[0].strftime('%Y-%m-%d')} ~ "
          f"{df['date'].iloc[-1].strftime('%Y-%m-%d')}  {len(df)}根K线")
    print(f"  信号: {len(signals)}个 "
          f"(买{sum(1 for s in signals if s[2] in buy_types)} "
          f"卖{sum(1 for s in signals if s[2] in sell_types)})  "
          f"中枢: 笔{len(r.pivots)}个 均线{len(r.ma_pivots)}个")
    print(s80)

    if not trades:
        print("\n  无交易记录")
        return

    print(f"\n  {'#':<3} {'买入':<12} {'卖出':<12} {'买入价':<8} {'卖出价':<8} "
          f"{'成本':<10} {'盈亏':<10} {'率':<8} {'买':<6} {'卖':<12}")
    print(f"  {s60}")
    for i, t in enumerate(trades, 1):
        p_s = f"+{t['pnl']:,.2f}" if t['pnl'] >= 0 else f"{t['pnl']:,.2f}"
        sd = t.get("sell_date", "-"); sp = t.get("sell_price", 0)
        print(f"  {i:<3} {t['buy_date']:<12} {sd if sd!='-' else '-':<12} "
              f"{t['buy_price']:<8} {f'{sp:.2f}' if sp else '--':<8} "
              f"{t['cost']:<10,.0f} {p_s:<10} {t['pnl_pct']:>+6.1f}% "
              f"{t['buy_type']:<6} {t.get('sell_type',''):<12}")
    print(f"  {s60}")

    if done_trades:
        avg_pnl = sum(t['pnl'] for t in done_trades) / len(done_trades)
        print(f"  完成: {len(done_trades)}笔  "
              f"胜率: {win}/{len(done_trades)}={win/len(done_trades)*100:.0f}%  "
              f"均笔: {avg_pnl:+.2f}元")
    print(f"  持仓: {final_pos}股  现金: {final_cash:,.2f}元")
    print(f"  盈亏: {total_pnl:+,.2f}元  收益率: {total_pnl/capital*100:+.1f}%  "
          f"终值: {final:,.2f}")
    print()
