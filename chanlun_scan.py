"""
缠中说禅 (ChanLun) 全市场日线买卖点扫描工具

用法:
    python chanlun_scan.py                              # 扫描全部0/6开头股票
    python chanlun_scan.py --top 30                     # 显示前30只
    python chanlun_scan.py --buy                        # 只显示买点
    python chanlun_scan.py --sell                       # 只显示卖点
    python chanlun_scan.py --scan-days 60                # 近60天内全部买卖信号
    python chanlun_scan.py --scan-days 60 --level 2      # 近60天内仅二三买卖
    python chanlun_scan.py --test-num 10                 # 测试模式: 收集到10只有信号的股票即停止
    python chanlun_scan.py --test-num 5 --scan-days 60   # 测试+近60天, 收集到5只停止
    python chanlun_scan.py --test-codes 000001,600036    # 只扫描指定代码 (逗号分割)
    python chanlun_scan.py --output my_report.txt        # 输出到指定文件

均线方案: 5, 13, 34, 144 (斐波那契序列)
"""

import argparse
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd

from chanlun import (ChanLunAnalyzer, ChanLunResult, BuySellType,
                     BuySellPoint, Pivot)
from data_fetcher import fetch_daily_kline, get_stock_name

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False


# ============================================================
#  配置
# ============================================================

from config import SCAN_MIN_KLINE, SCAN_MAX_WORKERS

# 扫描时每只分析最大K线数 (400根≈1.5年, 足够日线级别缠论分析)
SCAN_MAX_KLINES = 400

# 需要至少这么多根日线才能进行分析
MIN_KLINE_COUNT = SCAN_MIN_KLINE

# 并行扫描线程数
MAX_WORKERS = SCAN_MAX_WORKERS

# 买卖点优先级 (用于排序)
BUY_SELL_PRIORITY = {
    BuySellType.BUY_1: 0,
    BuySellType.BUY_2: 1,
    BuySellType.BUY_3: 2,
    BuySellType.SELL_1: 3,
    BuySellType.SELL_2: 4,
    BuySellType.SELL_3: 5,
    BuySellType.NONE: 99,
}


# ============================================================
#  单股分析
# ============================================================

# 全局预加载缓存 — 避免多线程争抢 pickle I/O
_preloaded_klines: Optional[Dict[str, pd.DataFrame]] = None

def preload_cache(codes: Optional[List[str]] = None, verbose: bool = True):
    """一次性把所有股票K线加载到内存, 后续分析零 I/O"""
    global _preloaded_klines
    from data_fetcher import _cache_path
    from config import DATA_MIN_KLINE
    import os as _os
    if codes is None:
        # 扫描缓存目录
        cache_dir = _os.path.dirname(_cache_path("000001"))
        if _os.path.isdir(cache_dir):
            codes = [f.replace(".pkl", "") for f in _os.listdir(cache_dir) if f.endswith(".pkl")]
    total = len(codes) if codes else 0
    if verbose:
        print(f"  预加载 {total} 只股票K线到内存...")
    _preloaded_klines = {}
    loaded = 0
    t0 = time.time()
    for i, code in enumerate(codes):
        path = _cache_path(code)
        if _os.path.exists(path):
            try:
                df = pd.read_pickle(path)
                if df is not None and len(df) >= DATA_MIN_KLINE:
                    # 只保留最近 SCAN_MAX_KLINES 根, 减少后续分析计算量
                    if len(df) > SCAN_MAX_KLINES:
                        df = df.iloc[-SCAN_MAX_KLINES:].reset_index(drop=True)
                    _preloaded_klines[code] = df
                    loaded += 1
            except Exception:
                pass
        if verbose and (i + 1) % 200 == 0:
            print(f"\r  预加载: {i+1}/{total} ({loaded}只有效)", end="", flush=True)
    if verbose:
        print(f"\r  预加载完成: {loaded}/{total} 只, 耗时{time.time()-t0:.1f}s")
    return loaded


def analyze_single(code: str, name: str = "",
                   start_date: str = "20240101") -> Optional[Tuple[str, str, ChanLunResult]]:
    """单股缠论分析, 优先从预加载内存取, 否则走缓存文件"""
    try:
        if _preloaded_klines is not None and code in _preloaded_klines:
            df = _preloaded_klines[code]
        else:
            df = fetch_daily_kline(code, start_date=start_date, fast_mode=True)
            if df is None or len(df) < MIN_KLINE_COUNT:
                return None

        if not name:
            name = get_stock_name(code)

        analyzer = ChanLunAnalyzer(df, name=name)
        result = analyzer.analyze()

        return (code, name, result)

    except Exception:
        return None


def get_stock_signal_info(result: ChanLunResult) -> Dict:
    """
    从分析结果提取信号摘要信息
    """
    points = result.buy_sell_points
    recent_signal = result.recent_signal

    # 找最近的同类型信号
    signal_point = None
    if points:
        for p in sorted(points, key=lambda x: -x.idx):
            if p.bstype == recent_signal:
                signal_point = p
                break
        if signal_point is None:
            signal_point = sorted(points, key=lambda x: -x.idx)[0]

    return {
        "signal": recent_signal,
        "date": signal_point.date if signal_point else "",
        "price": signal_point.price if signal_point else 0,
        "confidence": signal_point.confidence if signal_point else "",
        "reason": signal_point.reason if signal_point else "",
        "position_pct": signal_point.position_pct if signal_point else "",
        "stop_loss": signal_point.stop_loss if signal_point else 0,
        "pivot_ma_count": len(result.ma_pivots),
        "pivot_stroke_count": len(result.pivots),
        "total_fractals": len(result.fractals),
        "total_strokes": len(result.strokes),
        "trend_type": result.trend_type,
        "position": result.position,
    }


def get_stock_signal_info_for_point(result: ChanLunResult, point: BuySellPoint) -> Dict:
    """从单个 BuySellPoint 提取信号摘要 (用于多信号模式)"""
    return {
        "signal": point.bstype,
        "date": point.date,
        "price": point.price,
        "confidence": point.confidence,
        "reason": point.reason,
        "position_pct": point.position_pct,
        "stop_loss": point.stop_loss,
        "pivot_ma_count": len(result.ma_pivots),
        "pivot_stroke_count": len(result.pivots),
        "total_fractals": len(result.fractals),
        "total_strokes": len(result.strokes),
        "trend_type": result.trend_type,
        "position": result.position,
    }


# ============================================================
#  全市场扫描
# ============================================================

def scan_market(stock_pool: Dict[str, str],
                signal_filter: Optional[str] = None,
                top_n: int = 30,
                verbose: bool = True,
                update_cache: bool = True,
                days_back: int = 0,
                signal_level: int = 1,
                test_num: int = 0) -> List[Dict]:
    """
    全市场缠论买卖点扫描

    Args:
        stock_pool: {code: name} 股票池
        signal_filter: 'buy' 只显示买点, 'sell' 只显示卖点, None 全部
        top_n: 显示前N只
        verbose: 是否打印进度
        update_cache: 扫描前是否先增量更新缓存 (默认True)
        days_back: 近N天内信号 (0=仅最新信号, 默认行为)
        signal_level: 1=全部买卖点, 2=仅二三买卖 (默认1)
        test_num: 测试模式, 收集到N只有信号的股票后提前终止 (0=扫描全部)

    Returns:
        信号列表 (按优先级排序)
    """
    from core import ALL_BUY_TYPES as buy_types, ALL_SELL_TYPES as sell_types

    codes = list(stock_pool.keys())
    total = len(codes)
    results = []
    done = 0
    start_time = time.time()

    # 计算回看截止线
    if days_back > 0:
        cutoff_date = datetime.now() - timedelta(days=days_back)
        multi_signal_mode = True
    else:
        cutoff_date = None
        multi_signal_mode = False

    # 信号类型过滤: None=全部, "buy"=买点, "sell"=卖点
    # days_back模式下可进一步通过signal_level限制
    if days_back > 0 and signal_level == 2:
        # 仅二三买卖
        if signal_filter is None:
            allowed_types = {BuySellType.BUY_2, BuySellType.BUY_3,
                             BuySellType.SELL_2, BuySellType.SELL_3}
        elif signal_filter == "buy":
            allowed_types = {BuySellType.BUY_2, BuySellType.BUY_3}
        else:  # sell
            allowed_types = {BuySellType.SELL_2, BuySellType.SELL_3}
    elif days_back > 0:
        # 全部买卖点
        allowed_types = None
    else:
        allowed_types = None

    if verbose:
        print(f"\n{'='*70}")
        print(f"  缠中说禅全市场日线买卖点扫描")
        print(f"  均线方案: 5, 13, 34, 144")
        print(f"  股票池: {total} 只 | 并行: {MAX_WORKERS} 线程")
        if multi_signal_mode:
            if signal_level == 2:
                type_names = sorted(t.value for t in allowed_types)
                level_desc = f" | 信号: {', '.join(type_names)}"
            else:
                level_desc = " | 信号: 全部买卖点"
            print(f"  模式: 近{days_back}天{level_desc}")

    # 扫描前先批量增量更新缓存
    if update_cache:
        if verbose:
            print(f"\n  [1/3] 增量更新缓存...")
        from data_fetcher import batch_update_cache
        batch_update_cache(codes=codes, max_workers=MAX_WORKERS, verbose=verbose)

    # 预加载全部K线到内存 (消除并行读取pickle的I/O争抢)
    if verbose:
        print(f"\n  [2/3] 预加载K线到内存...")
    preload_cache(codes=codes, verbose=verbose)

    if verbose:
        print(f"\n  [3/3] 开始缠论分析...")
        if not multi_signal_mode:
            if signal_filter == "buy":
                print(f"  筛选: 仅显示买点")
            elif signal_filter == "sell":
                print(f"  筛选: 仅显示卖点")
        print(f"{'='*70}\n")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(analyze_single, code, stock_pool.get(code, "")): code
                   for code in codes}

        # 测试模式: 记录有信号的股票集合
        signal_codes = set()

        for future in as_completed(futures):
            done += 1
            code = futures[future]
            if verbose:
                elapsed = time.time() - start_time
                eta = elapsed / done * (total - done) if done > 0 else 0
                print(f"\r  分析中 {done}/{total} ({done*100//total}%)  "
                      f"当前:{code}  有信号股票:{len(signal_codes)}只  "
                      f"{elapsed:.0f}s/预计{eta:.0f}s", end="", flush=True)

            try:
                res = future.result()
                if res is None:
                    continue

                code, name, result = res

                if multi_signal_mode:
                    # 遍历全部买卖点, 筛选近N个月内且类型匹配的
                    for p in result.buy_sell_points:
                        if allowed_types is not None and p.bstype not in allowed_types:
                            continue
                        if cutoff_date:
                            try:
                                pd_date = pd.to_datetime(p.date)
                                if pd_date < cutoff_date:
                                    continue
                            except Exception:
                                continue
                        info = get_stock_signal_info_for_point(result, p)
                        info["code"] = code
                        info["name"] = name
                        info["priority"] = BUY_SELL_PRIORITY.get(p.bstype, 99)
                        info["signal_date"] = p.date
                        info["signal_price"] = p.price
                        results.append(info)
                        signal_codes.add(code)
                else:
                    # 原有逻辑: 只看最新信号
                    if signal_filter == "buy" and result.recent_signal not in buy_types:
                        continue
                    if signal_filter == "sell" and result.recent_signal not in sell_types:
                        continue
                    if result.recent_signal == BuySellType.NONE:
                        continue

                    info = get_stock_signal_info(result)
                    info["code"] = code
                    info["name"] = name
                    info["priority"] = BUY_SELL_PRIORITY.get(result.recent_signal, 99)
                    info["signal_date"] = info.get("date", "")
                    info["signal_price"] = info.get("price", 0)

                    results.append(info)
                    signal_codes.add(code)

            except Exception:
                continue

            # 测试模式: 收集到N只有信号的股票则提前终止
            if test_num > 0 and len(signal_codes) >= test_num:
                for f in futures:
                    f.cancel()
                break

    if verbose:
        print(f"\r  完成! {done}/{total} 只已处理, 发现 {len(results)} 个信号 ({len(signal_codes)}只有信号), "
              f"耗时 {time.time()-start_time:.1f}s")

    # 按股票收集, top_n限制的是有信号的股票只数而非信号条数
    # 用 signal_codes 维护股票顺序, 按每只股票的第一个信号(优先级最高/日期最早)排序
    stock_first_signal = {}
    for r in results:
        code = r["code"]
        if code not in stock_first_signal:
            stock_first_signal[code] = r

    # 按每只股票最优信号的优先级+日期排序
    stock_order = sorted(stock_first_signal.keys(),
                         key=lambda c: (stock_first_signal[c]["priority"],
                                        stock_first_signal[c].get("signal_date", "")))

    # 取前 top_n 只股票的 code
    top_codes = set(stock_order[:top_n])

    # 过滤: 只保留 top_codes 中的信号, 按股票分组排序
    results = [r for r in results if r["code"] in top_codes]
    results.sort(key=lambda r: (stock_order.index(r["code"]), r["priority"], r.get("signal_date", "")))

    return results




# ============================================================
#  输出格式化
# ============================================================

def print_results(scan_results: List[Dict], output_file: str = ""):
    """格式化打印扫描结果, 可选输出到文件"""
    _lines = []

    import re
    _strip = re.compile(r'\x1b\[[0-9;]*m')

    def emit(s=""):
        print(s)
        if output_file:
            _lines.append(_strip.sub('', s))  # 去颜色码

    if not scan_results:
        emit("\n  未发现符合缠论买卖点信号的股票。")
        return

    # 统计: 按股票归类
    from collections import OrderedDict
    stock_map = OrderedDict()  # code -> {name, buy_signals: [], sell_signals: []}
    buy_types_set = (BuySellType.BUY_1, BuySellType.BUY_2, BuySellType.BUY_3)
    for r in scan_results:
        code = r["code"]
        if code not in stock_map:
            stock_map[code] = {"name": r["name"], "buy": [], "sell": []}
        if r["signal"] in buy_types_set:
            stock_map[code]["buy"].append(r)
        else:
            stock_map[code]["sell"].append(r)

    buy_code_count = sum(1 for v in stock_map.values() if v["buy"])
    sell_code_count = sum(1 for v in stock_map.values() if v["sell"])
    buy_sig_count = sum(len(v["buy"]) for v in stock_map.values())
    sell_sig_count = sum(len(v["sell"]) for v in stock_map.values())

    emit(f"  信号统计: {buy_code_count}只股票出现买点 ({buy_sig_count}个) | "
         f"{sell_code_count}只股票出现卖点 ({sell_sig_count}个)\n")

    # 按股票分段输出明细表
    for stock_idx, (code, data) in enumerate(stock_map.items()):
        signals = data["buy"] + data["sell"]
        name = data["name"]

        if stock_idx > 0:
            emit()  # 股票间空行

        emit(f"  ┌─ {code}({name}) ─ {len(signals)}个信号 ─{'─'*80}")
        header = f"  │ {'信号':<6} {'日期':<12} {'价格':<8} {'置信':<6} {'仓位':<10} {'止损':<8} 理由"
        emit(header)
        emit(f"  │ {'-'*105}")

        for r in signals:
            signal = r["signal"].value if isinstance(r["signal"], BuySellType) else str(r["signal"])
            date = r.get("signal_date", "")
            price = f"{r.get('signal_price', 0):.2f}"
            conf = r.get("confidence", "")
            pos = r.get("position_pct", "")
            sl = f"{r.get('stop_loss', 0):.2f}" if r.get("stop_loss", 0) > 0 else "-"
            reason = r.get("reason", "")

            if HAS_COLOR:
                sig_type = r["signal"]
                if sig_type in (BuySellType.BUY_1, BuySellType.SELL_1):
                    signal_str = signal  # 一买/一卖: 白色
                elif sig_type in (BuySellType.BUY_2, BuySellType.BUY_3):
                    signal_str = f"{Fore.GREEN}{signal}{Style.RESET_ALL}"  # 二三买: 绿色
                elif sig_type in (BuySellType.SELL_2, BuySellType.SELL_3):
                    signal_str = f"{Fore.RED}{signal}{Style.RESET_ALL}"  # 二三卖: 红色
                else:
                    signal_str = signal
                if conf == "高":
                    conf_str = f"{Fore.YELLOW}{conf}{Style.RESET_ALL}"
                else:
                    conf_str = conf
            else:
                signal_str = signal
                conf_str = conf

            reason_short = reason[:40] + "..." if len(reason) > 43 else reason

            line = (f"  │ {signal_str:<10} "
                    f"{date:<12} {price:<8} {conf_str:<10} {pos:<10} {sl:<8} {reason_short}")
            emit(line)

        emit(f"  └{'─'*110}")

    emit(f"\n  共 {len(stock_map)} 只股票符合缠论买卖点条件")

    # 按信号类型汇总
    emit(f"\n  [信号类型说明]")
    arrow_map = {
        BuySellType.BUY_1: "底背驰反转", BuySellType.BUY_2: "回踩确认", BuySellType.BUY_3: "突破中枢回踩",
        BuySellType.SELL_1: "顶背驰反转", BuySellType.SELL_2: "反弹不破前高", BuySellType.SELL_3: "跌破中枢反抽",
    }
    for sig_type in [BuySellType.BUY_1, BuySellType.BUY_2, BuySellType.BUY_3,
                     BuySellType.SELL_1, BuySellType.SELL_2, BuySellType.SELL_3]:
        matched = [r for r in scan_results if r["signal"] == sig_type]
        if matched:
            codes = ", ".join(f"{r['code']}({r['name']})" for r in matched)
            emit(f"    {sig_type.value}: {len(matched)}个 → {codes}")
            emit(f"      含义: {arrow_map.get(sig_type, '')}")

    emit()
    # 写文件
    if output_file:
        from datetime import datetime
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"缠论日线买卖点扫描报告 | {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write("\n".join(_lines))


def print_detailed_report(code: str, name: str = "", start_date: str = "20240101"):
    """打印单只股票的详细缠论报告"""
    try:
        if not name:
            name = get_stock_name(code)
        print(f"\n{'='*60}")
        print(f"  {code} {name} - 缠中说禅日线买卖点详细分析")
        print(f"{'='*60}")

        df = fetch_daily_kline(code, start_date=start_date)
        if df is None or len(df) < MIN_KLINE_COUNT:
            print(f"\n  [错误] {code} 数据不足 (需要至少{MIN_KLINE_COUNT}根日K线)")
            return

        from chanlun import print_chanlun_report
        print_chanlun_report(df)

    except Exception as e:
        print(f"\n  [错误] {code}: {e}")


# ============================================================
#  主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="缠中说禅日线买卖点扫描 (均线 5/13/34/144)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    %(prog)s                   全市场扫描
    %(prog)s --top 20          显示前20只
    %(prog)s --buy                      只显示买点
    %(prog)s --sell                     只显示卖点
    %(prog)s --scan-days 60             近60天内全部买卖信号
    %(prog)s --scan-days 60 --level 2   近60天内仅二三买卖
        """,
    )

    parser.add_argument("--top", type=int, default=30,
                        help="显示前N只股票 (默认30)")
    parser.add_argument("--buy", action="store_true",
                        help="仅显示买点信号")
    parser.add_argument("--sell", action="store_true",
                        help="仅显示卖点信号")
    parser.add_argument("--output", type=str, default="",
                        help="输出报告到文件 (默认自动生成日期文件名)")
    parser.add_argument("--limit", type=int, default=0,
                        help="限制扫描数量 (0=全部, 用于快速测试)")
    parser.add_argument("--test-num", type=int, default=0, dest="test_num",
                        help="测试模式: 收集到N只有信号的股票后停止 (如 --test-num 10)")
    parser.add_argument("--test-codes", type=str, default="",
                        help="指定代码扫描, 以逗号或|分割 (如 --test-codes 000001,600036)")
    parser.add_argument("--online", action="store_true",
                        help="强制使用在线数据 (akshare)")
    parser.add_argument("--scan-days", type=int, default=0, dest="days_back",
                        help="近N天信号扫描 (0=仅最新信号, 如 --scan-days 60)")
    parser.add_argument("--level", type=int, default=1,
                        help="信号级别: 1=全部买卖点, 2=仅二三买卖 (默认1)")

    args = parser.parse_args()

    # 全市场扫描模式
    signal_filter = None
    if args.buy:
        signal_filter = "buy"
    elif args.sell:
        signal_filter = "sell"

    # 获取股票池
    print("正在获取股票池...")
    try:
        from screener import get_screened_stocks
        pool = get_screened_stocks()
    except ImportError:
        print("[警告] 无法导入 screener 模块, 使用预设测试股票池")
        pool = {
            "000001": "平安银行", "600036": "招商银行", "000858": "五粮液",
            "600519": "贵州茅台", "000333": "美的集团", "002415": "海康威视",
            "601318": "中国平安", "600276": "恒瑞医药", "000651": "格力电器",
            "002475": "立讯精密", "600030": "中信证券", "000725": "京东方A",
        }

    if args.test_codes:
        codes = [c.strip() for c in args.test_codes.replace("|", ",").split(",") if c.strip()]
        pool = {c: c for c in codes}  # 先用代码作名称, fetch时自动获取
        print(f"[指定代码] 仅扫描: {', '.join(codes)}")
    if args.test_num > 0:
        print(f"[测试模式] 收集到 {args.test_num} 只有信号的股票后停止")
    if args.limit > 0:
        pool = dict(list(pool.items())[:args.limit])
        print(f"限制扫描: 仅扫描前 {args.limit} 只")

    # 执行扫描
    results = scan_market(pool, signal_filter=signal_filter, top_n=args.top,
                          days_back=args.days_back, signal_level=args.level,
                          test_num=args.test_num)

    # 输出文件: 未指定则自动生成日期文件名
    report_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    os.makedirs(report_dir, exist_ok=True)
    if not args.output:
        args.output = os.path.join(report_dir, f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    elif not os.path.isabs(args.output):
        args.output = os.path.join(report_dir, args.output)

    # 打印结果
    print_results(results, args.output)
    if results:
        print(f"报告已保存: {args.output}")


if __name__ == "__main__":
    main()
