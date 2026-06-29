"""
数据获取模块 - 获取 A 股日线行情数据
数据源: pytdx(通达信) / akshare(东方财富)
本地缓存: .cache/klines/{code}.pkl
"""

import os
import pickle
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import TDX_HOSTS, CACHE_DIR

_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), CACHE_DIR, "klines")
os.makedirs(_cache_dir, exist_ok=True)


def _cache_path(symbol: str) -> str:
    return os.path.join(_cache_dir, f"{symbol}.pkl")


# ---- 线程本地 tdx 连接 ----
_TDX_LOCAL = threading.local()

def _get_tdx_api():
    if hasattr(_TDX_LOCAL, 'api') and _TDX_LOCAL.api is not None:
        try:
            _TDX_LOCAL.api.get_security_count(0)
            return _TDX_LOCAL.api
        except Exception:
            _TDX_LOCAL.api = None
    import socket
    import time as _t
    PORT = 7709
    for host in TDX_HOSTS:
        try:
            s = socket.socket(); s.settimeout(2); s.connect((host, PORT)); s.close()
            from pytdx.hq import TdxHq_API
            _TDX_LOCAL.api = TdxHq_API()
            if _TDX_LOCAL.api.connect(host, PORT):
                return _TDX_LOCAL.api
        except Exception:
            continue
    return None


def _fetch_kline_from_tdx(symbol: str) -> Optional[pd.DataFrame]:
    """从通达信获取日线 (含前复权). 最多获取1600根K线(分批请求)"""
    api = _get_tdx_api()
    if api is None:
        return None
    code = str(symbol).zfill(6)
    try:
        bars_all = []
        used_mkt = 0
        for mkt in (0, 1):
            # 分批请求: (0,800)+(800,800) → 最多1600根
            for start in (0, 800):
                result = api.get_security_bars(9, mkt, code, start, 800)
                if result and len(result) > 0:
                    bars_all.extend(result)
                    used_mkt = mkt
                else:
                    break  # 无更多数据
            if bars_all:
                break
        if not bars_all:
            return None
        # 按日期去重
        seen = set()
        bars = []
        for b in bars_all:
            key = str(b.get("datetime", b.get("date", "")))
            if key not in seen:
                seen.add(key)
                bars.append(b)
        df = pd.DataFrame(bars)
        df = df.rename(columns={"datetime": "date", "open": "open", "close": "close",
                                "high": "high", "low": "low", "vol": "volume", "amount": "amount"})
        df["date"] = pd.to_datetime(df["date"])
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # 前复权
        try:
            xdxr = api.get_xdxr_info(used_mkt, code)
            if xdxr:
                for row in sorted(xdxr, key=lambda r: (r.get("year", 0), r.get("month", 0), r.get("day", 0))):
                    y, m, d = row.get("year", 0), row.get("month", 0), row.get("day", 0)
                    if not y: continue
                    mask = df["date"] < pd.to_datetime(f"{y:04d}-{m:02d}-{d:02d}")
                    if not mask.any(): continue
                    cash_div = float(row.get("fenhong", 0) or 0) / 10.0
                    songzhuan = float(row.get("songzhuangu", 0) or 0) / 10.0
                    peigu = float(row.get("peigu", 0) or 0) / 10.0
                    peigujia = float(row.get("peigujia", 0) or 0)
                    prev = df[~mask].iloc[0]["close"] if (~mask).any() else 1
                    num = prev - cash_div
                    den = prev + peigujia * peigu
                    factor = num / (den if den > 0 else prev) / (1 + songzhuan)
                    if np.isfinite(factor) and factor > 0:
                        for col in ["open", "high", "low", "close"]:
                            df.loc[mask, col] *= factor
        except Exception:
            pass

        return df[["date", "open", "high", "low", "close", "volume", "amount"]]
    except Exception:
        return None


# ---- 缓存读写 ----
def _load_cache(symbol: str) -> Optional[pd.DataFrame]:
    p = _cache_path(symbol)
    if not os.path.exists(p):
        return None
    try:
        df = pd.read_pickle(p)
        if df is not None and len(df) >= 100:
            return df
    except Exception:
        pass
    return None


def _save_cache(symbol: str, df: pd.DataFrame):
    try:
        df.to_pickle(_cache_path(symbol))
    except Exception:
        pass


# ---- 统一入口 ----
def fetch_daily_kline(symbol: str, period: str = "daily", adjust: str = "qfq",
                      start_date: Optional[str] = None,
                      end_date: Optional[str] = None,
                      fast_mode: bool = False) -> pd.DataFrame:
    """
    获取日线K线 (缓存 → tdx → akshare)
    当 start_date 超出 tdx 的800根K线范围时, 自动启用 akshare 长历史模式
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")

    # 1) 尝试缓存 (今日已缓存则直接用)
    # fast_mode: 跳过日期检查，直接信任缓存 (增量更新已在扫描前完成)
    df = _load_cache(symbol)
    if df is not None and fast_mode:
        cache_hit = True
    else:
        cache_hit = False
        if df is not None:
            last = df["date"].iloc[-1]
            today = datetime.now().date()
            if last.date() == today:
                cache_hit = True

    if not cache_hit:
        need_akshare = False  # 是否需要走长历史路径

        # 2) tdx (快, 但只有800根≈3年)
        df = _fetch_kline_from_tdx(symbol)
        if df is not None and len(df) >= 100:
            # 检查 tdx 数据范围是否覆盖请求的起始日期
            tdx_earliest = df["date"].iloc[0]
            req_start = pd.to_datetime(start_date, format="%Y%m%d")
            if tdx_earliest > req_start + pd.Timedelta(days=5):
                # tdx 数据不够早, 需要 akshare 补充历史
                need_akshare = True
            else:
                _save_cache(symbol, df)
        else:
            need_akshare = True

        # 3) akshare 长历史 (可覆盖任意时间范围)
        if need_akshare:
            df_ak = _fetch_from_akshare(symbol, period, adjust, start_date, end_date)
            if df_ak is not None and len(df_ak) >= 20:
                df = df_ak
                _save_cache(symbol, df)
            elif df is None or len(df) < 20:
                # akshare 失败且 tdx 也无数据 → 报错
                raise RuntimeError(f"获取 {symbol} 数据失败: 所有数据源均无数据 (区间:{start_date}~{end_date})")

    if df is None or len(df) < 20:
        raise RuntimeError(f"获取 {symbol} 数据失败: 所有数据源均无数据")

    # 截断
    sd = pd.to_datetime(start_date, format="%Y%m%d")
    df = df[df["date"] >= sd].reset_index(drop=True)

    return df


def _fetch_from_akshare(symbol: str, period: str, adjust: str,
                         start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """从 akshare 获取长历史数据 (最多5次重试, 递增延迟)"""
    import time as _t
    import akshare as ak
    import io
    import sys as _sys

    for attempt in range(5):
        try:
            _old = _sys.stderr; _sys.stderr = io.StringIO()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    df_raw = ak.stock_zh_a_hist(symbol=symbol, period=period,
                                                 start_date=start_date,
                                                 end_date=end_date, adjust=adjust)
            finally:
                _sys.stderr = _old

            if df_raw is not None and not df_raw.empty:
                col_map = {"日期": "date", "开盘": "open", "收盘": "close",
                           "最高": "high", "最低": "low", "成交量": "volume",
                           "成交额": "amount", "涨跌幅": "pct_change"}
                df_raw.rename(columns=col_map, inplace=True)
                df_raw["date"] = pd.to_datetime(df_raw["date"])
                df_raw.sort_values("date", inplace=True)
                df_raw.reset_index(drop=True, inplace=True)
                return df_raw[["date", "open", "high", "low", "close", "volume", "amount"]]
        except Exception:
            if attempt < 4:
                _t.sleep(1.0 * (attempt + 1))  # 递增延迟: 1s/2s/3s/4s/5s
            continue
    return None


def _truncate_by_date(df: pd.DataFrame, start_date: Optional[str]) -> pd.DataFrame:
    if start_date and "date" in df.columns:
        sd = pd.to_datetime(start_date, format="%Y%m%d")
        df = df[df["date"] >= sd].reset_index(drop=True)
    return df


def get_stock_name(symbol: str) -> str:
    try:
        import akshare as ak
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = ak.stock_individual_info_em(symbol=symbol)
            name_row = info[info["item"] == "股票简称"]
            if not name_row.empty:
                return name_row["value"].values[0]
    except Exception:
        pass
    return symbol


# ============================================================
#  批量增量更新缓存
# ============================================================

def _scan_cache_codes() -> Dict[str, datetime]:
    """
    扫描缓存目录, 返回 {code: 缓存最新日期}。
    只返回已有缓存且最新日期 < 今天的股票 (需要增量更新)。
    """
    result: Dict[str, datetime] = {}
    today = datetime.now().date()
    if not os.path.isdir(_cache_dir):
        return result
    for fname in os.listdir(_cache_dir):
        if not fname.endswith(".pkl"):
            continue
        code = fname.replace(".pkl", "")
        path = os.path.join(_cache_dir, fname)
        try:
            df = pd.read_pickle(path)
            if df is None or len(df) == 0:
                continue
            last_date = df["date"].iloc[-1]
            if hasattr(last_date, "date"):
                last_date = last_date.date()
            if last_date < today:
                result[code] = last_date
        except Exception:
            continue
    return result


def _fetch_kline_from_tdx_recent(symbol: str, since_date: datetime) -> Optional[pd.DataFrame]:
    """
    从通达信获取指定股票最近几根K线 (用于增量更新)。
    只拉最近800根然后截断到 since_date 之后。
    """
    api = _get_tdx_api()
    if api is None:
        return None
    code = str(symbol).zfill(6)
    try:
        result = api.get_security_bars(9, 0, code, 0, 800)
        if not result:
            result = api.get_security_bars(9, 1, code, 0, 800)
        if not result:
            return None
        df = pd.DataFrame(result)
        df = df.rename(columns={
            "datetime": "date", "open": "open", "close": "close",
            "high": "high", "low": "low", "vol": "volume", "amount": "amount"
        })
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # 只保留 since_date 之后的新数据
        sd = pd.to_datetime(since_date).normalize()
        df = df[df["date"] > sd]
        if len(df) == 0:
            return None
        return df[["date", "open", "high", "low", "close", "volume", "amount"]]
    except Exception:
        return None


def _update_one_cache(code: str, last_date: datetime) -> Tuple[str, int, str]:
    """
    增量更新单只股票缓存。
    返回 (code, 新增根数, 错误信息或"")。
    """
    try:
        new_rows = _fetch_kline_from_tdx_recent(code, last_date)
        if new_rows is None or len(new_rows) == 0:
            return (code, 0, "")

        path = _cache_path(code)
        old_df = pd.read_pickle(path)
        if old_df is None:
            return (code, 0, "缓存损坏")

        # 合并: 拼接后去重
        combined = pd.concat([old_df, new_rows], ignore_index=True)
        combined.drop_duplicates(subset=["date"], keep="last", inplace=True)
        combined.sort_values("date", inplace=True)
        combined.reset_index(drop=True, inplace=True)

        # 前复权: 用新数据修正旧数据 (如果当天有除权除息)
        # 简化处理: 直接覆盖缓存, 不重新计算复权因子
        # 如果当天有除权, 下次全量拉取时会自动修正
        combined.to_pickle(path)
        return (code, len(new_rows), "")
    except Exception as e:
        return (code, 0, str(e))


def batch_update_cache(codes: Optional[List[str]] = None,
                       max_workers: int = 10,
                       verbose: bool = True) -> Dict:
    """
    批量增量更新所有已缓存股票的K线数据到今日。

    扫描缓存目录, 找出所有最新日期 < 今天的股票,
    从 tdx 拉取增量数据并追加到缓存。

    Args:
        codes: 指定要更新的股票列表, None=全部缓存
        max_workers: 并行线程数
        verbose: 是否打印进度

    Returns:
        {"updated": int, "skipped": int, "failed": int, "new_rows": int}
    """
    # 1) 扫描需要更新的股票
    all_stale = _scan_cache_codes()
    if codes:
        all_stale = {c: d for c, d in all_stale.items() if c in codes}

    if not all_stale:
        if verbose:
            print("  所有缓存已是最新, 无需更新")
        return {"updated": 0, "skipped": 0, "failed": 0, "new_rows": 0}

    total = len(all_stale)
    if verbose:
        print(f"  发现 {total} 只股票缓存需要增量更新")

    # 2) 先探测3只，如果都没有新数据则跳过全部（例如周末/非交易日）
    updated = 0
    failed = 0
    total_new_rows = 0
    done = 0
    t0 = datetime.now()

    probe_list = list(all_stale.items())[:3]
    probe_has_new = False
    with ThreadPoolExecutor(max_workers=min(3, max_workers)) as executor:
        probe_futures = {
            executor.submit(_update_one_cache, code, last_date): code
            for code, last_date in probe_list
        }
        for future in as_completed(probe_futures):
            _, new_rows, _ = future.result()
            if new_rows > 0:
                probe_has_new = True

    if not probe_has_new:
        if verbose:
            print(f"  探测无新数据 (非交易日或数据未更新), 跳过增量拉取")
        return {"updated": 0, "skipped": total, "failed": 0, "new_rows": 0}

    # 3) 并行增量拉取全部
    if verbose:
        print(f"  探测到新数据, 开始批量增量拉取...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_update_one_cache, code, last_date): code
            for code, last_date in all_stale.items()
        }
        for future in as_completed(futures):
            done += 1
            code, new_rows, err = future.result()
            if err:
                failed += 1
            elif new_rows > 0:
                updated += 1
                total_new_rows += new_rows
            if verbose:
                elapsed = (datetime.now() - t0).total_seconds()
                eta = elapsed / done * (total - done) if done > 0 else 0
                print(f"\r  增量更新: {done}/{total} ({done*100//total}%)  "
                      f"已更新:{updated} 失败:{failed}  "
                      f"{elapsed:.0f}s/预计{eta:.0f}s", end="", flush=True)

    if verbose:
        print(f"\r  增量更新完成! {done}/{total}  "
              f"更新:{updated}只({total_new_rows}根新K线)  失败:{failed}只  "
              f"耗时{(datetime.now()-t0).total_seconds():.1f}s")

    return {
        "updated": updated,
        "skipped": total - updated - failed,
        "failed": failed,
        "new_rows": total_new_rows,
    }
