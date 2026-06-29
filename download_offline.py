"""
离线数据下载模块 - 通过通达信(tdx)下载指定日期往前的1600根日K线并保存到本地

用法:
    python download_offline.py 000625                          # 下载到今日
    python download_offline.py 000625 --end 20250512           # 下载到指定日期
    python download_offline.py 000625 --dir ./offline_data     # 指定保存目录
    python download_offline.py 000625 --end 20250512 --dir ./offline_data
"""

import argparse
import os
import socket
import sys
import threading
import warnings
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from config import TDX_HOSTS

# 离线数据保存目录 (相对于项目根目录)
DEFAULT_OFFLINE_DIR = "offline_data"

# tdx 线程本地连接
_TDX_LOCAL = threading.local()


def _get_tdx_api():
    if hasattr(_TDX_LOCAL, 'api') and _TDX_LOCAL.api is not None:
        try:
            _TDX_LOCAL.api.get_security_count(0)
            return _TDX_LOCAL.api
        except Exception:
            _TDX_LOCAL.api = None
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


def _get_offline_dir(dir_path: str) -> str:
    """获取绝对路径的离线数据目录"""
    if not os.path.isabs(dir_path):
        base = os.path.dirname(os.path.abspath(__file__))
        dir_path = os.path.join(base, dir_path)
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


def _offline_path(code: str, dir_path: str) -> str:
    """离线数据文件路径"""
    code = str(code).zfill(6)
    return os.path.join(_get_offline_dir(dir_path), f"{code}.pkl")


def _fetch_kline_from_tdx_full(code: str) -> Optional[pd.DataFrame]:
    """
    从通达信获取日线 (含前复权), 最多1600根K线 (分4批, 每批800根)
    覆盖约6年数据
    """
    api = _get_tdx_api()
    if api is None:
        return None

    code = str(code).zfill(6)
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
                    break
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
        df = df.rename(columns={
            "datetime": "date", "open": "open", "close": "close",
            "high": "high", "low": "low", "vol": "volume", "amount": "amount"
        })
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # 前复权
        try:
            xdxr = api.get_xdxr_info(used_mkt, code)
            if xdxr:
                for row in sorted(xdxr, key=lambda r: (r.get("year", 0), r.get("month", 0), r.get("day", 0))):
                    y, m, d = row.get("year", 0), row.get("month", 0), row.get("day", 0)
                    if not y:
                        continue
                    mask = df["date"] < pd.to_datetime(f"{y:04d}-{m:02d}-{d:02d}")
                    if not mask.any():
                        continue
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


def download_stock_data(code: str, end_date: str = "", dir_path: str = "") -> str:
    """
    通过通达信下载指定日期往前的日线数据 (最多1600根K线, 约6年), 保存为 pkl

    Args:
        code: 股票代码
        end_date: 结束日期 YYYYMMDD, 默认今天
        dir_path: 保存目录, 默认 offline_data/

    Returns:
        保存的文件路径
    """
    code = str(code).zfill(6)
    if not end_date:
        end_date = datetime.now().strftime("%Y%m%d")
    if not dir_path:
        dir_path = DEFAULT_OFFLINE_DIR

    save_path = _offline_path(code, dir_path)
    print(f"  股票: {code}")
    print(f"  结束日期: {end_date}")
    print(f"  保存路径: {save_path}")
    print(f"  数据源: 通达信(tdx)")

    # tdx 拉取数据 (end_date 加一天确保拉取到当天数据)
    print(f"  正在下载 {code} 日线数据...", end="", flush=True)
    df = _fetch_kline_from_tdx_full(code)

    if df is None or len(df) < 20:
        print(f" 失败 (tdx无数据)")
        raise RuntimeError(f"下载 {code} 失败: tdx 无数据")

    # 从截止日往前截断: 保留 end_date+1 及之前的K线
    # +1天确保底分型确认所需的未来K线不丢失 (底分型需要 i+1 根K线确认)
    # tdx 拉取的是最新 1600 根, 覆盖范围通常超过 end_date
    ed = pd.to_datetime(end_date, format="%Y%m%d") + pd.Timedelta(days=1)
    df = df[df["date"] <= ed].reset_index(drop=True)

    if len(df) < 20:
        print(f"\n  失败 (截断后数据不足)")
        raise RuntimeError(f"下载 {code} 失败: 截断至{end_date}后数据不足")

    tdx_last = df['date'].iloc[-1]

    print(f"\n  下载完成: {len(df)} 根K线")
    print(f"  数据范围: {df['date'].iloc[0].strftime('%Y-%m-%d')} ~ "
          f"{tdx_last.strftime('%Y-%m-%d')}")
    if tdx_last < ed:
        print(f"  [WARN] tdx 最新数据 ({tdx_last.strftime('%Y-%m-%d')}) 早于目标结束日期 ({end_date}), 部分信号可能无法确认")

    # 保存
    df.to_pickle(save_path)
    print(f"  已保存: {save_path}")

    return save_path


def load_offline_data(code: str, dir_path: str = "") -> Optional[pd.DataFrame]:
    """
    读取离线数据

    Args:
        code: 股票代码
        dir_path: 数据目录, 默认 offline_data/

    Returns:
        DataFrame 或 None
    """
    code = str(code).zfill(6)
    if not dir_path:
        dir_path = DEFAULT_OFFLINE_DIR

    path = _offline_path(code, dir_path)
    if not os.path.exists(path):
        return None

    try:
        df = pd.read_pickle(path)
        if df is not None and len(df) >= 20:
            return df
    except Exception:
        pass

    return None


def main():
    parser = argparse.ArgumentParser(description="下载股票离线数据 (通达信)")
    parser.add_argument("code", type=str, help="股票代码 (如 000625)")
    parser.add_argument("--end", type=str, default="", help="结束日期 YYYYMMDD (默认今天)")
    parser.add_argument("--dir", type=str, default="", help="保存目录 (默认 offline_data/)")
    args = parser.parse_args()

    download_stock_data(args.code, args.end, args.dir)


if __name__ == "__main__":
    main()
