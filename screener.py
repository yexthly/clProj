"""
全市场筛选器 - 从线上拉取 0/6 开头、非ST、非亏损的 zz 池
数据源优先级: tdx → em
每日首次拉取后缓存，当日后续运行直接读缓存
"""

import os
import pickle
import warnings
import time
from datetime import datetime


TDX_HOSTS = [
    "hq.cjis.cn",
    "jstdx.gtjas.com",
    "tdx.mcsc.com.cn",
    "newdx.clpx.net",
    "hq1.tdx.com.cn",
    "hq2.tdx.com.cn",
]


def _fetch_from_eastmoney():
    """从em获取 zz 列表 (akshare)"""
    import akshare as ak
    import pandas as pd

    print("  [em] 正在拉取全市场 zz 数据...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = ak.stock_zh_a_spot_em()

    if df is None or df.empty:
        raise RuntimeError("em返回数据为空")

    df = df.rename(columns={"代码": "code", "名称": "name"})
    pe_col = None
    for c in df.columns:
        if "市盈" in c:
            pe_col = c
            break
    return df, pe_col


def _fetch_from_tdx():
    """从tdx获取 zz 列表和行情 (pytdx)"""
    start = time.time()

    PORT = 7709
    best_host = None
    best_time = 999
    for host in TDX_HOSTS:
        try:
            t0 = time.time()
            import socket
            s = socket.socket()
            s.settimeout(3)
            s.connect((host, PORT))
            s.close()
            elapsed = time.time() - t0
            if elapsed < best_time:
                best_time = elapsed
                best_host = host
        except Exception:
            continue

    if best_host is None:
        raise RuntimeError("所有tdx服务器均不可达")

    host = best_host
    print(f"  [tdx] 连接 {host}:{PORT} ...")

    from pytdx.hq import TdxHq_API
    import pandas as pd
    import numpy as np

    api = TdxHq_API()
    if not api.connect(host, PORT):
        raise RuntimeError("tdx服务器连接失败")

    records = []

    print("  [tdx] 获取沪市 zz 列表...")
    sh_start = 0
    while True:
        lst = api.get_security_list(1, sh_start)
        if not lst:
            break
        records.extend(lst)
        sh_start += 1000

    print("  [tdx] 获取深市 zz 列表...")
    sz_start = 0
    while True:
        lst = api.get_security_list(0, sz_start)
        if not lst:
            break
        records.extend(lst)
        sz_start += 1000

    api.disconnect()

    if not records:
        raise RuntimeError("tdx返回 zz 列表为空")

    rows = []
    for r in records:
        code = r.get("code", "")
        name = r.get("name", "").strip()
        vol = r.get("vol", 0) or 0
        if "." in code:
            code = code.split(".")[0]
        rows.append({"code": code, "name": name, "volume": vol})

    df = pd.DataFrame(rows)
    df = df[df["code"].str.match(r"^\d{6}$", na=False)]

    elapsed = time.time() - start
    print(f"  [tdx] 获取 {len(df)} 只 zz，耗时 {elapsed:.1f}s")

    return df, None


def _filter(df, pe_col=None):
    """统一筛选：0/6开头、非ST、非亏损"""
    import pandas as pd

    total = len(df)
    print(f"  全市场总数: {total} 只")

    df = df[df["code"].str.match(r"^[06]\d{5}$", na=False)]
    n06 = len(df)
    print(f"  0/6 开头: {n06} 只")

    df = df[~df["name"].str.contains("ST|\\*ST|退", na=False)]
    n_st = n06 - len(df)
    print(f"  排除 ST/退市: {n_st} 只")

    pe_removed = 0
    if pe_col and pe_col in df.columns:
        df[pe_col] = pd.to_numeric(df[pe_col], errors="coerce")
        before = len(df)
        df = df[(df[pe_col] > 0) | df[pe_col].isna()]
        pe_removed = before - len(df)
        print(f"  排除亏损(PE<=0): {pe_removed} 只")
    else:
        print(f"  排除亏损(PE<=0): 跳过 (当前数据源无PE)")

    print(f"  最终候选池: {len(df)} 只")

    if df.empty:
        raise RuntimeError("筛选后无可用 zz")

    return dict(zip(df["code"].tolist(), df["name"].tolist()))


def _pool_cache_path():
    """zz 池缓存路径"""
    today = datetime.now().strftime("%Y-%m-%d")
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    return os.path.join(cache_dir, f"pool_{today}.pkl")


def _load_pool_cache():
    """尝试从缓存加载 zz 池"""
    path = _pool_cache_path()
    if not os.path.exists(path):
        return None
    mtime = datetime.fromtimestamp(os.path.getmtime(path))
    if mtime.strftime("%Y-%m-%d") != datetime.now().strftime("%Y-%m-%d"):
        print(f"  zz池缓存已过期，重新拉取")
        return None
    with open(path, "rb") as f:
        pool = pickle.load(f)
    pass
    return pool


def _save_pool_cache(pool):
    """保存 zz 池到缓存"""
    os.makedirs(os.path.dirname(_pool_cache_path()), exist_ok=True)
    with open(_pool_cache_path(), "wb") as f:
        pickle.dump(pool, f)
    print(f"  zz池已缓存 → {len(pool)} 只")


def get_screened_stocks():
    """
    从线上获取全市场 0/6 开头、非ST、非亏损的 zz 列表。
    每日首次从 tdx 拉取并缓存，之后直接从缓存读取。
    """
    # 1) 尝试缓存
    cached = _load_pool_cache()
    if cached is not None:
        return cached

    # 2) 从 tdx 拉取
    tdx_error = None
    try:
        df, pe_col = _fetch_from_tdx()
        pool = _filter(df, pe_col)
        _save_pool_cache(pool)
        return pool
    except Exception as e:
        tdx_error = e
        print(f"  [tdx] 失败: {e}")

    # 3) 回退 em
    print("  => 切换到 em 数据源...")
    try:
        df, pe_col = _fetch_from_eastmoney()
        pool = _filter(df, pe_col)
        _save_pool_cache(pool)
        return pool
    except Exception as e:
        raise RuntimeError(
            f"所有数据源均失败:\n"
            f"  tdx: {tdx_error}\n"
            f"  em:  {e}"
        )
