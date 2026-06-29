"""
技术指标计算模块 - 计算常用技术指标
"""

from typing import Dict

import numpy as np
import pandas as pd


def calc_ma(df: pd.DataFrame, periods=(5, 10, 13, 20, 34, 60, 144, 120)) -> pd.DataFrame:
    """计算移动平均线 (MA)"""
    for p in periods:
        df[f"ma{p}"] = df["close"].rolling(window=p).mean()
    return df


def calc_ema(df: pd.DataFrame, periods=(12, 26)) -> pd.DataFrame:
    """计算指数移动平均线 (EMA)"""
    for p in periods:
        df[f"ema{p}"] = df["close"].ewm(span=p, adjust=False).mean()
    return df


def calc_macd(df: pd.DataFrame, fast=12, slow=26, signal=9) -> pd.DataFrame:
    """
    计算 MACD 指标。
    返回新增列: dif, dea, macd_hist
    """
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["dif"] = ema_fast - ema_slow
    df["dea"] = df["dif"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = 2 * (df["dif"] - df["dea"])
    return df


def calc_rsi(df: pd.DataFrame, period=6) -> pd.DataFrame:
    """
    计算 RSI (相对强弱指标)
    默认 6 日 RSI
    """
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))
    return df


def calc_kdj(df: pd.DataFrame, n=9, m1=3, m2=3) -> pd.DataFrame:
    """
    计算 KDJ 指标。
    返回新增列: k, d, j
    """
    low_list = df["low"].rolling(window=n).min()
    high_list = df["high"].rolling(window=n).max()
    rsv = ((df["close"] - low_list) / (high_list - low_list)) * 100

    k = np.zeros(len(df))
    d = np.zeros(len(df))
    for i in range(len(df)):
        if pd.isna(rsv.iloc[i]):
            k[i] = 50
            d[i] = 50
        else:
            k[i] = (m1 - 1) / m1 * k[i - 1] + 1 / m1 * rsv.iloc[i] if i > 0 else 50
            d[i] = (m2 - 1) / m2 * d[i - 1] + 1 / m2 * k[i] if i > 0 else 50

    df["kdj_k"] = k
    df["kdj_d"] = d
    df["kdj_j"] = 3 * k - 2 * d
    return df


def calc_boll(df: pd.DataFrame, period=20, std_dev=2) -> pd.DataFrame:
    """
    计算布林带 (Bollinger Bands)
    返回新增列: boll_mid, boll_upper, boll_lower, boll_width
    """
    df["boll_mid"] = df["close"].rolling(window=period).mean()
    std = df["close"].rolling(window=period).std()
    df["boll_upper"] = df["boll_mid"] + std_dev * std
    df["boll_lower"] = df["boll_mid"] - std_dev * std
    df["boll_width"] = (df["boll_upper"] - df["boll_lower"]) / df["boll_mid"] * 100
    return df


def calc_atr(df: pd.DataFrame, period=14) -> pd.DataFrame:
    """计算 ATR (平均真实波幅)"""
    high, low, close = df["high"], df["low"], df["close"]
    tr = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - close.shift(1)),
            np.abs(low - close.shift(1)),
        ),
    )
    df["atr"] = tr.ewm(span=period, adjust=False).mean()
    return df


def calc_vol_ma(df: pd.DataFrame, period=20) -> pd.DataFrame:
    """计算成交量均线"""
    df["vol_ma5"] = df["volume"].rolling(5).mean()
    df["vol_ma10"] = df["volume"].rolling(10).mean()
    df["vol_ma20"] = df["volume"].rolling(period).mean()
    return df


def calc_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算所有常用技术指标。
    返回包含全部指标列的 DataFrame。
    """
    df = df.copy()
    df = calc_ma(df)
    df = calc_ema(df)
    df = calc_macd(df)
    df = calc_rsi(df)
    df = calc_kdj(df)
    df = calc_boll(df)
    df = calc_atr(df)
    df = calc_vol_ma(df)

    # 计算涨跌幅
    df["pct_change"] = df["close"].pct_change() * 100

    return df


def get_latest_indicators(df: pd.DataFrame) -> Dict:
    """提取最新一日的指标快照"""
    row = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else row

    return {
        "date": row["date"].strftime("%Y-%m-%d"),
        "close": round(row["close"], 2),
        "open": round(row["open"], 2),
        "high": round(row["high"], 2),
        "low": round(row["low"], 2),
        "volume": int(row["volume"]),
        "pct_change": round(row.get("pct_change", 0), 2),
        "ma5": round(row.get("ma5", 0), 2),
        "ma10": round(row.get("ma10", 0), 2),
        "ma20": round(row.get("ma20", 0), 2),
        "ma60": round(row.get("ma60", 0), 2),
        "dif": round(row.get("dif", 0), 4),
        "dea": round(row.get("dea", 0), 4),
        "macd_hist": round(row.get("macd_hist", 0), 4),
        "rsi": round(row.get("rsi", 0), 1),
        "kdj_k": round(row.get("kdj_k", 50), 1),
        "kdj_d": round(row.get("kdj_d", 50), 1),
        "kdj_j": round(row.get("kdj_j", 50), 1),
        "boll_mid": round(row.get("boll_mid", 0), 2),
        "boll_upper": round(row.get("boll_upper", 0), 2),
        "boll_lower": round(row.get("boll_lower", 0), 2),
        "boll_width": round(row.get("boll_width", 0), 1),
        "vol_ma5": int(row.get("vol_ma5", 0)),
        "atr": round(row.get("atr", 0), 2),
        # 前一日的值 (用于判断金叉死叉)
        "prev_dif": round(prev.get("dif", 0), 4),
        "prev_dea": round(prev.get("dea", 0), 4),
        "prev_macd_hist": round(prev.get("macd_hist", 0), 4),
        "prev_kdj_k": round(prev.get("kdj_k", 50), 1),
        "prev_kdj_d": round(prev.get("kdj_d", 50), 1),
        "prev_ma5": round(prev.get("ma5", 0), 2),
        "prev_ma10": round(prev.get("ma10", 0), 2),
        "prev_ma20": round(prev.get("ma20", 0), 2),
    }
