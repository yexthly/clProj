"""
缠中说禅 (Chan Theory / ChanLun) 日线级别买卖点识别模块
基于均线系统: 5, 13, 34, 144 (斐波那契序列)

核心体系:
  形态学: 包含关系 → 分型 → 笔 → 线段 → 中枢 → 走势类型
  动力学: 均线吻面积背驰 + MACD柱面积背驰 + DIF背离 → 买卖点
  操作层: 体位判断 + 仓位建议 + 结构止损 + 中枢生长跟踪

文档: see CHANLUN_TECH_DOC.md
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import Enum

import numpy as np
import pandas as pd


# ============================================================
#  枚举与数据结构
# ============================================================

class BuySellType(Enum):
    BUY_1 = "一买"
    BUY_2 = "二买"
    BUY_3 = "三买"
    SELL_1 = "一卖"
    SELL_2 = "二卖"
    SELL_3 = "三卖"
    NONE = "无"


class FractalType(Enum):
    TOP = "顶分型"
    BOTTOM = "底分型"


class PositionType(Enum):
    """均线体位: 女上位/男上位"""
    FEMALE = "女上位"   # 短期均线在长期均线上方, 多头市场
    MALE = "男上位"     # 短期均线在长期均线下方, 空头市场
    TANGLED = "缠绕"    # 方向不明


class TrendType(Enum):
    """走势类型"""
    UP_TREND = "上涨趋势"     # >=2个依次向上的同向中枢
    DOWN_TREND = "下跌趋势"   # >=2个依次向下的同向中枢
    CONSOLIDATION = "盘整"    # 单一中枢震荡
    UNKNOWN = "未知"


class PivotState(Enum):
    """中枢生长状态"""
    EXTEND = "延伸"       # 中枢震荡未出三买/三卖
    EXPAND = "扩展"       # 两中枢波动区间重叠 → 高级别中枢
    NEWBORN = "新生"      # 出现三买/三卖, 新中枢形成
    INITIAL = "初始"      # 刚形成, 后续待确认


@dataclass
class Fractal:
    """分型"""
    idx: int
    ftype: FractalType
    bar_date: str = ""
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0


@dataclass
class Stroke:
    """笔"""
    start_idx: int
    end_idx: int
    direction: int           # 1=向上笔, -1=向下笔
    start_high: float = 0.0
    start_low: float = 0.0
    end_high: float = 0.0
    end_low: float = 0.0
    start_date: str = ""
    end_date: str = ""


@dataclass
class Pivot:
    """中枢"""
    start_idx: int
    end_idx: int
    zg: float = 0.0          # 中枢上沿
    zd: float = 0.0          # 中枢下沿
    segments: List = field(default_factory=list)
    start_date: str = ""
    end_date: str = ""
    state: str = ""          # 中枢状态: 延伸/扩展/新生


@dataclass
class BuySellPoint:
    """买卖点"""
    idx: int
    bstype: BuySellType
    date: str = ""
    price: float = 0.0
    pivot: Optional[Pivot] = None
    confidence: str = ""     # 高/中/低
    reason: str = ""
    stop_loss: float = 0.0   # 建议止损价
    position_pct: str = ""   # 建议仓位百分比


@dataclass
class ChanLunResult:
    """缠论分析完整结果"""
    name: str = ""              # 股票名称
    fractals: List[Fractal] = field(default_factory=list)
    strokes: List[Stroke] = field(default_factory=list)
    pivots: List[Pivot] = field(default_factory=list)
    ma_pivots: List[Pivot] = field(default_factory=list)
    buy_sell_points: List[BuySellPoint] = field(default_factory=list)
    recent_signal: BuySellType = BuySellType.NONE
    trend_type: str = "未知"
    position: str = "缠绕"
    trade_advice: Dict = field(default_factory=dict)


# ============================================================
#  缠论分析器
# ============================================================

class ChanLunAnalyzer:
    """
    缠中说禅日线级别分析器
    均线方案: 5, 13, 34, 144

    用法:
        analyzer = ChanLunAnalyzer(df)
        result = analyzer.analyze()
        advice = analyzer.get_trade_advice()  # 仓位+止损
        print(analyzer.get_summary())
    """

    from config import (MA_PERIODS, WET_KISS_RATIO, WET_KISS_MIN_DAYS, WET_KISS_BREAK_BARS,
                        STROKE_MIN_BARS, PIVOT_MIN_SEGMENTS, DIVERGENCE_LOOKBACK,
                        AREA_LOOKBACK, AREA_DIVERGENCE_RATIO, BUY2_DIF_ZERO_RANGE)
    MA_PERIODS = MA_PERIODS
    WET_KISS_RATIO = WET_KISS_RATIO
    WET_KISS_MIN_DAYS = WET_KISS_MIN_DAYS
    WET_KISS_BREAK_BARS = WET_KISS_BREAK_BARS
    STROKE_MIN_BARS = STROKE_MIN_BARS
    PIVOT_MIN_SEGMENTS = PIVOT_MIN_SEGMENTS
    DIVERGENCE_LOOKBACK = DIVERGENCE_LOOKBACK
    AREA_LOOKBACK = AREA_LOOKBACK
    AREA_DIVERGENCE_RATIO = AREA_DIVERGENCE_RATIO
    BUY2_DIF_ZERO_RANGE = BUY2_DIF_ZERO_RANGE

    def __init__(self, df: pd.DataFrame, name: str = "", lookback_days: int = 0):
        self.df = df.copy().reset_index(drop=True)
        self.lookback_days = lookback_days  # 用户指定回看天数
        self._div_precomputed = None  # 背驰预计算结果缓存
        self._ensure_columns()
        self._calc_mas()
        self._calc_macd()
        self.result = ChanLunResult(name=name)

    # ============================================
    #  基础计算
    # ============================================

    def _ensure_columns(self):
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in self.df.columns:
                raise ValueError(f"缺少必要列: {col}")
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
        if "date" in self.df.columns:
            self.df["date"] = pd.to_datetime(self.df["date"])

    def _calc_mas(self):
        for p in self.MA_PERIODS:
            self.df[f"ma{p}"] = self.df["close"].rolling(window=p).mean()

    def _calc_macd(self):
        ema12 = self.df["close"].ewm(span=12, adjust=False).mean()
        ema26 = self.df["close"].ewm(span=26, adjust=False).mean()
        self.df["dif"] = ema12 - ema26
        self.df["dea"] = self.df["dif"].ewm(span=9, adjust=False).mean()
        self.df["macd_hist"] = 2 * (self.df["dif"] - self.df["dea"])

    # ============================================
    #  1. K线包含关系处理
    # ============================================

    def _merge_contains(self, high: np.ndarray, low: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        处理K线包含关系:
          包含: 一根K线完全在另一根范围内
          上升趋势(上根低<当前低): 取高高 (高取高, 低取高)
          下降趋势(上根低>当前低): 取低低 (高取低, 低取低)
        返回处理后的high, low数组
        """
        n = len(high)
        if n < 3:
            return high.copy(), low.copy()

        h = high.copy().astype(float)
        l = low.copy().astype(float)

        for i in range(1, n):
            # 判断包含关系
            is_contain = (h[i] <= h[i - 1] and l[i] >= l[i - 1]) or \
                         (h[i] >= h[i - 1] and l[i] <= l[i - 1])
            if not is_contain:
                continue

            # 取前两根未包含K线判断方向
            prev = i - 1
            while prev > 0 and (h[prev] == h[prev - 1] and l[prev] == l[prev - 1]):
                prev -= 1
            if prev == 0:
                direction = 1  # 默认上升
            else:
                direction = 1 if h[prev] > h[prev - 1] else -1

            if direction == 1:  # 上升: 取高高
                if h[i] > h[i - 1]:
                    h[i - 1] = h[i]
                    l[i - 1] = l[i]
            else:  # 下降: 取低低
                if l[i] < l[i - 1]:
                    l[i - 1] = l[i]
                    h[i - 1] = h[i]

            # 标记当前K线为已合并
            h[i] = h[i - 1]
            l[i] = l[i - 1]

        return h, l

    # ============================================
    #  2. 分型识别
    # ============================================

    def find_fractals(self) -> List[Fractal]:
        """识别顶分型和底分型 (含包含关系处理)"""
        fractals = []
        n = len(self.df)
        if n < 3:
            return fractals

        # 处理包含关系后再识别分型
        highs_raw = self.df["high"].values
        lows_raw = self.df["low"].values
        highs, lows = self._merge_contains(highs_raw, lows_raw)

        closes = self.df["close"].values
        dates = (self.df["date"].dt.strftime("%Y-%m-%d").values
                 if "date" in self.df.columns else [""] * n)

        for i in range(1, n - 1):
            # 跳过被合并的K线 (高低点相同)
            if highs[i] == highs[i - 1] and lows[i] == lows[i - 1]:
                continue

            cond_top = (highs[i] > highs[i - 1] and highs[i] > highs[i + 1] and
                        lows[i] > lows[i - 1] and lows[i] > lows[i + 1])
            cond_bottom = (lows[i] < lows[i - 1] and lows[i] < lows[i + 1] and
                           highs[i] < highs[i - 1] and highs[i] < highs[i + 1])

            if cond_top and not cond_bottom:
                fractals.append(Fractal(
                    idx=i, ftype=FractalType.TOP,
                    bar_date=dates[i], high=highs[i], low=lows[i], close=closes[i],
                ))
            elif cond_bottom and not cond_top:
                fractals.append(Fractal(
                    idx=i, ftype=FractalType.BOTTOM,
                    bar_date=dates[i], high=highs[i], low=lows[i], close=closes[i],
                ))

        self.result.fractals = fractals
        return fractals

    # ============================================
    #  3. 笔的构建
    # ============================================

    def build_strokes(self) -> List[Stroke]:
        strokes = []
        fractals = self.result.fractals
        if len(fractals) < 2:
            return strokes

        pending: Optional[Fractal] = None
        for f in fractals:
            if pending is None:
                pending = f
                continue
            if f.ftype == pending.ftype:
                if f.ftype == FractalType.TOP and f.high > pending.high:
                    pending = f
                elif f.ftype == FractalType.BOTTOM and f.low < pending.low:
                    pending = f
                continue
            if abs(f.idx - pending.idx) >= self.STROKE_MIN_BARS:
                direction = 1 if f.ftype == FractalType.TOP else -1
                strokes.append(Stroke(
                    start_idx=pending.idx, end_idx=f.idx, direction=direction,
                    start_high=pending.high, start_low=pending.low,
                    end_high=f.high, end_low=f.low,
                    start_date=pending.bar_date, end_date=f.bar_date,
                ))
                pending = f

        self.result.strokes = strokes
        return strokes

    # ============================================
    #  4. 线段构建
    # ============================================

    def build_segments(self) -> List[dict]:
        segments = []
        strokes = self.result.strokes
        for i in range(len(strokes) - 2):
            s1, s2, s3 = strokes[i], strokes[i + 1], strokes[i + 2]
            if s1.direction == s3.direction and s1.direction != s2.direction:
                seg_high = max(
                    max(s1.start_high, s1.end_high),
                    max(s2.start_high, s2.end_high),
                    max(s3.start_high, s3.end_high),
                )
                seg_low = min(
                    min(s1.start_low, s1.end_low),
                    min(s2.start_low, s2.end_low),
                    min(s3.start_low, s3.end_low),
                )
                segments.append({
                    "start_idx": s1.start_idx, "end_idx": s3.end_idx,
                    "high": seg_high, "low": seg_low,
                    "start_date": s1.start_date, "end_date": s3.end_date,
                })
        return segments

    # ============================================
    #  5. 笔中枢识别
    # ============================================

    def find_pivots(self) -> List[Pivot]:
        pivots = []
        segments = self.build_segments()
        i = 0
        while i < len(segments) - 2:
            seg_slice = segments[i:i + self.PIVOT_MIN_SEGMENTS]
            highs = [s["high"] for s in seg_slice]
            lows = [s["low"] for s in seg_slice]
            zg = min(highs)
            zd = max(lows)
            if zg > zd:
                pivot = Pivot(
                    start_idx=seg_slice[0]["start_idx"],
                    end_idx=seg_slice[-1]["end_idx"],
                    zg=zg, zd=zd,
                    segments=list(seg_slice),
                    start_date=seg_slice[0]["start_date"],
                    end_date=seg_slice[-1]["end_date"],
                    state="初始",
                )
                if pivots and pivots[-1].zg > zd and zg > pivots[-1].zd:
                    pivots[-1].zg = max(pivots[-1].zg, zg)
                    pivots[-1].zd = min(pivots[-1].zd, zd)
                    pivots[-1].end_idx = pivot.end_idx
                    pivots[-1].end_date = pivot.end_date
                    pivots[-1].segments.extend(seg_slice)
                else:
                    pivots.append(pivot)
            i += 1

        self.result.pivots = pivots
        return pivots

    # ============================================
    #  6. 均线湿吻中枢
    # ============================================

    def find_ma_pivots(self) -> List[Pivot]:
        ma_pivots = []
        n = len(self.df)
        if n < 34:  # 至少需要MA34
            return ma_pivots

        close = self.df["close"].values
        ma13 = self.df["ma13"].values
        ma34 = self.df["ma34"].values
        ma144 = self.df["ma144"].values

        in_kiss = False
        kiss_start = 0
        kiss_highs: List[float] = []
        kiss_lows: List[float] = []

        # 从MA34可用位置开始 (兼容新股)
        start_ma = 144
        for i in range(34, n):
            if pd.notna(ma13[i]) and pd.notna(ma34[i]):
                # 如果MA144可用则用它, 否则只用MA13+MA34
                if pd.isna(ma144[i]):
                    start_ma = i
                    break
                else:
                    start_ma = i
                    break

        break_cnt = 0  # 连续不收敛计数器
        for i in range(start_ma, n):
            if pd.isna(ma13[i]) or pd.isna(ma34[i]):
                continue
            if pd.isna(ma144[i]):
                ma_max = max(ma13[i], ma34[i])
                ma_min = min(ma13[i], ma34[i])
            else:
                ma_max = max(ma13[i], ma34[i], ma144[i])
                ma_min = min(ma13[i], ma34[i], ma144[i])
            spread = ma_max - ma_min
            is_wet = (spread < close[i] * self.WET_KISS_RATIO)

            if is_wet:
                break_cnt = 0
                if not in_kiss:
                    in_kiss = True
                    kiss_start = i
                    kiss_highs = [ma_max]
                    kiss_lows = [ma_min]
                else:
                    kiss_highs.append(ma_max)
                    kiss_lows.append(ma_min)
            else:
                if in_kiss:
                    break_cnt += 1
                    # 需连续 BREAK_BARS 根K线不收敛才确认结束
                    if break_cnt >= self.WET_KISS_BREAK_BARS:
                        duration = i - break_cnt + 1 - kiss_start
                        if duration >= self.WET_KISS_MIN_DAYS:
                            zg = max(kiss_highs[:duration])
                            zd = min(kiss_lows[:duration])
                            if zg > zd:
                                ma_pivots.append(Pivot(
                                    start_idx=kiss_start, end_idx=i - break_cnt,
                                    zg=zg, zd=zd,
                                    start_date=self._date(kiss_start),
                                    end_date=self._date(i - break_cnt),
                                    state="初始",
                                ))
                        in_kiss = False
                        break_cnt = 0

        if in_kiss:
            duration = n - kiss_start
            if duration >= self.WET_KISS_MIN_DAYS:
                zg = max(kiss_highs)
                zd = min(kiss_lows)
                if zg > zd:
                    ma_pivots.append(Pivot(
                        start_idx=kiss_start, end_idx=n - 1,
                        zg=zg, zd=zd,
                        start_date=self._date(kiss_start),
                        end_date=self._date(n - 1),
                        state="初始",
                    ))

        self.result.ma_pivots = ma_pivots
        return ma_pivots

    def get_ma_pivots_at(self, cutoff_idx: int) -> List:
        """返回仅用 cutoff_idx 之前数据计算出的均线中枢 (消除未来函数偏差)
        用于严格回测: 每根K线调用一次, 模拟当日真实可见的中枢状态"""
        if cutoff_idx < 34:
            return []

        n = min(cutoff_idx + 1, len(self.df))
        close = self.df["close"].values
        ma13 = self.df["ma13"].values
        ma34 = self.df["ma34"].values
        ma144 = self.df["ma144"].values

        result = []
        in_kiss = False
        kiss_start = 0
        kiss_highs = []
        kiss_lows = []
        break_cnt = 0

        for i in range(34, n):
            if pd.isna(ma13[i]) or pd.isna(ma34[i]):
                continue
            if pd.isna(ma144[i]):
                ma_max = max(ma13[i], ma34[i])
                ma_min = min(ma13[i], ma34[i])
            else:
                ma_max = max(ma13[i], ma34[i], ma144[i])
                ma_min = min(ma13[i], ma34[i], ma144[i])
            is_wet = (ma_max - ma_min) < close[i] * self.WET_KISS_RATIO

            if is_wet:
                break_cnt = 0  # 重置, 收敛恢复
                if not in_kiss:
                    in_kiss = True
                    kiss_start = i
                    kiss_highs = [ma_max]
                    kiss_lows = [ma_min]
                else:
                    kiss_highs.append(ma_max)
                    kiss_lows.append(ma_min)
            else:
                if in_kiss:
                    break_cnt += 1
                    if break_cnt >= self.WET_KISS_BREAK_BARS:
                        duration = i - break_cnt + 1 - kiss_start
                        if duration >= self.WET_KISS_MIN_DAYS:
                            zg = max(kiss_highs[:duration])
                            zd = min(kiss_lows[:duration])
                            if zg > zd:
                                result.append(Pivot(
                                    start_idx=kiss_start, end_idx=i - break_cnt,
                                    zg=zg, zd=zd,
                                    start_date=self._date(kiss_start),
                                    end_date=self._date(i - break_cnt),
                                    state="初始",
                                ))
                        in_kiss = False
                        break_cnt = 0
        # 处理末尾未结束的收敛
        if in_kiss and n - kiss_start >= self.WET_KISS_MIN_DAYS:
            zg = max(kiss_highs)
            zd = min(kiss_lows)
            if zg > zd:
                result.append(Pivot(
                    start_idx=kiss_start, end_idx=n - 1,
                    zg=zg, zd=zd,
                    start_date=self._date(kiss_start),
                    end_date=self._date(n - 1),
                    state="初始",
                ))
        return result

    def _date(self, idx: int) -> str:
        if "date" in self.df.columns and 0 <= idx < len(self.df):
            return self.df["date"].iloc[idx].strftime("%Y-%m-%d")
        return ""

    # ============================================
    #  7. 中枢生长状态分析
    # ============================================

    def _classify_pivot_state(self) -> None:
        """
        分析中枢生长状态: 延伸 / 扩展 / 新生
        - 延伸: 中枢形成后, 后续走势仍在中枢范围内 (未出现三买/三卖)
        - 扩展(扩张): 两个同级别中枢波动区间重叠 → 升级为高级别中枢
        - 新生: 出现三买/三卖后, 在中枢外形成新中枢
        """
        all_pivots = self.result.pivots + self.result.ma_pivots
        if not all_pivots:
            return

        n = len(self.df)
        close = self.df["close"].values

        for pi, pivot in enumerate(all_pivots):
            # 检查中枢结束后是否出现三买或三卖
            has_buy3 = False
            has_sell3 = False

            for pt in self.result.buy_sell_points:
                if pt.bstype == BuySellType.BUY_3 and pt.pivot is pivot:
                    has_buy3 = True
                if pt.bstype == BuySellType.SELL_3 and pt.pivot is pivot:
                    has_sell3 = True

            if has_buy3 or has_sell3:
                pivot.state = "新生"
                continue

            # 检查中枢结束后的走势
            p_end = pivot.end_idx
            if p_end >= n - 3:
                continue

            # 检查后续走势是否仍在中枢内
            post_close = close[p_end + 1:min(p_end + 21, n)]
            inside = np.sum((post_close >= pivot.zd) & (post_close <= pivot.zg))
            if inside > len(post_close) * 0.6:
                pivot.state = "延伸"
                continue

            # 检查是否与下一个中枢重叠 (扩展)
            if pi + 1 < len(all_pivots):
                next_p = all_pivots[pi + 1]
                # 波动区间重叠 → 扩展
                if pivot.zg > next_p.zd and next_p.zg > pivot.zd:
                    pivot.state = "扩展"
                    next_p.state = "扩展"

    # ============================================
    #  8. 走势类型分类
    # ============================================

    def _classify_trend_type(self) -> TrendType:
        """根据中枢数量与位置判断走势类型: 盘整 / 上涨趋势 / 下跌趋势"""
        all_pivots = self.result.pivots + self.result.ma_pivots
        if not all_pivots:
            return TrendType.UNKNOWN

        # 按时间排序
        sorted_p = sorted(all_pivots, key=lambda p: p.start_idx)

        # 找到不重叠的中枢组 (重叠的视为一个盘整区域)
        # 注意: 只读, 不修改原中枢对象
        independent = []  # 存储 (zg, zd, end_idx) 元组, 避免污染原对象
        for p in sorted_p:
            if not independent:
                independent.append((p.zg, p.zd, p.end_idx))
                continue
            last_zg, last_zd, last_end = independent[-1]
            if last_zg > p.zd and p.zg > last_zd:
                # 重叠, 合并区间
                new_zg = max(last_zg, p.zg)
                new_zd = min(last_zd, p.zd)
                new_end = max(last_end, p.end_idx)
                independent[-1] = (new_zg, new_zd, new_end)
            else:
                independent.append((p.zg, p.zd, p.end_idx))

        if len(independent) < 2:
            return TrendType.CONSOLIDATION  # 盘整

        # 判断方向: 中枢的ZG是否逐步抬高
        zgs = [p[0] for p in independent[-3:]]  # (zg, zd, end_idx) 元组
        zds = [p[1] for p in independent[-3:]]

        if len(zgs) >= 2:
            zg_up = all(zgs[i] < zgs[i + 1] for i in range(len(zgs) - 1))
            zd_up = all(zds[i] < zds[i + 1] for i in range(len(zds) - 1))
            zg_down = all(zgs[i] > zgs[i + 1] for i in range(len(zgs) - 1))
            zd_down = all(zds[i] > zds[i + 1] for i in range(len(zds) - 1))

            if zg_up and zd_up:
                return TrendType.UP_TREND
            if zg_down and zd_down:
                return TrendType.DOWN_TREND

        return TrendType.CONSOLIDATION

    # ============================================
    #  9. MACD 背驰判断 (DIF背离 + 柱面积背离)
    # ============================================

    def _precompute_divergence(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        向量化预计算所有K线的DIF背离和MACD面积背驰状态。
        返回 (top_div_mask, bot_div_mask, area_div_mask) 布尔数组。
        
        使用 numpy sliding_window_view 批量计算滚动窗口内的极值，
        相比逐K线调用 _find_divergence 性能提升 30-60x。
        """
        n = len(self.df)
        lookback = self.DIVERGENCE_LOOKBACK
        close = self.df["close"].values.astype(np.float64)
        dif = self.df["dif"].values.astype(np.float64)

        top_div = np.zeros(n, dtype=bool)
        bot_div = np.zeros(n, dtype=bool)
        area_div_mask = np.zeros(n, dtype=bool)

        if n < lookback + 10:
            return top_div, bot_div, area_div_mask

        # ---- 向量化: 滑动窗口批量计算 DIF背离 ----
        # 对每个位置 i (lookback..n-1), 窗口 = close[i-lookback:i+1]
        # 用 np.lib.stride_tricks.sliding_window_view 构建所有窗口
        from numpy.lib.stride_tricks import sliding_window_view

        win_len = lookback + 1
        look_end_offset = 10  # 排除最后10根（避免当前K线附近的噪音）

        # 构建滑动窗口视图: shape=(n-win_len+1, win_len)
        close_views = sliding_window_view(close, win_len)
        dif_views = sliding_window_view(dif, win_len)

        # 每个窗口的前 look_end = win_len - look_end_offset 部分
        look_end = win_len - look_end_offset
        if look_end <= 20:
            return top_div, bot_div, area_div_mask

        close_front = close_views[:, :look_end]  # (n-win_len+1, look_end)
        dif_front = dif_views[:, :look_end]

        # 批量 argmax/argmin
        peak_indices = np.argmax(close_front, axis=1)  # (n-win_len+1,)
        valley_indices = np.argmin(close_front, axis=1)

        peak_prices = close_front[np.arange(len(close_front)), peak_indices]
        peak_difs = dif_front[np.arange(len(dif_front)), peak_indices]
        valley_prices = close_front[np.arange(len(close_front)), valley_indices]
        valley_difs = dif_front[np.arange(len(dif_front)), valley_indices]

        # 当前值 = 窗口最后一根
        current_close = close_views[:, -1]
        current_dif = dif_views[:, -1]

        # 顶背驰: 价近前高(>=95%) + DIF不及前高(<70%) + DIF>0
        top_div_win = (current_close >= peak_prices * 0.95) & \
                      (current_dif < peak_difs * 0.7) & \
                      (current_dif > 0)
        # 底背驰: 价近前低(<=105%) + DIF高于前低(>130%) + DIF<0
        bot_div_win = (current_close <= valley_prices * 1.05) & \
                      (current_dif > valley_difs * 1.3) & \
                      (current_dif < 0)

        # 映射回原始索引: win_i → orig_i = win_i + lookback
        top_div[lookback:] = top_div_win
        bot_div[lookback:] = bot_div_win

        # ---- MACD面积背驰 (仍逐K线, 因为涉及极值点划分) ----
        for i in range(lookback, n):
            area_div_mask[i] = self._calc_macd_area_divergence(i)

        return top_div, bot_div, area_div_mask

    def _find_divergence(self, idx: int) -> Dict:
        """
        DIF背离 + MACD柱面积背离 双重确认 (兼容旧接口, 委托给预计算结果)。
        """
        if self._div_precomputed is not None:
            return {
                "top_divergence": bool(self._div_precomputed[0][idx]),
                "bottom_divergence": bool(self._div_precomputed[1][idx]),
                "ref_idx": -1,
                "area_divergence": bool(self._div_precomputed[2][idx]),
            }

        # fallback: 原始逐K线计算 (当预计算未启用时)
        lookback = self.DIVERGENCE_LOOKBACK
        if idx < lookback:
            return {"top_divergence": False, "bottom_divergence": False,
                    "ref_idx": -1, "area_divergence": False}

        start = max(0, idx - lookback)
        window = slice(start, idx + 1)
        closes = self.df["close"].iloc[window].values
        difs = self.df["dif"].iloc[window].values

        if len(closes) < 20:
            return {"top_divergence": False, "bottom_divergence": False,
                    "ref_idx": -1, "area_divergence": False}

        current_close = closes[-1]
        current_dif = difs[-1]
        look_end = max(0, len(closes) - 10)

        result = {"top_divergence": False, "bottom_divergence": False,
                  "ref_idx": -1, "area_divergence": False}

        if look_end > 20:
            peak_idx = np.argmax(closes[:look_end])
            peak_price = closes[peak_idx]
            peak_dif = difs[peak_idx]
            if (current_close >= peak_price * 0.95 and
                    current_dif < peak_dif * 0.7 and current_dif > 0):
                result["top_divergence"] = True
                result["ref_idx"] = start + peak_idx

        if look_end > 20:
            valley_idx = np.argmin(closes[:look_end])
            valley_price = closes[valley_idx]
            valley_dif = difs[valley_idx]
            if (current_close <= valley_price * 1.05 and
                    current_dif > valley_dif * 1.3 and current_dif < 0):
                result["bottom_divergence"] = True
                result["ref_idx"] = start + valley_idx

        area_div = self._calc_macd_area_divergence(idx)
        result["area_divergence"] = area_div

        return result

    def _calc_macd_area_divergence(self, idx: int) -> bool:
        """
        MACD柱面积背驰 (缠论经典面积比较法):
        将最近一次DIF从零轴上→下(或下→上)的过程分成两段,
        计算每段 |HIST| 的面积, 比较面积是否缩小。
        面积缩小 → 背驰。
        """
        n = len(self.df)
        lookback = self.AREA_LOOKBACK
        if idx < lookback:
            return False

        start = max(0, idx - lookback)
        dif = self.df["dif"].iloc[start:idx + 1].values
        hist = self.df["macd_hist"].iloc[start:idx + 1].values

        if len(dif) < 20:
            return False

        # 向量化找DIF局部极值点
        # dif[i] 是峰值: > i-2, i-1, i+1, i+2
        dif_mid = dif[2:-2]
        is_peak = (dif_mid > dif[1:-3]) & (dif_mid > dif[0:-4]) & (dif_mid > dif[3:-1]) & (dif_mid > dif[4:])
        is_valley = (dif_mid < dif[1:-3]) & (dif_mid < dif[0:-4]) & (dif_mid < dif[3:-1]) & (dif_mid < dif[4:])

        peak_indices = np.where(is_peak)[0] + 2
        valley_indices = np.where(is_valley)[0] + 2
        all_extrema = sorted(
            [(int(p), dif[p], "peak") for p in peak_indices] +
            [(int(v), dif[v], "valley") for v in valley_indices],
            key=lambda x: x[0]
        )

        if len(all_extrema) < 3:
            return False

        # 取最近两段同向段比较面积
        seg1_start = all_extrema[-1][0]
        seg1_hist = hist[seg1_start:]
        seg1_area = np.sum(np.abs(seg1_hist))

        seg0_start = all_extrema[-2][0]
        seg0_end = all_extrema[-1][0]
        seg0_hist = hist[seg0_start:seg0_end]
        seg0_area = np.sum(np.abs(seg0_hist))

        if seg0_area > 0 and seg1_area > 0:
            ratio = seg1_area / seg0_area
            if ratio < self.AREA_DIVERGENCE_RATIO:
                return True

        return False

    # ============================================
    #  10. 买卖点识别
    # ============================================

    def find_buy_sell_points(self) -> List[BuySellPoint]:
        points: List[BuySellPoint] = []
        n = len(self.df)
        if n < 5:   # 最低需要5根K线识别分型
            return points

        all_pivots = self.result.pivots + self.result.ma_pivots

        close = self.df["close"].values
        ma5 = self.df["ma5"].values
        ma13 = self.df["ma13"].values
        ma34 = self.df["ma34"].values
        ma144 = self.df["ma144"].values
        dif = self.df["dif"].values
        dea = self.df["dea"].values

        # 从第一个MA5有效的K线开始 (新股兼容)
        start_i = 5
        for i in range(5, n):
            if pd.notna(ma5[i]) and pd.notna(ma13[i]):
                start_i = i
                break

        # ---- 预计算: 每根K线附近是否有中枢 (避免逐K线 O(n*m) 扫描) ----
        nearby_mask = np.zeros(n, dtype=bool)
        if all_pivots:
            for p in all_pivots:
                lo = max(0, p.start_idx - 30)
                hi = min(n, p.end_idx + 31)
                nearby_mask[lo:hi] = True

        for i in range(start_i, n):
            if pd.isna(ma5[i]) or pd.isna(ma13[i]):
                continue
            # MA34/MA144可能为NaN(新股), 只检查可用项
            ma34_ok = pd.notna(ma34[i])
            ma144_ok = pd.notna(ma144[i])

            date_str = self._date(i)
            pivot_nearby = self._get_nearby_pivot(i, all_pivots) if nearby_mask[i] else None
            div = self._find_divergence(i)

            # 综合背驰信号: DIF背离 OR 面积背离
            has_div = div["top_divergence"] or div["area_divergence"]
            has_div_bot = div["bottom_divergence"] or div["area_divergence"]

            # ======== 第一类买点 ========
            if div["bottom_divergence"]:
                # MA144确认: 有MA144则在下方, 无MA144(新股)直接放行
                ma144_confirm = not ma144_ok or close[i] < ma144[i] * 1.05
                if ma144_confirm:
                    conf = "高" if pivot_nearby else "中"
                    if div["area_divergence"]:
                        conf = "高"
                    stop = round(close[i] * 0.95, 2)
                    points.append(BuySellPoint(
                        idx=i, bstype=BuySellType.BUY_1, date=date_str,
                        price=close[i], pivot=pivot_nearby, confidence=conf,
                        reason=f"底背驰: DIF={dif[i]:.3f}"
                               f"{' (面积背驰)' if div['area_divergence'] else ''}"
                               f"{' [新股]' if not ma144_ok else ''}",
                        stop_loss=stop, position_pct="30-50%",
                    ))

            # ======== 第一类卖点 ========
            if div["top_divergence"]:
                ma144_confirm = not ma144_ok or close[i] > ma144[i] * 0.95
                if ma144_confirm:
                    conf = "高" if pivot_nearby else "中"
                    if div["area_divergence"]:
                        conf = "高"
                    points.append(BuySellPoint(
                        idx=i, bstype=BuySellType.SELL_1, date=date_str,
                        price=close[i], pivot=pivot_nearby, confidence=conf,
                        reason=f"顶背驰: DIF={dif[i]:.3f} "
                               f"{'(面积背驰)' if div['area_divergence'] else ''}",
                        stop_loss=0, position_pct="<30%",
                    ))

            # ======== 第二类买点: 底分型回踩 + MACD回零轴确认 ========
            # 底分型需要 i+1 确认, 信号标记在确认日 (i+1)
            if self._is_bottom_fractal(i):
                prev_low_idx = self._find_prev_low(i, lookback=30)
                if prev_low_idx > 0 and close[i] > close[prev_low_idx] * 0.98:
                    macd_back_zero = abs(dif[i]) < close[i] * self.BUY2_DIF_ZERO_RANGE
                    if (ma5[i] > ma5[i - 1] and close[i] > ma5[i] and dif[i] > dif[i - 1]):
                        conf = "高" if (pivot_nearby and macd_back_zero) else "中"
                        stop = round(min(close[i] * 0.95, close[prev_low_idx] * 0.99), 2)
                        confirm_idx = min(i + 1, n - 1)
                        points.append(BuySellPoint(
                            idx=confirm_idx, bstype=BuySellType.BUY_2, date=self._date(confirm_idx),
                            price=close[confirm_idx], pivot=pivot_nearby, confidence=conf,
                            reason=f"二买: 回踩不破前低 close={close[i]:.2f} "
                                   f"{'[MACD回零轴]' if macd_back_zero else ''}",
                            stop_loss=stop, position_pct="60-80%",
                        ))

            # ======== 第二类卖点 ========
            # 顶分型需要 i+1 确认, 信号标记在确认日 (i+1)
            if self._is_top_fractal(i):
                prev_high_idx = self._find_prev_high(i, lookback=30)
                if prev_high_idx > 0 and close[i] < close[prev_high_idx] * 1.02:
                    if (ma5[i] < ma5[i - 1] and close[i] < ma5[i] and dif[i] < dif[i - 1]):
                        macd_back_zero = abs(dif[i]) < close[i] * self.BUY2_DIF_ZERO_RANGE
                        conf = "高" if (pivot_nearby and macd_back_zero) else "中"
                        confirm_idx = min(i + 1, n - 1)
                        points.append(BuySellPoint(
                            idx=confirm_idx, bstype=BuySellType.SELL_2, date=self._date(confirm_idx),
                            price=close[confirm_idx], pivot=pivot_nearby, confidence=conf,
                            reason=f"二卖: 反弹不破前高 close={close[i]:.2f} "
                                   f"{'[MACD回零轴]' if macd_back_zero else ''}",
                            stop_loss=0, position_pct="空仓",
                        ))

        # ======== 第三类买卖点 ========
        for pivot in all_pivots:
            p_end = pivot.end_idx
            if p_end >= n - 1:
                continue
            # 三买/三卖仅在枢结束后检查, 防止中枢内部误触发
            for i in range(p_end + 1, min(p_end + 20, n)):
                if pd.isna(close[i]):
                    continue
                # 三买: 价格突破ZG后回踩ZG确认
                if close[i] > pivot.zg:
                    for j in range(i + 1, min(i + 10, n)):
                        if pd.isna(close[j]):
                            continue
                        if pivot.zg * 0.97 <= close[j] <= pivot.zg * 1.02:
                            stop = round(pivot.zg * 0.98, 2)
                            points.append(BuySellPoint(
                                idx=j, bstype=BuySellType.BUY_3,
                                date=self._date(j), price=close[j],
                                pivot=pivot, confidence="高",
                                reason=f"三买: 突破ZG={pivot.zg:.2f}回踩确认",
                                stop_loss=stop, position_pct="80-100%",
                            ))
                            break
                # 三卖: 价格跌破ZD后反抽ZD确认
                if close[i] < pivot.zd:
                    for j in range(i + 1, min(i + 10, n)):
                        if pd.isna(close[j]):
                            continue
                        if pivot.zd * 0.98 <= close[j] <= pivot.zd * 1.03:
                            points.append(BuySellPoint(
                                idx=j, bstype=BuySellType.SELL_3,
                                date=self._date(j), price=close[j],
                                pivot=pivot, confidence="高",
                                reason=f"三卖: 跌破ZD={pivot.zd:.2f}反抽确认",
                                stop_loss=0, position_pct="清仓",
                            ))
                            break

        # 去重
        points.sort(key=lambda p: (p.idx, p.bstype.value))
        deduped = []
        seen = set()
        for p in points:
            key = (p.idx, p.bstype)
            if key in seen:
                continue
            seen.add(key)
            if deduped and deduped[-1].bstype == p.bstype and p.idx - deduped[-1].idx <= 3:
                continue
            deduped.append(p)

        self.result.buy_sell_points = deduped
        return deduped

    # ============================================
    #  11. 体位判断
    # ============================================

    def get_position(self) -> PositionType:
        """
        判断当前体位:
          女上位: MA5 > MA13 > MA34  → 多头市场, 以买为主
          男上位: MA5 < MA13 < MA34  → 空头市场, 以卖为主
          缠绕:   其他
        """
        n = len(self.df)
        if n < 34:
            return PositionType.TANGLED

        last = self.df.iloc[-1]
        m5, m13, m34 = last.get("ma5"), last.get("ma13"), last.get("ma34")
        if pd.isna(m5) or pd.isna(m13) or pd.isna(m34):
            return PositionType.TANGLED

        if m5 > m13 > m34:
            return PositionType.FEMALE
        elif m5 < m13 < m34:
            return PositionType.MALE
        return PositionType.TANGLED

    # ============================================
    #  12. 仓位与止损建议
    # ============================================

    def get_trade_advice(self) -> Dict:
        """根据当前信号返回操作建议: 仓位 + 止损 + 策略"""
        rs = self.result.recent_signal
        pos = self.result.position
        trend = self.result.trend_type

        advice = {
            "signal": rs.value,
            "position": pos,
            "trend": trend,
            "position_pct": "观望",
            "stop_loss": 0,
            "strategy": "等待信号",
        }

        # 找当日信号点
        points = self.result.buy_sell_points
        n = len(self.df)
        today_pts = [p for p in points if p.idx == n - 1]
        if today_pts:
            latest = max(today_pts, key=lambda x: x.confidence == "高")
            advice["position_pct"] = latest.position_pct
            advice["stop_loss"] = latest.stop_loss

        # 策略建议
        strategy_map = {
            BuySellType.BUY_1: "底背驰反转, 试探建仓, 止损设一买低点下方",
            BuySellType.BUY_2: "回踩确认, 加仓, 止损设一买低点",
            BuySellType.BUY_3: "中枢突破确认, 可重仓, 止损设ZG下方",
            BuySellType.SELL_1: "顶背驰, 减仓至30%以下或清仓",
            BuySellType.SELL_2: "反弹确认, 继续减至空仓",
            BuySellType.SELL_3: "中枢破位, 立即清仓离场",
            BuySellType.NONE: "无信号, 观望等待",
        }
        advice["strategy"] = strategy_map.get(rs, "观望")

        # 体位修正
        if pos == PositionType.FEMALE.value:
            advice["bias"] = "以买入做多为主, 卖点按信号操作"
        elif pos == PositionType.MALE.value:
            advice["bias"] = "以卖出减仓为主, 买点需等确认"
        else:
            advice["bias"] = "方向不明, 轻仓或观望"

        self.result.trade_advice = advice
        return advice

    # ============================================
    #  13. 辅助方法
    # ============================================

    def _get_nearby_pivot(self, idx: int, pivots: List[Pivot]) -> Optional[Pivot]:
        closest = None
        min_dist = 999
        for p in pivots:
            if abs(idx - p.start_idx) <= 30 or abs(idx - p.end_idx) <= 30:
                dist = min(abs(idx - p.start_idx), abs(idx - p.end_idx))
                if dist < min_dist:
                    min_dist = dist
                    closest = p
        return closest

    def _is_top_fractal(self, idx: int) -> bool:
        if idx < 1 or idx >= len(self.df) - 1:
            return False
        h, l = self.df["high"].values, self.df["low"].values
        return (h[idx] > h[idx - 1] and h[idx] > h[idx + 1] and
                l[idx] > l[idx - 1] and l[idx] > l[idx + 1])

    def _is_bottom_fractal(self, idx: int) -> bool:
        if idx < 1 or idx >= len(self.df) - 1:
            return False
        h, l = self.df["high"].values, self.df["low"].values
        return (l[idx] < l[idx - 1] and l[idx] < l[idx + 1] and
                h[idx] < h[idx - 1] and h[idx] < h[idx + 1])

    def _find_prev_low(self, idx: int, lookback: int = 30) -> int:
        start = max(0, idx - lookback)
        w = self.df["close"].iloc[start:idx - 5].values
        if len(w) < 5:
            return -1
        return start + np.argmin(w)

    def _find_prev_high(self, idx: int, lookback: int = 30) -> int:
        start = max(0, idx - lookback)
        w = self.df["close"].iloc[start:idx - 5].values
        if len(w) < 5:
            return -1
        return start + np.argmax(w)

    # ============================================
    #  14. 运行完整分析
    # ============================================

    def analyze(self) -> ChanLunResult:
        # 预计算背驰信号 (向量化, 一次性算出所有K线的背驰状态)
        self._div_precomputed = self._precompute_divergence()
        self.find_fractals()
        self.build_strokes()
        self.find_pivots()
        self.find_ma_pivots()
        self.find_buy_sell_points()

        # 中枢状态分析
        self._classify_pivot_state()

        # 走势类型
        tt = self._classify_trend_type()
        self.result.trend_type = tt.value

        # 体位
        pos = self.get_position()
        self.result.position = pos.value

        # 当日信号 (只取最后一根K线, 代表今日买卖点)
        points = self.result.buy_sell_points
        n = len(self.df)
        today = [p for p in points if p.idx == n - 1]
        if today:
            buy_priority = {
                BuySellType.BUY_1: 0, BuySellType.BUY_2: 1, BuySellType.BUY_3: 2,
                BuySellType.SELL_1: 3, BuySellType.SELL_2: 4, BuySellType.SELL_3: 5,
            }
            today.sort(key=lambda p: buy_priority.get(p.bstype, 99))
            self.result.recent_signal = today[0].bstype

        # 仓位止损建议
        self.get_trade_advice()

        return self.result

    # ============================================
    #  15. 汇总输出
    # ============================================

    def get_summary(self) -> str:
        result = self.result
        n = len(self.df)
        last = self.df.iloc[-1] if n > 0 else None

        lines = []
        lines.append("=" * 60)
        lines.append("  缠中说禅 (ChanLun) 日线级别分析报告")
        lines.append(f"  均线方案: {', '.join(str(p) for p in self.MA_PERIODS)}")
        lines.append("=" * 60)

        # 最新行情
        if last is not None:
            date_str = (last["date"].strftime("%Y-%m-%d") if "date" in self.df.columns else "N/A")
            lines.append(f"\n  [最新行情] {date_str}")
            lines.append(f"    收盘: {last['close']:.2f}  高: {last['high']:.2f}  低: {last['low']:.2f}")
            pct = last.get("pct_change", 0)
            if pd.notna(pct):
                lines.append(f"    涨跌幅: {pct:+.2f}%")

        # 体位 + 走势类型
        lines.append(f"\n  [市场状态]")
        lines.append(f"    体位: {result.position} | 走势类型: {result.trend_type}")
        kiss = self._detect_kiss_type()
        lines.append(f"    均线吻: {kiss}")

        # 均线
        if last is not None:
            mas = []
            for p in self.MA_PERIODS:
                col = f"ma{p}"
                if col in last and pd.notna(last[col]):
                    mas.append(f"MA{p}: {last[col]:.2f}")
            lines.append(f"    均线: {', '.join(mas)}")

            ma_vals = [(p, last[f"ma{p}"]) for p in self.MA_PERIODS
                       if f"ma{p}" in last and pd.notna(last[f"ma{p}"])]
            if len(ma_vals) >= 3:
                sorted_mas = sorted(ma_vals, key=lambda x: x[1], reverse=True)
                order = " > ".join(f"MA{m[0]}" for m in sorted_mas)
                if all(sorted_mas[i][0] < sorted_mas[i + 1][0] for i in range(len(sorted_mas) - 1)):
                    lines.append(f"    排列: {order}  [多头排列]")
                elif all(sorted_mas[i][0] > sorted_mas[i + 1][0] for i in range(len(sorted_mas) - 1)):
                    lines.append(f"    排列: {order}  [空头排列]")
                else:
                    lines.append(f"    排列: {order}  [缠绕]")

        # MACD
        if last is not None:
            lines.append(f"\n  [MACD]")
            lines.append(f"    DIF: {last['dif']:.4f}  DEA: {last['dea']:.4f}  HIST: {last['macd_hist']:.4f}")
            lines.append(f"    位置: {'零轴上' if last['dif'] > 0 else '零轴下'}  "
                         f"|  {'红柱' if last['macd_hist'] > 0 else '绿柱'}")

        # 缠论结构
        lines.append(f"\n  [缠论结构]")
        n_top = sum(1 for f in result.fractals if f.ftype == FractalType.TOP)
        n_bot = sum(1 for f in result.fractals if f.ftype == FractalType.BOTTOM)
        lines.append(f"    数据: {n}根K线 | 分型: 顶{n_top}个 底{n_bot}个 | 笔: {len(result.strokes)}笔")
        lines.append(f"    笔中枢: {len(result.pivots)}个 | 均线中枢: {len(result.ma_pivots)}个")
        if n < 144:
            lines.append(f"    提示: 新股/次新股 (仅{n}根K线), MA144/MACD面积等指标未完全覆盖")

        # 中枢详情
        all_ps = result.pivots + result.ma_pivots
        if all_ps:
            lines.append(f"\n  [中枢列表]")
            for i, p in enumerate(all_ps[-5:]):
                state_tag = f"[{p.state}]" if p.state else ""
                lines.append(f"    #{i+1}: [{p.start_date}~{p.end_date}] "
                             f"ZG={p.zg:.2f} ZD={p.zd:.2f} {state_tag}")

        # ---- 当日买卖点 ----
        today_points = [p for p in result.buy_sell_points if p.idx == n - 1]
        if today_points:
            lines.append(f"\n  [当日买卖点]")
            for pt in sorted(today_points, key=lambda p: (
                {BuySellType.BUY_1:0,BuySellType.BUY_2:1,BuySellType.BUY_3:2,
                 BuySellType.SELL_1:3,BuySellType.SELL_2:4,BuySellType.SELL_3:5}.get(p.bstype,99)
            )):
                tag = "[H]" if pt.confidence == "高" else "[M]"
                sl = f" 止损={pt.stop_loss:.2f}" if pt.stop_loss > 0 else ""
                pos = f" 仓位={pt.position_pct}" if pt.position_pct else ""
                lines.append(f"    {tag} [{pt.date}] {pt.bstype.value} "
                             f"价格={pt.price:.2f}{sl}{pos}")
                lines.append(f"       {pt.reason}")
        else:
            lines.append(f"\n  [当日买卖点] 今日无信号")


        # ---- 历史信号 ----
        if self.lookback_days > 0 and "date" in self.df.columns:
            cutoff = self.df["date"].iloc[-1] - pd.Timedelta(days=self.lookback_days)
            history = [p for p in result.buy_sell_points
                       if p.idx <= n - 1 and pd.to_datetime(p.date) >= cutoff]
            span_label = f"{self.lookback_days}日"
        else:
            history = [p for p in result.buy_sell_points if p.idx <= n - 1]
            span_days = (self.df["date"].iloc[-1] - self.df["date"].iloc[0]).days if n >= 2 and "date" in self.df.columns else 0
            span_label = f"{span_days}日"
        if history:
            name_tag = f"{result.name} " if result.name else ""
            lines.append(f"\n  [信号历史] {name_tag}({len(history)}个, {span_label}数据)")
            # 分组: 买点组 / 卖点组
            buy_hist = [p for p in history if p.bstype in (BuySellType.BUY_1, BuySellType.BUY_2, BuySellType.BUY_3)]
            sell_hist = [p for p in history if p.bstype in (BuySellType.SELL_1, BuySellType.SELL_2, BuySellType.SELL_3)]
            if buy_hist:
                lines.append(f"    --- 买点 ({len(buy_hist)}个) ---")
                for pt in sorted(buy_hist, key=lambda p: p.idx):
                    tag = "[H]" if pt.confidence == "高" else "[M]"
                    lines.append(f"    {tag} [{pt.date}] {pt.bstype.value} "
                                 f"价格={pt.price:.2f}")
            if sell_hist:
                lines.append(f"    --- 卖点 ({len(sell_hist)}个) ---")
                for pt in sorted(sell_hist, key=lambda p: p.idx):
                    tag = "[H]" if pt.confidence == "高" else "[M]"
                    lines.append(f"    {tag} [{pt.date}] {pt.bstype.value} "
                                 f"价格={pt.price:.2f}")

        # 综合判断
        lines.append(f"\n  [操作建议]")
        advice = result.trade_advice
        if advice:
            lines.append(f"    仓位: {advice.get('position_pct', '观望')}")
            sl = advice.get("stop_loss", 0)
            if sl and sl > 0:
                lines.append(f"    止损: {sl:.2f}")
            lines.append(f"    策略: {advice.get('strategy', '')}")
            lines.append(f"    偏向: {advice.get('bias', '')}")
        else:
            lines.append(f"    当前无明确操作建议, 观望")

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)

    def _detect_kiss_type(self) -> str:
        n = len(self.df)
        if n < 10:
            return "数据不足"
        close = self.df["close"].values
        ma5 = self.df["ma5"].values
        ma13 = self.df["ma13"].values
        ma34 = self.df["ma34"].values

        # 新股兼容: MA数据可能不完整
        if pd.isna(ma5[n - 1]) or pd.isna(ma13[n - 1]):
            return "均线数据不足 (新股)"

        recent = slice(max(0, n - 10), n)
        denom = np.nanmean(close[recent])
        if denom == 0 or pd.isna(denom):
            return "数据不足"
        spread = np.nanmax(np.abs(ma13[recent] - ma34[recent])) / denom
        if pd.isna(spread):
            spread = 0.0

        if spread < 0.03:
            return "湿吻 (均线缠绕, 中枢构建中)"
        elif spread < 0.06:
            if ma5[n - 1] > ma13[n - 1] and ma5[n - 2] <= ma13[n - 2]:
                return "唇吻 (MA5回踩MA13)"
            elif ma5[n - 1] < ma13[n - 1] and ma5[n - 2] >= ma13[n - 2]:
                return "唇吻 (MA5下穿MA13)"
            return "湿吻 (均线开始收敛)"
        else:
            if pd.notna(ma34[n - 1]) and ma5[n - 1] > ma13[n - 1] > ma34[n - 1]:
                return "飞吻 (多头排列, 均线发散)"
            elif pd.notna(ma34[n - 1]) and ma5[n - 1] < ma13[n - 1] < ma34[n - 1]:
                return "飞吻 (空头排列, 均线发散)"
            return "唇吻 (均线间距适中)"


# ============================================================
#  便捷函数
# ============================================================

def analyze_chanlun(df: pd.DataFrame) -> ChanLunResult:
    analyzer = ChanLunAnalyzer(df)
    return analyzer.analyze()


def print_chanlun_report(df: pd.DataFrame):
    analyzer = ChanLunAnalyzer(df)
    analyzer.analyze()
    print(analyzer.get_summary())


# ============================================================
#  独立测试
# ============================================================

if __name__ == "__main__":
    from data_fetcher import fetch_daily_kline

    print("=" * 60)
    print("  缠中说禅日线买卖点分析 - 独立测试")
    print("=" * 60)

    for code in ["000001", "600036"]:
        print(f"\n>>> 正在分析 {code} ...")
        try:
            df = fetch_daily_kline(code, start_date="20240101")
            if df is not None and len(df) >= 144:
                print_chanlun_report(df)
            else:
                print(f"  [警告] {code} 数据不足")
        except Exception as e:
            print(f"  [错误] {code}: {e}")

    print("\n测试完成!")
