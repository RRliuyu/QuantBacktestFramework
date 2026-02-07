# 整体运行逻辑: 提供与 GPU 指标同名的 CPU 版本实现，便于在 GPU 不可用时回退并输出警示日志
import logging  # 本行作用: 引入 logging 以便输出回退告警
from typing import Tuple  # 本行作用: 引入类型提示声明返回值结构

import numpy as np  # 本行作用: 引入 numpy 实现数值运算
import pandas as pd  # 本行作用: 引入 pandas 以实现 rolling 计算

try:  # numpy 版本兼容性
    from numpy.lib.stride_tricks import sliding_window_view
except Exception:  # pragma: no cover - 旧 numpy 无该特性
    sliding_window_view = None  # type: ignore


class CPUIndicatorEngine:
    """函数作用+运行流程: 构建 CPU 指标计算引擎，在 GPU 不可用时提供参考实现"""

    def __init__(self, logger: logging.Logger) -> None:
        """函数作用+运行流程: 初始化引擎并记录启用 CPU 回退的告警"""
        self.logger = logger  # 本行作用: 保存日志记录器
        self.logger.warning("GPU 不可用，改用 CPU 指标实现，性能将显著下降")  # 本行作用: 输出回退告警

    def _prepare_input(self, data) -> Tuple[np.ndarray, int, int]:
        """函数作用+运行流程: 将输入数据转换为二维 numpy 数组并返回形状信息"""
        arr = np.asarray(data, dtype=np.float64)  # 本行作用: 将输入转换为 float64 数组
        if arr.ndim == 1:  # 本行作用: 若仅一维则视为单支股票
            arr = arr.reshape(1, -1)  # 本行作用: 调整为二维数组
        series_count, time_length = arr.shape  # 本行作用: 获取维度
        return arr, series_count, time_length  # 本行作用: 返回数组与尺寸

    def compute_ema(self, prices, alpha: float) -> np.ndarray:
        """函数作用+运行流程: 使用 CPU 递推公式计算 EMA"""
        prices_np, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备输入
        ema = np.full_like(prices_np, np.nan)  # 本行作用: 预填充 NaN
        one_minus = 1.0 - alpha  # 本行作用: 计算 1-alpha
        for i in range(series_count):  # 本行作用: 遍历每支股票
            prev = prices_np[i, 0]  # 本行作用: 读取首个价格
            if np.isnan(prev):  # 本行作用: 检测缺口
                ema[i, 0] = np.nan  # 本行作用: 输出 NaN
            else:
                ema[i, 0] = prev  # 本行作用: 首值直接赋值
            for t in range(1, time_length):  # 本行作用: 遍历时间序列
                price = prices_np[i, t]  # 本行作用: 当前价格
                if np.isnan(price) or np.isnan(prev):  # 本行作用: 若存在缺口
                    ema[i, t] = np.nan  # 本行作用: 输出 NaN
                else:
                    prev = alpha * price + one_minus * prev  # 本行作用: 递推 EMA
                    ema[i, t] = prev  # 本行作用: 写入结果
        self.logger.warning("指标 EMA 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出回退日志
        return ema  # 本行作用: 返回计算结果

    def compute_sma(self, prices, window: int) -> np.ndarray:
        """函数作用+运行流程: 使用 CPU 计算 SMA"""
        prices_np, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备输入
        sma = np.full_like(prices_np, np.nan)  # 本行作用: 初始化 SMA 输出
        window = max(int(window), 1)  # 本行作用: 确保窗口为正整数
        for i in range(series_count):  # 本行作用: 遍历每支股票
            series = prices_np[i]  # 本行作用: 取出当前股票序列
            if time_length < window:  # 本行作用: 样本不足直接跳过
                continue
            if sliding_window_view is not None:  # 本行作用: 使用滑窗加速
                windows = sliding_window_view(series, window_shape=window)
                means = windows.mean(axis=1)
                if np.isnan(windows).any():
                    nan_mask = np.isnan(windows).any(axis=1)
                    means[nan_mask] = np.nan
                sma[i, window - 1 :] = means
            else:
                series_pd = pd.Series(series, dtype=float)
                sma[i, :] = series_pd.rolling(window=window, min_periods=window).mean().to_numpy()
        self.logger.warning("指标 SMA 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出回退日志
        return sma  # 本行作用: 返回 SMA

    def compute_wma(self, prices, window: int) -> np.ndarray:
        """函数作用+运行流程: 使用 CPU 计算 WMA"""
        prices_np, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备输入
        wma = np.full_like(prices_np, np.nan)  # 本行作用: 初始化 WMA 输出
        window = max(int(window), 1)  # 本行作用: 确保窗口为正整数
        weights = np.arange(1, window + 1, dtype=float)  # 本行作用: 生成线性权重
        weight_sum = float(weights.sum())  # 本行作用: 计算权重总和
        for i in range(series_count):  # 本行作用: 遍历每支股票
            series = prices_np[i]  # 本行作用: 取出当前股票序列
            if time_length < window:  # 本行作用: 样本不足直接跳过
                continue
            if sliding_window_view is not None:  # 本行作用: 使用滑窗加速
                windows = sliding_window_view(series, window_shape=window)
                values = windows @ weights / weight_sum  # 本行作用: 计算加权平均
                if np.isnan(windows).any():
                    nan_mask = np.isnan(windows).any(axis=1)
                    values[nan_mask] = np.nan
                wma[i, window - 1 :] = values
            else:
                for t in range(window - 1, time_length):  # 本行作用: 手动滑动窗口
                    window_vals = series[t - window + 1 : t + 1]
                    if np.isnan(window_vals).any():
                        continue
                    wma[i, t] = float(np.dot(window_vals, weights) / weight_sum)
        self.logger.warning("指标 WMA 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出回退日志
        return wma  # 本行作用: 返回 WMA

    def compute_rsi(self, prices, window: int) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上按 Wilder 方法计算 RSI"""
        prices_np, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备数据
        rsi = np.full_like(prices_np, np.nan)  # 本行作用: 初始化输出
        for i in range(series_count):  # 本行作用: 遍历股票
            avg_gain = 0.0  # 本行作用: 初始化平均上涨
            avg_loss = 0.0  # 本行作用: 初始化平均下跌
            for t in range(1, time_length):  # 本行作用: 遍历时间
                curr = prices_np[i, t]  # 本行作用: 当前价格
                prev = prices_np[i, t - 1]  # 本行作用: 前一价格
                if np.isnan(curr) or np.isnan(prev):  # 本行作用: 检测缺口
                    rsi[i, t] = np.nan  # 本行作用: 输出 NaN
                    continue  # 本行作用: 跳过当前点
                change = curr - prev  # 本行作用: 计算涨跌幅
                gain = max(change, 0.0)  # 本行作用: 提取上涨
                loss = max(-change, 0.0)  # 本行作用: 提取下跌
                if t < window:  # 本行作用: 累计初始窗口
                    avg_gain += gain  # 本行作用: 累积上涨
                    avg_loss += loss  # 本行作用: 累积下跌
                    if t == window - 1:  # 本行作用: 初始化 RSI
                        avg_gain /= window  # 本行作用: 求平均上涨
                        avg_loss /= window  # 本行作用: 求平均下跌
                        if avg_loss == 0.0:  # 本行作用: 特殊情况处理
                            rsi[i, t] = 100.0  # 本行作用: 输出 100
                        else:
                            rs = avg_gain / avg_loss  # 本行作用: 相对强弱
                            rsi[i, t] = 100.0 - 100.0 / (1.0 + rs)  # 本行作用: 写入 RSI
                    else:
                        rsi[i, t] = np.nan  # 本行作用: 窗口不足
                else:
                    avg_gain = (avg_gain * (window - 1) + gain) / window  # 本行作用: Wilder 平滑
                    avg_loss = (avg_loss * (window - 1) + loss) / window  # 本行作用: Wilder 平滑
                    if avg_loss == 0.0:  # 本行作用: 分母检查
                        rsi[i, t] = 100.0  # 本行作用: 输出 100
                    else:
                        rs = avg_gain / avg_loss  # 本行作用: 相对强弱
                        rsi[i, t] = 100.0 - 100.0 / (1.0 + rs)  # 本行作用: 写入 RSI
        self.logger.warning("指标 RSI 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出回退日志
        return rsi  # 本行作用: 返回 RSI

    def compute_roc(self, prices, window: int) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上计算 ROC"""
        prices_np, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备输入
        roc = np.full_like(prices_np, np.nan)  # 本行作用: 初始化输出
        window = max(int(window), 1)  # 本行作用: 窗口下限保护
        for i in range(series_count):  # 本行作用: 遍历股票
            series = prices_np[i]  # 本行作用: 获取价格序列
            for t in range(window, time_length):  # 本行作用: 从窗口结束处开始计算
                prev = series[t - window]  # 本行作用: 读取窗口起点
                curr = series[t]  # 本行作用: 当前价格
                if np.isnan(prev) or np.isnan(curr) or prev == 0:  # 本行作用: 缺口或除零保护
                    continue
                roc[i, t] = (curr / prev - 1.0) * 100.0  # 本行作用: 计算 ROC 百分比
        self.logger.warning("指标 ROC 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出回退日志
        return roc  # 本行作用: 返回 ROC

    def compute_kdj(
        self,
        high,
        low,
        close,
        window: int,
        k_smooth: int,
        d_smooth: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """函数作用+运行流程: 在 CPU 上按照 RSV 平滑法计算 KDJ"""
        high_np, series_count, time_length = self._prepare_input(high)  # 本行作用: 处理最高价
        low_np, _, _ = self._prepare_input(low)  # 本行作用: 处理最低价
        close_np, _, _ = self._prepare_input(close)  # 本行作用: 处理收盘价
        k_arr = np.full_like(high_np, np.nan)  # 本行作用: 初始化 K
        d_arr = np.full_like(high_np, np.nan)  # 本行作用: 初始化 D
        j_arr = np.full_like(high_np, np.nan)  # 本行作用: 初始化 J
        for i in range(series_count):  # 本行作用: 遍历股票
            prev_k = 50.0  # 本行作用: 初始 K 值
            prev_d = 50.0  # 本行作用: 初始 D 值
            for t in range(time_length):  # 本行作用: 遍历时间
                start_idx = max(0, t - window + 1)  # 本行作用: 计算窗口起点
                high_slice = high_np[i, start_idx : t + 1]  # 本行作用: 取出窗口内最高价数据
                low_slice = low_np[i, start_idx : t + 1]  # 本行作用: 取出窗口内最低价数据
                if t + 1 < window or np.isnan(close_np[i, t]) or np.isnan(high_slice).all() or np.isnan(low_slice).all():  # 本行作用: 样本不足或窗口全为空
                    k_arr[i, t] = np.nan  # 本行作用: 输出 NaN
                    d_arr[i, t] = np.nan  # 本行作用: 输出 NaN
                    j_arr[i, t] = np.nan  # 本行作用: 输出 NaN
                    continue  # 本行作用: 跳过
                window_high = np.nanmax(high_slice)  # 本行作用: 计算窗口最高价
                window_low = np.nanmin(low_slice)  # 本行作用: 计算窗口最低价
                if np.isnan(window_high) or np.isnan(window_low):  # 本行作用: 若仍存在缺失则跳过
                    k_arr[i, t] = np.nan  # 本行作用: 输出 NaN
                    d_arr[i, t] = np.nan  # 本行作用: 输出 NaN
                    j_arr[i, t] = np.nan  # 本行作用: 输出 NaN
                    continue  # 本行作用: 跳过
                denom = window_high - window_low  # 本行作用: 分母
                rsv = 0.0 if denom == 0 else (close_np[i, t] - window_low) * 100.0 / denom  # 本行作用: 计算 RSV
                prev_k = (prev_k * (k_smooth - 1) + rsv) / k_smooth  # 本行作用: 平滑 K
                prev_d = (prev_d * (d_smooth - 1) + prev_k) / d_smooth  # 本行作用: 平滑 D
                j_val = 3 * prev_k - 2 * prev_d  # 本行作用: 计算 J
                k_arr[i, t] = prev_k  # 本行作用: 写入 K
                d_arr[i, t] = prev_d  # 本行作用: 写入 D
                j_arr[i, t] = j_val  # 本行作用: 写入 J
        self.logger.warning("指标 KDJ 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return k_arr, d_arr, j_arr  # 本行作用: 返回 K/D/J

    def compute_stoch(
        self,
        high,
        low,
        close,
        window: int,
        k_smooth: int,
        d_smooth: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """函数作用+运行流程: 在 CPU 上计算 Stochastic(K/D)"""
        high_np, series_count, time_length = self._prepare_input(high)  # 本行作用: 处理最高价
        low_np, _, _ = self._prepare_input(low)  # 本行作用: 处理最低价
        close_np, _, _ = self._prepare_input(close)  # 本行作用: 处理收盘价
        k_arr = np.full_like(high_np, np.nan)  # 本行作用: 初始化 K
        d_arr = np.full_like(high_np, np.nan)  # 本行作用: 初始化 D
        window = max(int(window), 1)  # 本行作用: 窗口保护
        k_smooth = max(int(k_smooth), 1)  # 本行作用: K 平滑保护
        d_smooth = max(int(d_smooth), 1)  # 本行作用: D 平滑保护
        for i in range(series_count):  # 本行作用: 遍历股票
            prev_k = 50.0  # 本行作用: 初始 K 值
            prev_d = 50.0  # 本行作用: 初始 D 值
            for t in range(time_length):  # 本行作用: 遍历时间
                if t + 1 < window:
                    continue
                high_slice = high_np[i, t - window + 1 : t + 1]  # 本行作用: 取窗口最高价
                low_slice = low_np[i, t - window + 1 : t + 1]  # 本行作用: 取窗口最低价
                close_val = close_np[i, t]  # 本行作用: 读取收盘价
                if np.isnan(close_val) or np.isnan(high_slice).any() or np.isnan(low_slice).any():
                    continue
                highest = np.nanmax(high_slice)  # 本行作用: 计算最高价
                lowest = np.nanmin(low_slice)  # 本行作用: 计算最低价
                denom = highest - lowest  # 本行作用: 计算分母
                rsv = 0.0 if denom == 0 else (close_val - lowest) * 100.0 / denom  # 本行作用: 计算 RSV
                prev_k = (prev_k * (k_smooth - 1) + rsv) / k_smooth  # 本行作用: 平滑 K
                prev_d = (prev_d * (d_smooth - 1) + prev_k) / d_smooth  # 本行作用: 平滑 D
                k_arr[i, t] = prev_k  # 本行作用: 写入 K
                d_arr[i, t] = prev_d  # 本行作用: 写入 D
        self.logger.warning("指标 STOCH 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return k_arr, d_arr  # 本行作用: 返回 K/D

    def compute_atr(self, high, low, close, window: int) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上计算 ATR"""
        high_np, series_count, time_length = self._prepare_input(high)  # 本行作用: 准备最高价
        low_np, _, _ = self._prepare_input(low)  # 本行作用: 准备最低价
        close_np, _, _ = self._prepare_input(close)  # 本行作用: 准备收盘价
        atr = np.full_like(high_np, np.nan)  # 本行作用: 初始化输出
        for i in range(series_count):  # 本行作用: 遍历股票
            sum_tr = 0.0  # 本行作用: 累计 TR
            prev_atr = np.nan  # 本行作用: 保存上一次 ATR
            for t in range(time_length):  # 本行作用: 遍历时间
                h = high_np[i, t]  # 本行作用: 当前最高
                l = low_np[i, t]  # 本行作用: 当前最低
                c = close_np[i, t]  # 本行作用: 当前收盘
                if np.isnan(h) or np.isnan(l) or np.isnan(c):  # 本行作用: 缺口时输出 NaN
                    atr[i, t] = np.nan  # 本行作用: 写入 NaN
                    continue  # 本行作用: 跳过
                prev_close = close_np[i, t - 1] if t > 0 else c  # 本行作用: 获取前收
                range1 = h - l  # 本行作用: 当日高低差
                range2 = abs(h - prev_close)  # 本行作用: 高与前收差
                range3 = abs(l - prev_close)  # 本行作用: 低与前收差
                tr = max(range1, range2, range3)  # 本行作用: 计算 TR
                if t < window:  # 本行作用: 初始化阶段
                    sum_tr += tr  # 本行作用: 累积
                    if t == window - 1:  # 本行作用: 初始化完成
                        prev_atr = sum_tr / window  # 本行作用: 平均
                        atr[i, t] = prev_atr  # 本行作用: 写入 ATR
                else:
                    prev_atr = (prev_atr * (window - 1) + tr) / window  # 本行作用: Wilder 平滑
                    atr[i, t] = prev_atr  # 本行作用: 写入 ATR
        self.logger.warning("指标 ATR 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出警示
        return atr  # 本行作用: 返回 ATR

    def compute_adx(self, high, low, close, window: int) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上计算 ADX"""
        high_np, series_count, time_length = self._prepare_input(high)  # 本行作用: 准备最高价
        low_np, _, _ = self._prepare_input(low)  # 本行作用: 准备最低价
        close_np, _, _ = self._prepare_input(close)  # 本行作用: 准备收盘价
        adx = np.full_like(high_np, np.nan)  # 本行作用: 初始化 ADX
        window = max(int(window), 1)  # 本行作用: 窗口保护
        for i in range(series_count):  # 本行作用: 遍历股票
            plus_dm = np.full(time_length, np.nan)  # 本行作用: 正向动量
            minus_dm = np.full(time_length, np.nan)  # 本行作用: 负向动量
            tr = np.full(time_length, np.nan)  # 本行作用: True Range
            for t in range(1, time_length):  # 本行作用: 遍历时间
                h = high_np[i, t]  # 本行作用: 当前最高价
                l = low_np[i, t]  # 本行作用: 当前最低价
                c = close_np[i, t]  # 本行作用: 当前收盘价
                prev_h = high_np[i, t - 1]  # 本行作用: 前一最高价
                prev_l = low_np[i, t - 1]  # 本行作用: 前一最低价
                prev_c = close_np[i, t - 1]  # 本行作用: 前一收盘价
                if np.isnan(h) or np.isnan(l) or np.isnan(c) or np.isnan(prev_h) or np.isnan(prev_l) or np.isnan(prev_c):
                    continue
                up_move = h - prev_h  # 本行作用: 计算上行幅度
                down_move = prev_l - l  # 本行作用: 计算下行幅度
                plus_dm[t] = up_move if up_move > down_move and up_move > 0 else 0.0  # 本行作用: 正向动量
                minus_dm[t] = down_move if down_move > up_move and down_move > 0 else 0.0  # 本行作用: 负向动量
                range1 = h - l  # 本行作用: 当日振幅
                range2 = abs(h - prev_c)  # 本行作用: 与昨收差
                range3 = abs(l - prev_c)  # 本行作用: 与昨收差
                tr[t] = max(range1, range2, range3)  # 本行作用: True Range
            if time_length <= window:
                continue
            tr_smooth = np.full(time_length, np.nan)  # 本行作用: 平滑 TR
            plus_smooth = np.full(time_length, np.nan)  # 本行作用: 平滑 +DM
            minus_smooth = np.full(time_length, np.nan)  # 本行作用: 平滑 -DM
            init_slice = slice(1, window + 1)  # 本行作用: 初始窗口切片
            if np.isnan(tr[init_slice]).any() or np.isnan(plus_dm[init_slice]).any() or np.isnan(minus_dm[init_slice]).any():
                continue
            tr_smooth[window] = np.sum(tr[init_slice])  # 本行作用: 初始 TR 平滑值
            plus_smooth[window] = np.sum(plus_dm[init_slice])  # 本行作用: 初始 +DM 平滑值
            minus_smooth[window] = np.sum(minus_dm[init_slice])  # 本行作用: 初始 -DM 平滑值
            for t in range(window + 1, time_length):  # 本行作用: Wilder 平滑递推
                if np.isnan(tr[t]) or np.isnan(tr_smooth[t - 1]) or np.isnan(plus_smooth[t - 1]) or np.isnan(minus_smooth[t - 1]):
                    continue
                tr_smooth[t] = tr_smooth[t - 1] - (tr_smooth[t - 1] / window) + tr[t]  # 本行作用: 平滑 TR
                plus_smooth[t] = plus_smooth[t - 1] - (plus_smooth[t - 1] / window) + plus_dm[t]  # 本行作用: 平滑 +DM
                minus_smooth[t] = minus_smooth[t - 1] - (minus_smooth[t - 1] / window) + minus_dm[t]  # 本行作用: 平滑 -DM
            dx = np.full(time_length, np.nan)  # 本行作用: 计算 DX
            for t in range(window, time_length):
                tr_val = tr_smooth[t]
                if tr_val is None or np.isnan(tr_val) or tr_val == 0:
                    continue
                plus_di = 100.0 * plus_smooth[t] / tr_val  # 本行作用: 计算 +DI
                minus_di = 100.0 * minus_smooth[t] / tr_val  # 本行作用: 计算 -DI
                denom = plus_di + minus_di  # 本行作用: 计算分母
                if denom == 0 or np.isnan(denom):
                    continue
                dx[t] = 100.0 * abs(plus_di - minus_di) / denom  # 本行作用: 计算 DX
            adx_start = window * 2 - 1  # 本行作用: ADX 起点
            if adx_start >= time_length:
                continue
            init_dx = dx[window : window * 2]  # 本行作用: 初始 DX 窗口
            if np.isnan(init_dx).any():
                continue
            adx[i, adx_start] = np.mean(init_dx)  # 本行作用: 初始 ADX
            for t in range(adx_start + 1, time_length):  # 本行作用: 平滑 ADX
                if np.isnan(adx[i, t - 1]) or np.isnan(dx[t]):
                    continue
                adx[i, t] = (adx[i, t - 1] * (window - 1) + dx[t]) / window
        self.logger.warning("指标 ADX 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return adx  # 本行作用: 返回 ADX

    def compute_cci(self, high, low, close, window: int, constant: float) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上计算 CCI"""
        high_np, series_count, time_length = self._prepare_input(high)  # 本行作用: 准备最高价
        low_np, _, _ = self._prepare_input(low)  # 本行作用: 准备最低价
        close_np, _, _ = self._prepare_input(close)  # 本行作用: 准备收盘价
        cci = np.full_like(high_np, np.nan)  # 本行作用: 初始化 CCI 输出
        window = max(int(window), 1)  # 本行作用: 确保窗口为正整数
        constant = float(constant) if constant else 0.015  # 本行作用: 兜底常量
        for i in range(series_count):  # 本行作用: 遍历股票
            typ = (high_np[i] + low_np[i] + close_np[i]) / 3.0  # 本行作用: 计算典型价格
            if time_length < window:
                continue
            if sliding_window_view is not None:
                windows = sliding_window_view(typ, window_shape=window)
                means = windows.mean(axis=1)
                abs_dev = np.mean(np.abs(windows - means[:, None]), axis=1)
                denom = constant * abs_dev
                values = (typ[window - 1 :] - means) / denom
                values[denom == 0] = np.nan
                if np.isnan(windows).any():
                    nan_mask = np.isnan(windows).any(axis=1)
                    values[nan_mask] = np.nan
                cci[i, window - 1 :] = values
            else:
                typ_series = pd.Series(typ, dtype=float)
                typ_ma = typ_series.rolling(window=window, min_periods=window).mean()
                avedev = typ_series.rolling(window=window, min_periods=window).apply(self._mean_abs_dev, raw=True)
                denom = constant * avedev
                cci_series = (typ_series - typ_ma) / denom
                cci_series = cci_series.replace([np.inf, -np.inf], np.nan)
                cci[i, :] = cci_series.to_numpy()
        self.logger.warning("指标 CCI 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出回退日志
        return cci  # 本行作用: 返回 CCI

    def compute_boll(self, close, window: int, band_width: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """函数作用+运行流程: 在 CPU 上计算布林带"""
        close_np, series_count, time_length = self._prepare_input(close)  # 本行作用: 处理收盘价
        mid = np.full_like(close_np, np.nan)  # 本行作用: 初始化中轨
        upper = np.full_like(close_np, np.nan)  # 本行作用: 初始化上轨
        lower = np.full_like(close_np, np.nan)  # 本行作用: 初始化下轨
        for i in range(series_count):  # 本行作用: 遍历股票
            for t in range(time_length):  # 本行作用: 遍历时间
                if t + 1 < window or np.isnan(close_np[i, t]):  # 本行作用: 样本不足或缺口
                    continue  # 本行作用: 保持 NaN
                window_slice = close_np[i, t - window + 1 : t + 1]  # 本行作用: 截取窗口
                if np.isnan(window_slice).any():  # 本行作用: 检测缺口
                    continue  # 本行作用: 保持 NaN
                mean = window_slice.mean()  # 本行作用: 计算均值
                std_val = window_slice.std(ddof=0)  # 本行作用: 计算标准差
                mid[i, t] = mean  # 本行作用: 写入中轨
                upper[i, t] = mean + band_width * std_val  # 本行作用: 写入上轨
                lower[i, t] = mean - band_width * std_val  # 本行作用: 写入下轨
        self.logger.warning("指标 BOLL 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return mid, upper, lower  # 本行作用: 返回布林带

    def compute_macd(
        self,
        prices,
        alpha_fast: float,
        alpha_slow: float,
        alpha_signal: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """函数作用+运行流程: 在 CPU 上计算 MACD 指标"""
        prices_np, _, _ = self._prepare_input(prices)  # 本行作用: 准备价格
        ema_fast = self.compute_ema(prices_np, alpha_fast)  # 本行作用: 快速 EMA
        ema_slow = self.compute_ema(prices_np, alpha_slow)  # 本行作用: 慢速 EMA
        diff = ema_fast - ema_slow  # 本行作用: 计算 DIF
        signal = self.compute_ema(diff, alpha_signal)  # 本行作用: 计算信号线
        hist = diff - signal  # 本行作用: 计算柱状图
        self.logger.warning("指标 MACD 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return diff, signal, hist  # 本行作用: 返回 MACD 结果

    def compute_obv(self, close, volume) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上计算 OBV"""
        close_np, series_count, time_length = self._prepare_input(close)  # 本行作用: 准备收盘价
        volume_np, _, _ = self._prepare_input(volume)  # 本行作用: 准备成交量
        obv = np.full_like(close_np, np.nan)  # 本行作用: 初始化 OBV 输出
        for i in range(series_count):  # 本行作用: 遍历股票
            obv_val = 0.0  # 本行作用: 初始化 OBV
            first_close = close_np[i, 0]  # 本行作用: 首个收盘价
            obv[i, 0] = 0.0 if not np.isnan(first_close) else np.nan  # 本行作用: 设置首日 OBV
            for t in range(1, time_length):  # 本行作用: 遍历时间
                curr = close_np[i, t]  # 本行作用: 当前收盘价
                prev = close_np[i, t - 1]  # 本行作用: 前一收盘价
                vol = volume_np[i, t]  # 本行作用: 当前成交量
                if np.isnan(curr) or np.isnan(prev) or np.isnan(vol):  # 本行作用: 缺口处理
                    obv[i, t] = np.nan
                    continue
                vol = max(float(vol), 0.0)  # 本行作用: 负成交量保护
                if curr > prev:
                    obv_val += vol  # 本行作用: 上涨累加
                elif curr < prev:
                    obv_val -= vol  # 本行作用: 下跌减少
                obv[i, t] = obv_val  # 本行作用: 写入 OBV
        self.logger.warning("指标 OBV 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return obv  # 本行作用: 返回 OBV

    def compute_mfi(self, high, low, close, volume, window: int) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上计算 MFI"""
        high_np, series_count, time_length = self._prepare_input(high)  # 本行作用: 准备最高价
        low_np, _, _ = self._prepare_input(low)  # 本行作用: 准备最低价
        close_np, _, _ = self._prepare_input(close)  # 本行作用: 准备收盘价
        volume_np, _, _ = self._prepare_input(volume)  # 本行作用: 准备成交量
        mfi = np.full_like(high_np, np.nan)  # 本行作用: 初始化 MFI
        window = max(int(window), 1)  # 本行作用: 窗口保护
        for i in range(series_count):  # 本行作用: 遍历股票
            typ = (high_np[i] + low_np[i] + close_np[i]) / 3.0  # 本行作用: 计算典型价格
            raw_flow = typ * volume_np[i]  # 本行作用: 计算资金流
            pos_flow = np.full(time_length, np.nan)  # 本行作用: 初始化正向资金流
            neg_flow = np.full(time_length, np.nan)  # 本行作用: 初始化负向资金流
            for t in range(1, time_length):  # 本行作用: 遍历时间
                if np.isnan(typ[t]) or np.isnan(typ[t - 1]) or np.isnan(volume_np[i, t]) or volume_np[i, t] <= 0:
                    continue
                if typ[t] > typ[t - 1]:
                    pos_flow[t] = raw_flow[t]  # 本行作用: 记录正向流
                    neg_flow[t] = 0.0  # 本行作用: 负向为 0
                elif typ[t] < typ[t - 1]:
                    pos_flow[t] = 0.0  # 本行作用: 正向为 0
                    neg_flow[t] = raw_flow[t]  # 本行作用: 记录负向流
                else:
                    pos_flow[t] = 0.0  # 本行作用: 无变化
                    neg_flow[t] = 0.0  # 本行作用: 无变化
            for t in range(window, time_length):  # 本行作用: 滚动窗口计算
                window_pos = pos_flow[t - window + 1 : t + 1]  # 本行作用: 取正向窗口
                window_neg = neg_flow[t - window + 1 : t + 1]  # 本行作用: 取负向窗口
                if np.isnan(window_pos).any() or np.isnan(window_neg).any():
                    continue
                sum_pos = np.sum(window_pos)  # 本行作用: 正向累计
                sum_neg = np.sum(window_neg)  # 本行作用: 负向累计
                if sum_neg == 0 and sum_pos == 0:
                    continue
                if sum_neg == 0:
                    mfi[i, t] = 100.0  # 本行作用: 无负向流
                else:
                    ratio = sum_pos / sum_neg  # 本行作用: 资金流比率
                    mfi[i, t] = 100.0 - 100.0 / (1.0 + ratio)  # 本行作用: 计算 MFI
        self.logger.warning("指标 MFI 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return mfi  # 本行作用: 返回 MFI

    def compute_vwap(self, volume, amount) -> np.ndarray:
        """函数作用+运行流程: 在 CPU 上计算 VWAP（日频）"""
        volume_np, series_count, time_length = self._prepare_input(volume)  # 本行作用: 准备成交量
        amount_np, _, _ = self._prepare_input(amount)  # 本行作用: 准备成交额
        vwap = np.full_like(volume_np, np.nan)  # 本行作用: 初始化 VWAP
        for i in range(series_count):  # 本行作用: 遍历股票
            for t in range(time_length):  # 本行作用: 遍历时间
                vol = volume_np[i, t]  # 本行作用: 当前成交量
                amt = amount_np[i, t]  # 本行作用: 当前成交额
                if np.isnan(vol) or np.isnan(amt) or vol <= 0:  # 本行作用: 缺口或除零保护
                    continue
                vwap[i, t] = amt / vol  # 本行作用: 计算 VWAP
        self.logger.warning("指标 VWAP 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出告警
        return vwap  # 本行作用: 返回 VWAP

    def compute_rvol(self, volume, window: int) -> np.ndarray:
        """函数作用+运行流程: 基于 rolling mean 计算相对成交量 RVOL 指标"""
        volume_np, series_count, _ = self._prepare_input(volume)  # 本行作用: 准备成交量矩阵
        rvol = np.full_like(volume_np, np.nan)  # 本行作用: 初始化输出为 NaN
        eps = 1e-12  # 本行作用: 防止除零
        for idx in range(series_count):  # 本行作用: 遍历每只股票
            series = pd.Series(volume_np[idx], dtype=float)  # 本行作用: 将当前股票数据包装为 Series
            rolling_mean = series.rolling(window=window, min_periods=window).mean().shift(1)  # 本行作用: 计算前 shift 的平均成交量
            denom = rolling_mean.to_numpy(dtype=float, copy=False)  # 本行作用: 获取分母数组
            values = series.to_numpy(dtype=float, copy=False)  # 本行作用: 获取原始成交量数组
            valid_mask = ~np.isnan(denom)  # 本行作用: 仅在分母有效时计算
            rvol[idx, valid_mask] = values[valid_mask] / (denom[valid_mask] + eps)  # 本行作用: 计算 RVOL
        self.logger.warning("指标 RVOL 使用 CPU 计算，原因: GPU Kernels 不可用")  # 本行作用: 输出 CPU Fallback 日志
        return rvol  # 本行作用: 返回 RVOL 结果

    @staticmethod
    def _mean_abs_dev(arr: np.ndarray) -> float:
        if arr.size == 0:
            return np.nan
        mean_val = float(np.mean(arr))
        return float(np.mean(np.abs(arr - mean_val)))
