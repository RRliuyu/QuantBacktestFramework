# 整体运行逻辑: 基于 CUDA 内核完成多种技术指标的单次扫描计算，返回 CuPy 数组并记录 GPU 运行日志
import logging  # 本行作用: 引入 logging 以便输出指标运行日志
from typing import Any, Dict, Optional, Tuple  # 本行作用: 引入类型提示帮助阅读函数接口

import numpy as np  # 本行作用: 引入 numpy 用于 CPU 回退计算

try:  # 本行作用: 尝试导入 CuPy 以在 GPU 上执行计算
    import cupy as cp  # 本行作用: 引入 CuPy 并简写为 cp
    CUPY_AVAILABLE = True  # 本行作用: 标记 CuPy 导入成功
    CUPY_INIT_ERROR = ""  # 本行作用: 初始化导入错误信息为空字符串
except Exception as exc:  # 本行作用: 捕获导入失败异常
    cp = None  # type: ignore  # 本行作用: 将 cp 设为 None 防止后续访问报错
    CUPY_AVAILABLE = False  # 本行作用: 标记 CuPy 不可用
    CUPY_INIT_ERROR = str(exc)  # 本行作用: 记录失败原因用于日志

# 本行作用: 定义每种指标对应的 CUDA RawKernel 模板字符串，使用 {float_type} 占位以兼容 FP32/64
EMA_KERNEL_TEMPLATE = r"""
extern "C" __global__
void ema_kernel(const {float_type}* __restrict__ prices,
                {float_type}* __restrict__ ema,
                const int time_length,
                const int series_count,
                const {float_type} alpha,
                const {float_type} one_minus_alpha){
    int series = blockIdx.x; // 本行作用: 每个 block 处理一支股票
    if(series >= series_count) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算该股票在一维数组中的偏移
    {float_type} prev = prices[base]; // 本行作用: 初始化 EMA 起点
    if(isnan(prev)){ // 本行作用: 若首个数据缺失则输出 NaN
        ema[base] = ({float_type})nan(""); // 本行作用: 写入 NaN 表示无法计算
    }else{
        ema[base] = prev; // 本行作用: 首个有效值直接作为 EMA
    }
    for(int t = 1; t < time_length; ++t){ // 本行作用: 单次扫描遍历时间轴
        {float_type} price = prices[base + t]; // 本行作用: 读取当前价格
        if(isnan(price) || isnan(prev)){ // 本行作用: 检测缺口并在输出中保留 NaN
            ema[base + t] = ({float_type})nan(""); // 本行作用: 写入 NaN 表示该点不可用
        }else{
            prev = alpha * price + one_minus_alpha * prev; // 本行作用: 根据递推公式计算 EMA
            ema[base + t] = prev; // 本行作用: 写回 EMA 结果
        }
    }
}
"""

RSI_KERNEL_TEMPLATE = r"""
extern "C" __global__
void rsi_kernel(const {float_type}* __restrict__ prices,
                {float_type}* __restrict__ rsi,
                const int time_length,
                const int series_count,
                const int window){
    int series = blockIdx.x; // 本行作用: 每个 block 负责一支股票
    if(series >= series_count) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算一维偏移
    {float_type} avg_gain = 0.0; // 本行作用: 初始化平均上涨
    {float_type} avg_loss = 0.0; // 本行作用: 初始化平均下跌
    rsi[base] = ({float_type})nan(""); // 本行作用: 第一个点无法计算 RSI
    for(int t = 1; t < time_length; ++t){ // 本行作用: 单次遍历时间序列
        {float_type} curr = prices[base + t]; // 本行作用: 当前价格
        {float_type} prev = prices[base + t - 1]; // 本行作用: 上一价格
        if(isnan(curr) || isnan(prev)){ // 本行作用: 若任一值缺失则写入 NaN
            rsi[base + t] = ({float_type})nan(""); // 本行作用: 标记缺口
            continue; // 本行作用: 跳过计算
        }
        {float_type} change = curr - prev; // 本行作用: 计算价格变化
        {float_type} gain = change > 0 ? change : 0.0; // 本行作用: 提取上涨部分
        {float_type} loss = change < 0 ? -change : 0.0; // 本行作用: 提取下跌部分
        if(t < window){ // 本行作用: 在窗口长度前累积均值
            avg_gain += gain; // 本行作用: 累计上涨
            avg_loss += loss; // 本行作用: 累计下跌
            rsi[base + t] = ({float_type})nan(""); // 本行作用: 窗口不足时输出 NaN
            if(t == window - 1){ // 本行作用: 初始化窗口结束
                avg_gain /= window; // 本行作用: 平均上涨
                avg_loss /= window; // 本行作用: 平均下跌
                if(avg_loss == 0.0){ // 本行作用: 避免除零
                    rsi[base + t] = ({float_type})100.0; // 本行作用: 完全上涨时 RSI=100
                }else{
                    {float_type} rs = avg_gain / avg_loss; // 本行作用: 计算相对强弱
                    rsi[base + t] = 100.0 - (100.0 / (1.0 + rs)); // 本行作用: 写入 RSI
                }
            }
        }else{
            avg_gain = (avg_gain * (window - 1) + gain) / window; // 本行作用: Wilder 平滑上涨
            avg_loss = (avg_loss * (window - 1) + loss) / window; // 本行作用: Wilder 平滑下跌
            if(avg_loss == 0.0){ // 本行作用: 检查下跌为零
            rsi[base + t] = ({float_type})100.0; // 本行作用: 无下跌时 RSI=100
            }else{
                {float_type} rs = avg_gain / avg_loss; // 本行作用: 计算 RS
                rsi[base + t] = 100.0 - (100.0 / (1.0 + rs)); // 本行作用: 写入 RSI
            }
        }
    }
}
"""

KDJ_KERNEL_TEMPLATE = r"""
extern "C" __global__
void kdj_kernel(const {float_type}* __restrict__ high,
                const {float_type}* __restrict__ low,
                const {float_type}* __restrict__ close,
                {float_type}* __restrict__ k_out,
                {float_type}* __restrict__ d_out,
                {float_type}* __restrict__ j_out,
                const int time_length,
                const int series_count,
                const int window,
                const int k_smooth,
                const int d_smooth){
    int series = blockIdx.x; // 本行作用: 每个 block 处理一支股票
    if(series >= series_count) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算一维偏移
    {float_type} prev_k = 50.0; // 本行作用: 初始 K 值设为 50
    {float_type} prev_d = 50.0; // 本行作用: 初始 D 值设为 50
    for(int t = 0; t < time_length; ++t){ // 本行作用: 遍历时间序列
        {float_type} h = high[base + t]; // 本行作用: 读取当日最高价
        {float_type} l = low[base + t]; // 本行作用: 读取当日最低价
        {float_type} c = close[base + t]; // 本行作用: 读取当日收盘价
        if(isnan(h) || isnan(l) || isnan(c)){ // 本行作用: 检测缺口
            k_out[base + t] = ({float_type})nan(""); // 本行作用: 输出 NaN
            d_out[base + t] = ({float_type})nan(""); // 本行作用: 输出 NaN
            j_out[base + t] = ({float_type})nan(""); // 本行作用: 输出 NaN
            continue; // 本行作用: 跳过后续计算
        }
        {float_type} highest = h; // 本行作用: 初始化最高价
        {float_type} lowest = l; // 本行作用: 初始化最低价
        int count = 0; // 本行作用: 统计有效样本数量
        for(int k = 0; k < window; ++k){ // 本行作用: 在窗口内寻找最高最低
            int idx = t - k; // 本行作用: 计算窗口内索引
            if(idx < 0) break; // 本行作用: 边界检查
            {float_type} h_val = high[base + idx]; // 本行作用: 读取历史最高价
            {float_type} l_val = low[base + idx]; // 本行作用: 读取历史最低价
            if(isnan(h_val) || isnan(l_val)){ // 本行作用: 若历史数据缺失
                continue; // 本行作用: 不纳入统计
            }
            if(h_val > highest) highest = h_val; // 本行作用: 更新最高价
            if(l_val < lowest) lowest = l_val; // 本行作用: 更新最低价
            count += 1; // 本行作用: 样本数 +1
        }
        if(count < window){ // 本行作用: 样本不足时返回 NaN
            k_out[base + t] = ({float_type})nan(""); // 本行作用: 输出 NaN
            d_out[base + t] = ({float_type})nan(""); // 本行作用: 输出 NaN
            j_out[base + t] = ({float_type})nan(""); // 本行作用: 输出 NaN
            continue; // 本行作用: 继续下一时间点
        }
        {float_type} denominator = highest - lowest; // 本行作用: 计算分母
        {float_type} rsv = 0.0; // 本行作用: 初始化 RSV
        if(denominator != 0.0){ // 本行作用: 避免除零
            rsv = (c - lowest) * 100.0 / denominator; // 本行作用: 计算 RSV
        }
        prev_k = (prev_k * (k_smooth - 1) + rsv) / k_smooth; // 本行作用: 计算平滑 K
        prev_d = (prev_d * (d_smooth - 1) + prev_k) / d_smooth; // 本行作用: 计算平滑 D
        {float_type} j = 3.0 * prev_k - 2.0 * prev_d; // 本行作用: 计算 J
        k_out[base + t] = prev_k; // 本行作用: 写入 K
        d_out[base + t] = prev_d; // 本行作用: 写入 D
        j_out[base + t] = j; // 本行作用: 写入 J
    }
}
"""

ATR_KERNEL_TEMPLATE = r"""
extern "C" __global__
void atr_kernel(const {float_type}* __restrict__ high,
                const {float_type}* __restrict__ low,
                const {float_type}* __restrict__ close,
                {float_type}* __restrict__ atr,
                const int time_length,
                const int series_count,
                const int window){
    int series = blockIdx.x; // 本行作用: 每个 block 处理一支股票
    if(series >= series_count) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算偏移
    {float_type} sum_tr = 0.0; // 本行作用: 记录窗口内 true range 累计
    {float_type} prev_atr = 0.0; // 本行作用: 保存上一次 ATR
    for(int t = 0; t < time_length; ++t){ // 本行作用: 遍历时间序列
        {float_type} h = high[base + t]; // 本行作用: 读取最高价
        {float_type} l = low[base + t]; // 本行作用: 读取最低价
        {float_type} c = close[base + t]; // 本行作用: 读取收盘价
        if(isnan(h) || isnan(l) || isnan(c)){ // 本行作用: 检测缺口
            atr[base + t] = ({float_type})nan(""); // 本行作用: 输出 NaN
            continue; // 本行作用: 跳过计算
        }
        {float_type} prev_close = (t == 0) ? c : close[base + t - 1]; // 本行作用: 获取前收
        {float_type} range1 = h - l; // 本行作用: 当日高低差
        {float_type} range2 = fabs(h - prev_close); // 本行作用: 高与前收差
        {float_type} range3 = fabs(l - prev_close); // 本行作用: 低与前收差
        {float_type} tr = fmax(range1, fmax(range2, range3)); // 本行作用: 选取最大范围
        if(t < window){ // 本行作用: 前 window 天累积求和
            sum_tr += tr; // 本行作用: 累加 TR
            atr[base + t] = ({float_type})nan(""); // 本行作用: 样本不足时输出 NaN
            if(t == window - 1){ // 本行作用: 初始化 ATR
                prev_atr = sum_tr / window; // 本行作用: 将平均 TR 作为初始 ATR
                atr[base + t] = prev_atr; // 本行作用: 写入初始 ATR
            }
        }else{
            prev_atr = (prev_atr * (window - 1) + tr) / window; // 本行作用: 采用 Wilder 平滑
            atr[base + t] = prev_atr; // 本行作用: 写入 ATR
        }
    }
}
"""

BOLL_KERNEL_TEMPLATE = r"""
extern "C" __global__
void boll_kernel(const {float_type}* __restrict__ close,
                 {float_type}* __restrict__ mid,
                 {float_type}* __restrict__ upper,
                 {float_type}* __restrict__ lower,
                 const int time_length,
                 const int series_count,
                 const int window,
                 const {float_type} band_width){
    int series = blockIdx.x; // 本行作用: 每个 block 处理一支股票
    if(series >= series_count) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算偏移
    {float_type} sum = 0.0; // 本行作用: 初始化窗口求和
    {float_type} sum_sq = 0.0; // 本行作用: 初始化窗口平方和
    for(int t = 0; t < time_length; ++t){ // 本行作用: 遍历时间序列
        {float_type} price = close[base + t]; // 本行作用: 读取当前收盘价
        if(isnan(price)){ // 本行作用: 遇到缺口直接写 NaN
            mid[base + t] = ({float_type})nan(""); // 本行作用: 中轨 NaN
            upper[base + t] = ({float_type})nan(""); // 本行作用: 上轨 NaN
            lower[base + t] = ({float_type})nan(""); // 本行作用: 下轨 NaN
            continue; // 本行作用: 跳过本次
        }
        sum += price; // 本行作用: 将当前价格加入窗口累积
        sum_sq += price * price; // 本行作用: 同时累加平方
        if(t >= window){ // 本行作用: 窗口滑出左边界时减去旧值
            {float_type} old_price = close[base + t - window]; // 本行作用: 获取窗口外价格
            if(!isnan(old_price)){ // 本行作用: 若旧值有效则从累积中减去
                sum -= old_price; // 本行作用: 更新总和
                sum_sq -= old_price * old_price; // 本行作用: 更新平方和
            }
        }
        if(t + 1 < window){ // 本行作用: 窗口长度不足则写 NaN
            mid[base + t] = ({float_type})nan(""); // 本行作用: 中轨 NaN
            upper[base + t] = ({float_type})nan(""); // 本行作用: 上轨 NaN
            lower[base + t] = ({float_type})nan(""); // 本行作用: 下轨 NaN
            continue; // 本行作用: 跳过输出
        }
        {float_type} count = window; // 本行作用: 样本数量
        {float_type} mean = sum / count; // 本行作用: 计算均值
        {float_type} variance = (sum_sq / count) - mean * mean; // 本行作用: 计算方差
        if(variance < 0.0) variance = 0.0; // 本行作用: 数值稳定性处理
        {float_type} std_val = sqrt(variance); // 本行作用: 计算标准差
        mid[base + t] = mean; // 本行作用: 写入中轨
        upper[base + t] = mean + band_width * std_val; // 本行作用: 上轨
        lower[base + t] = mean - band_width * std_val; // 本行作用: 下轨
    }
}
"""

MACD_KERNEL_TEMPLATE = r"""
extern "C" __global__
void macd_hist_kernel(const {float_type}* __restrict__ diff,
                      const {float_type}* __restrict__ signal,
                      {float_type}* __restrict__ hist,
                      const int total_elements){
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // 本行作用: 计算线性索引
    if(idx >= total_elements) return; // 本行作用: 越界保护
    hist[idx] = diff[idx] - signal[idx]; // 本行作用: 计算柱状图
}
"""


class GPUIndicatorEngine:
    """函数作用+运行流程: 管理所有 GPU 指标的内核编译、调用与日志记录"""

    def __init__(self, use_fp64: bool, logger: logging.Logger) -> None:
        """函数作用+运行流程: 初始化引擎，准备 dtype、编译内核并校验可用性"""
        self.logger = logger  # 本行作用: 保存日志记录器以供后续使用
        self.use_fp64 = use_fp64  # 本行作用: 保存是否使用双精度的标记
        self.available = CUPY_AVAILABLE  # 本行作用: 标记 CuPy 是否可用
        self.dtype = cp.dtype(cp.float64 if use_fp64 else cp.float32) if CUPY_AVAILABLE else None  # 本行作用: 选择目标 dtype
        self.float_type = "double" if use_fp64 else "float"  # 本行作用: 为内核代码准备的类型名称
        self.raw_kernels: Dict[str, cp.RawKernel] = {}  # 本行作用: 存储已编译的 RawKernel
        if not self.available:  # 本行作用: 当 CuPy 不可用时输出警告
            self.logger.warning("GPU 指标不可用，将回退 CPU，原因: %s", CUPY_INIT_ERROR)  # 本行作用: 记录失败原因
            return  # 本行作用: 结束初始化
        self._compile_all_kernels()  # 本行作用: 编译所有指标相关内核

    def _compile_all_kernels(self) -> None:
        """函数作用+运行流程: 统一编译各项 RawKernel 并缓存"""
        self.raw_kernels["ema"] = cp.RawKernel(EMA_KERNEL_TEMPLATE.replace("{float_type}", self.float_type), "ema_kernel")  # 本行作用: 编译 EMA 内核
        self.raw_kernels["rsi"] = cp.RawKernel(RSI_KERNEL_TEMPLATE.replace("{float_type}", self.float_type), "rsi_kernel")  # 本行作用: 编译 RSI 内核
        self.raw_kernels["kdj"] = cp.RawKernel(KDJ_KERNEL_TEMPLATE.replace("{float_type}", self.float_type), "kdj_kernel")  # 本行作用: 编译 KDJ 内核
        self.raw_kernels["atr"] = cp.RawKernel(ATR_KERNEL_TEMPLATE.replace("{float_type}", self.float_type), "atr_kernel")  # 本行作用: 编译 ATR 内核
        self.raw_kernels["boll"] = cp.RawKernel(BOLL_KERNEL_TEMPLATE.replace("{float_type}", self.float_type), "boll_kernel")  # 本行作用: 编译 BOLL 内核
        self.raw_kernels["macd"] = cp.RawKernel(MACD_KERNEL_TEMPLATE.replace("{float_type}", self.float_type), "macd_hist_kernel")  # 本行作用: 编译 MACD 辅助内核
        self.logger.info("GPU 指标内核编译完成，使用 dtype=%s", self.float_type)  # 本行作用: 记录编译成功日志

    def _ensure_ready(self) -> None:
        """函数作用+运行流程: 校验 GPU 引擎是否可用，不可用时抛出异常给上层回退"""
        if not self.available:  # 本行作用: 判断 CuPy 是否可用
            raise RuntimeError(f"GPU 指标不可用，原因: {CUPY_INIT_ERROR}")  # 本行作用: 抛出异常提示调用方

    def _prepare_input(self, data) -> Tuple[Any, int, int]:
        """函数作用+运行流程: 将输入数据转换为 CuPy 数组并返回形状信息"""
        arr = cp.asarray(data, dtype=self.dtype)  # 本行作用: 将输入转换为指定 dtype 的 CuPy 数组
        if arr.ndim == 1:  # 本行作用: 若为一维则视作单支股票
            arr = arr.reshape(1, -1)  # 本行作用: 调整为 (1, time) 形状
        series_count, time_length = arr.shape  # 本行作用: 读取行列信息
        return arr, series_count, time_length  # 本行作用: 返回数组与形状

    def _launch_single_series_kernel(
        self,
        kernel_name: str,
        args: Tuple,
        series_count: int,
        time_length: int,
        indicator_name: str,
    ) -> float:
        """函数作用+运行流程: 调用每个 block 处理一支股票的内核并记录耗时"""
        kernel = self.raw_kernels[kernel_name]  # 本行作用: 读取对应内核
        start = cp.cuda.Event()  # 本行作用: 创建起始事件
        end = cp.cuda.Event()  # 本行作用: 创建结束事件
        start.record()  # 本行作用: 记录开始时间
        kernel((series_count,), (1,), args)  # 本行作用: 启动内核
        end.record()  # 本行作用: 记录结束时间
        end.synchronize()  # 本行作用: 等待计算完成
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)  # 本行作用: 计算耗时（毫秒）
        total_elements = series_count * time_length  # 本行作用: 计算处理元素数量
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0  # 本行作用: 计算吞吐
        self.logger.info(
            "GPU 指标=%s 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            indicator_name,
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )  # 本行作用: 输出日志
        return elapsed_ms  # 本行作用: 返回耗时用于上层需要时复用

    def compute_ema(self, prices, alpha: float) -> Any:
        """函数作用+运行流程: 使用单次扫描内核计算 EMA 并返回 CuPy 数组"""
        self._ensure_ready()  # 本行作用: 校验 GPU 可用
        prices_gpu, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备输入
        ema_gpu = cp.empty_like(prices_gpu)  # 本行作用: 为输出分配显存
        alpha_val = self.dtype.type(alpha)  # 本行作用: 将平滑因子转换为目标 dtype
        one_minus_alpha = self.dtype.type(1.0 - alpha)  # 本行作用: 计算 1-alpha
        args = (
            prices_gpu,
            ema_gpu,
            int(time_length),
            int(series_count),
            alpha_val,
            one_minus_alpha,
        )  # 本行作用: 构造内核参数元组
        self._launch_single_series_kernel("ema", args, series_count, time_length, "EMA")  # 本行作用: 启动内核并记录日志
        return ema_gpu  # 本行作用: 返回 EMA 结果

    def compute_sma(self, prices, window: int) -> Any:
        """函数作用+运行流程: 使用 GPU 计算 SMA 指标"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("SMA window 必须为正整数")
        prices_gpu, series_count, time_length = self._prepare_input(prices)
        sma_gpu = cp.full_like(prices_gpu, cp.nan)
        if time_length < window:
            return sma_gpu
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        values = cp.where(cp.isnan(prices_gpu), self.dtype.type(0.0), prices_gpu)
        cumsum_vals = cp.cumsum(values, axis=1)
        pad_vals = cp.concatenate([cp.zeros((series_count, 1), dtype=self.dtype), cumsum_vals], axis=1)
        window_sum = pad_vals[:, window:] - pad_vals[:, :-window]
        valid_flags = cp.where(cp.isnan(prices_gpu), self.dtype.type(0.0), self.dtype.type(1.0))
        cumsum_valid = cp.cumsum(valid_flags, axis=1)
        pad_valid = cp.concatenate([cp.zeros((series_count, 1), dtype=self.dtype), cumsum_valid], axis=1)
        window_valid = pad_valid[:, window:] - pad_valid[:, :-window]
        mean_values = cp.where(window_valid == self.dtype.type(window), window_sum / self.dtype.type(window), cp.nan)
        sma_gpu[:, window - 1 :] = mean_values
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=SMA 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return sma_gpu

    def compute_wma(self, prices, window: int) -> Any:
        """函数作用+运行流程: 使用 GPU 计算 WMA 指标"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("WMA window 必须为正整数")
        prices_gpu, series_count, time_length = self._prepare_input(prices)
        wma_gpu = cp.full_like(prices_gpu, cp.nan)
        if time_length < window:
            return wma_gpu
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        try:
            windows = cp.lib.stride_tricks.sliding_window_view(prices_gpu, window_shape=window, axis=1)
            weights = cp.arange(1, window + 1, dtype=self.dtype)
            weight_sum = cp.sum(weights)
            values = cp.sum(windows * weights, axis=2) / weight_sum
            nan_mask = cp.isnan(windows).any(axis=2)
            values = cp.where(nan_mask, cp.nan, values)
            wma_gpu[:, window - 1 :] = values
        except Exception as exc:
            self.logger.warning("GPU WMA 计算退回 CPU: %s", exc)
            cpu_result = self._compute_wma_cpu(cp.asnumpy(prices_gpu), window)
            wma_gpu = cp.asarray(cpu_result)
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=WMA 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return wma_gpu

    def compute_rsi(self, prices, window: int) -> Any:
        """函数作用+运行流程: 使用 GPU 单次扫描内核计算 RSI 指标"""
        self._ensure_ready()  # 本行作用: 校验 GPU 可用
        prices_gpu, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备数据
        rsi_gpu = cp.empty_like(prices_gpu)  # 本行作用: 分配输出
        args = (
            prices_gpu,
            rsi_gpu,
            int(time_length),
            int(series_count),
            int(window),
        )  # 本行作用: 构造参数
        self._launch_single_series_kernel("rsi", args, series_count, time_length, "RSI")  # 本行作用: 启动内核
        return rsi_gpu  # 本行作用: 返回 RSI 数组

    def compute_roc(self, prices, window: int) -> Any:
        """函数作用+运行流程: 使用 GPU 计算 ROC 指标"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("ROC window 必须为正整数")
        prices_gpu, series_count, time_length = self._prepare_input(prices)
        roc_gpu = cp.full_like(prices_gpu, cp.nan)
        if time_length <= window:
            return roc_gpu
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        prev = prices_gpu[:, :-window]
        curr = prices_gpu[:, window:]
        valid = (~cp.isnan(prev)) & (~cp.isnan(curr)) & (prev != 0)
        values = (curr / prev - self.dtype.type(1.0)) * self.dtype.type(100.0)
        result = cp.where(valid, values, cp.nan)
        roc_gpu[:, window:] = result
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=ROC 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return roc_gpu

    def compute_kdj(
        self,
        high,
        low,
        close,
        window: int,
        k_smooth: int,
        d_smooth: int,
    ) -> Tuple[Any, Any, Any]:
        """函数作用+运行流程: 计算 KDJ 指标并返回 K/D/J 三条 CuPy 序列"""
        self._ensure_ready()  # 本行作用: 校验 GPU 可用
        high_gpu, series_count, time_length = self._prepare_input(high)  # 本行作用: 准备最高价
        low_gpu, _, _ = self._prepare_input(low)  # 本行作用: 准备最低价
        close_gpu, _, _ = self._prepare_input(close)  # 本行作用: 准备收盘价
        k_gpu = cp.empty_like(high_gpu)  # 本行作用: 分配 K 输出
        d_gpu = cp.empty_like(high_gpu)  # 本行作用: 分配 D 输出
        j_gpu = cp.empty_like(high_gpu)  # 本行作用: 分配 J 输出
        args = (
            high_gpu,
            low_gpu,
            close_gpu,
            k_gpu,
            d_gpu,
            j_gpu,
            int(time_length),
            int(series_count),
            int(window),
            int(k_smooth),
            int(d_smooth),
        )  # 本行作用: 构造参数
        self._launch_single_series_kernel("kdj", args, series_count, time_length, "KDJ")  # 本行作用: 启动内核
        return k_gpu, d_gpu, j_gpu  # 本行作用: 返回 K/D/J

    def compute_stoch(
        self,
        high,
        low,
        close,
        window: int,
        k_smooth: int,
        d_smooth: int,
    ) -> Tuple[Any, Any]:
        """函数作用+运行流程: 使用 GPU 计算 Stochastic(K/D)"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("STOCH window 必须为正整数")
        high_gpu, series_count, time_length = self._prepare_input(high)
        low_gpu, _, _ = self._prepare_input(low)
        close_gpu, _, _ = self._prepare_input(close)
        k_gpu = cp.full_like(high_gpu, cp.nan)
        d_gpu = cp.full_like(high_gpu, cp.nan)
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        cpu_result = self._compute_stoch_cpu(
            cp.asnumpy(high_gpu),
            cp.asnumpy(low_gpu),
            cp.asnumpy(close_gpu),
            window,
            k_smooth,
            d_smooth,
        )
        k_gpu = cp.asarray(cpu_result[0])
        d_gpu = cp.asarray(cpu_result[1])
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=STOCH 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return k_gpu, d_gpu

    def compute_atr(self, high, low, close, window: int) -> Any:
        """函数作用+运行流程: 计算 ATR 指标并返回 CuPy 数组"""
        self._ensure_ready()  # 本行作用: 校验 GPU 可用
        high_gpu, series_count, time_length = self._prepare_input(high)  # 本行作用: 准备最高价
        low_gpu, _, _ = self._prepare_input(low)  # 本行作用: 准备最低价
        close_gpu, _, _ = self._prepare_input(close)  # 本行作用: 准备收盘价
        atr_gpu = cp.empty_like(high_gpu)  # 本行作用: 分配 ATR 输出
        args = (
            high_gpu,
            low_gpu,
            close_gpu,
            atr_gpu,
            int(time_length),
            int(series_count),
            int(window),
        )  # 本行作用: 构造参数
        self._launch_single_series_kernel("atr", args, series_count, time_length, "ATR")  # 本行作用: 启动 ATR 内核
        return atr_gpu  # 本行作用: 返回 ATR

    def compute_adx(self, high, low, close, window: int) -> Any:
        """函数作用+运行流程: 使用 GPU 计算 ADX"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("ADX window 必须为正整数")
        high_gpu, series_count, time_length = self._prepare_input(high)
        low_gpu, _, _ = self._prepare_input(low)
        close_gpu, _, _ = self._prepare_input(close)
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        cpu_result = self._compute_adx_cpu(
            cp.asnumpy(high_gpu),
            cp.asnumpy(low_gpu),
            cp.asnumpy(close_gpu),
            window,
        )
        adx_gpu = cp.asarray(cpu_result)
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=ADX 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return adx_gpu

    def compute_cci(self, high, low, close, window: int, constant: float) -> Any:
        """函数作用+运行流程: 计算 CCI 指标并返回 CuPy 数组"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("CCI window 必须为正整数")
        high_gpu, series_count, time_length = self._prepare_input(high)
        low_gpu, _, _ = self._prepare_input(low)
        close_gpu, _, _ = self._prepare_input(close)
        cci_gpu = cp.full_like(high_gpu, cp.nan)
        if time_length < window:
            return cci_gpu
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        typ = (high_gpu + low_gpu + close_gpu) / self.dtype.type(3.0)
        try:
            windows = cp.lib.stride_tricks.sliding_window_view(typ, window_shape=window, axis=1)
            means = windows.mean(axis=2)
            abs_dev = cp.mean(cp.abs(windows - means[:, :, None]), axis=2)
            denom = self.dtype.type(constant) * abs_dev
            values = (typ[:, window - 1 :] - means) / denom
            values = cp.where(denom == 0, cp.nan, values)
            cci_gpu[:, window - 1 :] = values
        except Exception as exc:
            self.logger.warning("GPU CCI 计算退回 CPU: %s", exc)
            cpu_result = self._compute_cci_cpu(cp.asnumpy(typ), window, constant)
            cci_gpu = cp.asarray(cpu_result)
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=CCI 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return cci_gpu

    def compute_boll(self, close, window: int, band_width: float) -> Tuple[Any, Any, Any]:
        """函数作用+运行流程: 计算布林带指标并返回中轨/上轨/下轨"""
        self._ensure_ready()  # 本行作用: 校验 GPU 可用
        close_gpu, series_count, time_length = self._prepare_input(close)  # 本行作用: 准备收盘价
        mid_gpu = cp.empty_like(close_gpu)  # 本行作用: 分配中轨
        upper_gpu = cp.empty_like(close_gpu)  # 本行作用: 分配上轨
        lower_gpu = cp.empty_like(close_gpu)  # 本行作用: 分配下轨
        args = (
            close_gpu,
            mid_gpu,
            upper_gpu,
            lower_gpu,
            int(time_length),
            int(series_count),
            int(window),
            self.dtype.type(band_width),
        )  # 本行作用: 构造参数
        self._launch_single_series_kernel("boll", args, series_count, time_length, "BOLL")  # 本行作用: 启动内核
        return mid_gpu, upper_gpu, lower_gpu  # 本行作用: 返回布林带三条线

    def compute_macd(
        self,
        prices,
        alpha_fast: float,
        alpha_slow: float,
        alpha_signal: float,
    ) -> Tuple[Any, Any, Any]:
        """函数作用+运行流程: 计算 MACD 的 DIF、DEA、Histogram 序列"""
        self._ensure_ready()  # 本行作用: 校验 GPU 可用
        prices_gpu, series_count, time_length = self._prepare_input(prices)  # 本行作用: 准备价格数组
        ema_fast = self.compute_ema(prices_gpu, alpha_fast)  # 本行作用: 计算快速 EMA
        ema_slow = self.compute_ema(prices_gpu, alpha_slow)  # 本行作用: 计算慢速 EMA
        diff_gpu = ema_fast - ema_slow  # 本行作用: 计算 DIF 序列
        signal_gpu = self.compute_ema(diff_gpu, alpha_signal)  # 本行作用: 计算信号线
        hist_gpu = cp.empty_like(diff_gpu)  # 本行作用: 分配柱状图
        total_elements = series_count * time_length  # 本行作用: 计算元素数量
        args = (
            diff_gpu.ravel(),
            signal_gpu.ravel(),
            hist_gpu.ravel(),
            int(total_elements),
        )  # 本行作用: 构造 MACD 辅助内核参数
        kernel = self.raw_kernels["macd"]  # 本行作用: 获取 MACD 内核
        start = cp.cuda.Event()  # 本行作用: 创建计时起点
        end = cp.cuda.Event()  # 本行作用: 创建计时终点
        start.record()  # 本行作用: 记录开始
        block_dim = 256  # 本行作用: 设置块大小
        grid_dim = (total_elements + block_dim - 1) // block_dim  # 本行作用: 计算网格大小
        kernel((grid_dim,), (block_dim,), args)  # 本行作用: 启动内核
        end.record()  # 本行作用: 记录结束
        end.synchronize()  # 本行作用: 等待完成
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)  # 本行作用: 获取耗时
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0  # 本行作用: 计算吞吐
        self.logger.info(
            "GPU 指标=MACD 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )  # 本行作用: 输出 MACD 日志
        return diff_gpu, signal_gpu, hist_gpu  # 本行作用: 返回 DIF/DEA/Histogram

    def compute_obv(self, close, volume) -> Any:
        """函数作用+运行流程: 使用 GPU 计算 OBV"""
        self._ensure_ready()
        close_gpu, series_count, time_length = self._prepare_input(close)
        volume_gpu, _, _ = self._prepare_input(volume)
        obv_gpu = cp.full_like(close_gpu, cp.nan)
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        cpu_result = self._compute_obv_cpu(cp.asnumpy(close_gpu), cp.asnumpy(volume_gpu))
        obv_gpu = cp.asarray(cpu_result)
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=OBV 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return obv_gpu

    def compute_mfi(self, high, low, close, volume, window: int) -> Any:
        """函数作用+运行流程: 使用 GPU 计算 MFI"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("MFI window 必须为正整数")
        high_gpu, series_count, time_length = self._prepare_input(high)
        low_gpu, _, _ = self._prepare_input(low)
        close_gpu, _, _ = self._prepare_input(close)
        volume_gpu, _, _ = self._prepare_input(volume)
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        cpu_result = self._compute_mfi_cpu(
            cp.asnumpy(high_gpu),
            cp.asnumpy(low_gpu),
            cp.asnumpy(close_gpu),
            cp.asnumpy(volume_gpu),
            window,
        )
        mfi_gpu = cp.asarray(cpu_result)
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=MFI 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return mfi_gpu

    def compute_vwap(self, volume, amount) -> Any:
        """函数作用+运行流程: 使用 GPU 计算 VWAP（日频）"""
        self._ensure_ready()
        volume_gpu, series_count, time_length = self._prepare_input(volume)
        amount_gpu, _, _ = self._prepare_input(amount)
        vwap_gpu = cp.full_like(volume_gpu, cp.nan)
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        valid = (~cp.isnan(volume_gpu)) & (~cp.isnan(amount_gpu)) & (volume_gpu > 0)
        values = amount_gpu / volume_gpu
        vwap_gpu = cp.where(valid, values, cp.nan)
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=VWAP 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return vwap_gpu

    def compute_rvol(self, volume, window: int) -> Any:
        """函数作用+运行流程: 使用 CuPy cumsum 差分计算 RVOL 指标"""
        self._ensure_ready()
        if window <= 0:
            raise ValueError("RVOL window 必须为正整数")
        volume_gpu, series_count, time_length = self._prepare_input(volume)
        eps = self.dtype.type(1e-12)
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        shifted = cp.empty_like(volume_gpu)
        shifted[:, 0] = cp.nan
        if time_length > 1:
            shifted[:, 1:] = volume_gpu[:, :-1]
        values = cp.where(cp.isnan(shifted), self.dtype.type(0.0), shifted)
        cumsum_vals = cp.cumsum(values, axis=1)
        pad_vals = cp.concatenate([cp.zeros((series_count, 1), dtype=self.dtype), cumsum_vals], axis=1)
        window_sum = pad_vals[:, window:] - pad_vals[:, :-window]
        valid_flags = cp.where(cp.isnan(shifted), self.dtype.type(0.0), self.dtype.type(1.0))
        cumsum_valid = cp.cumsum(valid_flags, axis=1)
        pad_valid = cp.concatenate([cp.zeros((series_count, 1), dtype=self.dtype), cumsum_valid], axis=1)
        window_valid = pad_valid[:, window:] - pad_valid[:, :-window]
        rolling_mean = cp.full_like(volume_gpu, cp.nan)
        if window_sum.size > 0:
            mean_values = cp.where(window_valid == self.dtype.type(window), window_sum / self.dtype.type(window), cp.nan)
            rolling_mean[:, window - 1 :] = mean_values
        denom = rolling_mean + eps
        rvol_gpu = cp.where(cp.isnan(rolling_mean), cp.nan, volume_gpu / denom)
        end.record()
        end.synchronize()
        elapsed_ms = cp.cuda.get_elapsed_time(start, end)
        total_elements = series_count * time_length
        throughput = total_elements / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        self.logger.info(
            "GPU 指标=RVOL 形状=(%s,%s) 耗时=%.3fms 吞吐=%.2f elements/s",
            series_count,
            time_length,
            elapsed_ms,
            throughput,
        )
        return rvol_gpu

    @staticmethod
    def _compute_cci_cpu(typ: np.ndarray, window: int, constant: float) -> np.ndarray:
        result = np.full_like(typ, np.nan, dtype=float)
        window = max(int(window), 1)
        constant = float(constant) if constant else 0.015
        series_count, time_length = typ.shape
        if time_length < window:
            return result
        for idx in range(series_count):
            values = typ[idx]
            if hasattr(np.lib.stride_tricks, "sliding_window_view"):
                windows = np.lib.stride_tricks.sliding_window_view(values, window_shape=window)
                means = windows.mean(axis=1)
                abs_dev = np.mean(np.abs(windows - means[:, None]), axis=1)
                denom = constant * abs_dev
                slice_vals = (values[window - 1 :] - means) / denom
                slice_vals[denom == 0] = np.nan
                if np.isnan(windows).any():
                    nan_mask = np.isnan(windows).any(axis=1)
                    slice_vals[nan_mask] = np.nan
                result[idx, window - 1 :] = slice_vals
            else:
                for pos in range(window - 1, time_length):
                    window_vals = values[pos - window + 1 : pos + 1]
                    if np.isnan(window_vals).any():
                        continue
                    mean_val = float(np.mean(window_vals))
                    abs_dev = float(np.mean(np.abs(window_vals - mean_val)))
                    denom = constant * abs_dev
                    if denom == 0:
                        continue
                    result[idx, pos] = (values[pos] - mean_val) / denom
        return result

    @staticmethod
    def _compute_wma_cpu(values: np.ndarray, window: int) -> np.ndarray:
        result = np.full_like(values, np.nan, dtype=float)
        window = max(int(window), 1)
        weights = np.arange(1, window + 1, dtype=float)
        weight_sum = float(weights.sum())
        series_count, time_length = values.shape
        if time_length < window:
            return result
        for idx in range(series_count):
            series = values[idx]
            if hasattr(np.lib.stride_tricks, "sliding_window_view"):
                windows = np.lib.stride_tricks.sliding_window_view(series, window_shape=window)
                calc = windows @ weights / weight_sum
                if np.isnan(windows).any():
                    nan_mask = np.isnan(windows).any(axis=1)
                    calc[nan_mask] = np.nan
                result[idx, window - 1 :] = calc
            else:
                for pos in range(window - 1, time_length):
                    window_vals = series[pos - window + 1 : pos + 1]
                    if np.isnan(window_vals).any():
                        continue
                    result[idx, pos] = float(np.dot(window_vals, weights) / weight_sum)
        return result

    @staticmethod
    def _compute_stoch_cpu(
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        window: int,
        k_smooth: int,
        d_smooth: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        series_count, time_length = high.shape
        k_arr = np.full_like(high, np.nan, dtype=float)
        d_arr = np.full_like(high, np.nan, dtype=float)
        window = max(int(window), 1)
        k_smooth = max(int(k_smooth), 1)
        d_smooth = max(int(d_smooth), 1)
        for idx in range(series_count):
            prev_k = 50.0
            prev_d = 50.0
            for pos in range(time_length):
                if pos + 1 < window:
                    continue
                high_slice = high[idx, pos - window + 1 : pos + 1]
                low_slice = low[idx, pos - window + 1 : pos + 1]
                close_val = close[idx, pos]
                if np.isnan(close_val) or np.isnan(high_slice).any() or np.isnan(low_slice).any():
                    continue
                highest = np.nanmax(high_slice)
                lowest = np.nanmin(low_slice)
                denom = highest - lowest
                rsv = 0.0 if denom == 0 else (close_val - lowest) * 100.0 / denom
                prev_k = (prev_k * (k_smooth - 1) + rsv) / k_smooth
                prev_d = (prev_d * (d_smooth - 1) + prev_k) / d_smooth
                k_arr[idx, pos] = prev_k
                d_arr[idx, pos] = prev_d
        return k_arr, d_arr

    @staticmethod
    def _compute_adx_cpu(
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        window: int,
    ) -> np.ndarray:
        series_count, time_length = high.shape
        adx = np.full_like(high, np.nan, dtype=float)
        window = max(int(window), 1)
        for idx in range(series_count):
            plus_dm = np.full(time_length, np.nan, dtype=float)
            minus_dm = np.full(time_length, np.nan, dtype=float)
            tr = np.full(time_length, np.nan, dtype=float)
            for pos in range(1, time_length):
                h = high[idx, pos]
                l = low[idx, pos]
                c = close[idx, pos]
                prev_h = high[idx, pos - 1]
                prev_l = low[idx, pos - 1]
                prev_c = close[idx, pos - 1]
                if np.isnan(h) or np.isnan(l) or np.isnan(c) or np.isnan(prev_h) or np.isnan(prev_l) or np.isnan(prev_c):
                    continue
                up_move = h - prev_h
                down_move = prev_l - l
                plus_dm[pos] = up_move if up_move > down_move and up_move > 0 else 0.0
                minus_dm[pos] = down_move if down_move > up_move and down_move > 0 else 0.0
                range1 = h - l
                range2 = abs(h - prev_c)
                range3 = abs(l - prev_c)
                tr[pos] = max(range1, range2, range3)
            if time_length <= window:
                continue
            init_slice = slice(1, window + 1)
            if np.isnan(tr[init_slice]).any() or np.isnan(plus_dm[init_slice]).any() or np.isnan(minus_dm[init_slice]).any():
                continue
            tr_smooth = np.full(time_length, np.nan, dtype=float)
            plus_smooth = np.full(time_length, np.nan, dtype=float)
            minus_smooth = np.full(time_length, np.nan, dtype=float)
            tr_smooth[window] = np.sum(tr[init_slice])
            plus_smooth[window] = np.sum(plus_dm[init_slice])
            minus_smooth[window] = np.sum(minus_dm[init_slice])
            for pos in range(window + 1, time_length):
                if np.isnan(tr[pos]) or np.isnan(tr_smooth[pos - 1]) or np.isnan(plus_smooth[pos - 1]) or np.isnan(minus_smooth[pos - 1]):
                    continue
                tr_smooth[pos] = tr_smooth[pos - 1] - (tr_smooth[pos - 1] / window) + tr[pos]
                plus_smooth[pos] = plus_smooth[pos - 1] - (plus_smooth[pos - 1] / window) + plus_dm[pos]
                minus_smooth[pos] = minus_smooth[pos - 1] - (minus_smooth[pos - 1] / window) + minus_dm[pos]
            dx = np.full(time_length, np.nan, dtype=float)
            for pos in range(window, time_length):
                tr_val = tr_smooth[pos]
                if tr_val == 0 or np.isnan(tr_val):
                    continue
                plus_di = 100.0 * plus_smooth[pos] / tr_val
                minus_di = 100.0 * minus_smooth[pos] / tr_val
                denom = plus_di + minus_di
                if denom == 0 or np.isnan(denom):
                    continue
                dx[pos] = 100.0 * abs(plus_di - minus_di) / denom
            adx_start = window * 2 - 1
            if adx_start >= time_length:
                continue
            init_dx = dx[window : window * 2]
            if np.isnan(init_dx).any():
                continue
            adx[idx, adx_start] = np.mean(init_dx)
            for pos in range(adx_start + 1, time_length):
                if np.isnan(adx[idx, pos - 1]) or np.isnan(dx[pos]):
                    continue
                adx[idx, pos] = (adx[idx, pos - 1] * (window - 1) + dx[pos]) / window
        return adx

    @staticmethod
    def _compute_obv_cpu(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
        series_count, time_length = close.shape
        obv = np.full_like(close, np.nan, dtype=float)
        for idx in range(series_count):
            obv_val = 0.0
            obv[idx, 0] = 0.0 if not np.isnan(close[idx, 0]) else np.nan
            for pos in range(1, time_length):
                curr = close[idx, pos]
                prev = close[idx, pos - 1]
                vol = volume[idx, pos]
                if np.isnan(curr) or np.isnan(prev) or np.isnan(vol):
                    obv[idx, pos] = np.nan
                    continue
                vol = max(float(vol), 0.0)
                if curr > prev:
                    obv_val += vol
                elif curr < prev:
                    obv_val -= vol
                obv[idx, pos] = obv_val
        return obv

    @staticmethod
    def _compute_mfi_cpu(
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        volume: np.ndarray,
        window: int,
    ) -> np.ndarray:
        series_count, time_length = high.shape
        mfi = np.full_like(high, np.nan, dtype=float)
        window = max(int(window), 1)
        for idx in range(series_count):
            typ = (high[idx] + low[idx] + close[idx]) / 3.0
            raw_flow = typ * volume[idx]
            pos_flow = np.full(time_length, np.nan, dtype=float)
            neg_flow = np.full(time_length, np.nan, dtype=float)
            for pos in range(1, time_length):
                if np.isnan(typ[pos]) or np.isnan(typ[pos - 1]) or np.isnan(volume[idx, pos]) or volume[idx, pos] <= 0:
                    continue
                if typ[pos] > typ[pos - 1]:
                    pos_flow[pos] = raw_flow[pos]
                    neg_flow[pos] = 0.0
                elif typ[pos] < typ[pos - 1]:
                    pos_flow[pos] = 0.0
                    neg_flow[pos] = raw_flow[pos]
                else:
                    pos_flow[pos] = 0.0
                    neg_flow[pos] = 0.0
            for pos in range(window, time_length):
                window_pos = pos_flow[pos - window + 1 : pos + 1]
                window_neg = neg_flow[pos - window + 1 : pos + 1]
                if np.isnan(window_pos).any() or np.isnan(window_neg).any():
                    continue
                sum_pos = np.sum(window_pos)
                sum_neg = np.sum(window_neg)
                if sum_neg == 0 and sum_pos == 0:
                    continue
                if sum_neg == 0:
                    mfi[idx, pos] = 100.0
                else:
                    ratio = sum_pos / sum_neg
                    mfi[idx, pos] = 100.0 - 100.0 / (1.0 + ratio)
        return mfi
