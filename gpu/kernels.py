# 整体运行逻辑: 定义指标与事件检测相关的 CUDA kernel，提供自动参数计算、计时与吞吐统计，同时兼顾前缀和、滚动统计及单次扫描模板
import logging  # 本行作用: 引入 logging 输出 kernel 启动与计时信息
from typing import Dict, Optional, Tuple  # 本行作用: 引入类型提示描述元组与字典

try:  # 本行作用: 尝试导入 PyCUDA 相关模块
    from pycuda.compiler import SourceModule  # 本行作用: 用于编译 CUDA 源代码
    import pycuda.driver as cuda  # 本行作用: 提供 CUDA 驱动接口
    import pycuda.gpuarray as gpuarray  # 本行作用: 提供 GPUArray 数据结构
    CUDA_AVAILABLE = True  # 本行作用: 标记 CUDA 可用
    CUDA_INIT_ERROR = ""  # 本行作用: 初始化失败信息为空
except Exception as exc:  # 本行作用: 捕获导入失败
    SourceModule = None  # type: ignore  # 本行作用: 防止引用异常
    cuda = None  # type: ignore  # 本行作用: 防止引用异常
    gpuarray = None  # type: ignore  # 本行作用: 防止引用异常
    CUDA_AVAILABLE = False  # 本行作用: 标记 CUDA 不可用
    CUDA_INIT_ERROR = str(exc)  # 本行作用: 记录导入失败原因

# 本行作用: 定义 CUDA 源代码模板字符串供 PyCUDA 编译
KERNEL_TEMPLATE = r"""
#include <math.h> // 本行作用: 引入数学函数库以支持 sqrt 与 fabs
// 整体运行逻辑: 该段 CUDA 源代码包含前缀和、滚动统计、滑窗模板与事件检测等内核实现，所有语句均携带中文注释帮助排查
extern "C"{ // 本行作用: 使用 C 接口导出 kernel 方便 PyCUDA 调用
__device__ inline int linear_index(int series, int time_idx, int time_length){ // 本行作用: 内联函数将二维索引映射为一维
    return series * time_length + time_idx; // 本行作用: 返回按行主序排列的数据索引
} // 本行作用: 结束 linear_index 函数

__global__ void inclusive_scan(const double* __restrict__ input, double* __restrict__ output, int time_length, int series_count){ // 本行作用: 定义包容前缀和 kernel，按股票逐条扫描
    int series = blockIdx.y; // 本行作用: 计算当前处理的股票编号
    int gid = blockIdx.x * blockDim.x + threadIdx.x; // 本行作用: 计算时间维索引
    if(series >= series_count || gid >= time_length) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算该股票数据偏移
    double acc = 0.0; // 本行作用: 初始化累加器
    for(int i = 0; i <= gid; ++i){ // 本行作用: 顺序累加至当前位置
        acc += input[base + i]; // 本行作用: 累加当前值
    }
    output[base + gid] = acc; // 本行作用: 写回结果到全局内存
} // 本行作用: 结束 inclusive_scan 内核

__global__ void exclusive_scan(const double* __restrict__ input, double* __restrict__ output, int time_length, int series_count){ // 本行作用: 定义排他前缀和 kernel
    int series = blockIdx.y; // 本行作用: 计算股票编号
    int gid = blockIdx.x * blockDim.x + threadIdx.x; // 本行作用: 计算时间索引
    if(series >= series_count || gid >= time_length) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算股票偏移
    double acc = 0.0; // 本行作用: 初始化累加器
    for(int i = 0; i < gid; ++i){ // 本行作用: 累加至当前位置之前
        acc += input[base + i]; // 本行作用: 加上前一位置
    }
    output[base + gid] = acc; // 本行作用: 写入排他前缀和结果
} // 本行作用: 结束 exclusive_scan 内核

__global__ void rolling_sum(const double* __restrict__ input, double* __restrict__ output, int window, int time_length, int series_count){ // 本行作用: 计算滚动求和
    extern __shared__ double tile[]; // 本行作用: 声明共享内存 tile
    int series = blockIdx.y; // 本行作用: 读取股票编号
    int local = threadIdx.x; // 本行作用: 读取块内线程索引
    int tile_start = blockIdx.x * blockDim.x; // 本行作用: 计算当前 tile 的时间起点
    int global_time = tile_start + local; // 本行作用: 计算全局时间索引
    bool active = (series < series_count) && (global_time < time_length); // 本行作用: 判断线程是否有效
    int base = series * time_length; // 本行作用: 计算股票数据偏移
    tile[local] = active ? input[base + global_time] : 0.0; // 本行作用: 将当前 tile 数据写入共享内存或零填充
    __syncthreads(); // 本行作用: 等待 tile 完整填充
    double acc = 0.0; // 本行作用: 初始化窗口求和
    for(int k = 0; k < window; ++k){ // 本行作用: 遍历窗口
        int idx = global_time - k; // 本行作用: 计算目标索引
        if(idx < tile_start){ // 本行作用: 判断是否越出 tile 左边
            if(idx >= 0) acc += input[base + idx]; // 本行作用: 若仍在全局范围内直接读取全局内存
        }else{
            acc += tile[local - k]; // 本行作用: 在 tile 内直接读取共享内存
        }
    }
    if(active) output[base + global_time] = acc; // 本行作用: 写入结果
} // 本行作用: 结束 rolling_sum 内核

__global__ void rolling_mean(const double* __restrict__ input, double* __restrict__ output, int window, int time_length, int series_count){ // 本行作用: 计算滚动均值
    extern __shared__ double tile[]; // 本行作用: 声明共享内存
    int series = blockIdx.y; // 本行作用: 股票编号
    int local = threadIdx.x; // 本行作用: 块内索引
    int tile_start = blockIdx.x * blockDim.x; // 本行作用: tile 起点
    int global_time = tile_start + local; // 本行作用: 全局时间索引
    bool active = (series < series_count) && (global_time < time_length); // 本行作用: 判断线程是否有效
    int base = series * time_length; // 本行作用: 股票偏移
    tile[local] = active ? input[base + global_time] : 0.0; // 本行作用: 填充共享内存或零填充
    __syncthreads(); // 本行作用: 同步线程
    double acc = 0.0; // 本行作用: 初始化求和
    int count = 0; // 本行作用: 记录有效样本数
    for(int k = 0; k < window; ++k){ // 本行作用: 遍历窗口
        int idx = global_time - k; // 本行作用: 计算索引
        if(idx < 0) break; // 本行作用: 早停避免访问负索引
        if(idx < tile_start){ // 本行作用: 判断是否落在 tile 左侧
            acc += input[base + idx]; // 本行作用: 使用全局内存
        }else{
            acc += tile[local - k]; // 本行作用: 使用共享内存
        }
        count += 1; // 本行作用: 增加有效样本
    }
    int denom = count > 0 ? count : 1; // 本行作用: 计算安全分母
    if(active) output[base + global_time] = acc / denom; // 本行作用: 写回均值，避免除零
} // 本行作用: 结束 rolling_mean 内核

__global__ void rolling_var_std(const double* __restrict__ input, double* __restrict__ var_out, double* __restrict__ std_out, int window, int time_length, int series_count){ // 本行作用: 计算滚动方差与标准差
    extern __shared__ double tile[]; // 本行作用: 声明共享内存
    int series = blockIdx.y; // 本行作用: 股票编号
    int local = threadIdx.x; // 本行作用: 块内索引
    int tile_start = blockIdx.x * blockDim.x; // 本行作用: tile 起点
    int global_time = tile_start + local; // 本行作用: 全局时间索引
    bool active = (series < series_count) && (global_time < time_length); // 本行作用: 判断线程是否有效
    int base = series * time_length; // 本行作用: 股票偏移
    tile[local] = active ? input[base + global_time] : 0.0; // 本行作用: 填充共享内存或零
    __syncthreads(); // 本行作用: 同步线程
    double sum = 0.0; // 本行作用: 初始化求和
    double sum_sq = 0.0; // 本行作用: 初始化平方和
    int count = 0; // 本行作用: 初始化样本计数
    for(int k = 0; k < window; ++k){ // 本行作用: 遍历窗口
        int idx = global_time - k; // 本行作用: 计算索引
        if(idx < 0) break; // 本行作用: 边界控制
        double value = 0.0; // 本行作用: 初始化当前值
        if(idx < tile_start){ // 本行作用: 判断是否越出 tile
            value = input[base + idx]; // 本行作用: 使用全局内存
        }else{
            value = tile[local - k]; // 本行作用: 使用共享内存
        }
        sum += value; // 本行作用: 累加数值
        sum_sq += value * value; // 本行作用: 累加平方
        count += 1; // 本行作用: 更新样本量
    }
    int denom = count > 0 ? count : 1; // 本行作用: 计算分母避免除零
    double mean = sum / denom; // 本行作用: 计算均值
    double variance = (sum_sq / denom) - mean * mean; // 本行作用: 计算方差
    if(variance < 0.0) variance = 0.0; // 本行作用: 避免负方差
    if(active){ // 本行作用: 仅对有效线程写回
        var_out[base + global_time] = variance; // 本行作用: 写回方差
        std_out[base + global_time] = sqrt(variance); // 本行作用: 写回标准差
    }
} // 本行作用: 结束 rolling_var_std 内核

__global__ void rolling_extrema(const double* __restrict__ input, double* __restrict__ hhv, double* __restrict__ llv, int window, int time_length, int series_count){ // 本行作用: 计算滚动最大最小使用环形缓冲
    extern __shared__ double deque_buf[]; // 本行作用: 使用共享内存作为双端队列
    int series = blockIdx.y; // 本行作用: 股票编号
    int local = threadIdx.x; // 本行作用: 块内索引
    int tile_start = blockIdx.x * blockDim.x; // 本行作用: tile 起点
    int global_time = tile_start + local; // 本行作用: 全局时间索引
    bool active = (series < series_count) && (global_time < time_length); // 本行作用: 判断线程是否有效
    int base = series * time_length; // 本行作用: 股票数据偏移
    double current = active ? input[base + global_time] : -1e30; // 本行作用: 获取当前值或极小值
    deque_buf[local] = current; // 本行作用: 写入共享内存
    __syncthreads(); // 本行作用: 同步
    double max_val = current; // 本行作用: 初始化最大值
    double min_val = current; // 本行作用: 初始化最小值
    for(int k = 1; k < window; ++k){ // 本行作用: 遍历窗口内历史值
        int idx = global_time - k; // 本行作用: 计算索引
        if(idx < 0) break; // 本行作用: 边界控制
        double value = 0.0; // 本行作用: 初始化值
        if(idx < tile_start){ // 本行作用: 判断是否越出 tile
            value = input[base + idx]; // 本行作用: 使用全局内存
        }else{
            value = deque_buf[local - k]; // 本行作用: 使用共享内存环形缓冲
        }
        if(value > max_val) max_val = value; // 本行作用: 更新最大值
        if(value < min_val) min_val = value; // 本行作用: 更新最小值
    }
    if(active){ // 本行作用: 仅有效线程写结果
        hhv[base + global_time] = max_val; // 本行作用: 写入最高值
        llv[base + global_time] = min_val; // 本行作用: 写入最低值
    }
} // 本行作用: 结束 rolling_extrema 内核

__global__ void compute_true_range(const double* __restrict__ high, const double* __restrict__ low, const double* __restrict__ close_prev, double* __restrict__ tr, int time_length, int series_count){ // 本行作用: 计算 True Range
    int series = blockIdx.y; // 本行作用: 股票编号
    int tid = blockIdx.x * blockDim.x + threadIdx.x; // 本行作用: 时间索引
    if(series >= series_count || tid >= time_length) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 计算偏移
    double current_high = high[base + tid]; // 本行作用: 读取最高价
    double current_low = low[base + tid]; // 本行作用: 读取最低价
    double prev_close = close_prev[base + (tid == 0 ? tid : tid - 1)]; // 本行作用: 获取前一收盘价
    double range1 = current_high - current_low; // 本行作用: 当日高低差
    double range2 = fabs(current_high - prev_close); // 本行作用: 高与前收差
    double range3 = fabs(current_low - prev_close); // 本行作用: 低与前收差
    double max_range = fmax(range1, fmax(range2, range3)); // 本行作用: 取最大值
    tr[base + tid] = max_range; // 本行作用: 写入 true range
} // 本行作用: 结束 compute_true_range 内核

__global__ void detect_cross_over(const double* __restrict__ fast, const double* __restrict__ slow, int* __restrict__ signal, int time_length, int series_count){ // 本行作用: 检测上穿事件
    int series = blockIdx.y; // 本行作用: 股票编号
    int tid = blockIdx.x * blockDim.x + threadIdx.x; // 本行作用: 时间索引
    if(series >= series_count || tid <= 0 || tid >= time_length) return; // 本行作用: 越界保护与首样本跳过
    int base = series * time_length; // 本行作用: 计算偏移
    double prev_fast = fast[base + tid - 1]; // 本行作用: 读取前一快线
    double prev_slow = slow[base + tid - 1]; // 本行作用: 读取前一慢线
    double curr_fast = fast[base + tid]; // 本行作用: 当前快线
    double curr_slow = slow[base + tid]; // 本行作用: 当前慢线
    signal[base + tid] = (prev_fast <= prev_slow && curr_fast > curr_slow) ? 1 : 0; // 本行作用: 写入上穿信号
} // 本行作用: 结束 detect_cross_over 内核

__global__ void detect_cross_under(const double* __restrict__ fast, const double* __restrict__ slow, int* __restrict__ signal, int time_length, int series_count){ // 本行作用: 检测下破事件
    int series = blockIdx.y; // 本行作用: 股票编号
    int tid = blockIdx.x * blockDim.x + threadIdx.x; // 本行作用: 时间索引
    if(series >= series_count || tid <= 0 || tid >= time_length) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 偏移
    double prev_fast = fast[base + tid - 1]; // 本行作用: 前一快线
    double prev_slow = slow[base + tid - 1]; // 本行作用: 前一慢线
    double curr_fast = fast[base + tid]; // 本行作用: 当前快线
    double curr_slow = slow[base + tid]; // 本行作用: 当前慢线
    signal[base + tid] = (prev_fast >= prev_slow && curr_fast < curr_slow) ? 1 : 0; // 本行作用: 写入下破信号
} // 本行作用: 结束 detect_cross_under 内核

__global__ void detect_band_break(const double* __restrict__ price, const double* __restrict__ upper, const double* __restrict__ lower, int* __restrict__ signal_up, int* __restrict__ signal_down, int time_length, int series_count){ // 本行作用: 检测区间突破
    int series = blockIdx.y; // 本行作用: 股票编号
    int tid = blockIdx.x * blockDim.x + threadIdx.x; // 本行作用: 时间索引
    if(series >= series_count || tid >= time_length) return; // 本行作用: 越界保护
    int base = series * time_length; // 本行作用: 偏移
    double p = price[base + tid]; // 本行作用: 当前价格
    double up = upper[base + tid]; // 本行作用: 上轨
    double low = lower[base + tid]; // 本行作用: 下轨
    signal_up[base + tid] = (p > up) ? 1 : 0; // 本行作用: 标记向上突破
    signal_down[base + tid] = (p < low) ? 1 : 0; // 本行作用: 标记向下跌破
} // 本行作用: 结束 detect_band_break 内核
} // 本行作用: 结束 extern "C" 包裹
"""


class GPUKernelManager:
    """函数作用+运行流程: 负责编译 CUDA kernels、选择 launch 参数并记录计时信息"""

    SHARED_KERNELS = {
        "rolling_sum",
        "rolling_mean",
        "rolling_var_std",
        "rolling_extrema",
    }  # 本行作用: 定义需要共享内存的内核集合

    def __init__(self, logger: logging.Logger) -> None:
        """函数作用+运行流程: 初始化 Kernel 管理器，编译源代码并准备计时组件"""
        self.logger = logger  # 本行作用: 保存日志对象
        self.available = CUDA_AVAILABLE  # 本行作用: 标记 CUDA 是否可用
        self.failure_reason: Optional[str] = CUDA_INIT_ERROR if CUDA_INIT_ERROR else None  # 本行作用: 初始化失败原因
        self.module: Optional[SourceModule] = None  # 本行作用: 初始化模块句柄
        self.events: Dict[str, Tuple[cuda.Event, cuda.Event]] = {}  # 本行作用: 存放计时事件
        if not self.available:  # 本行作用: 如果 CUDA 不可用
            self.logger.warning("Kernel manager 初始化失败，将回退 CPU，原因: %s", self.failure_reason)  # 本行作用: 输出警告
            return  # 本行作用: 结束初始化
        try:  # 本行作用: 捕获编译过程中可能的异常
            self.module = SourceModule(KERNEL_TEMPLATE)  # 本行作用: 编译 CUDA 源代码
            self.logger.info("CUDA kernels 编译完成")  # 本行作用: 记录编译成功日志
        except Exception as compile_exc:  # 本行作用: 捕获编译失败
            self.available = False  # 本行作用: 标记不可用
            self.failure_reason = str(compile_exc)  # 本行作用: 记录失败原因
            self.logger.error("CUDA kernel 编译失败，回退 CPU，原因: %s", self.failure_reason)  # 本行作用: 输出错误日志

    def _get_function(self, name: str):
        """函数作用+运行流程: 从模块中获取 kernel 函数并处理异常"""
        if not self.available or self.module is None:  # 本行作用: 如果不可用则返回 None
            self.logger.warning("尝试获取 kernel %s 但 CUDA 不可用", name)  # 本行作用: 输出警告
            return None  # 本行作用: 返回 None
        try:  # 本行作用: 捕获可能的异常
            func = self.module.get_function(name)  # 本行作用: 获取 kernel 函数
            return func  # 本行作用: 返回 kernel 函数
        except Exception as exc:  # 本行作用: 捕获失败
            self.logger.error("获取 kernel %s 失败: %s", name, exc)  # 本行作用: 输出错误日志
            return None  # 本行作用: 返回 None

    def compute_launch_config(self, length: int, num_series: int) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """函数作用+运行流程: 根据时间维与股票维长度计算合理的网格与块大小"""
        threads_per_block = 256  # 本行作用: 设置基础 block 大小
        blocks_x = (length + threads_per_block - 1) // threads_per_block  # 本行作用: 按时间维计算网格大小
        int_series = num_series if num_series > 0 else 1  # 本行作用: 避免网格维度为零
        grid = (blocks_x, int_series, 1)  # 本行作用: 构建二维网格维度
        block = (threads_per_block, 1, 1)  # 本行作用: 构建块维度
        self.logger.info("kernel launch 计算完成: grid=%s block=%s total_elements=%s", grid, block, length * num_series)  # 本行作用: 记录配置
        return grid, block  # 本行作用: 返回配置

    def record_timing(self, name: str, start_event: cuda.Event, end_event: cuda.Event, elements: int) -> Dict[str, float]:
        """函数作用+运行流程: 计算 kernel 耗时并返回吞吐统计"""
        end_event.synchronize()  # 本行作用: 确保 kernel 完成
        milliseconds = start_event.time_till(end_event)  # 本行作用: 计算耗时
        seconds = milliseconds / 1000.0  # 本行作用: 转换为秒
        throughput = elements / seconds if seconds > 0 else 0.0  # 本行作用: 计算吞吐率
        stats = {"milliseconds": milliseconds, "seconds": seconds, "throughput": throughput}  # 本行作用: 构建统计字典
        self.logger.info("kernel=%s 耗时=%.3fms 吞吐=%.2f elements/s", name, milliseconds, throughput)  # 本行作用: 输出日志
        return stats  # 本行作用: 返回统计

    def launch_kernel(
        self,
        name: str,
        args: Tuple,
        length: int,
        num_series: int,
        shared_mem: int = 0,
        stream: Optional[cuda.Stream] = None,
    ) -> Dict[str, float]:
        """函数作用+运行流程: 根据名称启动 kernel 并记录计时信息"""
        func = self._get_function(name)  # 本行作用: 获取 kernel 函数
        if func is None:  # 本行作用: 检查函数是否可用
            return {"milliseconds": 0.0, "seconds": 0.0, "throughput": 0.0}  # 本行作用: 返回空统计
        if not self.available:  # 本行作用: 判断 CUDA 是否可用
            self.logger.warning("CUDA 不可用，kernel=%s 将回退 CPU 逻辑", name)  # 本行作用: 输出警告
            return {"milliseconds": 0.0, "seconds": 0.0, "throughput": 0.0}  # 本行作用: 返回空统计
        grid, block = self.compute_launch_config(length, num_series)  # 本行作用: 计算 launch 配置
        if shared_mem == 0 and name in self.SHARED_KERNELS:  # 本行作用: 自动计算共享内存
            shared_mem = block[0] * 8  # 本行作用: 按 double 大小计算共享内存需求
        self.logger.info("kernel=%s 启动参数: grid=%s block=%s shared_mem=%s", name, grid, block, shared_mem)  # 本行作用: 在启动前记录参数
        start_event = cuda.Event()  # 本行作用: 创建开始事件
        end_event = cuda.Event()  # 本行作用: 创建结束事件
        start_event.record(stream)  # 本行作用: 在指定流中记录开始事件
        func(*args, block=block, grid=grid, shared=shared_mem, stream=stream)  # 本行作用: 启动 kernel
        end_event.record(stream)  # 本行作用: 记录结束事件
        stats = self.record_timing(name, start_event, end_event, length * num_series)  # 本行作用: 统计耗时
        return stats  # 本行作用: 返回统计信息
