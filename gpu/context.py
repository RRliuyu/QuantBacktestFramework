# 整体运行逻辑: 使用 CuPy 管理 GPU 状态、流与内存池，提供安全的回退信息
import logging  # 本行作用: 引入 logging 记录 GPU 初始化情况
from contextlib import contextmanager  # 本行作用: 引入 contextmanager 提供 with 语义
from typing import Any, Dict, List, Optional  # 本行作用: 引入类型提示提升可读性

try:  # 本行作用: 尝试导入 CuPy
    import cupy as cp  # 本行作用: 将 CuPy 简写为 cp
    CUPY_AVAILABLE = True  # 本行作用: 标记 GPU 可用
    CUPY_INIT_ERROR = ""  # 本行作用: 初始化失败信息为空
except Exception as exc:  # 本行作用: 捕获导入失败
    cp = None  # type: ignore  # 本行作用: 将 cp 设为 None 以避免引用错误
    CUPY_AVAILABLE = False  # 本行作用: 标记 GPU 不可用
    CUPY_INIT_ERROR = str(exc)  # 本行作用: 记录失败原因


class GPUContextManager:
    """函数作用+运行流程: 统一管理 CuPy 上下文、流与内存池，并在失败时提供回退信息"""

    def __init__(self, stream_count: int, logger: logging.Logger) -> None:
        self.logger = logger  # 本行作用: 保存日志记录器
        self.stream_count = max(1, stream_count)  # 本行作用: 确保至少存在一个 stream
        self.available = CUPY_AVAILABLE  # 本行作用: 保存 GPU 可用标记
        self.failure_reason: Optional[str] = CUPY_INIT_ERROR if CUPY_INIT_ERROR else None  # 本行作用: 保存失败原因
        self.device: Optional[Any] = None  # 本行作用: 保存当前设备
        self.streams: List[Any] = []  # 本行作用: 保存 CUDA stream 列表
        self.memory_pool: Optional[Any] = None  # 本行作用: 保存内存池
        self.device_name: str = "unknown"
        self.compute_capability: str = "unknown"
        self.total_memory_mb: float = 0.0
        if not self.available:  # 本行作用: 若 GPU 不可用直接记录警告
            self.logger.warning("GPU 初始化失败，原因: %s", self.failure_reason)
            return
        try:  # 本行作用: 初始化 CuPy 上下文
            self.device = cp.cuda.Device(0)  # 本行作用: 选择默认设备
            self.device.use()  # 本行作用: 激活设备
            props = self._get_device_properties(self.device)
            self.total_memory_mb = props.get("totalGlobalMem", 0) / (1024 * 1024)
            self.device_name = props.get("name", "unknown")
            self.compute_capability = props.get("compute_capability", "unknown")
            self.logger.info(
                "GPU 设备初始化: name=%s, compute_capability=%s, total_memory=%.2f MB",
                self.device_name,
                self.compute_capability,
                self.total_memory_mb,
            )
            self.streams = [cp.cuda.Stream(non_blocking=True) for _ in range(self.stream_count)]  # 本行作用: 创建流
            self.memory_pool = cp.cuda.MemoryPool()  # 本行作用: 创建内存池
            cp.cuda.set_allocator(self.memory_pool.malloc)  # 本行作用: 指定默认分配器
            self.logger.info("已创建 %s 个 CUDA streams 并启用 CuPy 内存池", len(self.streams))
        except Exception as exc:  # 本行作用: 捕获初始化异常
            self.available = False
            self.failure_reason = str(exc)
            self.streams = []
            self.memory_pool = None
            self.logger.warning("GPU 上下文构建失败，将回退 CPU，原因: %s", self.failure_reason)

    def get_stream(self, index: int) -> Optional[Any]:
        """函数作用+运行流程: 返回指定编号的 CUDA Stream"""
        if not self.available or not self.streams:
            return None
        return self.streams[index % len(self.streams)]

    def alloc_device_array(self, shape: tuple, dtype) -> Optional[Any]:
        """函数作用+运行流程: 使用 CuPy 内存池分配数组"""
        if not self.available:
            return None
        return cp.empty(shape=shape, dtype=dtype)

    def allocate(self, shape: tuple, dtype) -> Optional[Any]:  # 本行作用: 兼容旧接口
        return self.alloc_device_array(shape, dtype)

    def release(self) -> None:
        """函数作用+运行流程: 释放上下文与流资源"""
        if not self.available:
            return
        try:
            cp.cuda.Device().synchronize()
        except Exception:
            pass
        self.streams = []
        if self.memory_pool is not None:
            self.memory_pool.free_all_blocks()
            self.memory_pool = None
        self.available = False
        self.logger.info("GPU 上下文资源释放完成")

    def __del__(self) -> None:
        """函数作用+运行流程: 析构时确保资源清理"""
        try:
            self.release()
        except Exception:
            pass

    def alloc_pinned_host(self, size: int) -> Optional[memoryview]:  # 本行作用: 提供 pinned 内存分配接口（可选）
        if not self.available:
            return None
        buf = cp.cuda.alloc_pinned_memory(size)
        return memoryview(buf)

    def release_pinned_host(self, size: int, buffer: memoryview) -> None:
        """函数作用+运行流程: CuPy pinned 内存由 GC 管理，无需显式回收"""
        return

    @contextmanager
    def using_stream(self, index: int):
        """函数作用+运行流程: 提供 with 语义返回指定流"""
        stream = self.get_stream(index)
        if stream is None:
            yield None
        else:
            with stream:
                yield stream

    @contextmanager
    def using_device_array(self, shape: tuple, dtype):
        """函数作用+运行流程: with 语义分配数组并在退出时自动回收"""
        array = self.alloc_device_array(shape, dtype)
        try:
            yield array
        finally:
            if array is not None:
                del array

    def snapshot_state(self) -> Dict[str, Any]:
        """函数作用+运行流程: 返回当前 GPU 状态信息供日志记录"""
        if not self.available:
            return {"device": "cpu", "reason": self.failure_reason}
        state = {
            "device": "gpu",
            "name": self.device_name,
            "streams": len(self.streams),
            "memory_pool_blocks": self.memory_pool.n_free_blocks if self.memory_pool else 0,
            "total_memory_mb": self.total_memory_mb,
            "compute_capability": self.compute_capability,
        }
        blocks = self.memory_pool.n_free_blocks if self.memory_pool else 0
        if callable(blocks):
            try:
                blocks = blocks()
            except Exception:
                blocks = 0
        state["memory_pool_blocks"] = int(blocks)
        return state

    def _get_device_properties(self, device) -> Dict[str, Any]:
        """内部工具: 兼容不同 CuPy 版本的设备属性读取"""
        props: Dict[str, Any] = {}
        try:
            runtime_props = cp.cuda.runtime.getDeviceProperties(int(device))
            props = dict(runtime_props)
            name = props.get("name")
            if isinstance(name, bytes):
                props["name"] = name.decode("utf-8", errors="ignore")
            major = props.get("major")
            minor = props.get("minor")
            if major is not None and minor is not None:
                props["compute_capability"] = f"{major}.{minor}"
        except Exception:
            try:
                attrs = device.attributes  # type: ignore[attr-defined]
                props = dict(attrs)
                props["name"] = getattr(device, "name", lambda: "unknown")()
                props["compute_capability"] = getattr(device, "compute_capability", "unknown")
                props["totalGlobalMem"] = attrs.get("TOTAL_MEMORY", 0)
            except Exception:
                props = {"name": "unknown", "compute_capability": "unknown", "totalGlobalMem": 0}
        return props
