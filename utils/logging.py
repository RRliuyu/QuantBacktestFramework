# 整体运行逻辑: 提供统一的日志初始化工具，支持人类可读控制台输出与 JSON 结构化文件输出，并注入 run_id 等上下文字段
import json  # 本行作用: 引入 json 模块以便将日志记录序列化为 JSON
import logging  # 本行作用: 引入 logging 模块以使用标准日志 API
from pathlib import Path  # 本行作用: 引入 Path 以安全处理文件路径
from typing import Any, Dict  # 本行作用: 引入类型提示帮助理解元数据结构


class JsonLogHandler(logging.Handler):
    """函数作用+运行流程: 自定义日志处理器，将日志记录按行写入 JSON 文件，附带固定元数据字段"""

    def __init__(self, log_file: str, metadata: Dict[str, Any]) -> None:
        """函数作用+运行流程: 初始化 JSON 处理器、创建目标文件并缓存元数据"""
        super().__init__()  # 本行作用: 初始化基类 Handler
        self._log_path = Path(log_file)  # 本行作用: 将日志文件路径转换为 Path
        self._log_path.parent.mkdir(parents=True, exist_ok=True)  # 本行作用: 确保日志目录存在
        self._stream = self._log_path.open("a", encoding="utf-8")  # 本行作用: 以追加方式打开文件流
        self._metadata = metadata  # 本行作用: 保存固定的日志元数据字段

    def emit(self, record: logging.LogRecord) -> None:
        """函数作用+运行流程: 将单条日志记录转换为 JSON 并写入文件"""
        try:  # 本行作用: 捕获写入过程中可能出现的异常
            payload = {  # 本行作用: 构建日志字典
                "message": record.getMessage(),  # 本行作用: 获取日志消息
                "level": record.levelname,  # 本行作用: 记录日志等级
                "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S.%fZ"),  # 本行作用: 格式化时间戳
            }  # 本行作用: 结束字典构建
            payload.update(self._metadata)  # 本行作用: 合并固定元数据字段
            if record.__dict__.get("extra_json"):  # 本行作用: 判断是否提供附加 JSON 数据
                payload["extra"] = record.__dict__["extra_json"]  # 本行作用: 写入附加字段
            self._stream.write(json.dumps(payload, ensure_ascii=False) + "\n")  # 本行作用: 写入 JSON 行
            self._stream.flush()  # 本行作用: 立即刷新缓冲
        except Exception:  # 本行作用: 捕获所有异常避免中断主流程
            self.handleError(record)  # 本行作用: 调用基类错误处理逻辑

    def close(self) -> None:
        """函数作用+运行流程: 关闭文件句柄并释放资源"""
        self.acquire()  # 本行作用: 获取线程锁
        try:  # 本行作用: 确保关闭过程安全
            if not self._stream.closed:  # 本行作用: 判断文件是否已关闭
                self._stream.close()  # 本行作用: 关闭文件
            super().close()  # 本行作用: 调用基类关闭逻辑
        finally:  # 本行作用: 无论如何释放锁
            self.release()  # 本行作用: 释放线程锁


def setup_logging(
    log_level: str,
    log_file: str,
    metadata: Dict[str, Any],
) -> logging.Logger:
    """函数作用+运行流程: 初始化日志记录器，校验参数，创建控制台与 JSON 文件处理器"""
    if not log_level:  # 本行作用: 校验日志等级是否提供
        raise ValueError("缺少日志等级参数，请使用 --log-level 指定")  # 本行作用: 抛出缺失提示
    if not log_file:  # 本行作用: 校验日志文件是否提供
        raise ValueError("缺少日志文件路径，请使用 --log-file 指定")  # 本行作用: 抛出缺失提示
    required_meta = ["run_id", "version", "device_route", "fallback_reason", "data_source_summary", "timing_sections"]  # 本行作用: 定义必备元数据字段
    for field in required_meta:  # 本行作用: 遍历必需字段
        if field not in metadata:  # 本行作用: 检查元数据中是否存在当前字段
            raise ValueError(f"日志元数据缺失字段: {field}")  # 本行作用: 提示缺失元数据
    logger = logging.getLogger(f"quant_backtest_framework_{metadata['run_id']}")  # 本行作用: 根据 run_id 创建独立记录器
    logger.setLevel(getattr(logging, str(log_level).upper()))  # 本行作用: 将日志等级字符串转换为枚举
    logger.handlers.clear()  # 本行作用: 清理旧处理器避免重复输出
    human_formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")  # 本行作用: 定义人类可读日志格式
    stream_handler = logging.StreamHandler()  # 本行作用: 创建控制台输出处理器
    stream_handler.setFormatter(human_formatter)  # 本行作用: 绑定格式化器
    logger.addHandler(stream_handler)  # 本行作用: 注册控制台处理器
    json_handler = JsonLogHandler(log_file=log_file, metadata=metadata)  # 本行作用: 创建 JSON 文件处理器
    logger.addHandler(json_handler)  # 本行作用: 注册 JSON 处理器
    logger.debug("日志系统初始化完成，metadata=%s", json.dumps(metadata, ensure_ascii=False))  # 本行作用: 输出调试信息确认元数据
    return logger  # 本行作用: 返回配置完成的记录器
