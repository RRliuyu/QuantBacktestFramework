# 说明: 提供统一的版本号读取接口，避免模块间交叉依赖

from pathlib import Path  # 引入 Path 处理版本文件路径

VERSION_PATH = Path(__file__).resolve().parents[1] / "VERSION"  # 本行作用: 计算版本号文件路径


def load_version() -> str:
    """函数作用+运行流程: 读取 VERSION 文件，若不存在则返回 unknown"""
    return VERSION_PATH.read_text(encoding="utf-8").strip() if VERSION_PATH.exists() else "unknown"


VERSION = load_version()  # 本行作用: 缓存当前版本号
