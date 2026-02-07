# 说明: 本模块负责检测当前运行环境是否为 WSL，并尽可能推断 Windows 主机在 WSL 内可达的 IP
# 重要: 在 WSL 中直接访问 127.0.0.1 只会连接到 WSL 自身而非 Windows 主机，因此需要特殊处理

import logging  # 引入 logging 用于记录检测过程的详细信息
from pathlib import Path  # 引入 Path 便于读取 /proc 与 /etc 配置文件


LOGGER = logging.getLogger("utils.wsl")  # 初始化专用日志记录器，便于统一控制日志输出


def is_wsl() -> bool:
    """
    函数作用: 判定当前 Python 进程是否运行在 WSL 环境中
    运行原理: 检查 /proc/version 是否包含 Microsoft 字样，或目录 /proc/sys/fs/binfmt_misc/WSLInterop 是否存在
    """
    version_path = Path("/proc/version")  # 构造 /proc/version 路径用于读取内核版本信息
    try:
        content = version_path.read_text(encoding="utf-8", errors="ignore") if version_path.exists() else ""  # 尝试读取版本字符串
    except OSError as exc:  # 捕获读取异常以保证函数健壮性
        LOGGER.debug("读取 /proc/version 失败: %s", exc)  # 记录失败原因供定位问题
        content = ""  # 读取失败时降级为空字符串
    if "Microsoft" in content:  # 检查关键字 Microsoft 显示 Windows 内核特征
        LOGGER.debug("检测到 /proc/version 含 Microsoft，推断当前为 WSL 环境")  # 输出调试日志
        return True  # 函数返回 True 表示运行在 WSL 中
    wsl_interop = Path("/proc/sys/fs/binfmt_misc/WSLInterop")  # 构造 WSLInterop 路径用于进一步验证
    if wsl_interop.exists():  # 若特殊文件存在亦可表明当前为 WSL
        LOGGER.debug("检测到 /proc/sys/fs/binfmt_misc/WSLInterop 存在，推断当前为 WSL 环境")  # 输出调试日志
        return True  # 返回 True
    LOGGER.debug("未检测到 WSL 特征，视为常规 Linux 环境")  # 若上述检测都失败则认为不是 WSL
    return False  # 返回 False 表示不在 WSL


def get_windows_host_ip() -> str | None:
    """
    函数作用: 在 WSL 环境下推断 Windows 主机的可访问 IP 地址
    运行原理: 读取 /etc/resolv.conf 获取 DNS nameserver 列表，取第一个记录作为 Windows 主机地址
    注意事项: 若解析失败需要记录详细原因，并提醒用户手动设置或调整网络配置
    """
    resolv_path = Path("/etc/resolv.conf")  # 构造 resolv.conf 路径用于读取 nameserver
    if not resolv_path.exists():  # 若文件不存在无法继续
        LOGGER.warning("未找到 /etc/resolv.conf，无法自动推断 Windows 主机 IP；可尝试手动设置 PG_HOST 环境变量")  # 提示手动处理
        return None  # 返回 None 表示推断失败
    try:
        lines = resolv_path.read_text(encoding="utf-8", errors="ignore").splitlines()  # 读取文件并拆分为行
    except OSError as exc:  # 捕获读取异常
        LOGGER.warning(
            "读取 /etc/resolv.conf 失败，原因: %s。请手动执行 awk '/nameserver/{print $2; exit}' /etc/resolv.conf 获取 IP。", exc
        )  # 提供替代方案
        return None  # 返回 None
    for line in lines:  # 遍历每一行寻找 nameserver
        stripped = line.strip()  # 去除首尾空白便于匹配
        if stripped.startswith("nameserver"):  # 检查是否为 nameserver 配置行
            parts = stripped.split()  # 拆分行内容提取 IP
            if len(parts) >= 2:  # 确保存在 IP 字段
                ip_addr = parts[1]  # 取第二个字段作为 IP 地址
                LOGGER.info("在 /etc/resolv.conf 中发现 nameserver=%s，推断 Windows 主机 IP 为该地址", ip_addr)  # 记录成功消息
                LOGGER.info("提醒: 在 WSL 中访问 Windows 127.0.0.1 会指向 WSL 自身，需改用该 IP 才能访问 Windows 服务")  # 提醒原因
                return ip_addr  # 返回推断出的 IP
    LOGGER.warning(
        "未在 /etc/resolv.conf 中找到 nameserver 配置，无法自动推断 Windows 主机 IP；请手动导出 PG_HOST 或检查网络设置"
    )  # 未找到 nameserver 时输出说明
    return None  # 返回 None 表示推断失败
