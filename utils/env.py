# 说明: 本模块集中处理环境变量读取与 PostgreSQL 连接配置合并逻辑，确保日志可追踪每一步来源
# 重要: 按优先级合并 CLI/环境变量/YAML/WSL 检测，不允许静态写死 127.0.0.1 等地址

import logging  # 引入 logging 以便在配置解析过程中输出详细日志
import os  # 引入 os 用于读取环境变量
from typing import Dict, Optional, Tuple  # 引入类型注解提升代码可读性

from utils.wsl import get_windows_host_ip, is_wsl  # 引入 WSL 工具用于自动探测 Windows 主机 IP


LOGGER = logging.getLogger("utils.env")  # 初始化模块级日志记录器，方便统一控制日志等级


def get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    """
    函数作用: 统一读取环境变量并在日志中记录命中情况，便于排查配置来源
    参数说明:
        name: 目标环境变量名称，例如 PG_HOST
        default: 未命中环境变量时返回的默认值，可为 None
    """
    raw_value = os.getenv(name)  # 读取环境变量原始值
    if raw_value is None:  # 若变量不存在
        LOGGER.info("环境变量 %s 未命中，使用默认值 %s", name, default)  # 记录未命中情况
        return default  # 返回默认值
    value = raw_value.strip()  # 去除首尾空白，保证后续逻辑安全
    if not value:  # 若变量存在但内容为空
        LOGGER.info("环境变量 %s 命中但为空字符串，使用默认值 %s", name, default)  # 输出提示
        return default  # 返回默认值
    # 针对敏感信息进行脱敏显示，避免在日志中泄露密码等内容
    masked = "***" if any(token in name.upper() for token in ("PASS", "SECRET", "KEY")) else value  # 判断是否需要脱敏
    LOGGER.info("环境变量 %s 命中，取值 %s", name, masked)  # 记录命中情况
    return value  # 返回处理后的值


def build_pg_config(
    cli_args: Dict[str, Optional[str]],
    yaml_cfg: Dict[str, Dict[str, Optional[str]]],
    *,
    include_trace: bool = False,
) -> Dict[str, Optional[str]] | Tuple[Dict[str, Optional[str]], Dict[str, str]]:
    """
    函数作用: 按优先级合并 PostgreSQL 连接参数，确保来源可追踪且安全
    参数说明:
        cli_args: 来自 CLI 的平铺字典，例如 {"pg_host": "..."}
        yaml_cfg: 来自 YAML 的嵌套字典，例如 {"pg": {"host": "..."}}
    返回值:
        包含 host/port/dbname/user/password/schema 键的配置字典
    """
    trace: Dict[str, str] = {}  # 本行作用: 初始化来源跟踪字典，用于记录每个字段的命中路径

    yaml_sections = []
    if isinstance(yaml_cfg, dict):  # 预先收集 YAML 中可能的配置段
        for section_name in ("pg", "database"):
            section = yaml_cfg.get(section_name)
            if isinstance(section, dict):
                yaml_sections.append((section_name, section))

    def _resolve_field(cli_aliases, env_name, yaml_keys, trace_key) -> Optional[str]:
        """内部工具: 按 CLI -> 环境变量 -> YAML 顺序解析字段，并记录来源标签"""
        for alias in cli_aliases:  # 遍历所有 CLI 参数别名
            if alias in cli_args and cli_args[alias] is not None:  # 判断别名是否在 CLI 中出现
                candidate = str(cli_args[alias]).strip()  # 统一格式为去首尾空格的字符串
                if candidate:  # 确保 CLI 值非空
                    trace[trace_key] = "cli"  # 记录字段来源为 CLI
                    LOGGER.info("CLI 参数 %s 命中，优先使用该值", alias)  # 输出来源日志
                    return candidate  # 返回 CLI 提供的值
        env_value = get_env(env_name, default=None) if env_name else None  # 尝试读取环境变量
        if env_value:  # 若命中环境变量
            trace[trace_key] = "env"  # 记录来源为环境变量
            return env_value  # 返回环境变量值
        yaml_key_candidates = (
            (yaml_keys,) if isinstance(yaml_keys, str) else tuple(yaml_keys)
        )  # 允许针对不同 section 提供多个键名
        for section_name, yaml_section in yaml_sections:  # 依次检查 pg/database 等配置段
            for yaml_key in yaml_key_candidates:  # 支持 db 与 dbname、pass 与 password 等写法
                yaml_value = yaml_section.get(yaml_key)  # 提取 YAML 对应键
                if yaml_value is None:
                    continue
                if not str(yaml_value).strip():
                    continue
                trace[trace_key] = f"yaml[{section_name}]"  # 记录来源并标注具体 section
                LOGGER.info(
                    "YAML 配置 %s.%s 命中，使用该值",
                    section_name,
                    yaml_key,
                )  # 输出来源日志
                return str(yaml_value).strip()  # 返回 YAML 值
        return None  # 若三种来源都未命中则返回 None

    host = _resolve_field(["pg_host", "host"], "PG_HOST", "host", "host")  # 解析 host 字段
    port = _resolve_field(["pg_port", "port"], "PG_PORT", "port", "port")  # 解析 port 字段
    dbname = _resolve_field(
        ["pg_db", "dbname", "database"],
        "PG_DB",
        ("db", "dbname"),
        "dbname",
    )  # 解析 dbname 字段
    user = _resolve_field(["pg_user", "user", "username"], "PG_USER", "user", "user")  # 解析 user 字段
    password = _resolve_field(
        ["pg_pass", "password"],
        "PG_PASS",
        ("pass", "password"),
        "password",
    )  # 解析 password 字段
    schema = _resolve_field(["pg_schema", "schema"], "PG_SCHEMA", "schema", "schema")  # 解析 schema 字段，可为空

    auto_detect_raw = _resolve_field(
        ["pg_auto_detect_wsl", "auto_detect_wsl"],
        "",
        "auto_detect_wsl",
        "_auto_detect",
    )  # 解析自动探测开关（允许为空字符串）
    auto_detect_enabled = str(auto_detect_raw).lower() in {"true", "1", "yes"} if auto_detect_raw is not None else False  # 将开关转为布尔

    if not host and auto_detect_enabled:  # 若 host 为空且用户启用了自动探测
        if is_wsl():  # 确认当前运行环境为 WSL
            LOGGER.info("已启用 WSL 自动探测，尝试从 /etc/resolv.conf 推断 Windows 主机 IP")  # 提示用户当前行为
            detected_ip = get_windows_host_ip()  # 调用工具函数推断 Windows 主机地址
            if detected_ip:  # 若成功解析到 IP
                host = detected_ip  # 使用解析到的 IP 作为 host
                trace["host"] = "wsl_auto"  # 更新来源为 WSL 自动探测
            else:  # 若未解析到 IP
                LOGGER.warning("WSL 自动探测未获取到 IP，请参考 README 的 WSL 章节手动设置 PG_HOST")  # 提示用户手动处理
        else:  # 非 WSL 环境
            LOGGER.info("检测到当前环境非 WSL，忽略 --pg-auto-detect-wsl 开关")  # 说明忽略原因

    config = {
        "host": host,  # 汇总 host
        "port": port,  # 汇总 port
        "dbname": dbname,  # 汇总 dbname
        "user": user,  # 汇总 user
        "password": password,  # 汇总 password
        "schema": schema,  # 汇总 schema
    }  # 构建最终配置字典

    required_keys = ["host", "port", "dbname", "user", "password"]  # 定义必须填写的关键字段
    missing_keys = [key for key in required_keys if not config.get(key)]  # 检查是否存在缺失项
    if missing_keys:  # 若有缺失字段
        LOGGER.error("PostgreSQL 配置缺失字段: %s，请通过 CLI/环境变量/YAML 补充完整", missing_keys)  # 在日志中输出错误提示
        raise ValueError(f"PostgreSQL 配置缺失字段: {missing_keys}")  # 抛出异常提醒调用方

    LOGGER.info(
        "PostgreSQL 参数来源汇总: host=%s port=%s dbname=%s user=%s schema=%s",
        trace.get("host", "unknown"),
        trace.get("port", "unknown"),
        trace.get("dbname", "unknown"),
        trace.get("user", "unknown"),
        trace.get("schema", "unknown"),
    )  # 输出来源汇总日志，帮助快速定位配置链路

    if include_trace:  # 若调用方需要来源映射
        return config, trace  # 返回配置与来源字典
    return config  # 默认仅返回配置
