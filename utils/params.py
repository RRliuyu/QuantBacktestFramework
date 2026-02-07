# 整体运行逻辑: 负责加载 YAML 配置与 CLI 覆盖值，合并 PostgreSQL 配置并生成 run_id 与最终参数快照
import json  # 本行作用: 引入 json 模块以输出结构化快照
import logging  # 本行作用: 引入 logging 记录来源与生成信息
from datetime import datetime  # 本行作用: 引入 datetime 用于生成带时间戳的 run_id
from typing import Any, Dict, List, Tuple  # 本行作用: 引入类型提示提升可读性

from utils.config_io import deep_merge as _deep_merge  # 本行作用: 引入共享深度合并工具
from utils.config_io import load_yaml_config as _load_yaml_config  # 本行作用: 引入共享配置加载工具
from utils.env import build_pg_config  # 本行作用: 引入 PG 配置合并工具
from utils.version import VERSION  # 本行作用: 引入统一版本号

PLACEHOLDER_VALUE = "SET_BY_CLI"  # 本行作用: 定义占位符常量用于校验
LOGGER = logging.getLogger("utils.params")  # 本行作用: 初始化日志记录器

def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """函数作用+运行流程: 加载指定 YAML 配置文件并返回字典"""
    return _load_yaml_config(
        config_path,
        allow_missing=False,
        allow_empty=False,
        missing_message="未提供配置文件路径，请使用 --config-path 并参考 --help",
        empty_message=f"配置文件为空: {config_path}，请参考 --help 补全参数",
        not_found_message=f"配置文件不存在: {config_path}，请检查路径或使用 --help",
    )  # 本行作用: 交由共享实现处理并保留原有报错信息


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 深度合并基础配置与覆盖配置"""
    return _deep_merge(base, override)  # 本行作用: 交由共享实现处理


def detect_placeholders(node: Any, path: str = "") -> List[str]:
    """函数作用+运行流程: 递归检查配置中是否仍存在占位符或空值"""
    issues: List[str] = []  # 本行作用: 初始化问题列表
    if isinstance(node, dict):  # 本行作用: 判断当前节点是否为字典
        for key, value in node.items():  # 本行作用: 遍历字典元素
            child_path = f"{path}.{key}" if path else key  # 本行作用: 构建路径字符串
            issues.extend(detect_placeholders(value, child_path))  # 本行作用: 递归处理子节点
    elif isinstance(node, list):  # 本行作用: 判断节点是否为列表
        for index, value in enumerate(node):  # 本行作用: 遍历列表元素
            child_path = f"{path}[{index}]"  # 本行作用: 构建列表路径
            issues.extend(detect_placeholders(value, child_path))  # 本行作用: 递归处理列表
    else:  # 本行作用: 处理标量值
        if node is None or node == PLACEHOLDER_VALUE:  # 本行作用: 判断是否为占位值
            issues.append(path)  # 本行作用: 记录问题路径
    return issues  # 本行作用: 返回问题列表


def generate_run_id(prefix: str) -> str:
    """函数作用+运行流程: 基于时间戳与前缀生成唯一 run_id"""
    if not prefix:  # 本行作用: 校验前缀是否提供
        raise ValueError("生成 run_id 需要提供前缀参数，请检查 CLI 输入")  # 本行作用: 提示缺失前缀
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")  # 本行作用: 生成 UTC 时间戳
    return f"{prefix}-{timestamp}"  # 本行作用: 返回拼接后的 run_id


def resolve_parameters(config_path: str, cli_params: Dict[str, Any], run_prefix: str) -> Tuple[str, Dict[str, Any]]:
    """函数作用+运行流程: 加载 YAML 与 CLI 参数、合并 PG 配置并输出带脱敏快照的最终参数"""
    yaml_config = load_yaml_config(config_path)  # 本行作用: 读取 YAML 配置
    try:
        pg_result = build_pg_config(cli_params, yaml_config, include_trace=True)  # 本行作用: 合并 PG 配置并记录来源
    except ValueError as exc:
        raise ValueError(f"{exc}；请参考 README 的《WSL 访问 Windows 本机 PostgreSQL》章节配置网络访问") from exc  # 本行作用: 提示用户参考文档
    if isinstance(pg_result, tuple):  # 本行作用: 解析返回值是否包含来源
        pg_config, pg_trace = pg_result  # 本行作用: 解包配置与来源
    else:
        pg_config, pg_trace = pg_result, {}  # 本行作用: 兼容无来源形式

    merged_config = deep_merge(yaml_config, cli_params)  # 本行作用: 合并 YAML 与 CLI 覆盖
    merged_config.setdefault("pg", {}).update(pg_config)  # 本行作用: 在配置中写入 PG 结果
    merged_config.setdefault("database", {}).update(  # 本行作用: 同步 PG 配置到 database 段落
        {
            "host": pg_config["host"],
            "port": pg_config["port"],
            "dbname": pg_config["dbname"],
            "user": pg_config["user"],
            "password": pg_config["password"],
            "schema": pg_config.get("schema"),
        }
    )

    required_pg = ["host", "port", "dbname", "user"]  # 本行作用: 定义必须具有的 PG 关键字段
    missing_pg = [field for field in required_pg if not pg_config.get(field)]  # 本行作用: 检查关键字段是否缺失
    if missing_pg:  # 本行作用: 若存在缺失字段
        raise ValueError(
            f"PostgreSQL 关键参数缺失: {missing_pg}；请参考 README 的《WSL 访问 Windows 本机 PostgreSQL》章节配置网络与凭证"
        )  # 本行作用: 引导用户参考文档补齐配置

    run_id = generate_run_id(run_prefix)  # 本行作用: 生成带前缀的 run_id
    version = VERSION  # 本行作用: 读取版本
    LOGGER.info(
        "参数整合完成: run_id=%s version=%s pg_host_source=%s",
        run_id,
        version,
        pg_trace.get("host", "unknown"),
    )  # 本行作用: 日志记录 run_id、版本及 host 来源路径

    metadata = {  # 本行作用: 构造元数据字典
        "run_id": run_id,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "version": version,
    }  # 本行作用: 包含 run_id 与生成时间
    merged_config.setdefault("metadata", {}).update(metadata)  # 本行作用: 将元数据写入配置

    sanitized_pg = pg_config.copy()  # 本行作用: 脱敏 PG 配置用于输出
    if sanitized_pg.get("password"):
        sanitized_pg["password"] = "***"  # 本行作用: 将密码替换为星号
    snapshot_config = json.loads(json.dumps(merged_config))  # 本行作用: 通过序列化深拷贝配置
    snapshot_config.setdefault("pg", {}).update(sanitized_pg)  # 本行作用: 写入脱敏 PG 配置
    snapshot_config.setdefault("database", {}).update(
        {
            "host": sanitized_pg["host"],
            "port": sanitized_pg["port"],
            "dbname": sanitized_pg["dbname"],
            "user": sanitized_pg["user"],
            "password": sanitized_pg["password"],
            "schema": sanitized_pg.get("schema"),
        }
    )  # 本行作用: 同步脱敏信息到数据库段落
    LOGGER.info(
        "PostgreSQL 参数来源: host=%s port=%s dbname=%s user=%s schema=%s",
        pg_trace.get("host", "unknown"),
        pg_trace.get("port", "unknown"),
        pg_trace.get("dbname", "unknown"),
        pg_trace.get("user", "unknown"),
        pg_trace.get("schema", "unknown"),
    )  # 本行作用: 在日志中记录所有字段来源
    snapshot = json.dumps(snapshot_config, ensure_ascii=False, indent=2)  # 本行作用: 序列化脱敏配置供人类阅读
    print("参数快照(JSON, 已脱敏):")  # 本行作用: 输出提示说明快照已脱敏
    print(snapshot)  # 本行作用: 打印脱敏后的快照
    return run_id, merged_config  # 本行作用: 返回 run_id 与完整配置供后续使用
