# 整体运行逻辑: 提供 PostgreSQL 数据加载与缓存能力，支持从环境变量或 CLI 配置建立连接并按股票视图批量拉取数据
import hashlib  # 本行作用: 引入 hashlib 以计算数据哈希用于缓存命名
import json  # 本行作用: 引入 json 用于生成缓存元数据
import logging  # 本行作用: 引入 logging 以记录运行信息
import os  # 本行作用: 引入 os 以读取环境变量
from pathlib import Path  # 本行作用: 引入 Path 方便处理文件路径
from typing import Dict, Iterable, List, Tuple  # 本行作用: 引入类型提示描述参数与返回值

import pandas as pd  # 本行作用: 引入 pandas 处理表格数据
import psycopg2  # 本行作用: 引入 psycopg2 建立 PostgreSQL 连接
import psycopg2.extras  # 本行作用: 引入 extras 提供 DictCursor

LOGGER = logging.getLogger("quant_backtest_framework.data.db")  # 本行作用: 初始化模块级日志记录器

REQUIRED_ENV_VARS = ["PG_HOST", "PG_PORT", "PG_DB", "PG_USER", "PG_PASS"]  # 本行作用: 定义必须存在的环境变量列表
ALIASES = {
    "PG_HOST": ["pg_host", "host"],
    "PG_PORT": ["pg_port", "port"],
    "PG_DB": ["pg_db", "dbname", "database"],
    "PG_USER": ["pg_user", "user", "username"],
    "PG_PASS": ["pg_pass", "password", "pass"],
}


def _extract_from_cli(cli_params: Dict[str, str], target: str) -> str:
    """辅助函数: 支持多种键名读取数据库配置"""
    for key in [target.lower()] + ALIASES.get(target, []):
        if key in cli_params and cli_params[key]:
            return str(cli_params[key])
    return ""


def build_db_config(cli_params: Dict[str, str]) -> Dict[str, str]:
    """函数作用+运行流程: 综合环境变量与 CLI 参数构造数据库连接字典，优先使用 CLI 值，缺失时报错"""
    config: Dict[str, str] = {}  # 本行作用: 初始化配置字典
    for key in REQUIRED_ENV_VARS:  # 本行作用: 遍历必要环境变量
        value = _extract_from_cli(cli_params, key)  # 本行作用: 先尝试从 CLI/YAML 获取
        if not value:  # 本行作用: 若未获取到则尝试环境变量
            env_value = os.getenv(key)
            if env_value:
                value = env_value
        if value:
            config[key] = value
    missing = [key for key in REQUIRED_ENV_VARS if key not in config or not config[key]]  # 本行作用: 查找缺失字段
    if missing:  # 本行作用: 如果存在缺失字段
        raise ValueError(f"数据库连接信息缺失: {missing}，请通过环境变量或 CLI 参数提供")  # 本行作用: 抛出异常提醒补充信息
    return config  # 本行作用: 返回完整配置


def create_pg_connection(config: Dict[str, str]):
    """函数作用+运行流程: 基于配置创建 PostgreSQL 连接并开启自动提交"""
    safe_info = {
        "host": config.get("PG_HOST"),
        "port": config.get("PG_PORT"),
        "db": config.get("PG_DB"),
        "user": config.get("PG_USER"),
    }
    LOGGER.info(
        "尝试连接 PostgreSQL: host=%s port=%s db=%s user=%s",
        safe_info["host"],
        safe_info["port"],
        safe_info["db"],
        safe_info["user"],
    )
    try:
        conn = psycopg2.connect(  # 本行作用: 使用 psycopg2 建立数据库连接
            host=config["PG_HOST"],  # 本行作用: 设置主机地址
            port=config["PG_PORT"],  # 本行作用: 设置端口
            dbname=config["PG_DB"],  # 本行作用: 设置数据库名
            user=config["PG_USER"],  # 本行作用: 设置用户名
            password=config["PG_PASS"],  # 本行作用: 设置密码
            cursor_factory=psycopg2.extras.DictCursor,  # 本行作用: 使用 DictCursor 方便列名访问
        )  # 本行作用: 完成连接对象构造
    except Exception as exc:
        LOGGER.exception(
            "数据库连接失败: host=%s port=%s db=%s user=%s 错误=%s",
            safe_info["host"],
            safe_info["port"],
            safe_info["db"],
            safe_info["user"],
            exc,
        )
        raise
    LOGGER.info(
        "数据库连接成功: host=%s port=%s db=%s user=%s",
        safe_info["host"],
        safe_info["port"],
        safe_info["db"],
        safe_info["user"],
    )
    conn.autocommit = True  # 本行作用: 打开自动提交避免显式事务控制
    return conn  # 本行作用: 返回连接对象



def load_stocklist_metadata(conn, logger: logging.Logger) -> pd.DataFrame:
    """函数作用+运行流程: 查询 public.Stocklist 获取行业与板块元数据并返回 DataFrame"""
    sql = 'SELECT ts_code, industry, market, list_date, area FROM "public"."Stocklist"'  # 本行作用: 使用双引号保留大小写
    with conn.cursor() as cur:  # 本行作用: 创建游标执行查询
        cur.execute(sql)  # 本行作用: 执行 SQL
        rows = cur.fetchall()  # 本行作用: 获取所有结果
    df = pd.DataFrame(rows, columns=["ts_code", "industry", "market", "list_date", "area"])  # 本行作用: 将结果转换为 DataFrame
    logger.info("Stocklist 元数据加载完成，共 %s 条记录", len(df))  # 本行作用: 记录加载结果
    return df  # 本行作用: 返回元数据 DataFrame


def _build_cache_path(cache_dir: Path, ts_code: str, run_id: str, query_hash: str) -> Path:
    """函数作用+运行流程: 构造包含 run_id 与查询哈希的缓存文件路径"""
    cache_dir.mkdir(parents=True, exist_ok=True)  # 本行作用: 确保缓存目录存在
    filename = f"{run_id}_{ts_code}_{query_hash}.parquet"  # 本行作用: 组合缓存文件名
    return cache_dir / filename  # 本行作用: 返回完整路径


def _hash_query_params(params: Dict[str, str]) -> str:
    """函数作用+运行流程: 将查询参数序列化并计算 SHA256 哈希"""
    serialized = json.dumps(params, sort_keys=True).encode("utf-8")  # 本行作用: 将参数排序并序列化为字节
    return hashlib.sha256(serialized).hexdigest()  # 本行作用: 返回哈希值


def fetch_stock_data(
    conn,
    ts_code: str,
    cache_dir: Path,
    run_id: str,
    logger: logging.Logger,
    schema: str = "public",
) -> pd.DataFrame:
    """函数作用+运行流程: 拉取单只股票的复权数据，若缓存存在则直接读取"""
    params = {"ts_code": ts_code}  # 本行作用: 构建查询参数
    query_hash = _hash_query_params(params)  # 本行作用: 计算参数哈希
    cache_path = _build_cache_path(cache_dir, ts_code, run_id, query_hash)  # 本行作用: 生成缓存路径
    if cache_path.exists():  # 本行作用: 判断缓存是否存在
        logger.info("使用缓存数据: %s", cache_path)  # 本行作用: 输出缓存命中日志
        df = pd.read_parquet(cache_path)  # 本行作用: 读取缓存文件
        if "pre_close" not in df.columns:  # 本行作用: 兼容旧缓存缺少昨收字段
            df["pre_close"] = df["close"].shift(1)  # 本行作用: 追加昨收列供涨跌停检查
        return _normalize_market_data(df)  # 本行作用: 返回缓存数据
    core_symbol = ts_code.split(".")[0]  # 本行作用: 提取 6 位代码
    view_name = f"\"{schema}\".\"mv_qfq_{core_symbol}\""  # 本行作用: 使用 schema+物化视图名称
    sql = (
        f"SELECT trade_date, open, high, low, close, vol, amount, adj_factor "
        f"FROM {view_name} ORDER BY trade_date"
    )  # 本行作用: 构建查询语句
    with conn.cursor() as cur:  # 本行作用: 创建游标
        cur.execute(sql)  # 本行作用: 执行查询
        rows = cur.fetchall()  # 本行作用: 取出全部数据
    df = pd.DataFrame(
        rows,
        columns=[
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "vol",
            "amount",
            "adj_factor",
        ],
    )  # 本行作用: 构造 DataFrame 并命名列
    df["pre_close"] = df["close"].shift(1)  # 本行作用: 计算昨收供涨跌停顺延逻辑使用
    if df.empty:  # 本行作用: 判断数据是否为空
        logger.warning("股票 %s 数据为空", ts_code)  # 本行作用: 输出警告
        return df  # 本行作用: 返回空 DataFrame
    df["trade_date"] = pd.to_datetime(df["trade_date"], utc=True)  # 本行作用: 将交易日期转为 datetime64
    df.sort_values("trade_date", inplace=True)  # 本行作用: 确保按照日期排序
    normalized_df = _normalize_market_data(df)
    cache_path.parent.mkdir(parents=True, exist_ok=True)  # 本行作用: 确保缓存目录存在
    normalized_df.to_parquet(cache_path, index=False)  # 本行作用: 写入 Parquet 文件作为缓存
    logger.info(
        "缓存写入完成: %s，记录数=%s，日期范围=%s~%s",
        cache_path,
        len(normalized_df),
        normalized_df["trade_date"].min(),
        normalized_df["trade_date"].max(),
    )  # 本行作用: 记录缓存写入日志
    return normalized_df  # 本行作用: 返回数据


def _normalize_market_data(df: pd.DataFrame) -> pd.DataFrame:
    """辅助函数: 将行情数值列统一转换为 float，避免 Decimal 与 numpy 计算冲突"""
    numeric_cols = ["open", "high", "low", "close", "vol", "amount", "adj_factor", "pre_close"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
    return df


def fetch_batch_stock_data(
    conn,
    ts_codes: Iterable[str],
    cache_dir: Path,
    run_id: str,
    logger: logging.Logger,
    schema: str = "public",
) -> Dict[str, pd.DataFrame]:
    """函数作用+运行流程: 对多只股票执行数据拉取并打印记录数与时间范围"""
    results: Dict[str, pd.DataFrame] = {}  # 本行作用: 初始化结果字典
    for ts_code in ts_codes:  # 本行作用: 遍历每只股票
        df = fetch_stock_data(conn, ts_code, cache_dir, run_id, logger, schema=schema)  # 本行作用: 调用单股数据拉取
        if df.empty:  # 本行作用: 判断数据是否为空
            logger.warning("股票 %s 无数据，跳过记录统计", ts_code)  # 本行作用: 输出警告
            continue  # 本行作用: 跳过当前股票
        logger.info(
            "股票 %s 拉取完成: 记录数=%s，日期范围=%s~%s",
            ts_code,
            len(df),
            df['trade_date'].min(),
            df['trade_date'].max(),
        )  # 本行作用: 输出数据统计信息
        results[ts_code] = df  # 本行作用: 将数据保存到结果字典
    return results  # 本行作用: 返回所有股票数据
