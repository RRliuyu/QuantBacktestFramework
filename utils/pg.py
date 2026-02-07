# 说明: PostgreSQL 连通性自检工具，供 CLI 层调用，避免直接依赖 data 层

import logging  # 引入 logging 以记录自检日志
from typing import Dict  # 引入类型提示定义配置字典

import psycopg2  # 引入 psycopg2 建立数据库连接
import psycopg2.extras  # 引入 extras 提供 DictCursor

LOGGER = logging.getLogger("utils.pg")  # 初始化模块级日志记录器


def check_connectivity(pg_config: Dict[str, str]) -> Dict[str, str]:
    """函数作用+运行流程: 用于 CLI 自检模式下验证数据库是否可连接，并返回服务端/客户端地址等信息"""
    required = ["host", "port", "dbname", "user", "password"]  # 本行作用: 定义自检必须提供的字段
    missing = [key for key in required if not pg_config.get(key)]  # 本行作用: 检查是否有缺失字段
    if missing:  # 本行作用: 若存在缺失字段
        raise ValueError(f"数据库自检缺少字段: {missing}")  # 本行作用: 提示调用方补全参数
    LOGGER.info(
        "开始数据库连通性检查: host=%s port=%s db=%s user=%s",
        pg_config["host"],
        pg_config["port"],
        pg_config["dbname"],
        pg_config["user"],
    )  # 本行作用: 输出自检起始日志
    connection = None  # 本行作用: 初始化连接句柄
    try:
        connection = psycopg2.connect(  # 本行作用: 使用新式配置建立连接
            host=pg_config["host"],
            port=pg_config["port"],
            dbname=pg_config["dbname"],
            user=pg_config["user"],
            password=pg_config["password"],
            cursor_factory=psycopg2.extras.DictCursor,
        )  # 本行作用: 建立连接对象
        with connection.cursor() as cursor:  # 本行作用: 创建游标执行自检 SQL
            cursor.execute("SELECT inet_server_addr(), inet_client_addr(), version();")  # 本行作用: 查询服务端/客户端地址及版本
            server_addr, client_addr, version = cursor.fetchone()  # 本行作用: 获取查询结果
        LOGGER.info(
            "数据库连通性检查通过: server_addr=%s client_addr=%s version=%s",
            server_addr,
            client_addr,
            version.split()[0] if version else "unknown",
        )  # 本行作用: 输出检查结果摘要
        return {
            "server_addr": server_addr,
            "client_addr": client_addr,
            "version": version,
        }  # 本行作用: 返回包含详细信息的结果字典
    finally:
        if connection is not None:  # 本行作用: 确保连接在自检结束时关闭
            connection.close()  # 本行作用: 释放连接资源
