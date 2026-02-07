# 整体运行逻辑: 根据不同的运行模式筛选股票池，支持行业、自定义 SQL、单支与多支配置，并记录最终列表
import logging  # 本行作用: 引入 logging 用于输出筛选日志
from typing import Iterable, List, Optional  # 本行作用: 引入类型提示描述函数参数

import pandas as pd  # 本行作用: 引入 pandas 以便对 Stocklist 进行筛选


def _filter_by_industry(stocklist: pd.DataFrame, industries: Iterable[str]) -> List[str]:
    """函数作用+运行流程: 根据行业列表筛选股票代码"""
    industry_set = {item.strip() for item in industries if item}  # 本行作用: 清洗行业字符串集合
    if not industry_set:  # 本行作用: 检查集合是否为空
        raise ValueError("行业列表为空，请通过 --industry 指定至少一个行业")  # 本行作用: 抛出异常提示
    subset = stocklist[stocklist["industry"].isin(industry_set)]  # 本行作用: 根据行业过滤
    return subset["ts_code"].tolist()  # 本行作用: 返回股票代码列表


def _filter_by_symbols(symbols: Iterable[str]) -> List[str]:
    """函数作用+运行流程: 清洗并返回股票代码列表"""
    cleaned = [symbol.strip() for symbol in symbols if symbol]  # 本行作用: 去除空白并过滤空字符串
    if not cleaned:  # 本行作用: 检查结果是否为空
        raise ValueError("股票代码列表为空，请通过 --symbols 提供至少一个 ts_code")  # 本行作用: 抛出异常提醒
    return cleaned  # 本行作用: 返回清洗后的列表


def _filter_by_custom_sql(conn, sql: str) -> List[str]:
    """函数作用+运行流程: 通过自定义 SQL 获取股票列表"""
    if not sql:  # 本行作用: 校验 SQL 是否提供
        raise ValueError("未提供自定义 SQL，请使用 --custom-sql 指定过滤语句")  # 本行作用: 抛出异常
    with conn.cursor() as cur:  # 本行作用: 创建数据库游标
        cur.execute(sql)  # 本行作用: 执行自定义 SQL
        rows = cur.fetchall()  # 本行作用: 获取查询结果
    ts_codes = [row[0] for row in rows]  # 本行作用: 抽取第一列作为 ts_code
    if not ts_codes:  # 本行作用: 检查结果是否为空
        raise ValueError("自定义 SQL 未返回任何股票，请检查查询条件")  # 本行作用: 抛出异常提示
    return ts_codes  # 本行作用: 返回股票列表


def select_universe(
    mode: str,
    stocklist: pd.DataFrame,
    logger: logging.Logger,
    industries: Optional[Iterable[str]] = None,
    symbols: Optional[Iterable[str]] = None,
    custom_sql: Optional[str] = None,
    conn=None,
) -> List[str]:
    """函数作用+运行流程: 根据模式选择股票池并记录日志"""
    if not mode:  # 本行作用: 校验模式是否提供
        raise ValueError("未指定股票池模式，请通过 --universe 提供 full/industry/custom/single/multi")  # 本行作用: 抛出异常
    normalized_mode = mode.lower()  # 本行作用: 标准化模式字符串
    if normalized_mode == "full":  # 本行作用: 检测 full 模式
        universe = stocklist["ts_code"].tolist()  # 本行作用: 全量返回所有股票
    elif normalized_mode == "industry":  # 本行作用: 检测 industry 模式
        universe = _filter_by_industry(stocklist, industries or [])  # 本行作用: 根据行业筛选
    elif normalized_mode == "custom":  # 本行作用: 检测 custom 模式
        if conn is None:  # 本行作用: 校验数据库连接
            raise ValueError("执行自定义 SQL 需要数据库连接，请确保已创建连接")  # 本行作用: 抛出异常
        universe = _filter_by_custom_sql(conn, custom_sql or "")  # 本行作用: 调用 SQL 过滤
    elif normalized_mode == "single":  # 本行作用: 检测 single 模式
        codes = _filter_by_symbols(symbols or [])  # 本行作用: 解析单支代码
        if len(codes) != 1:  # 本行作用: 单股模式必须仅有一支股票
            raise ValueError("single 模式必须提供且仅提供一个 ts_code")  # 本行作用: 抛出异常
        universe = codes  # 本行作用: 使用单支列表
    elif normalized_mode == "multi":  # 本行作用: 检测 multi 模式
        universe = _filter_by_symbols(symbols or [])  # 本行作用: 解析多支代码
    else:  # 本行作用: 非法模式分支
        raise ValueError(f"不支持的股票池模式: {mode}")  # 本行作用: 抛出异常提示
    logger.info("股票池选择完成: 模式=%s, 数量=%s, 示例=%s", normalized_mode, len(universe), universe[:5])  # 本行作用: 记录筛选结果
    if len(universe) == 0:  # 本行作用: 检查结果是否为空
        raise ValueError(f"股票池模式 {mode} 返回空列表，请检查输入条件")  # 本行作用: 抛出异常提醒
    return universe  # 本行作用: 返回最终股票列表
