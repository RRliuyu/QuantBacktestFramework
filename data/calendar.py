# 整体运行逻辑: 统一处理多股票的交易日历，将数据对齐到共同日期索引并在发现缺口时记录告警
import logging  # 本行作用: 引入 logging 以输出告警与信息
from typing import Dict, Optional  # 本行作用: 引入类型提示描述字典结构

import pandas as pd  # 本行作用: 引入 pandas 以处理时间序列数据


def build_trading_calendar(
    data_map: Dict[str, pd.DataFrame],
    start: Optional[str],
    end: Optional[str],
    logger: logging.Logger,
) -> pd.DatetimeIndex:
    """函数作用+运行流程: 根据所有股票数据生成统一交易日历并按 start/end 裁剪"""
    if not data_map:  # 本行作用: 判断是否传入数据
        raise ValueError("数据字典为空，无法构建交易日历")  # 本行作用: 抛出异常提醒调用者
    all_dates = set()  # 本行作用: 初始化日期集合
    for ticker, df in data_map.items():  # 本行作用: 遍历每只股票的数据
        if "trade_date" not in df.columns:  # 本行作用: 校验日期列存在
            raise ValueError(f"股票 {ticker} 缺少 trade_date 列")  # 本行作用: 抛出异常
        all_dates.update(pd.to_datetime(df["trade_date"], utc=True))  # 本行作用: 将日期加入集合
    calendar = pd.DatetimeIndex(sorted(all_dates))  # 本行作用: 将集合转换为排序后的索引
    if start:  # 本行作用: 判断是否指定开始日期
        calendar = calendar[calendar >= pd.to_datetime(start, utc=True)]  # 本行作用: 裁剪起始日期
    if end:  # 本行作用: 判断是否指定结束日期
        calendar = calendar[calendar <= pd.to_datetime(end, utc=True)]  # 本行作用: 裁剪结束日期
    logger.info("统一交易日历构建完成，共 %s 个交易日", len(calendar))  # 本行作用: 输出日历大小
    return calendar  # 本行作用: 返回日期索引


def align_data_to_calendar(
    data_map: Dict[str, pd.DataFrame],
    calendar: pd.DatetimeIndex,
    logger: logging.Logger,
) -> Dict[str, pd.DataFrame]:
    """函数作用+运行流程: 将每只股票的数据对齐至统一交易日历并记录缺口信息"""
    aligned: Dict[str, pd.DataFrame] = {}  # 本行作用: 初始化对齐后的结果字典
    warning_entries = []  # 本行作用: 收集缺口信息以便汇总
    for ticker, df in data_map.items():  # 本行作用: 遍历每只股票
        working = df.copy()  # 本行作用: 拷贝数据避免修改原始 DataFrame
        working["trade_date"] = pd.to_datetime(working["trade_date"], utc=True)  # 本行作用: 确保日期列类型一致
        working.set_index("trade_date", inplace=True)  # 本行作用: 将日期设为索引
        reindexed = working.reindex(calendar)  # 本行作用: 使用统一日历重新索引
        missing_dates = reindexed.index[reindexed["close"].isna()]  # 本行作用: 检测 close 缺失的日期
        if len(missing_dates) > 0:  # 本行作用: 如果存在缺口
            warning_entries.append(
                (ticker, len(missing_dates), list(missing_dates.astype(str))[:5])
            )  # 本行作用: 暂存后统一输出
        aligned[ticker] = reindexed.reset_index().rename(columns={"index": "trade_date"})  # 本行作用: 还原索引并命名
    if warning_entries:
        detail_limit = 30
        for ticker, count, sample in warning_entries[:detail_limit]:
            logger.warning("股票 %s 在 %s 个交易日缺少数据: %s", ticker, count, sample)
        if len(warning_entries) > detail_limit:
            remaining = warning_entries[detail_limit:]
            total_missing = sum(item[1] for item in remaining)
            max_missing = max(item[1] for item in remaining)
            avg_missing = total_missing / len(remaining)
            logger.warning(
                "另有 %s 只股票存在缺失数据，平均缺 %0.1f 个交易日 (最大 %s)。如需完整列表请启用 DEBUG 日志。",
                len(remaining),
                avg_missing,
                max_missing,
            )
    return aligned  # 本行作用: 返回对齐后的数据字典
