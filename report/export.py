# 整体运行逻辑: 将回测得到的成交、权益与汇总结果导出为 CSV，并保存参数与计时等元数据 JSON
import json  # 本行作用: 引入 json 序列化参数与计时信息
import os  # 本行作用: 引入 os 以获取 CPU 核心数
import re  # 本行作用: 引入 re 解析英文枚举并转成中文描述
from concurrent.futures import ThreadPoolExecutor, as_completed  # 本行作用: 并发写入多只股票的导出文件
from pathlib import Path  # 本行作用: 引入 Path 统一处理文件路径
from typing import Any, Dict  # 本行作用: 引入类型提示定义字典结构

import pandas as pd  # 本行作用: 引入 pandas 进行表格数据导出

TRADE_COLUMN_MAP = {
    "trade_date": "交易日期",
    "ts_code": "股票代码",
    "side": "买卖方向",
    "quantity": "成交数量",
    "price": "成交价格",
    "notional": "成交金额",
    "fee": "手续费",
    "stamp_duty": "印花税",
    "slippage": "滑点成本",
    "defer_note": "顺延备注",
    "signal_reason": "信号原因",
    "position": "成交后仓位",
    "cash": "成交后现金",
    "shares": "成交后持股数量",
    "equity": "成交后账户权益",
}

EQUITY_COLUMN_MAP = {
    "equity": "账户权益",
    "position": "目标仓位",
    "exposure": "上一交易日仓位",
    "daily_return": "当日收益率",
    "pnl_abs": "当日盈亏",
    "shares": "持股数量",
    "cash": "现金余额",
}

SUMMARY_COLUMN_MAP = {
    "ts_code": "股票代码",
    "total_return": "总收益",
    "annualized_return": "年化收益",
    "win_rate": "胜率",
    "max_drawdown": "最大回撤",
    "sharpe": "夏普比率",
    "calmar": "卡玛比率",
    "trade_count": "成交次数",
    "rank": "排名",
}

SIDE_VALUE_MAP = {
    "buy": "买入",
    "sell": "卖出",
}

DEFER_REASON_MAP = {
    "success_defer": "顺延成交",
    "limit_reject": "涨跌停受限",
    "t_plus_one": "买入未满一日限制",
}

SIGNAL_REASON_MAP = {
    "SMA_entry": "仅均线建仓",
    "CCI_entry": "仅顺势指标建仓",
    "SMA+CCI_entry": "均线与顺势指标共振建仓",
    "CCI_rebound_entry": "顺势指标极值反弹建仓",
    "SMA_exit": "均线跌破清仓",
    "CCI_add": "顺势指标补强加仓",
    "CCI_exit": "顺势指标信号失效清仓",
    "SMA_add": "均线补强加仓",
    "SMA+CCI_exit": "均线与顺势指标同时失效清仓",
    "CCI_drop_to_20": "顺势指标跌回 20% 仓位",
    "SMA_drop_to_80": "均线跌回 80% 仓位",
    "entry": "开仓指令",
    "exit": "平仓指令",
    "entry_signal": "策略建仓信号",
    "exit_signal": "策略平仓信号",
    "atr_budget_stop": "波动预算止损",
    "max_drawdown_stop": "最大回撤止损",
    "take_profit": "止盈",
    "stop_loss": "止损",
    "time_stop": "持仓时长止损",
    "time_take": "持仓时长止盈",
    "no_change": "仓位维持不变",
}

EXCHANGE_SUFFIX_MAP = {
    ".SZ": "深市",
    ".SH": "沪市",
    ".BJ": "北交所",
    ".HK": "港股",
}

EQUITY_INDEX_LABEL = "交易日期"


def _rename_for_export(frame: pd.DataFrame, column_map: Dict[str, str]) -> pd.DataFrame:
    """辅助函数: 将列名映射为中文后返回新 DataFrame"""
    if frame is None or frame.empty:
        return frame
    rename_map = {col: column_map[col] for col in frame.columns if col in column_map}
    if not rename_map:
        return frame.copy()
    return frame.rename(columns=rename_map)


def _translate_ts_code(value: Any) -> Any:
    """将股票代码中的交易所后缀替换为中文描述"""
    if value is None:
        return value
    text = str(value)
    for suffix, label in EXCHANGE_SUFFIX_MAP.items():
        if text.endswith(suffix):
            return text[:-len(suffix)] + label
    return text


def _translate_defer_note(value: Any) -> Any:
    """将顺延/成交说明转成中文"""
    if value is None or value == "":
        return value
    text = str(value)
    if text == "filled":
        return "即时成交"
    success_match = re.match(r"success_defer_round_(\d+)", text)
    if success_match:
        round_idx = success_match.group(1)
        return f"顺延成交第{round_idx}轮"
    round_match = re.match(r"([a-zA-Z_]+)_round_(\d+)", text)
    if round_match:
        reason = round_match.group(1)
        round_idx = round_match.group(2)
        reason_cn = DEFER_REASON_MAP.get(reason, reason)
        return f"{reason_cn}第{round_idx}轮"
    return DEFER_REASON_MAP.get(text, text)


def _translate_signal_reason(value: Any) -> Any:
    """将仓位/信号原因转换为中文短语"""
    if value is None or value == "":
        return value
    text = str(value)
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        parts = [text]
    translated: list[str] = []
    for part in parts:
        if part.startswith("pyramid_add_level_"):
            level = part.rsplit("_", 1)[-1]
            translated.append(f"金字塔加仓第{level}级")
            continue
        if part.startswith("pyramid_reduce_level_"):
            level = part.rsplit("_", 1)[-1]
            translated.append(f"金字塔减仓第{level}级")
            continue
        translated.append(SIGNAL_REASON_MAP.get(part, part))
    return "、".join(translated) if translated else text


def _translate_trade_values(frame: pd.DataFrame) -> pd.DataFrame:
    """对成交明细中的字符串值进行中文化处理"""
    if frame is None or frame.empty:
        return frame
    work = frame.copy()
    if "ts_code" in work.columns:
        work["ts_code"] = work["ts_code"].apply(_translate_ts_code)
    if "side" in work.columns:
        work["side"] = work["side"].apply(
            lambda val: SIDE_VALUE_MAP.get(val.lower(), val) if isinstance(val, str) else val
        )
    if "defer_note" in work.columns:
        work["defer_note"] = work["defer_note"].apply(_translate_defer_note)
    if "signal_reason" in work.columns:
        work["signal_reason"] = work["signal_reason"].apply(_translate_signal_reason)
    return work


def _translate_summary_values(frame: pd.DataFrame) -> pd.DataFrame:
    """对汇总表的字符串列进行中文化处理"""
    if frame is None or frame.empty:
        return frame
    work = frame.copy()
    if "ts_code" in work.columns:
        work["ts_code"] = work["ts_code"].apply(_translate_ts_code)
    return work


def export_reports(
    run_id: str,
    output_dir: str,
    trades: Dict[str, pd.DataFrame],
    equity_tables: Dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    metadata: Dict[str, Any],
    write_trades: bool = False,
    write_equity: bool = True,
    write_summary: bool = True,
    write_summary_cn: bool = True,
    write_metadata: bool = True,
) -> None:
    """函数作用+运行流程: 将回测结果导出为 CSV 文件并保存元数据"""
    resolved_dir = output_dir.replace("${RUN_ID}", run_id)  # 本行作用: 展开 RUN_ID 占位符
    base_path = Path(resolved_dir)  # 本行作用: 将输出目录转换为 Path 方便操作
    base_path.mkdir(parents=True, exist_ok=True)  # 本行作用: 确保输出目录存在
    trades_path = base_path / f"成交明细_{run_id}.csv"  # 本行作用: 拼接成交导出文件路径
    if write_trades and trades:  # 本行作用: 判断是否需要导出成交数据
        trade_frames = []
        for ts_code, df in trades.items():
            if df.empty:
                continue
            frame = df.copy()
            if "ts_code" not in frame.columns:
                frame["ts_code"] = ts_code
            equity_df = equity_tables.get(ts_code)
            if equity_df is not None and not equity_df.empty and "trade_date" in df.columns:
                equity_df_reset = (
                    equity_df.reset_index()
                    .rename(columns={"index": "trade_date"})
                )
                merged = frame.merge(
                    equity_df_reset[["trade_date", "shares", "cash", "equity"]],
                    on="trade_date",
                    how="left",
                )
                frame["shares"] = merged["shares"].ffill()
                frame["cash"] = merged["cash"].ffill()
                frame["equity"] = merged["equity"].ffill()
            trade_frames.append(frame)
        if trade_frames:
            trades_concat = pd.concat(trade_frames, ignore_index=True).sort_values(["trade_date", "ts_code"])
            trades_prepared = _translate_trade_values(trades_concat)
            trades_export = _rename_for_export(trades_prepared, TRADE_COLUMN_MAP)
            trades_export.to_csv(trades_path, index=False, encoding="utf-8")

    def _write_equity(ts_code: str, df: pd.DataFrame) -> None:
        equity_label = _translate_ts_code(ts_code)
        equity_path = base_path / f"权益曲线_{equity_label}_{run_id}.csv"
        equity_export = _rename_for_export(df, EQUITY_COLUMN_MAP)
        equity_export.to_csv(equity_path, index=True, index_label=EQUITY_INDEX_LABEL, encoding="utf-8")

    if write_equity and equity_tables:
        worker_count = min(len(equity_tables), max(1, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(_write_equity, ts_code, df) for ts_code, df in equity_tables.items()]
            for fut in as_completed(futures):
                fut.result()
    summary_path = base_path / f"绩效指标_{run_id}.csv"  # 本行作用: 构建汇总导出路径
    summary_ready = summary is not None and not summary.empty
    summary_source = _translate_summary_values(summary) if summary_ready else None
    summary_chinese = _rename_for_export(summary_source, SUMMARY_COLUMN_MAP) if summary_source is not None else None
    if write_summary and summary_ready and summary_chinese is not None:
        summary_chinese.to_csv(summary_path, index=False, encoding="utf-8")  # 本行作用: 导出汇总表
    if write_summary_cn and summary_ready and summary_chinese is not None:
        summary_cn_path = base_path / f"股票表现汇总_{run_id}.csv"
        chinese_cols = [SUMMARY_COLUMN_MAP[col] for col in summary.columns if col in SUMMARY_COLUMN_MAP]
        if chinese_cols:
            summary_chinese[chinese_cols].to_csv(summary_cn_path, index=False, encoding="utf-8")
        else:
            summary_chinese.to_csv(summary_cn_path, index=False, encoding="utf-8")
    if write_metadata:
        metadata_path = base_path / f"metadata_{run_id}.json"  # 本行作用: 构建元数据导出路径
        metadata_text = json.dumps(metadata, ensure_ascii=False, indent=2)  # 本行作用: 将元数据字典序列化为 JSON 字符串
        metadata_path.write_text(metadata_text, encoding="utf-8")  # 本行作用: 将 JSON 写入文件
