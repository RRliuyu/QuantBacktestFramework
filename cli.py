# 整体运行逻辑: 该文件负责解析 CLI 参数、加载 YAML 配置、统一合并 PostgreSQL 连接信息并输出最终参数快照
# 设计要点: 所有敏感信息必须由外部注入，代码内严禁写死默认数据库地址或凭证，打印快照时必须脱敏密码

import argparse  # 本行作用: 引入 argparse 用于定义与解析命令行参数
import copy  # 本行作用: 引入 copy 以便在打印快照时生成脱敏副本
import re  # 本行作用: 引入 re 以便解析股票列表分隔符
import sys  # 本行作用: 引入 sys 以支持从外部传入 argv 并控制退出码
from pathlib import Path  # 本行作用: 引入 Path 处理文件路径
from typing import Any, Dict, List, Optional  # 本行作用: 引入类型提示提升可读性

import yaml  # 本行作用: 引入 PyYAML 读取与输出配置快照

from utils.pg import check_connectivity  # 本行作用: 引入数据库连通性自检工具
from utils.config_io import deep_merge as _deep_merge  # 本行作用: 引入共享深度合并工具
from utils.config_io import load_yaml_config as _load_yaml_config  # 本行作用: 引入共享配置加载工具
from utils.env import build_pg_config  # 本行作用: 引入 PG 配置合并工具，统一处理 CLI/ENV/YAML/WSL


def load_yaml_config(config_path: Optional[str]) -> Dict[str, Any]:
    """函数作用+运行流程: 加载 YAML 配置并转换为字典，未指定时返回空字典"""
    return _load_yaml_config(config_path)  # 本行作用: 交由共享实现处理


def build_parser() -> argparse.ArgumentParser:
    """函数作用+运行流程: 构建命令行解析器并定义所有可选项"""
    parser = argparse.ArgumentParser(  # 本行作用: 创建解析器并设置描述
        description=(
            "量化回测框架 CLI。所有参数均需通过 CLI、环境变量或 YAML 注入，严禁写死默认值；"
            "数据库示例: PG_HOST=<env> python main.py --pg-auto-detect-wsl true --pg-user <CLI传入> --pg-pass <安全注入>"
        ),
    )
    parser.add_argument("--config-path", dest="config_path", help="YAML 配置文件路径，例如 config/template_default.yaml，可与环境变量组合使用")  # 本行作用: 配置文件路径
    parser.add_argument("--mode", dest="mode", help="回测运行模式，例如 full/industry，自行通过 CLI 指定")  # 本行作用: 运行模式
    parser.add_argument("--stock-pool-scope", dest="stock_pool_scope", help="股票池范围描述，例如 banking 或 custom_tag")  # 本行作用: 股票池范围
    parser.add_argument("--stock-pool-tickers", dest="stock_pool_tickers", help="股票代码列表，建议以逗号分隔，例如 000001.SZ,000002.SZ")  # 本行作用: 股票列表
    parser.add_argument("--stock-pool-custom-path", dest="stock_pool_custom_path", help="自定义股票池文件路径，例如 configs/pool.sql")  # 本行作用: 自定义股票池文件
    parser.add_argument("--strategy-dsl", dest="strategy_dsl", help="策略组合 DSL 规则字符串，例如 (PRICE.close > EMA.value)")  # 本行作用: 策略 DSL
    parser.add_argument("--time-start", dest="time_start", help="回测开始日期，例如 2023-01-01")  # 本行作用: 回测开始时间
    parser.add_argument("--time-end", dest="time_end", help="回测结束日期，例如 2023-12-31")  # 本行作用: 回测结束时间
    parser.add_argument("--time-frequency", dest="time_frequency", help="数据频率，例如 1d 或 1h")  # 本行作用: 数据频率
    parser.add_argument("--indicator-sma-window", dest="indicator_sma_window", help="SMA 周期，例如 20")  # 本行作用: SMA 周期
    parser.add_argument("--indicator-ema-window", dest="indicator_ema_window", help="EMA 周期，例如 18")  # 本行作用: EMA 周期
    parser.add_argument("--indicator-ema-decay", dest="indicator_ema_decay", help="EMA 衰减系数，例如 0.9")  # 本行作用: EMA 衰减参数
    parser.add_argument("--indicator-wma-window", dest="indicator_wma_window", help="WMA 周期，例如 10")  # 本行作用: WMA 周期
    parser.add_argument("--indicator-rsi-window", dest="indicator_rsi_window", help="RSI 周期，例如 14")  # 本行作用: RSI 周期
    parser.add_argument("--indicator-rsi-upper", dest="indicator_rsi_upper", help="RSI 超买阈值，例如 70")  # 本行作用: RSI 上界
    parser.add_argument("--indicator-rsi-lower", dest="indicator_rsi_lower", help="RSI 超卖阈值，例如 30")  # 本行作用: RSI 下界
    parser.add_argument("--indicator-kdj-n", dest="indicator_kdj_n", help="KDJ N 参数，例如 9")  # 本行作用: KDJ 参数
    parser.add_argument("--indicator-kdj-k", dest="indicator_kdj_k", help="KDJ K 平滑参数，例如 3")  # 本行作用: KDJ K
    parser.add_argument("--indicator-kdj-d", dest="indicator_kdj_d", help="KDJ D 平滑参数，例如 3")  # 本行作用: KDJ D
    parser.add_argument("--indicator-stoch-window", dest="indicator_stoch_window", help="Stochastic 周期，例如 14")  # 本行作用: STOCH 周期
    parser.add_argument("--indicator-stoch-k", dest="indicator_stoch_k", help="Stochastic K 平滑参数，例如 3")  # 本行作用: STOCH K
    parser.add_argument("--indicator-stoch-d", dest="indicator_stoch_d", help="Stochastic D 平滑参数，例如 3")  # 本行作用: STOCH D
    parser.add_argument("--indicator-atr-window", dest="indicator_atr_window", help="ATR 周期，例如 14")  # 本行作用: ATR 参数
    parser.add_argument("--indicator-atr-multiplier", dest="indicator_atr_multiplier", help="ATR 波动倍数，例如 2.0")  # 本行作用: ATR 倍数
    parser.add_argument("--indicator-adx-window", dest="indicator_adx_window", help="ADX 周期，例如 14")  # 本行作用: ADX 周期
    parser.add_argument("--indicator-roc-window", dest="indicator_roc_window", help="ROC 周期，例如 10")  # 本行作用: ROC 周期
    parser.add_argument("--indicator-obv-enabled", dest="indicator_obv_enabled", help="OBV 启用开关，例如 true/false")  # 本行作用: OBV 开关
    parser.add_argument("--indicator-mfi-window", dest="indicator_mfi_window", help="MFI 周期，例如 14")  # 本行作用: MFI 周期
    parser.add_argument("--indicator-vwap-enabled", dest="indicator_vwap_enabled", help="VWAP 启用开关，例如 true/false")  # 本行作用: VWAP 开关
    parser.add_argument("--indicator-rvol-window", dest="indicator_rvol_window", help="RVOL 周期，例如 20")  # 本行作用: RVOL 周期
    parser.add_argument("--indicator-boll-window", dest="indicator_boll_window", help="BOLL 周期，例如 20")  # 本行作用: BOLL 周期
    parser.add_argument("--indicator-boll-band-width", dest="indicator_boll_band_width", help="BOLL 带宽倍数，例如 2.0")  # 本行作用: BOLL 带宽
    parser.add_argument("--indicator-macd-fast-window", dest="indicator_macd_fast_window", help="MACD 快线周期，例如 12")  # 本行作用: MACD 快线
    parser.add_argument("--indicator-macd-slow-window", dest="indicator_macd_slow_window", help="MACD 慢线周期，例如 26")  # 本行作用: MACD 慢线
    parser.add_argument("--indicator-macd-signal-window", dest="indicator_macd_signal_window", help="MACD 信号线周期，例如 9")  # 本行作用: MACD 信号线
    parser.add_argument("--indicator-cci-window", dest="indicator_cci_window", help="CCI 周期，例如 84")  # 本行作用: CCI 周期
    parser.add_argument("--indicator-cci-constant", dest="indicator_cci_constant", help="CCI 常数，例如 0.015")  # 本行作用: CCI 常数
    parser.add_argument("--indicator-custom-definitions", dest="indicator_custom_definitions", help="自定义指标定义（JSON/字符串），例如 {...}")  # 本行作用: 自定义指标
    parser.add_argument("--indicator-state-machine-enabled", dest="indicator_state_machine_enabled", help="状态机指标开关，例如 true/false")  # 本行作用: 状态机指标开关
    parser.add_argument("--indicator-state-machine-sma-windows", dest="indicator_state_machine_sma_windows", help="状态机 SMA 窗口列表，例如 20,50,200")  # 本行作用: 状态机 SMA 窗口
    parser.add_argument("--indicator-state-machine-slope-window", dest="indicator_state_machine_slope_window", help="状态机 SMA 斜率窗口，例如 20")  # 本行作用: 状态机斜率窗口
    parser.add_argument("--indicator-state-machine-trend-gap-threshold", dest="indicator_state_machine_trend_gap_threshold", help="状态机趋势间距阈值，例如 0.03")  # 本行作用: 状态机趋势阈值
    parser.add_argument("--indicator-state-machine-slope-threshold", dest="indicator_state_machine_slope_threshold", help="状态机斜率阈值，例如 0.015")  # 本行作用: 状态机斜率阈值
    parser.add_argument("--matching-fee-rate", dest="matching_fee_rate", help="交易费率，例如 1.0")  # 本行作用: 费率参数
    parser.add_argument("--matching-slippage", dest="matching_slippage", help="滑点设置，例如 5.0")  # 本行作用: 滑点参数
    parser.add_argument("--matching-limit-extension", dest="matching_limit_extension", help="涨跌停顺延规则，例如 carry")  # 本行作用: 涨跌停顺延
    parser.add_argument("--matching-tplus1", dest="matching_tplus1", help="T+1 开关，例如 true/false")  # 本行作用: T+1 设置
    parser.add_argument("--matching-halt-adjustment", dest="matching_halt_adjustment", help="停牌处理方式，例如 ignore")  # 本行作用: 停牌处理
    parser.add_argument("--position-per-stock", dest="position_per_stock", help="每股独立资金，例如 100000")  # 本行作用: 每股资金
    parser.add_argument("--position-max-ratio", dest="position_max_ratio", help="单标的最大仓位比例，例如 1.0")  # 本行作用: 最大仓位
    parser.add_argument("--position-cash-buffer", dest="position_cash_buffer", help="现金缓冲比例，例如 0.1")  # 本行作用: 现金缓冲
    parser.add_argument("--gpu-enable", dest="gpu_enable", help="GPU 启用标记，例如 true/false")  # 本行作用: GPU 使能
    parser.add_argument("--gpu-prefer-fp64", dest="gpu_prefer_fp64", help="是否优先选择 FP64，例如 true/false")  # 本行作用: FP64 开关
    parser.add_argument("--gpu-streams", dest="gpu_streams", help="CUDA streams 数量，例如 2")  # 本行作用: CUDA 流数量
    parser.add_argument("--gpu-batch-size-stocks", dest="gpu_batch_size_stocks", help="GPU 指标批次股票数量，例如 64")  # 本行作用: 批次股票数
    parser.add_argument("--export-dir", dest="export_dir", help="导出目录，例如 exports/${RUN_ID}")  # 本行作用: 导出目录
    parser.add_argument("--export-csv", dest="export_csv", help="是否导出 CSV，例如 true")  # 本行作用: CSV 导出
    parser.add_argument("--export-json", dest="export_json", help="是否导出 JSON，例如 true")  # 本行作用: JSON 导出
    parser.add_argument("--chart-grid", dest="chart_grid", help="图表网格配置，例如 3x1")  # 本行作用: 图表网格
    parser.add_argument("--chart-size", dest="chart_size", help="子图尺寸，例如 1200x320")  # 本行作用: 图表尺寸
    parser.add_argument("--chart-dual-axis", dest="chart_dual_axis", help="图表是否启用双轴，例如 true")  # 本行作用: 双轴开关
    parser.add_argument("--log-level", dest="log_level", help="日志等级，例如 INFO/DEBUG，建议通过 CLI 或环境变量指定")  # 本行作用: 日志等级
    parser.add_argument("--pg-host", dest="pg_host", help="PostgreSQL 主机，例如 pg.example.com；可用环境变量 PG_HOST 或 --pg-auto-detect-wsl true 自动注入")  # 本行作用: PG 主机
    parser.add_argument("--pg-port", dest="pg_port", help="PostgreSQL 端口，例如 5432，推荐通过环境变量 PG_PORT 注入")  # 本行作用: PG 端口
    parser.add_argument("--pg-db", dest="pg_db", help="PostgreSQL 数据库名，例如 quant_db，建议使用环境变量 PG_DB")  # 本行作用: PG 数据库名
    parser.add_argument("--pg-user", dest="pg_user", help="PostgreSQL 用户名，例如 quant_user，推荐使用安全存储传递")  # 本行作用: PG 用户
    parser.add_argument("--pg-pass", dest="pg_pass", help="PostgreSQL 密码，建议通过环境变量 PG_PASS 或秘密管理服务注入")  # 本行作用: PG 密码
    parser.add_argument("--pg-schema", dest="pg_schema", help="PostgreSQL schema，例如 public")  # 本行作用: PG schema
    parser.add_argument("--pg-auto-detect-wsl", dest="pg_auto_detect_wsl", help="是否启用 WSL 自动探测 Windows 主机 IP，例如 true/false")  # 本行作用: WSL 自动探测开关
    parser.add_argument("--check-db-only", dest="check_db_only", action="store_true", help="仅执行数据库连通性自检，通过后立即退出，不进入回测流程")  # 本行作用: 自检模式
    return parser  # 本行作用: 返回构建好的解析器


def namespace_to_dict(namespace: argparse.Namespace) -> Dict[str, Any]:
    """函数作用+运行流程: 将 argparse 解析结果转换为字典并过滤掉值为 None 的键"""
    raw_dict = vars(namespace)  # 本行作用: 获取 Namespace 的底层字典表示
    filtered = {key: value for key, value in raw_dict.items() if value is not None}  # 本行作用: 过滤掉未提供的参数
    return filtered  # 本行作用: 返回过滤后的字典供后续处理


def _parse_symbol_list(value: Any) -> List[str]:
    """函数作用+运行流程: 将 CLI 传入的股票列表字段统一转换为字符串列表"""
    if isinstance(value, str):
        candidates = re.split(r"[,\s]+", value.strip())
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]
    cleaned = [str(item).strip() for item in candidates if str(item).strip()]
    return cleaned


def _parse_int_list(value: Any) -> List[int]:
    """函数作用+运行流程: 将输入转换为整数列表"""
    if value is None:
        return []
    if isinstance(value, str):
        candidates = re.split(r"[,\s]+", value.strip())
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]
    cleaned: List[int] = []
    for item in candidates:
        text = str(item).strip()
        if not text:
            continue
        cleaned.append(int(float(text)))
    return cleaned


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 深度合并两个字典，优先使用 override 中的值"""
    return _deep_merge(base, override)  # 本行作用: 交由共享实现处理


def _is_effective_value(value: Any) -> bool:
    """辅助函数: 判定配置值是否有效（排除 None/空字符串/SET_BY_CLI）"""
    if value is None:
        return False
    if isinstance(value, str):
        trimmed = value.strip()
        if not trimmed:
            return False
    else:
        return True
    return trimmed.upper() != "SET_BY_CLI"


def _apply_matching_aliases(config: Dict[str, Any]) -> None:
    """辅助函数: 将 matching.* 字段同步到实际撮合配置段落"""
    matching = config.get("matching")
    if not isinstance(matching, dict):
        return
    price_cfg = config.setdefault("price_model", {})
    if _is_effective_value(matching.get("fee_rate")) and not _is_effective_value(price_cfg.get("fee_bps")):
        price_cfg["fee_bps"] = matching["fee_rate"]
    if _is_effective_value(matching.get("slippage")) and not _is_effective_value(price_cfg.get("slippage_bps")):
        price_cfg["slippage_bps"] = matching["slippage"]
    broker_cfg = config.setdefault("broker", {})
    limit_cfg = broker_cfg.setdefault("limit_rule", {})
    if _is_effective_value(matching.get("limit_move_extension")) and not _is_effective_value(limit_cfg.get("rule")):
        limit_cfg["rule"] = matching["limit_move_extension"]
    if _is_effective_value(matching.get("halt_adjustment")) and not _is_effective_value(broker_cfg.get("halt_adjustment")):
        broker_cfg["halt_adjustment"] = matching["halt_adjustment"]


def build_cli_overrides(cli_args: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 将平铺的 CLI 参数映射为层级化配置结构"""
    overrides: Dict[str, Any] = {}  # 本行作用: 初始化覆盖字典
    if "mode" in cli_args:  # 本行作用: 判断是否提供运行模式
        overrides.setdefault("runtime", {})["mode"] = cli_args["mode"]  # 本行作用: 写入运行模式
    stock_pool_section: Dict[str, Any] = {}  # 本行作用: 初始化股票池段落
    if "stock_pool_scope" in cli_args:  # 本行作用: 判断是否提供股票池范围
        stock_pool_section["mode"] = cli_args["stock_pool_scope"]  # 本行作用: 写入股票池模式
    if "stock_pool_tickers" in cli_args:  # 本行作用: 判断是否提供股票列表
        tickers = _parse_symbol_list(cli_args["stock_pool_tickers"])
        if tickers:
            stock_pool_section["tickers"] = tickers  # 本行作用: 写入股票代码列表
    if "stock_pool_custom_path" in cli_args:  # 本行作用: 判断是否提供自定义股票池文件
        stock_pool_section["custom_definition_path"] = cli_args["stock_pool_custom_path"]  # 本行作用: 写入自定义股票池文件路径
    if stock_pool_section:  # 本行作用: 若股票池段落非空
        overrides["stock_pool"] = stock_pool_section  # 本行作用: 将股票池段落写入覆盖字典
    time_section: Dict[str, Any] = {}  # 本行作用: 初始化时间段落
    if "time_start" in cli_args:  # 本行作用: 判断是否提供开始时间
        time_section["start"] = cli_args["time_start"]  # 本行作用: 写入开始时间
    if "time_end" in cli_args:  # 本行作用: 判断是否提供结束时间
        time_section["end"] = cli_args["time_end"]  # 本行作用: 写入结束时间
    if "time_frequency" in cli_args:  # 本行作用: 判断是否提供频率
        time_section["frequency"] = cli_args["time_frequency"]  # 本行作用: 写入频率
    if time_section:  # 本行作用: 若时间段落非空
        overrides["time_range"] = time_section  # 本行作用: 写入时间配置
    indicator_section: Dict[str, Any] = {}  # 本行作用: 初始化指标段落
    if "indicator_sma_window" in cli_args:  # 本行作用: 判断是否提供 SMA 周期
        indicator_section.setdefault("sma", {})["window"] = cli_args["indicator_sma_window"]  # 本行作用: 写入 SMA 周期
    if "indicator_ema_window" in cli_args:  # 本行作用: 判断是否提供 EMA 周期
        indicator_section.setdefault("ema", {})["window"] = cli_args["indicator_ema_window"]  # 本行作用: 写入 EMA 周期
    if "indicator_ema_decay" in cli_args:  # 本行作用: 判断是否提供 EMA 衰减系数
        indicator_section.setdefault("ema", {})["decay"] = cli_args["indicator_ema_decay"]  # 本行作用: 写入 EMA 衰减系数
    if "indicator_wma_window" in cli_args:  # 本行作用: 判断是否提供 WMA 周期
        indicator_section.setdefault("wma", {})["window"] = cli_args["indicator_wma_window"]  # 本行作用: 写入 WMA 周期
    if "indicator_rsi_window" in cli_args:  # 本行作用: 判断是否提供 RSI 周期
        indicator_section.setdefault("rsi", {})["window"] = cli_args["indicator_rsi_window"]  # 本行作用: 写入 RSI 周期
    if "indicator_rsi_upper" in cli_args:  # 本行作用: 判断是否提供 RSI 上界
        indicator_section.setdefault("rsi", {})["upper"] = cli_args["indicator_rsi_upper"]  # 本行作用: 写入 RSI 上界
    if "indicator_rsi_lower" in cli_args:  # 本行作用: 判断是否提供 RSI 下界
        indicator_section.setdefault("rsi", {})["lower"] = cli_args["indicator_rsi_lower"]  # 本行作用: 写入 RSI 下界
    if "indicator_kdj_n" in cli_args:  # 本行作用: 判断是否提供 KDJ N
        indicator_section.setdefault("kdj", {})["n"] = cli_args["indicator_kdj_n"]  # 本行作用: 写入 KDJ 参数
    if "indicator_kdj_k" in cli_args:  # 本行作用: 判断是否提供 KDJ K
        indicator_section.setdefault("kdj", {})["k"] = cli_args["indicator_kdj_k"]  # 本行作用: 写入 KDJ K
    if "indicator_kdj_d" in cli_args:  # 本行作用: 判断是否提供 KDJ D
        indicator_section.setdefault("kdj", {})["d"] = cli_args["indicator_kdj_d"]  # 本行作用: 写入 KDJ D
    if "indicator_stoch_window" in cli_args:  # 本行作用: 判断是否提供 STOCH 周期
        indicator_section.setdefault("stoch", {})["window"] = cli_args["indicator_stoch_window"]  # 本行作用: 写入 STOCH 周期
    if "indicator_stoch_k" in cli_args:  # 本行作用: 判断是否提供 STOCH K
        indicator_section.setdefault("stoch", {})["k"] = cli_args["indicator_stoch_k"]  # 本行作用: 写入 STOCH K
    if "indicator_stoch_d" in cli_args:  # 本行作用: 判断是否提供 STOCH D
        indicator_section.setdefault("stoch", {})["d"] = cli_args["indicator_stoch_d"]  # 本行作用: 写入 STOCH D
    if "indicator_atr_window" in cli_args:  # 本行作用: 判断是否提供 ATR 周期
        indicator_section.setdefault("atr", {})["window"] = cli_args["indicator_atr_window"]  # 本行作用: 写入 ATR 周期
    if "indicator_atr_multiplier" in cli_args:  # 本行作用: 判断是否提供 ATR 倍数
        indicator_section.setdefault("atr", {})["multiplier"] = cli_args["indicator_atr_multiplier"]  # 本行作用: 写入 ATR 倍数
    if "indicator_adx_window" in cli_args:  # 本行作用: 判断是否提供 ADX 周期
        indicator_section.setdefault("adx", {})["window"] = cli_args["indicator_adx_window"]  # 本行作用: 写入 ADX 周期
    if "indicator_roc_window" in cli_args:  # 本行作用: 判断是否提供 ROC 周期
        indicator_section.setdefault("roc", {})["window"] = cli_args["indicator_roc_window"]  # 本行作用: 写入 ROC 周期
    if "indicator_obv_enabled" in cli_args:  # 本行作用: 判断是否提供 OBV 开关
        indicator_section.setdefault("obv", {})["enabled"] = cli_args["indicator_obv_enabled"]  # 本行作用: 写入 OBV 开关
    if "indicator_mfi_window" in cli_args:  # 本行作用: 判断是否提供 MFI 周期
        indicator_section.setdefault("mfi", {})["window"] = cli_args["indicator_mfi_window"]  # 本行作用: 写入 MFI 周期
    if "indicator_vwap_enabled" in cli_args:  # 本行作用: 判断是否提供 VWAP 开关
        indicator_section.setdefault("vwap", {})["enabled"] = cli_args["indicator_vwap_enabled"]  # 本行作用: 写入 VWAP 开关
    if "indicator_rvol_window" in cli_args:  # 本行作用: 判断是否提供 RVOL 周期
        indicator_section.setdefault("rvol", {})["window"] = cli_args["indicator_rvol_window"]  # 本行作用: 写入 RVOL 周期
    if "indicator_boll_window" in cli_args:  # 本行作用: 判断是否提供 BOLL 周期
        indicator_section.setdefault("boll", {})["window"] = cli_args["indicator_boll_window"]  # 本行作用: 写入 BOLL 周期
    if "indicator_boll_band_width" in cli_args:  # 本行作用: 判断是否提供 BOLL 带宽
        indicator_section.setdefault("boll", {})["band_width"] = cli_args["indicator_boll_band_width"]  # 本行作用: 写入 BOLL 带宽
    if "indicator_macd_fast_window" in cli_args:  # 本行作用: 判断是否提供 MACD 快线
        indicator_section.setdefault("macd_fast", {})["window"] = cli_args["indicator_macd_fast_window"]  # 本行作用: 写入 MACD 快线
    if "indicator_macd_slow_window" in cli_args:  # 本行作用: 判断是否提供 MACD 慢线
        indicator_section.setdefault("macd_slow", {})["window"] = cli_args["indicator_macd_slow_window"]  # 本行作用: 写入 MACD 慢线
    if "indicator_macd_signal_window" in cli_args:  # 本行作用: 判断是否提供 MACD 信号线
        indicator_section.setdefault("macd_signal", {})["window"] = cli_args["indicator_macd_signal_window"]  # 本行作用: 写入 MACD 信号线
    if "indicator_cci_window" in cli_args:  # 本行作用: 判断是否提供 CCI 周期
        indicator_section.setdefault("cci", {})["window"] = cli_args["indicator_cci_window"]  # 本行作用: 写入 CCI 周期
    if "indicator_cci_constant" in cli_args:  # 本行作用: 判断是否提供 CCI 常数
        indicator_section.setdefault("cci", {})["constant"] = cli_args["indicator_cci_constant"]  # 本行作用: 写入 CCI 常数
    if "indicator_custom_definitions" in cli_args:  # 本行作用: 判断是否提供自定义指标
        indicator_section.setdefault("custom", {})["definitions"] = cli_args["indicator_custom_definitions"]  # 本行作用: 写入自定义指标
    state_machine_section: Dict[str, Any] = {}  # 本行作用: 初始化状态机指标段落
    if "indicator_state_machine_enabled" in cli_args:  # 本行作用: 判断是否提供启用开关
        state_machine_section["enabled"] = cli_args["indicator_state_machine_enabled"]  # 本行作用: 写入开关
    if "indicator_state_machine_sma_windows" in cli_args:  # 本行作用: 判断是否提供 SMA 窗口
        windows = _parse_int_list(cli_args["indicator_state_machine_sma_windows"])
        if windows:
            state_machine_section["sma_windows"] = windows  # 本行作用: 写入 SMA 窗口列表
    if "indicator_state_machine_slope_window" in cli_args:  # 本行作用: 判断是否提供斜率窗口
        state_machine_section["slope_window"] = cli_args["indicator_state_machine_slope_window"]  # 本行作用: 写入斜率窗口
    if "indicator_state_machine_trend_gap_threshold" in cli_args:  # 本行作用: 判断是否提供趋势阈值
        state_machine_section["trend_gap_threshold"] = cli_args["indicator_state_machine_trend_gap_threshold"]  # 本行作用: 写入趋势阈值
    if "indicator_state_machine_slope_threshold" in cli_args:  # 本行作用: 判断是否提供斜率阈值
        state_machine_section["slope_threshold"] = cli_args["indicator_state_machine_slope_threshold"]  # 本行作用: 写入斜率阈值
    if state_machine_section:  # 本行作用: 若状态机段落非空
        indicator_section["state_machine"] = state_machine_section  # 本行作用: 写入状态机指标段落
    if indicator_section:  # 本行作用: 若指标段落非空
        overrides["indicator_params"] = indicator_section  # 本行作用: 将指标段落写入覆盖字典
    if "strategy_dsl" in cli_args:  # 本行作用: 判断是否提供策略 DSL
        overrides.setdefault("strategy", {})["dsl_rules"] = cli_args["strategy_dsl"]  # 本行作用: 写入策略规则
    matching_section: Dict[str, Any] = {}  # 本行作用: 初始化撮合段落
    if "matching_fee_rate" in cli_args:
        matching_section["fee_rate"] = cli_args["matching_fee_rate"]  # 本行作用: 写入费率
    if "matching_slippage" in cli_args:
        matching_section["slippage"] = cli_args["matching_slippage"]  # 本行作用: 写入滑点
    if "matching_limit_extension" in cli_args:
        matching_section["limit_move_extension"] = cli_args["matching_limit_extension"]  # 本行作用: 写入涨跌停顺延
    if "matching_tplus1" in cli_args:
        matching_section["t_plus_one"] = cli_args["matching_tplus1"]  # 本行作用: 写入 T+1
    if "matching_halt_adjustment" in cli_args:
        matching_section["halt_adjustment"] = cli_args["matching_halt_adjustment"]  # 本行作用: 写入停牌处理方式
    if matching_section:
        overrides["matching"] = matching_section  # 本行作用: 将撮合段落写入覆盖字典
    position_section: Dict[str, Any] = {}  # 本行作用: 初始化仓位控制段落
    if "position_per_stock" in cli_args:
        position_section["per_stock_capital"] = cli_args["position_per_stock"]  # 本行作用: 写入每股资金
    if "position_max_ratio" in cli_args:
        position_section["max_position_ratio"] = cli_args["position_max_ratio"]  # 本行作用: 写入最大仓位
    if "position_cash_buffer" in cli_args:
        position_section["cash_buffer_ratio"] = cli_args["position_cash_buffer"]  # 本行作用: 写入现金缓冲
    if position_section:
        overrides["position_control"] = position_section  # 本行作用: 写入仓位配置
    gpu_section: Dict[str, Any] = {}  # 本行作用: 初始化 GPU 配置段落
    if "gpu_enable" in cli_args:
        gpu_section["enabled"] = cli_args["gpu_enable"]  # 本行作用: 写入 GPU 开关
    if "gpu_prefer_fp64" in cli_args:
        gpu_section["prefer_fp64"] = cli_args["gpu_prefer_fp64"]  # 本行作用: 写入 FP64 偏好
    if "gpu_streams" in cli_args:
        gpu_section["streams"] = cli_args["gpu_streams"]  # 本行作用: 写入 CUDA 流数量
    if "gpu_batch_size_stocks" in cli_args:
        gpu_section["batch_size_stocks"] = cli_args["gpu_batch_size_stocks"]  # 本行作用: 写入批次股票数
    if gpu_section:
        overrides["gpu"] = gpu_section  # 本行作用: 写入 GPU 配置
    export_section: Dict[str, Any] = {}  # 本行作用: 初始化导出段落
    if "export_dir" in cli_args:
        export_section["output_dir"] = cli_args["export_dir"]  # 本行作用: 写入导出目录
    if "export_csv" in cli_args:
        export_section["csv"] = cli_args["export_csv"]  # 本行作用: 写入 CSV 开关
    if "export_json" in cli_args:
        export_section["json"] = cli_args["export_json"]  # 本行作用: 写入 JSON 开关
    if export_section:
        overrides["export"] = export_section  # 本行作用: 写入导出配置
    chart_section: Dict[str, Any] = {}  # 本行作用: 初始化图表配置
    if "chart_grid" in cli_args:
        grid_value = str(cli_args["chart_grid"]).strip()
        grid_match = re.match(r"(\d+)\s*[xX]\s*(\d+)", grid_value)
        if grid_match:
            chart_section["grid_rows"] = int(grid_match.group(1))
            chart_section["grid_cols"] = int(grid_match.group(2))
        else:
            chart_section["grid_spec"] = cli_args["chart_grid"]  # 本行作用: fallback
    if "chart_size" in cli_args:
        size_value = str(cli_args["chart_size"]).strip()
        size_match = re.match(r"(\d+)\s*[xX]\s*(\d+)", size_value)
        if size_match:
            chart_section["subplot_width"] = f"{size_match.group(1)}px"
            chart_section["subplot_height"] = f"{size_match.group(2)}px"
        else:
            chart_section["subplot_size"] = cli_args["chart_size"]  # 本行作用: fallback
    if "chart_dual_axis" in cli_args:
        chart_section["dual_axis"] = cli_args["chart_dual_axis"]  # 本行作用: 写入双轴开关
    if chart_section:
        overrides["charts"] = chart_section  # 本行作用: 写入图表配置
    if "log_level" in cli_args:
        overrides.setdefault("logging", {})["level"] = cli_args["log_level"]  # 本行作用: 写入日志等级
    return overrides  # 本行作用: 返回 CLI 覆盖字典


def validate_required_parameters(config: Dict[str, Any]) -> None:
    """函数作用+运行流程: 校验关键必填参数，缺失时抛出异常"""
    missing_fields = []  # 本行作用: 初始化缺失字段列表
    runtime_mode = config.get("runtime", {}).get("mode")  # 本行作用: 读取运行模式
    if not runtime_mode:
        missing_fields.append("runtime.mode")  # 本行作用: 记录缺失的运行模式
    strategy_cfg = config.get("strategy", {})
    strategy_rules = strategy_cfg.get("dsl_rules")
    strategy_name = strategy_cfg.get("name")
    if not strategy_rules and not strategy_name:
        missing_fields.append("strategy.dsl_rules")  # 本行作用: 记录缺失的策略规则
    time_start = config.get("time_range", {}).get("start")  # 本行作用: 读取时间范围起点
    time_end = config.get("time_range", {}).get("end")  # 本行作用: 读取时间范围终点
    if not time_start:
        missing_fields.append("time_range.start")  # 本行作用: 记录缺失的开始时间
    if not time_end:
        missing_fields.append("time_range.end")  # 本行作用: 记录缺失的结束时间
    if missing_fields:
        joined = ", ".join(missing_fields)  # 本行作用: 将缺失字段拼接成字符串
        raise ValueError(f"以下必要参数缺失: {joined}")  # 本行作用: 抛出异常提示用户补充


def resolve_parameters(argv: Optional[Any] = None) -> Dict[str, Any]:
    """函数作用+运行流程: 解析 CLI / YAML，合并 PG 配置并输出脱敏快照"""
    parser = build_parser()  # 本行作用: 构建 CLI 解析器
    parsed = parser.parse_args(argv)  # 本行作用: 解析传入的参数
    cli_dict = namespace_to_dict(parsed)  # 本行作用: 将解析结果转换为字典以便处理
    config_path_arg = cli_dict.get("config_path")
    yaml_config = load_yaml_config(config_path_arg)  # 本行作用: 加载 YAML 配置
    if config_path_arg:
        config_stem = Path(config_path_arg).stem
        if config_stem:
            yaml_config.setdefault("metadata", {})["config_filename"] = config_stem

    pg_result = build_pg_config(cli_dict, yaml_config, include_trace=True)  # 本行作用: 合并 PG 配置并获取来源轨迹
    if isinstance(pg_result, tuple):  # 本行作用: 判断返回值是否包含来源字典
        pg_config, pg_trace = pg_result  # 本行作用: 解包配置与来源
    else:
        pg_config, pg_trace = pg_result, {}  # 本行作用: 兼容无轨迹返回形式

    check_db_only = bool(cli_dict.pop("check_db_only", False))  # 本行作用: 读取数据库自检开关并从字典移除
    pg_cli_keys = [
        "pg_host",
        "pg_port",
        "pg_db",
        "pg_user",
        "pg_pass",
        "pg_schema",
        "pg_auto_detect_wsl",
    ]  # 本行作用: 定义需要从 CLI 字典剔除的 PG 键
    for key in pg_cli_keys:
        cli_dict.pop(key, None)  # 本行作用: 移除 PG 相关 CLI 键避免干扰其他段落

    cli_overrides = build_cli_overrides(cli_dict)  # 本行作用: 根据剩余 CLI 参数构建覆盖配置
    merged = deep_merge(yaml_config, cli_overrides)  # 本行作用: 将 YAML 与 CLI 覆盖合并
    merged.setdefault("pg", {}).update(pg_config)  # 本行作用: 写入最终 PG 配置
    merged.setdefault("database", {}).update(  # 本行作用: 同步 PG 配置到 database 段落以兼容旧逻辑
        {
            "host": pg_config["host"],
            "port": pg_config["port"],
            "dbname": pg_config["dbname"],
            "user": pg_config["user"],
            "password": pg_config["password"],
            "schema": pg_config.get("schema"),
        }
    )
    _apply_matching_aliases(merged)  # 本行作用: 将 matching 字段同步到实际撮合配置

    validate_required_parameters(merged)  # 本行作用: 校验必填参数是否齐全，避免遗漏

    sanitized_pg = pg_config.copy()  # 本行作用: 复制 PG 配置用于脱敏输出
    if sanitized_pg.get("password"):
        sanitized_pg["password"] = "***"  # 本行作用: 将密码脱敏为星号
    sanitized_config = copy.deepcopy(merged)  # 本行作用: 深拷贝最终配置以构建脱敏快照
    sanitized_config.setdefault("pg", {}).update(sanitized_pg)  # 本行作用: 将脱敏 PG 信息写回快照
    sanitized_config.setdefault("database", {}).update(  # 本行作用: 同步脱敏信息到 database 段落
        {
            "host": sanitized_pg["host"],
            "port": sanitized_pg["port"],
            "dbname": sanitized_pg["dbname"],
            "user": sanitized_pg["user"],
            "password": sanitized_pg["password"],
            "schema": sanitized_pg.get("schema"),
        }
    )
    print(
        "PostgreSQL 参数来源: host={host} port={port} dbname={dbname} user={user} schema={schema}".format(
            host=pg_trace.get("host", "unknown"),
            port=pg_trace.get("port", "unknown"),
            dbname=pg_trace.get("dbname", "unknown"),
            user=pg_trace.get("user", "unknown"),
            schema=pg_trace.get("schema", "unknown"),
        )
    )  # 本行作用: 输出 PG 字段的来源信息，便于审计配置链路
    snapshot_text = yaml.safe_dump(sanitized_config, sort_keys=True, allow_unicode=True)  # 本行作用: 将脱敏配置转储为 YAML 方便阅读
    print("最终参数快照(已脱敏):")  # 本行作用: 输出提示文本
    print(snapshot_text)  # 本行作用: 打印脱敏后的参数快照

    if check_db_only:  # 本行作用: 若仅需执行数据库连通性自检
        try:
            result = check_connectivity(pg_config)  # 本行作用: 调用连通性检查
        except Exception as exc:
            print(f"数据库连通性自检失败: {exc}", file=sys.stderr)  # 本行作用: 输出失败原因
            sys.exit(1)  # 本行作用: 失败时退出码为 1
        print("数据库连通性自检成功:")  # 本行作用: 输出成功提示
        print(f"  server_addr: {result.get('server_addr')}")  # 本行作用: 打印服务端地址
        print(f"  client_addr: {result.get('client_addr')}")  # 本行作用: 打印客户端地址
        print(f"  version: {result.get('version')}")  # 本行作用: 打印 PostgreSQL 版本
        sys.exit(0)  # 本行作用: 自检成功后以 0 正常退出

    return merged  # 本行作用: 返回最终合并后的配置供主流程使用


def main() -> None:
    """函数作用+运行流程: 作为脚本入口执行解析逻辑并处理异常"""
    try:
        resolve_parameters()  # 本行作用: 执行参数解析流程
    except Exception as exc:
        print(f"参数解析失败: {exc}", file=sys.stderr)  # 本行作用: 输出错误信息
        sys.exit(1)  # 本行作用: 设置非零退出码指示失败


if __name__ == "__main__":  # 本行作用: 判断是否直接执行该脚本
    main()  # 本行作用: 触发入口函数
