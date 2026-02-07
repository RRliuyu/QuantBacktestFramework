# 整体运行逻辑: 解析参数、运行回测、导出 CSV/JSON/HTML 报告并记录耗时
import sys  # 本行作用: 引入 sys 控制退出码

import pandas as pd  # 本行作用: 引入 pandas 组合制图数据

from cli import resolve_parameters as cli_resolve_parameters  # 本行作用: 复用 CLI 解析逻辑
from engine.backtester import Backtester  # 本行作用: 引入回测核心
from engine.state_machine_trend_range import TrendRangeStateMachineRunner  # 本行作用: 引入状态机执行器
from engine.sweep import run_parameter_sweep  # 本行作用: 引入参数 sweep 编排
from report.orchestrator import export_charts_if_enabled, export_reports_bundle  # 本行作用: 引入导出与图表编排
from utils.run_context import (  # 本行作用: 引入运行上下文工具
    prepare_run_id as _prepare_run_id,
    resolve_logging_config as _resolve_logging_config,
    setup_logger,
)
from utils.run_summary import build_run_summary  # 本行作用: 引入回测汇总计算工具
from utils.timers import TimingManager  # 本行作用: 引入计时管理器


def main() -> None:
    """函数作用+运行流程: CLI 入口，串联单次或批量 SMA 回测"""
    config = cli_resolve_parameters()
    runtime_cfg = config.get("runtime", {})
    mode = (runtime_cfg.get("mode") or "backtest").lower()
    sweep_cfg = runtime_cfg.get("parameter_sweep")
    try:
        if mode == "state_machine_trend_range":
            _run_state_machine_backtest(config)
        elif sweep_cfg:
            _run_parameter_sweep(config, sweep_cfg)
        else:
            _run_single_backtest(config)
    except Exception:
        sys.exit(1)


def _run_single_backtest(config: dict) -> dict:
    """函数作用: 按当前配置执行一次完整回测并返回核心指标"""
    run_id = _prepare_run_id(config)
    logging_cfg = _resolve_logging_config(config, run_id)
    logger = setup_logger(logging_cfg)
    timers = TimingManager()
    logger.info("回测流程启动")
    backtester = Backtester(run_id=run_id, config=config, logger=logger, timers=timers)
    try:
        results = backtester.run()
        summary_df = results.get("summary_table", pd.DataFrame())
        output_dir = export_reports_bundle(
            run_id=run_id,
            config=config,
            results=results,
            summary_df=summary_df,
            default_trades=False,
            default_equity=True,
            default_summary=True,
            default_summary_cn=True,
            default_metadata=True,
            include_gpu_state=True,
        )
        export_charts_if_enabled(
            run_id=run_id,
            config=config,
            results=results,
            output_dir=output_dir,
            strategy_plot_indicators=getattr(backtester, "strategy_plot_indicators", None),
            logger=logger,
        )
        logger.info("全部任务完成，输出目录: %s", output_dir)
        return build_run_summary(results, summary_df, run_id, output_dir)
    except Exception as exc:
        logger.exception("回测流程失败: %s", exc)
        raise


def _run_state_machine_backtest(config: dict) -> dict:
    """状态机策略专用回测入口"""
    run_id = _prepare_run_id(config)
    logging_cfg = _resolve_logging_config(config, run_id)
    logger = setup_logger(logging_cfg)
    config.setdefault("metadata", {})["run_id"] = run_id
    logger.info("状态机回测启动")
    runner = TrendRangeStateMachineRunner(config=config, run_id=run_id, logger=logger)
    try:
        results = runner.run()
        summary_df = results.get("summary_table", pd.DataFrame())
        output_dir = export_reports_bundle(
            run_id=run_id,
            config=config,
            results=results,
            summary_df=summary_df,
            default_trades=True,
            default_equity=True,
            default_summary=True,
            default_summary_cn=True,
            default_metadata=True,
            include_gpu_state=False,
        )
        logger.info("全部任务完成，输出目录: %s", output_dir)
        return build_run_summary(results, summary_df, run_id, output_dir)
    except Exception as exc:
        logger.exception("状态机回测失败: %s", exc)
        raise


def _run_parameter_sweep(base_config: dict, sweep_cfg: dict) -> None:
    """函数作用: 根据 parameter_sweep 配置批量跑不同 SMA 窗口"""
    run_parameter_sweep(base_config, sweep_cfg, _run_single_backtest)


if __name__ == "__main__":
    main()
