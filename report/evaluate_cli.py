"""CLI entry for offline evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from report.evaluation import (
    EvaluationConfig,
    build_diagnostics,
    build_scorecard,
    compute_core_metrics,
    compute_cost_stress,
    compute_executability,
    compute_monthly_stats,
    compute_returns_from_equity,
    compute_segment_metrics,
    compute_trade_metrics,
    infer_annual_factor,
    render_markdown_report,
)
from report.evaluation_adapter import build_evaluation_input, discover_run_dirs

METRICS_COLUMN_MAP_ZH = {
    "run_id": "运行ID",
    "strategy_name": "策略名称",
    "frequency": "频率",
    "start_date": "开始日期",
    "end_date": "结束日期",
    "cagr": "年化复合收益",
    "annualized_vol": "年化波动",
    "sharpe": "夏普比率",
    "sortino": "索提诺比率",
    "calmar": "卡玛比率",
    "total_return": "总收益",
    "max_drawdown": "最大回撤",
    "max_drawdown_duration": "回撤持续期",
    "drawdown_start": "回撤起点",
    "drawdown_end": "回撤终点",
    "monthly_win_rate": "月度胜率",
    "trade_count": "交易次数",
    "win_rate": "胜率",
    "profit_factor": "盈亏因子",
    "avg_win": "平均盈利",
    "avg_loss": "平均亏损",
    "expectancy": "单笔期望",
    "avg_holding_period": "平均持仓天数",
    "max_single_trade_loss": "单笔最大亏损",
    "tail_trade_loss_avg": "最差5%平均亏损",
    "tail_trade_loss_p05": "最差5%分位",
    "turnover": "换手率",
    "fill_fail_rate": "成交失败率",
    "suspension_days": "停牌持仓天数",
    "limit_up_days": "涨停持仓天数",
    "limit_down_days": "跌停持仓天数",
    "capacity_ratio_mean": "成交额占比均值",
    "capacity_ratio_max": "成交额占比最大",
    "cost_cagr_drop": "成本后CAGR降幅",
    "segment_stability": "分段稳定性",
}

SCORECARD_COLUMN_MAP_ZH = {
    "run_id": "运行ID",
    "strategy_name": "策略名称",
    "return_quality": "收益质量评分",
    "risk_control": "风险控制评分",
    "cost_execution": "成本与可执行评分",
    "robustness": "稳健性评分",
    "total_score": "总分",
    "diagnostics": "诊断摘要",
    "rank": "排名",
}


def _parse_bps_list(value: str) -> List[int]:
    items = [item.strip() for item in str(value).split(",") if item.strip()]
    bps_list = []
    for item in items:
        try:
            bps_list.append(int(float(item)))
        except ValueError:
            continue
    return bps_list or [0, 5, 10, 20]


def _ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def evaluate_runs(run_dirs: List[Path], out_dir: Path, config: EvaluationConfig) -> Dict[str, Any]:
    summary_rows: List[Dict[str, Any]] = []
    scorecard_rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}

    for run_dir in run_dirs:
        data = build_evaluation_input(run_dir)
        equity = data.equity_curve
        returns = data.returns
        if equity is not None and (returns is None or returns.empty):
            returns = compute_returns_from_equity(equity)
        annual_factor, freq = infer_annual_factor(equity.index if equity is not None else pd.Index([]), data.frequency or config.annualization_hint)
        if equity is not None:
            core = compute_core_metrics(equity, returns, annual_factor, config.risk_free_rate)
        else:
            core = {
                "cagr": pd.NA,
                "annualized_vol": pd.NA,
                "sharpe": pd.NA,
                "sortino": pd.NA,
                "calmar": pd.NA,
                "total_return": pd.NA,
                "max_drawdown": pd.NA,
                "max_drawdown_duration": pd.NA,
                "drawdown_start": None,
                "drawdown_end": None,
            }
        monthly = compute_monthly_stats(equity) if equity is not None else {}
        trade_metrics = compute_trade_metrics(data.trades, equity) if equity is not None else compute_trade_metrics(data.trades, pd.Series(dtype=float))
        cost_stress = compute_cost_stress(equity, data.trades, config.bps_list) if equity is not None else {"scenarios": {}, "sensitivity": {}}
        exec_stats = compute_executability(data.trades, data.equity_by_symbol, data.market_data)
        segments = compute_segment_metrics(equity, config.risk_free_rate) if equity is not None else {"segments": [], "stability": None}

        metrics = {
            "run_id": data.run_id,
            "strategy_name": data.strategy_name,
            "frequency": freq,
            "start_date": data.start_date,
            "end_date": data.end_date,
            **core,
            "monthly_win_rate": monthly.get("monthly_win_rate"),
            **trade_metrics,
            "fill_fail_rate": exec_stats.get("fill_fail_rate"),
            "suspension_days": exec_stats.get("suspension_days"),
            "limit_up_days": exec_stats.get("limit_up_days"),
            "limit_down_days": exec_stats.get("limit_down_days"),
            "capacity_ratio_mean": exec_stats.get("capacity_ratio_mean"),
            "capacity_ratio_max": exec_stats.get("capacity_ratio_max"),
            "cost_cagr_drop": cost_stress.get("sensitivity", {}).get("cagr_drop"),
            "segment_stability": segments.get("stability"),
        }
        score = build_scorecard(metrics, config)
        diagnostics = build_diagnostics(metrics)
        if equity is None:
            diagnostics.append("缺少权益曲线")

        summary_rows.append(metrics)
        scorecard_rows.append({
            "run_id": data.run_id,
            "strategy_name": data.strategy_name,
            "return_quality": score.get("return_quality"),
            "risk_control": score.get("risk_control"),
            "cost_execution": score.get("cost_execution"),
            "robustness": score.get("robustness"),
            "total_score": score.get("total_score"),
            "diagnostics": "、".join(diagnostics),
        })
        details[data.run_id] = {
            "metrics": metrics,
            "monthly": monthly,
            "trade_metrics": trade_metrics,
            "cost_stress": cost_stress,
            "executability": exec_stats,
            "segments": segments,
            "diagnostics": diagnostics,
        }

    summary_df = pd.DataFrame(summary_rows)
    scorecard_df = pd.DataFrame(scorecard_rows)
    if not scorecard_df.empty:
        scorecard_df.sort_values(["total_score", "run_id"], ascending=[False, True], inplace=True)
        scorecard_df["rank"] = range(1, len(scorecard_df) + 1)
    summary_df_zh = summary_df.rename(columns={k: v for k, v in METRICS_COLUMN_MAP_ZH.items() if k in summary_df.columns})
    scorecard_df_zh = scorecard_df.rename(columns={k: v for k, v in SCORECARD_COLUMN_MAP_ZH.items() if k in scorecard_df.columns})
    report_text = render_markdown_report(summary_df_zh, scorecard_df_zh, details)

    metrics_path = out_dir / "metrics_summary.csv"
    scorecard_path = out_dir / "scorecard.csv"
    detail_path = out_dir / "metrics_detail.json"
    report_path = out_dir / "report.md"

    summary_df_zh.to_csv(metrics_path, index=False, encoding="utf-8")
    scorecard_df_zh.to_csv(scorecard_path, index=False, encoding="utf-8")
    import json as _json
    detail_path.write_text(_json.dumps(details, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "metrics_summary": metrics_path,
        "scorecard": scorecard_path,
        "detail": detail_path,
        "report": report_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="离线策略评估：读取 run_dir 输出统一指标、评分卡与报告")
    parser.add_argument("--run-dir", action="append", help="单个回测输出目录，可重复传入")
    parser.add_argument("--runs-root", help="扫描目录下的多个 run_dir")
    parser.add_argument("--out", dest="out_dir", help="评估输出目录，默认 evaluation/<timestamp>")
    parser.add_argument("--bps", dest="bps_list", help="成本压力测试 bps 列表，如 0,5,10,20")
    parser.add_argument("--risk-free", dest="risk_free", help="无风险利率，默认 0")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_dirs = []
    if args.run_dir:
        run_dirs.extend([Path(item) for item in args.run_dir])
    if args.runs_root:
        run_dirs.extend(discover_run_dirs(Path(args.runs_root)))
    run_dirs = [path for path in run_dirs if path.exists()]
    if not run_dirs:
        raise SystemExit("未找到有效的 run_dir，请检查 --run-dir 或 --runs-root")
    out_dir = Path(args.out_dir) if args.out_dir else Path("evaluation") / pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    _ensure_output_dir(out_dir)
    config = EvaluationConfig()
    if args.bps_list:
        config.bps_list = _parse_bps_list(args.bps_list)
    if args.risk_free:
        try:
            config.risk_free_rate = float(args.risk_free)
        except ValueError:
            pass
    evaluate_runs(run_dirs, out_dir, config)
    print(f"评估完成，输出目录: {out_dir}")


if __name__ == "__main__":
    main()
