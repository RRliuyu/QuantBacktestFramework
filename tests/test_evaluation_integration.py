import tempfile
import unittest
from pathlib import Path

import pandas as pd

from report.evaluate_cli import evaluate_runs
from report.evaluation import EvaluationConfig


class TestEvaluationIntegration(unittest.TestCase):
    def test_evaluation_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "sample_run"
            run_dir.mkdir(parents=True, exist_ok=True)
            trades = pd.DataFrame(
                {
                    "交易日期": ["2023-01-02", "2023-01-03"],
                    "股票代码": ["000001深市", "000001深市"],
                    "买卖方向": ["买入", "卖出"],
                    "成交数量": [10.0, 10.0],
                    "成交价格": [10.0, 11.0],
                    "成交金额": [100.0, 110.0],
                    "手续费": [0.0, 0.0],
                    "印花税": [0.0, 0.0],
                    "滑点成本": [0.0, 0.0],
                    "顺延备注": ["即时成交", "即时成交"],
                    "信号原因": ["entry", "exit"],
                }
            )
            trades.to_csv(run_dir / "成交明细_sample_run.csv", index=False, encoding="utf-8")
            equity = pd.DataFrame(
                {
                    "交易日期": ["2023-01-02", "2023-01-03"],
                    "账户权益": [100000.0, 100010.0],
                }
            )
            equity.to_csv(run_dir / "权益曲线_000001深市_sample_run.csv", index=False, encoding="utf-8")

            out_dir = Path(tmpdir) / "evaluation"
            out_dir.mkdir(parents=True, exist_ok=True)
            results = evaluate_runs([run_dir], out_dir, EvaluationConfig())

            self.assertTrue(results["metrics_summary"].exists())
            self.assertTrue(results["scorecard"].exists())
            self.assertTrue(results["detail"].exists())
            self.assertTrue(results["report"].exists())


if __name__ == "__main__":
    unittest.main()
