import unittest

import pandas as pd

from utils.run_summary import build_run_summary


class TestRunSummary(unittest.TestCase):
    def test_build_run_summary_with_data(self):
        results = {
            "total_return": 0.12,
            "annualized_return": 0.34,
            "sharpe": 1.2,
            "max_drawdown": 0.1,
            "calmar": 0.8,
        }
        summary_df = pd.DataFrame(
            {
                "win_rate": [0.2, 0.8],
                "trade_count": [1, 2],
            }
        )
        summary = build_run_summary(results, summary_df, "run-1", "exports/run-1")
        self.assertEqual(summary["run_id"], "run-1")
        self.assertEqual(summary["output_dir"], "exports/run-1")
        self.assertEqual(summary["total_return"], 0.12)
        self.assertEqual(summary["annualized_return"], 0.34)
        self.assertEqual(summary["sharpe"], 1.2)
        self.assertEqual(summary["max_drawdown"], 0.1)
        self.assertEqual(summary["calmar"], 0.8)
        self.assertEqual(summary["avg_win_rate"], 0.5)
        self.assertEqual(summary["median_win_rate"], 0.5)
        self.assertEqual(summary["total_trade_count"], 3)

    def test_build_run_summary_missing_columns(self):
        results = {}
        summary = build_run_summary(results, pd.DataFrame(), "run-2", "exports/run-2")
        self.assertEqual(summary["avg_win_rate"], None)
        self.assertEqual(summary["median_win_rate"], None)
        self.assertEqual(summary["total_trade_count"], 0)


if __name__ == "__main__":
    unittest.main()
