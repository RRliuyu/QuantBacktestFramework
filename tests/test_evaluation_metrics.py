import unittest

import pandas as pd

from report.evaluation import compute_core_metrics, compute_drawdown_stats, compute_trade_metrics


class TestEvaluationMetrics(unittest.TestCase):
    def test_core_metrics_basic(self):
        equity = pd.Series([100.0, 110.0], index=pd.date_range("2023-01-01", periods=2, freq="D"))
        returns = equity.pct_change().fillna(0.0)
        metrics = compute_core_metrics(equity, returns, annual_factor=2, risk_free_rate=0.0)
        self.assertAlmostEqual(metrics["cagr"], 0.1, places=6)
        self.assertAlmostEqual(metrics["total_return"], 0.1, places=6)

    def test_drawdown_duration(self):
        equity = pd.Series([100.0, 120.0, 90.0, 110.0], index=pd.RangeIndex(4))
        stats = compute_drawdown_stats(equity)
        self.assertAlmostEqual(stats["max_drawdown"], -0.25, places=6)
        self.assertEqual(stats["max_drawdown_duration"], 2.0)

    def test_trade_metrics_basic(self):
        trades = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
                "ts_code": ["000001.SZ", "000001.SZ"],
                "side": ["buy", "sell"],
                "quantity": [10.0, 10.0],
                "price": [10.0, 12.0],
                "notional": [100.0, 120.0],
                "fee": [0.0, 0.0],
                "stamp_duty": [0.0, 0.0],
                "slippage": [0.0, 0.0],
            }
        )
        metrics = compute_trade_metrics(trades, pd.Series([100.0, 120.0]))
        self.assertEqual(metrics["trade_count"], 2)
        self.assertAlmostEqual(metrics["expectancy"], 20.0, places=6)
        self.assertAlmostEqual(metrics["win_rate"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
