import logging
import unittest

import numpy as np
import pandas as pd

from engine.pipeline.indicator_stage import IndicatorPipeline


class TestIndicatorPipeline(unittest.TestCase):
    def test_pipeline_includes_new_indicators(self):
        dates = pd.date_range("2023-01-01", periods=5, freq="D")
        close = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        frame = pd.DataFrame(
            {
                "close": close,
                "high": close + 0.5,
                "low": close - 0.5,
                "volume": np.full(5, 10.0),
                "amount": close * 10.0,
            },
            index=dates,
        )
        panel_data = {"000001.SZ": frame}
        config = {
            "gpu": {"enabled": "false"},
            "indicator_params": {
                "ema": {"window": 3},
                "rsi": {"window": 3},
                "kdj": {"n": 3, "k": 3, "d": 3},
                "atr": {"window": 3},
                "boll": {"window": 3, "band_width": 2.0},
                "macd_fast": {"window": 3},
                "macd_slow": {"window": 5},
                "macd_signal": {"window": 2},
                "cci": {"window": 3, "constant": 0.015},
                "wma": {"window": 3},
                "roc": {"window": 2},
                "stoch": {"window": 3, "k": 3, "d": 3},
                "adx": {"window": 3},
                "obv": {"enabled": True},
                "mfi": {"window": 3},
                "vwap": {"enabled": True},
            },
            "strategy": {"name": "sma_cross", "params": {"fast_window": 2, "slow_window": 3}},
        }
        pipeline = IndicatorPipeline(config, logging.getLogger("test"))
        indicator_mapping, _, _, _ = pipeline.compute(panel_data)
        series_map = indicator_mapping["000001.SZ"]
        for key in [
            "WMA.value",
            "ROC.value",
            "STOCH.K",
            "STOCH.D",
            "ADX.value",
            "OBV.value",
            "MFI.value",
            "VWAP.value",
        ]:
            self.assertIn(key, series_map)
            self.assertEqual(len(series_map[key]), len(dates))
        self.assertAlmostEqual(series_map["VWAP.value"].iloc[-1], close[-1], places=6)
        self.assertAlmostEqual(series_map["OBV.value"].iloc[-1], 40.0, places=6)


if __name__ == "__main__":
    unittest.main()
