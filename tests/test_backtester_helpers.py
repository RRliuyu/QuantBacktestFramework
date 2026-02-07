import unittest

import numpy as np
import pandas as pd

from engine.backtester_helpers import (
    build_position_config,
    build_price_arrays,
    hash_data,
    position_curve_to_orders,
    ratio_below_lot_threshold,
    record_slowest,
)
from engine.broker import BrokerConfig, LimitRuleConfig, PriceModelConfig


class TestBacktesterHelpers(unittest.TestCase):
    def _broker_config(self, lot_size: int = 100, capital: float = 1000.0) -> BrokerConfig:
        price_cfg = PriceModelConfig(
            price_model="open",
            slippage_bps=0.0,
            fee_bps=0.0,
            min_commission=0.0,
            stamp_duty_bps=0.0,
        )
        limit_cfg = LimitRuleConfig(rule="carry", check_mode="open", carry_forward_days=1)
        return BrokerConfig(
            capital_per_stock=capital,
            price=price_cfg,
            limit=limit_cfg,
            t_plus_one=False,
            lot_size=lot_size,
        )

    def test_record_slowest_limits(self):
        slowest = [("a", 1.0), ("b", 2.0)]
        record_slowest(slowest, "c", 3.0, limit=2)
        self.assertEqual(slowest, [("c", 3.0), ("b", 2.0)])

    def test_build_price_arrays_aligns(self):
        index = pd.to_datetime(["2020-01-01", "2020-01-02"])
        frame = pd.DataFrame({"open": [1.0, 2.0], "close": [1.5, 2.5]}, index=index)
        arrays = build_price_arrays(frame, index)
        self.assertTrue(np.array_equal(arrays["open"], np.array([1.0, 2.0])))
        self.assertTrue(np.array_equal(arrays["close"], np.array([1.5, 2.5])))

    def test_ratio_below_lot_threshold(self):
        broker_config = self._broker_config(lot_size=100, capital=1000.0)
        price_arrays = {"low": np.array([10.0])}
        self.assertTrue(ratio_below_lot_threshold(0.05, 0, price_arrays, broker_config))
        self.assertFalse(ratio_below_lot_threshold(1.0, 0, price_arrays, broker_config))

    def test_position_curve_to_orders(self):
        broker_config = self._broker_config(lot_size=100, capital=1000.0)
        index = pd.to_datetime(["2020-01-01", "2020-01-02"])
        curve = pd.Series([0.0, 1.0], index=index)
        orders = position_curve_to_orders(curve, "000001.SZ", broker_config, {})
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].side, "buy")
        self.assertEqual(orders[0].target_ratio, 1.0)
        self.assertEqual(orders[0].trade_date, index[1])
        self.assertEqual(orders[0].reason, "entry")

    def test_hash_data_stable(self):
        curves = {
            "000001.SZ": pd.Series([1.0, 2.0]),
            "000002.SZ": pd.Series([2.0, 3.0]),
        }
        first = hash_data(curves)
        second = hash_data(curves)
        self.assertEqual(first, second)
        curves["000001.SZ"] = pd.Series([1.0, 2.1])
        self.assertNotEqual(first, hash_data(curves))

    def test_build_position_config(self):
        pos_cfg = {"mode": "fixed_ratio", "base_value": 0.5, "pyramid": {"mode": "add", "step": 0.2}}
        risk_cfg = {"atr_multiplier": 2.0, "max_drawdown": -0.2}
        config = build_position_config(pos_cfg, risk_cfg)
        self.assertEqual(config.base_mode, "fixed_ratio")
        self.assertEqual(config.base_value, 0.5)
        self.assertIsNotNone(config.pyramid)
        self.assertIsNotNone(config.risk)


if __name__ == "__main__":
    unittest.main()
