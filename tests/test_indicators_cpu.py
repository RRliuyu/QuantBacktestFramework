import logging
import unittest

import numpy as np

from indicators.indicators_cpu import CPUIndicatorEngine


class TestCPUIndicators(unittest.TestCase):
    def setUp(self):
        self.engine = CPUIndicatorEngine(logger=logging.getLogger("test"))

    def test_wma_basic(self):
        prices = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = self.engine.compute_wma(prices, window=3)[0]
        expected = np.array([np.nan, np.nan, 14.0 / 6.0, 20.0 / 6.0, 26.0 / 6.0])
        np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)

    def test_roc_basic(self):
        prices = np.array([100.0, 110.0, 121.0])
        result = self.engine.compute_roc(prices, window=1)[0]
        expected = np.array([np.nan, 10.0, 10.0])
        np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)

    def test_stoch_constant(self):
        high = np.array([1.0, 1.0, 1.0, 1.0])
        low = np.array([1.0, 1.0, 1.0, 1.0])
        close = np.array([1.0, 1.0, 1.0, 1.0])
        k_arr, d_arr = self.engine.compute_stoch(high, low, close, window=3, k_smooth=3, d_smooth=3)
        expected_k2 = 50.0 * 2 / 3
        expected_k3 = expected_k2 * 2 / 3
        expected_d2 = (50.0 * 2 + expected_k2) / 3
        expected_d3 = (expected_d2 * 2 + expected_k3) / 3
        expected_k = np.array([np.nan, np.nan, expected_k2, expected_k3])
        expected_d = np.array([np.nan, np.nan, expected_d2, expected_d3])
        np.testing.assert_allclose(k_arr[0], expected_k, rtol=1e-6, equal_nan=True)
        np.testing.assert_allclose(d_arr[0], expected_d, rtol=1e-6, equal_nan=True)

    def test_adx_simple_trend(self):
        high = np.array([2.0, 3.0, 4.0, 5.0])
        low = np.array([1.0, 2.0, 3.0, 4.0])
        close = np.array([1.5, 2.5, 3.5, 4.5])
        result = self.engine.compute_adx(high, low, close, window=2)[0]
        self.assertTrue(np.isnan(result[0]))
        self.assertTrue(np.isnan(result[1]))
        self.assertTrue(np.isnan(result[2]))
        self.assertAlmostEqual(result[3], 100.0, places=6)

    def test_obv_basic(self):
        close = np.array([1.0, 2.0, 1.0, 1.0])
        volume = np.array([10.0, 10.0, 10.0, 10.0])
        result = self.engine.compute_obv(close, volume)[0]
        expected = np.array([0.0, 10.0, 0.0, 0.0])
        np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)

    def test_mfi_basic(self):
        high = np.array([1.0, 2.0, 1.0])
        low = np.array([1.0, 2.0, 1.0])
        close = np.array([1.0, 2.0, 1.0])
        volume = np.array([10.0, 10.0, 10.0])
        result = self.engine.compute_mfi(high, low, close, volume, window=2)[0]
        expected = np.array([np.nan, np.nan, 100.0 - 100.0 / (1.0 + 2.0)])
        np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)

    def test_vwap_basic(self):
        volume = np.array([10.0, 0.0, 20.0])
        amount = np.array([100.0, 50.0, 400.0])
        result = self.engine.compute_vwap(volume, amount)[0]
        expected = np.array([10.0, np.nan, 20.0])
        np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
