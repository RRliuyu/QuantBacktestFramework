import unittest

from engine import sweep


class TestSweepHelpers(unittest.TestCase):
    def test_resolve_value_range_from_values(self):
        cfg = {"values": [1, 2.0, "3"]}
        self.assertEqual(sweep.resolve_value_range(cfg, "x"), [1, 2, 3])

    def test_resolve_value_range_from_start_end(self):
        cfg = {"start": 1, "end": 3, "step": 1}
        self.assertEqual(sweep.resolve_value_range(cfg, "x"), [1, 2, 3])

    def test_apply_sma_window_updates_config(self):
        config = {
            "execution_graph": {"signal_basis": {"ma": "SMA(10)"}},
            "strategy": {"params": {"slow_window": 10}},
        }
        sweep.apply_sma_window(config, 20)
        self.assertEqual(config["indicator_params"]["sma"]["window"], 20)
        self.assertEqual(config["strategy"]["params"]["slow_window"], 20)
        self.assertEqual(config["execution_graph"]["signal_basis"]["ma"], "SMA(20)")

    def test_format_template(self):
        context = {"sma_threshold": 5}
        self.assertEqual(sweep.format_template("SMA>{sma_threshold}", context), "SMA>5")
        self.assertEqual(sweep.format_template("SMA>${sma_threshold}", context), "SMA>${sma_threshold}")

    def test_format_sweep_label_fallback(self):
        label = sweep.format_sweep_label("{config}_{missing}", "base", {"window": 5})
        self.assertEqual(label, "base_window5")


if __name__ == "__main__":
    unittest.main()
