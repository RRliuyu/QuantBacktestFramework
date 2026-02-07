import tempfile
import unittest
from pathlib import Path

import cli


class TestCliConfigHelpers(unittest.TestCase):
    def test_load_yaml_config_none_returns_empty(self):
        self.assertEqual(cli.load_yaml_config(None), {})

    def test_load_yaml_config_empty_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.yaml"
            path.write_text("", encoding="utf-8")
            self.assertEqual(cli.load_yaml_config(str(path)), {})

    def test_deep_merge_prefers_override(self):
        base = {"a": 1, "b": {"c": 2, "d": 3}}
        override = {"b": {"c": 99}, "e": 5}
        merged = cli.deep_merge(base, override)
        self.assertEqual(merged["a"], 1)
        self.assertEqual(merged["b"]["c"], 99)
        self.assertEqual(merged["b"]["d"], 3)
        self.assertEqual(merged["e"], 5)

    def test_parse_symbol_list(self):
        symbols = cli._parse_symbol_list("000001.SZ, 000002.SZ 000003.SZ")
        self.assertEqual(symbols, ["000001.SZ", "000002.SZ", "000003.SZ"])

    def test_build_cli_overrides_maps_sections(self):
        args = {
            "mode": "full",
            "stock_pool_scope": "custom",
            "stock_pool_tickers": "000001.SZ,000002.SZ",
            "time_start": "2020-01-01",
            "time_end": "2020-12-31",
            "strategy_dsl": "PRICE.close > EMA.value",
            "matching_fee_rate": "1.5",
            "position_per_stock": "100000",
            "gpu_enable": "true",
            "export_dir": "exports/${RUN_ID}",
            "chart_grid": "3x1",
            "chart_size": "1200x320",
            "log_level": "INFO",
        }
        overrides = cli.build_cli_overrides(args)
        self.assertEqual(overrides["runtime"]["mode"], "full")
        self.assertEqual(overrides["stock_pool"]["mode"], "custom")
        self.assertEqual(overrides["stock_pool"]["tickers"], ["000001.SZ", "000002.SZ"])
        self.assertEqual(overrides["time_range"]["start"], "2020-01-01")
        self.assertEqual(overrides["time_range"]["end"], "2020-12-31")
        self.assertEqual(overrides["strategy"]["dsl_rules"], "PRICE.close > EMA.value")
        self.assertEqual(overrides["matching"]["fee_rate"], "1.5")
        self.assertEqual(overrides["position_control"]["per_stock_capital"], "100000")
        self.assertEqual(overrides["gpu"]["enabled"], "true")
        self.assertEqual(overrides["export"]["output_dir"], "exports/${RUN_ID}")
        self.assertEqual(overrides["charts"]["grid_rows"], 3)
        self.assertEqual(overrides["charts"]["grid_cols"], 1)
        self.assertEqual(overrides["charts"]["subplot_width"], "1200px")
        self.assertEqual(overrides["charts"]["subplot_height"], "320px")
        self.assertEqual(overrides["logging"]["level"], "INFO")

    def test_apply_matching_aliases_sets_defaults(self):
        config = {
            "matching": {
                "fee_rate": 1.2,
                "slippage": 2.5,
                "limit_move_extension": "carry",
                "halt_adjustment": "ignore",
            }
        }
        cli._apply_matching_aliases(config)
        self.assertEqual(config["price_model"]["fee_bps"], 1.2)
        self.assertEqual(config["price_model"]["slippage_bps"], 2.5)
        self.assertEqual(config["broker"]["limit_rule"]["rule"], "carry")
        self.assertEqual(config["broker"]["halt_adjustment"], "ignore")

    def test_apply_matching_aliases_respects_existing(self):
        config = {
            "matching": {"fee_rate": 1.2},
            "price_model": {"fee_bps": 9.9},
        }
        cli._apply_matching_aliases(config)
        self.assertEqual(config["price_model"]["fee_bps"], 9.9)


if __name__ == "__main__":
    unittest.main()
