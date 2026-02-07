#!/usr/bin/env python3
"""生成本地测试用的逐股行情 CSV 数据"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_STOCKS = [
    "000001.SZ",
    "000002.SZ",
    "000004.SZ",
    "000006.SZ",
    "000007.SZ",
    "000008.SZ",
    "000009.SZ",
    "000010.SZ",
    "000012.SZ",
    "000016.SZ",
]


def _generate_single(ts_code: str, dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    base_price = rng.uniform(8.0, 20.0)
    daily_returns = rng.normal(loc=0.0005, scale=0.02, size=len(dates))
    close = base_price * np.cumprod(1 + daily_returns)
    close = np.round(close, 4)
    pre_close = np.roll(close, 1)
    pre_close[0] = close[0]
    open_price = pre_close * (1 + rng.normal(0, 0.005, len(dates)))
    high = np.maximum(open_price, close) * (1 + np.abs(rng.normal(0, 0.01, len(dates))))
    low = np.minimum(open_price, close) * (1 - np.abs(rng.normal(0, 0.01, len(dates))))
    change = close - pre_close
    pct_chg = np.divide(change, pre_close, out=np.zeros_like(change), where=pre_close != 0) * 100
    vol = rng.integers(200_000, 2_000_000, len(dates)).astype(float)
    amount = vol * (open_price + close) / 2
    adj = 100 + np.linspace(0, 5, len(dates)) + rng.normal(0, 0.5, len(dates))

    df = pd.DataFrame(
        {
            "trade_date": dates.strftime("%Y%m%d"),
            "open": np.round(open_price, 4),
            "high": np.round(high, 4),
            "low": np.round(low, 4),
            "close": close,
            "pre_close": np.round(pre_close, 4),
            "change": np.round(change, 4),
            "pct_chg": np.round(pct_chg, 2),
            "vol": np.round(vol, 2),
            "amount": np.round(amount, 3),
            "adj_factor": np.round(adj, 4),
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="生成本地行情样本 CSV")
    parser.add_argument("--output-dir", default="data/sample_prices", help="输出目录")
    parser.add_argument("--start", default="2000-01-01", help="开始日期，默认 2000-01-01")
    parser.add_argument("--end", default="2025-10-01", help="结束日期，默认 2025-10-01")
    parser.add_argument("--stocks", nargs="*", default=SAMPLE_STOCKS, help="需要生成的股票代码数组")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    dates = pd.date_range(args.start, args.end, freq="B")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    for ts_code in args.stocks:
        df = _generate_single(ts_code, dates, rng)
        path = out_dir / f"{ts_code}.csv"
        df.to_csv(path, index=False)
        print(f"Generated {path} with {len(df)} rows")


if __name__ == "__main__":
    main()
