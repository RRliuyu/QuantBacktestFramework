"""数据加载阶段：负责 Stocklist、股票池与行情读取"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

from data.db import build_db_config, create_pg_connection, fetch_batch_stock_data, load_stocklist_metadata
from data.universe import select_universe


class DataPipeline:
    """封装 Stocklist/股票池/行情的加载流程，便于在 Backtester 外复用"""

    def __init__(self, config, run_id: str, logger: logging.Logger) -> None:
        self.config = config
        self.run_id = run_id
        self.logger = logger

    # Stocklist -------------------------------------------------------------
    def load_stocklist(self) -> pd.DataFrame:
        """连接数据库或本地 CSV，返回 Stocklist DataFrame"""
        db_section = self.config.get("database", {})
        local_stocklist = db_section.get("stocklist_local_path")
        local_stocklist_path = Path(local_stocklist) if local_stocklist else None
        try:
            db_config = build_db_config(db_section)
        except ValueError as exc:
            self.logger.warning("Stocklist 数据库配置不完整: %s", exc)
            db_config = None
        self.logger.info(
            "Stocklist 优先尝试数据库数据: host=%s db=%s user=%s",
            db_config.get("PG_HOST") if db_config else "N/A",
            db_config.get("PG_DB") if db_config else "N/A",
            db_config.get("PG_USER") if db_config else "N/A",
        )
        if db_config:
            try:
                conn = create_pg_connection(db_config)
                try:
                    stocklist_df = load_stocklist_metadata(conn, self.logger)
                    self.logger.info("Stocklist 使用数据库数据，共 %s 条", len(stocklist_df))
                    return stocklist_df
                finally:
                    conn.close()
            except Exception as exc:  # pragma: no cover - 连接失败走本地 fallback
                self.logger.warning("连接数据库加载 Stocklist 失败=%s，将尝试使用本地测试数据", exc)
        else:
            self.logger.warning("未配置数据库连接信息，直接尝试本地主流数据")
        if local_stocklist_path and local_stocklist_path.exists():
            self.logger.warning("Stocklist 使用本地测试数据: %s", local_stocklist_path)
            stocklist_df = pd.read_csv(local_stocklist_path)
            for column in ("list_date", "delist_date"):
                if column in stocklist_df.columns:
                    stocklist_df[column] = pd.to_datetime(stocklist_df[column], errors="coerce").dt.date
            return stocklist_df
        if local_stocklist_path:
            self.logger.error("配置的本地 Stocklist 不存在: %s", local_stocklist_path)
        raise RuntimeError("无法从数据库加载 Stocklist，且本地测试数据无效，终止流程")

    # 股票池 ---------------------------------------------------------------
    def select_universe(self, stocklist_df: pd.DataFrame) -> List[str]:
        """根据配置筛选股票池"""
        universe_cfg = self.config.get("stock_pool", {})
        mode = universe_cfg.get("mode")
        industries = universe_cfg.get("industries") or []
        symbols = universe_cfg.get("tickers") or []
        custom_path = universe_cfg.get("custom_definition_path")
        sql_text = Path(custom_path).read_text(encoding="utf-8") if custom_path else None
        conn = None
        if sql_text:
            db_config = build_db_config(self.config.get("database", {}))
            conn = create_pg_connection(db_config)
        try:
            universe = select_universe(
                mode=mode,
                stocklist=stocklist_df,
                logger=self.logger,
                industries=industries,
                symbols=symbols,
                custom_sql=sql_text,
                conn=conn,
            )
        finally:
            if conn:
                conn.close()
        self.logger.info("股票池选择完成: 数量=%s", len(universe))
        return universe

    # 行情加载 -------------------------------------------------------------
    def fetch_market_data(self, universe: List[str]) -> Dict[str, pd.DataFrame]:
        """批量拉取行情数据并写入缓存目录"""
        db_section = self.config.get("database", {})
        local_market_dir = db_section.get("market_data_local_dir")
        db_config = None
        try:
            db_config = build_db_config(db_section)
        except ValueError as exc:
            self.logger.warning("行情数据库配置不完整: %s", exc)
        if db_config:
            try:
                conn = create_pg_connection(db_config)
                export_dir_template = self.config.get("export", {}).get("output_dir", f"exports/{self.run_id}")
                cache_dir = Path(export_dir_template.replace("${RUN_ID}", self.run_id))
                cache_dir.mkdir(parents=True, exist_ok=True)
                batch_size = int(self.config.get("gpu", {}).get("batch_size_stocks") or len(universe))
                batches = [universe[i : i + batch_size] for i in range(0, len(universe), batch_size)]
                results: Dict[str, pd.DataFrame] = {}
                schema = db_section.get("schema") or "public"
                try:
                    for batch in batches:
                        batch_data = fetch_batch_stock_data(conn, batch, cache_dir, self.run_id, self.logger, schema=schema)
                        results.update(batch_data)
                finally:
                    conn.close()
                self.logger.info("行情数据加载完成: 股票数量=%s", len(results))
                return results
            except Exception as exc:  # pragma: no cover - 异常时转用本地数据
                self.logger.warning("从数据库加载行情失败=%s，将尝试使用本地行情文件", exc)
        if local_market_dir:
            local_dir = Path(local_market_dir)
            results = self._load_local_market_data(local_dir, universe)
            return results
        raise RuntimeError("无法从数据库加载行情数据，且未配置本地行情目录")

    def _load_local_market_data(self, directory: Path, universe: List[str]) -> Dict[str, pd.DataFrame]:
        """加载本地 CSV 行情数据"""
        if not directory.exists():
            raise RuntimeError(f"本地行情目录不存在: {directory}")
        results: Dict[str, pd.DataFrame] = {}
        for ts_code in universe:
            file_path = directory / f"{ts_code}.csv"
            if not file_path.exists():
                self.logger.warning("本地行情文件缺失: %s", file_path)
                continue
            df = pd.read_csv(file_path)
            if "ts_code" not in df.columns:
                df["ts_code"] = ts_code
            if "trade_date" not in df.columns:
                self.logger.warning("行情文件缺少 trade_date 列: %s", file_path)
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d", errors="coerce")
            df.sort_values("trade_date", inplace=True)
            results[ts_code] = df
        if not results:
            raise RuntimeError(f"在本地行情目录 {directory} 中未找到任何有效数据")
        self.logger.warning("行情数据使用本地文件目录: %s，股票数=%s", directory, len(results))
        return results
