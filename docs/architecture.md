# Architecture Overview

This document summarizes the current module responsibilities and layering to keep refactors behavior-preserving and auditable.

## Layers
- CLI/config: `cli.py`, `utils/config_io.py`, `utils/env.py`, `utils/pg.py`
- Orchestration: `main.py`, `utils/run_context.py`, `utils/run_summary.py`
- Core engine: `engine/backtester.py`, `engine/backtester_helpers.py`, `engine/pipeline/`
- Strategy/Signals: `strategies/`, `engine/signals.py`, `engine/rules.py`
- Execution: `engine/position.py`, `engine/broker.py`
- Data & infra: `data/`, `gpu/`, `report/`
- Shared utils: `utils/version.py`

## Key Modules
- `cli.py`: CLI parsing, YAML load, config merge, and parameter validation.
- `utils/config_io.py`: shared YAML loading and deep-merge helpers (used by CLI and utils).
- `utils/pg.py`: database connectivity self-check for CLI without data-layer coupling.
- `utils/version.py`: shared version loader used across engine modules.
- `utils/run_context.py`: run_id and logging setup.
- `utils/run_summary.py`: summary metric aggregation for run outputs.
- `engine/backtester.py`: end-to-end orchestration of the backtest pipeline.
- `engine/backtester_helpers.py`: pure helpers for order conversion, hashing, and config assembly.
- `engine/pipeline/data_stage.py`: stocklist/universe/data loading.
- `engine/pipeline/indicator_stage.py`: CPU/GPU indicator computation and signal standardization.
- `engine/broker.py`: order matching and trade event simulation.
- `engine/position.py`: position curve generation and risk controls.
- `report/orchestrator.py`: CSV/JSON/chart export orchestration.

## Legacy/Experimental
- `gpu/kernels.py`: experimental CUDA kernels not wired into the current runtime pipeline.
- `utils/params.py`: legacy parameter loader kept for compatibility; main entrypoint uses `cli.py`.
