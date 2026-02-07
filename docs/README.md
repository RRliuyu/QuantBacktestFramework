# 项目详细功能介绍与使用方法

> 标注说明：
> - 【代码事实】明确来自当前仓库代码或配置文件的事实。
> - 【建议】基于代码行为给出的使用建议或实践经验，非代码强制逻辑。

## A. 项目概览
- 【代码事实】项目主入口为 `main.py`，流程为：解析参数 -> 数据加载 -> 指标计算 -> 策略/DSL 规则 -> 仓位/撮合 -> 绩效汇总 -> 导出报告与图表。
- 【代码事实】支持两类运行模式：常规回测 `runtime.mode=backtest`；状态机回测 `runtime.mode=state_machine_trend_range`（走独立执行器）。
- 【代码事实】指标计算支持 GPU (CuPy) 与 CPU 双路径，GPU 不可用时自动回退到 CPU 并记录原因。
- 【代码事实】数据源优先从 PostgreSQL 读取，失败后回退本地 CSV（Stocklist + 行情目录）。
- 【代码事实】输出包含：成交明细 CSV、逐股权益曲线 CSV、绩效汇总 CSV、元数据 JSON；可选生成 HTML 图表报告。
- 【代码事实】提供离线评估工具，可汇总多个回测输出目录生成指标汇总、评分卡与报告（`report/evaluate_cli.py`）。

## B. 快速开始
### B.1 环境准备
- 【代码事实】依赖版本由 `requirements.txt` 给出（numpy/pandas/cupy-cuda12x/pycuda/psycopg2/PyYAML/pyecharts/tushare 等）。
- 【建议】使用虚拟环境安装依赖：
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### B.2 数据准备（两种路径）
#### 方案 1：PostgreSQL 数据库（正式数据）
- 【代码事实】Stocklist 表读取 SQL 固定为 `SELECT ts_code, industry, market, list_date, area FROM "public"."Stocklist"`。
- 【代码事实】行情表从物化视图读取，命名规则为 `"{schema}"."mv_qfq_<6位代码>"`，查询字段为 `trade_date, open, high, low, close, vol, amount, adj_factor`。
- 【代码事实】PostgreSQL 连接参数来自 CLI/环境变量/YAML 合并，缺失会直接报错（`utils.env.build_pg_config`）。
- 【建议】如果需要批量构建 `mv_qfq_*` 视图，可使用 `downloadstock.py`（TuShare -> PostgreSQL），该脚本支持 `--refresh-only` 仅刷新物化视图。

#### 方案 2：本地 CSV（快速本地跑通）
- 【代码事实】本地 Stocklist 路径来自 `database.stocklist_local_path`，行情目录来自 `database.market_data_local_dir`。
- 【代码事实】本地行情文件要求含 `trade_date` 列（YYYYMMDD），缺失会被跳过；缺少 `ts_code` 会自动补齐；指标/撮合需要 `open/high/low/close`，量价指标需要 `volume/amount`。
- 【代码事实】仓库已提供示例：`data/sample_stocklist.csv` 与 `data/sample_prices/`。
- 【建议】如需重新生成本地行情样本，可运行：
```bash
python scripts/generate_sample_prices.py --output-dir data/sample_prices
```

### B.3 最小可运行路径（从零跑一次回测）
#### 路径 1：使用仓库自带样例配置
- 【代码事实】`config/sma18_full.yaml` 含完整回测配置（含本地兜底数据路径）。
- 【代码事实】`main.py` 会调用 `cli.resolve_parameters` 校验 `runtime.mode`、`strategy.dsl_rules`/`strategy.name`、`time_range.start/end` 必填。
- 【建议】直接执行：
```bash
python main.py --config-path config/sma18_full.yaml
```
- 【注意】YAML 中 `${PG_HOST}` 等不会被代码自动展开，若要使用数据库请替换为真实值或改用环境变量 + 空值 YAML（见配置说明）。

#### 路径 2：状态机回测
- 【代码事实】`config/state_machine_full_trend_range.yaml` 已包含 `runtime.mode=state_machine_trend_range` 与状态机参数。
- 【建议】执行：
```bash
python main.py --config-path config/state_machine_full_trend_range.yaml
```

#### 数据库连通性自检
- 【代码事实】`--check-db-only` 仅做 PostgreSQL 连通性检查并退出。
```bash
python main.py --config-path config/sma18_full.yaml --check-db-only
```

## C. 功能详解（参数与使用方式，按模块）
> 说明：本节强调“每个功能有哪些参数、如何使用”。所有参数均来自代码与配置样例。若未特别标注，默认应通过 YAML 配置；CLI 只覆盖部分字段（见各小节）。

### C.1 数据加载与股票池（data/ + engine/pipeline/data_stage.py）
**用途**
- 负责加载 Stocklist（股票元数据）、选择股票池、批量拉取行情数据，并最终在主流程中对齐统一交易日历。

**参数清单（YAML 路径）**
- `database.host/port/dbname/user/password/schema`：PostgreSQL 连接信息。
- `database.stocklist_local_path`：本地 Stocklist CSV 路径（数据库失败时回退）。
- `database.market_data_local_dir`：本地行情 CSV 目录（数据库失败时回退）。
- `database.read_batch_size`：预留字段，当前未被 data 层读取。
- `pg.host/port/db/user/pass/schema/auto_detect_wsl`：用于 CLI 合并 PG 配置并回写到 `database.*`。
- `stock_pool.mode`：`full/industry/custom/single/multi`。
- `stock_pool.industries`：`industry` 模式下使用，完全匹配 Stocklist 的 `industry` 列。
- `stock_pool.tickers`：`single/multi` 模式下使用。
- `stock_pool.custom_definition_path`：`custom` 模式下 SQL 文件路径，取结果第一列为股票代码。
- `time_range.start/end`：统一交易日历裁剪范围。
- `time_range.frequency`：仅作为元数据/评估频率，不直接影响回测。

**CLI 覆盖（存在时）**
- `--stock-pool-scope` → `stock_pool.mode`
- `--stock-pool-tickers` → `stock_pool.tickers`
- `--stock-pool-custom-path` → `stock_pool.custom_definition_path`
- `--time-start` → `time_range.start`
- `--time-end` → `time_range.end`
- `--time-frequency` → `time_range.frequency`
- `--pg-host/--pg-port/--pg-db/--pg-user/--pg-pass/--pg-schema` → 合并到 `pg.*` 并回写 `database.*`
- `--pg-auto-detect-wsl` → `pg.auto_detect_wsl`

**输入与输出**
- 输入：数据库连接信息或本地 CSV 路径；股票池条件；时间区间。
- 输出：
  - Stocklist DataFrame（含 `ts_code/industry/market/list_date/area`）；
  - 股票池列表（`List[str]`）；
  - 行情 DataFrame 字典（`Dict[ts_code, DataFrame]`）。

**内部流程（做了哪些步骤）**
1) **加载 Stocklist**
   - 优先尝试数据库 `public.Stocklist`；失败则尝试 `database.stocklist_local_path` CSV。
   - 本地 CSV 会对 `list_date/delist_date` 做日期转换。
2) **选择股票池**
   - `full`：全量 ts_code。
   - `industry`：按行业列表过滤（完全匹配）。
   - `custom`：读取 SQL 文件并在数据库执行（取第一列为 ts_code）。
   - `single/multi`：使用 `tickers` 列表。
3) **拉取行情数据**
   - 优先数据库：通过 `data/db.py` 按股票视图 `"{schema}"."mv_qfq_<6位代码>"` 拉取，并写入 parquet 缓存（目录来自 `export.output_dir`）。
   - 数据库失败或缺配置则回退本地 CSV：目录下必须有 `<TS_CODE>.csv`。
4) **统一交易日历与对齐**（在 `Backtester` 与状态机执行器中完成）
   - 汇总所有股票交易日，裁剪到 `time_range.start/end`。
   - 以该日历对齐各股票数据；缺失日期会被记录并告警。

**如何使用（建议流程）**
1) 数据库环境：确保 PG 环境变量齐全；确认 Stocklist 表和 `mv_qfq_*` 视图存在。
2) 本地环境：配置 `database.stocklist_local_path` 与 `database.market_data_local_dir`，且 CSV 满足字段要求。
3) 运行回测：`python main.py --config-path <CONFIG>`。

**常见错误与边界**
- Stocklist 与本地 CSV 均不可用 → 直接抛错终止。
- `custom` 模式无数据库连接 → 抛错。
- 本地行情缺 `trade_date` 或关键字段 → 单股跳过，可能导致股票池为空或回测失败。


### C.2 指标计算（engine/pipeline/indicator_stage.py + indicators/ + gpu/）
**用途**
- 根据策略/DSL/仓位/图表所需字段计算指标，并输出标准化信号供策略与规则引擎使用。

**参数清单（YAML 路径）**
- `indicator_params` 下每个指标的参数：
  - `sma.window` → 输出 `SMA`；额外 `SMA.w{n}`。
  - `ema.window` → 输出 `EMA.value`（`ema.decay` 当前未使用）。
  - `wma.window` → 输出 `WMA.value`。
  - `rsi.window` → 输出 `RSI.value`（`upper/lower` 当前未参与指标计算）。
  - `kdj.n/k/d` → 输出 `KDJ.K/KDJ.D/KDJ.J`。
  - `stoch.window/k/d` → 输出 `STOCH.K/STOCH.D`。
  - `atr.window` → 输出 `ATR.value`（`multiplier` 当前不参与指标计算）。
  - `adx.window` → 输出 `ADX.value`。
  - `roc.window` → 输出 `ROC.value`。
  - `cci.window/constant` → 输出 `CCI.value`。
  - `boll.window/band_width` → 输出 `BOLL.mid/BOLL.upper/BOLL.lower`。
  - `macd_fast.window` / `macd_slow.window` / `macd_signal.window` → 输出 `MACD.diff/MACD.dea/MACD.hist`。
  - `obv.enabled` → 输出 `OBV.value`（需要 volume）。
  - `mfi.window` → 输出 `MFI.value`（需要 high/low/close/volume）。
  - `vwap.enabled` → 输出 `VWAP.value`（需要 amount/volume）。
  - `rvol.window` → 输出 `RVOL{window}`（需要 volume）。
  - `state_machine.enabled/sma_windows/slope_window/trend_gap_threshold/slope_threshold` → 生成 `STATE.*` 指标。
  - `custom.definitions`：预留字段，当前未被指标管线读取。

**CLI 覆盖（存在时）**
- `--indicator-sma-window` → `indicator_params.sma.window`
- `--indicator-ema-window/--indicator-ema-decay`
- `--indicator-wma-window`
- `--indicator-rsi-window/--indicator-rsi-upper/--indicator-rsi-lower`
- `--indicator-kdj-n/--indicator-kdj-k/--indicator-kdj-d`
- `--indicator-stoch-window/--indicator-stoch-k/--indicator-stoch-d`
- `--indicator-atr-window/--indicator-atr-multiplier`
- `--indicator-adx-window`
- `--indicator-roc-window`
- `--indicator-cci-window/--indicator-cci-constant`
- `--indicator-boll-window/--indicator-boll-band-width`
- `--indicator-macd-fast-window/--indicator-macd-slow-window/--indicator-macd-signal-window`
- `--indicator-obv-enabled`
- `--indicator-mfi-window`
- `--indicator-vwap-enabled`
- `--indicator-rvol-window`
- `--indicator-state-machine-enabled/--indicator-state-machine-sma-windows/--indicator-state-machine-slope-window/--indicator-state-machine-trend-gap-threshold/--indicator-state-machine-slope-threshold`

**输入与输出**
- 输入：对齐后的行情面板 `panel_data`（每个 ts_code 的 DataFrame）。
- 输出：
  - `indicator_outputs`：原始指标映射（每个 ts_code -> {指标字段: Series}）。
  - `standardized`：标准化信号（扁平化字段名，如 `MACD.hist`）。
  - `strategy_plot_indicators`：图表建议展示的指标列表。
  - `gpu_state`：GPU 可用状态与资源信息。

**内部流程（做了哪些步骤）**
1) **收集所需指标**
   - 从 DSL 规则、策略参数、仓位模式、风险控制（ATR）、图表需求中解析所需字段。
2) **构建 SMA 计划**
   - `SMA` 主窗口优先取 `strategy.params.slow_window`，否则取 `indicator_params.sma.window`，默认 20。
   - `SMA.fast` 需要 `fast_window > 1`。
   - `SMA.w{n}` 用于状态机或显式需求。
3) **选择 GPU/CPU 引擎**
   - `gpu.enabled=true` 且 CuPy 可用 → GPU；否则 CPU。
   - 记录 `gpu_state`（device/streams/memory）。
4) **批次计算指标**
   - `gpu.batch_size_stocks` 控制每批股票数。
   - 对 `close/high/low/volume/amount` 构建矩阵并计算各指标。
5) **补充 STATE.* 指标**
   - 当启用 `indicator_params.state_machine` 或 DSL 需要 `STATE.*` 时生成趋势/区间相关信号。
6) **标准化信号**
   - 将指标输出扁平化为 `Indicator.field` 形式供 DSL/策略引用。

**如何使用**
1) 在 YAML 中补齐需要的指标窗口。
2) 在 DSL/策略参数中引用输出字段（如 `PRICE.close`、`SMA`、`MACD.hist`）。
3) 需要 GPU 加速时，确保 CuPy 可用并设置 `gpu.enabled=true`。

**边界与注意**
- 若行情缺 `volume/amount`，OBV/MFI/VWAP/RVOL 会返回 NaN。
- 若 DSL 引用了未计算的指标字段，将在规则评估时抛 `KeyError`。


### C.3 策略与 DSL 规则（strategies/ + engine/rules.py）
**用途**
- 生成基础买卖信号，并通过 DSL 规则组合形成最终入场/出场序列。

**参数清单（YAML 路径）**
- `strategy.name`：内置策略名称；未提供时默认 `sma_cross`。
- `strategy.params`：策略参数字典（见下方必填参数）。
- `strategy.dsl_rules`：最终入/出场规则；支持字符串或字典。

**CLI 覆盖（存在时）**
- `--strategy-dsl` → `strategy.dsl_rules`（字符串形式，自动生成 `exit = !(entry)`）。

**内置策略与必填参数**
- `sma_cross`：`fast_window, slow_window, price_key, confirmation`（可选 `volume_filter_key, volume_min`）。
- `ema_cross`：`fast_span, slow_span, price_key, adjust, confirmation`。
- `rsi_threshold`：`rsi_series_key, upper, lower, confirmation, compare`。
- `kdj_cross`：`k_key, d_key, upper, lower, confirmation`。
- `cci_threshold`：`cci_key, upper, lower, confirmation`。
- `macd_signal`：`diff_key, dea_key, confirmation`。
- `atr_breakout`：`close_key, atr_key, multiplier, confirmation`。
- `boll_break`：`close_key, upper_key, lower_key, confirmation`。
- `ma20_cci_full_toggle`：`price_key, sma_key, cci_key`（可选 `cci_upper/cci_lower`）。

**输入与输出**
- 输入：标准化信号（指标输出）、行情面板、策略配置。
- 输出：
  - `signals_output[ts_code]`，含 `strategy_buy/strategy_sell/strategy_score` 以及 `entry/exit`。

**内部流程（做了哪些步骤）**
1) **策略执行**
   - 对每支股票调用策略函数，生成 `buy_signal` 与 `sell_signal`。
2) **DSL 规则评估**
   - 若 `strategy.dsl_rules` 为字符串：`entry = dsl_rules`，`exit = !entry`。
   - 若为字典：读取 `entry/exit` 字段。
   - 若 `strategy.dsl_rules` 缺失：`entry = strategy_buy`，`exit = strategy_sell`。
3) **规则引擎特性**
   - 支持 `& | ! ( )`、比较符以及 `lag/hold_for/cooldown/only_flat`。
   - `symbol.lagN` 语法会自动对指标做位移。
   - `only_flat` 目前始终为 True（持仓序列是占位 0），为未来持仓约束预留。

**如何使用**
1) 选择 `strategy.name` 并补齐 `strategy.params` 必填项。
2) 用 `strategy.dsl_rules` 明确入/出场；若希望与策略信号一致，可不填写 DSL。
3) 在 DSL 中使用指标字段（如 `PRICE.close`、`SMA`、`CCI.value`）。

**边界与注意**
- DSL 引用不存在的字段会抛 `KeyError`。
- 若同时使用策略和 DSL，最终入/出场以 DSL 评估结果为准。


### C.4 仓位控制与风险管理（engine/position.py + engine/backtester.py）
**用途**
- 根据策略信号与风险规则生成目标仓位曲线，并在撮合后重建实际权益与持仓。

**参数清单（YAML 路径）**
- `position_control.mode`：`fixed_ratio` / `rule_based` / `ma20_cci_state`。
- `position_control.base_value`：基础目标仓位比例。
- `position_control.per_stock_capital`：每股资金规模。
- `position_control.pyramid`：`mode/step/max_step/cooldown`（金字塔加减仓）。
- `position_control.rule_based`：`ma_indicator_key/cci_indicator_key/buy_* / sell_* / cci_upper/cci_lower`。
- `position_control.state_machine`：`ma_portion/cci_portion/cci_*`（MA20/CCI 状态机）。
- `risk_control.atr_multiplier/max_drawdown/take_profit/time_stop/time_take`：风控阈值。
- `profiling.position_workers`：仓位计算并发数。

**输入与输出**
- 输入：`entry/exit` 信号、价格序列、ATR 序列与仓位配置。
- 输出：
  - `target_position_curves`：目标仓位（0~1）。
  - `trade_details`：撮合成交明细（由后续撮合产生）。
  - `equity_tables`：实际权益/仓位/现金/持仓等。

**内部流程（做了哪些步骤）**
1) **目标仓位生成**
   - 若 `mode=ma20_cci_state`：按 MA20/CCI 状态机输出 0/20/80/100% 仓位。
   - 若 `mode=rule_based`：基于 MA/CCI 阶梯规则加减仓。
   - 否则使用标准 `generate_position_curve`：
     - `entry` 触发建仓至 `base_value`。
     - `exit` 强制清仓。
     - 金字塔加减仓（可选）。
     - 风险控制（ATR 止损、最大回撤、止盈、时间止损/止盈）。
2) **并行加速**
   - `profiling.position_workers > 1` 时，按股票维度并行计算目标仓位。
3) **实际权益重建**
   - 撮合后根据成交记录与收盘价重建 shares/cash/equity 曲线。

**如何使用**
1) **固定比例**：`mode: fixed_ratio` + `base_value`。
2) **阶梯规则**：`mode: rule_based`，并配置 `rule_based` 参数。
3) **状态机仓位**：`mode: ma20_cci_state`，并配置 `state_machine` 参数。
4) 风控阈值：在 `risk_control` 中开启。

**边界与注意**
- ATR 止损依赖 `ATR.value`，若 ATR 缺失则不会触发。
- `max_drawdown` 为负值才会触发回撤止损。
- `position_control.max_position_ratio/cash_buffer_ratio/rebalancing_cycle` 当前未被使用（预留）。


### C.5 撮合与交易成本（engine/broker.py）
**用途**
- 将目标仓位转换为订单，并在行情中撮合成交，考虑费用、滑点、T+1 与涨跌停顺延。

**参数清单（YAML 路径）**
- `price_model.model`：`open/mid/vwap/close`（`vwap` 仅在行情含 vwap 列时生效）。
- `price_model.slippage_bps/fee_bps/min_commission/stamp_duty_bps`：交易成本参数。
- `broker.limit_rule.rule/check_mode/carry_forward_days`：涨跌停检测与顺延。
- `broker.lot_size`：最小交易单位。
- `broker.order_execution_lag`：订单执行延迟天数。
- `matching.fee_rate/slippage/t_plus_one/limit_move_extension/halt_adjustment`：别名字段，映射到 `price_model` 与 `broker.limit_rule`（`halt_adjustment` 未实际使用）。

**CLI 覆盖（存在时）**
- `--matching-fee-rate` → `matching.fee_rate` → `price_model.fee_bps`
- `--matching-slippage` → `matching.slippage` → `price_model.slippage_bps`
- `--matching-tplus1` → `matching.t_plus_one`
- `--matching-limit-extension` → `matching.limit_move_extension` → `broker.limit_rule.rule`
- `--matching-halt-adjustment` → `matching.halt_adjustment`（未使用）

**输入与输出**
- 输入：目标仓位曲线、行情、券商参数。
- 输出：`成交明细_<RUN_ID>.csv`（含成交数量、费用、顺延原因等）。

**内部流程（做了哪些步骤）**
1) **订单生成**
   - 由目标仓位曲线与价格数组计算下单比例 `target_ratio`。
   - 过滤低于最小交易单位的订单。
   - 若 `broker.order_execution_lag > 0`，订单延后执行。
2) **撮合引擎**
   - 逐订单定位交易日行情，按价格模型计算成交价与滑点。
   - 应用涨跌停限制：`check_mode` 选择 open/close 或成交价。
   - 若触发涨跌停或 T+1，则顺延到下一交易日（最大 `carry_forward_days`）。
   - 成交量字段存在时，会对成交数量做上限限制（模拟部分成交）。
3) **费用处理**
   - 佣金按 bps 计算，并应用最低佣金。
   - 卖出收取印花税。

**如何使用**
1) 配置 `price_model` 与 `broker`，或只用 `matching` 别名快速设置。
2) 若需更严格的成交模拟，提供 `pre_close/volume/amount` 列有助于涨跌停与容量分析。

**边界与注意**
- `matching.partial_fill` 当前未被撮合引擎读取（预留）。
- 行情缺失或成交价无效时，订单会被跳过并记录日志。


### C.6 GPU 加速（gpu/ + engine/pipeline/indicator_stage.py）
**用途**
- 为指标计算与 DSL 规则评估提供 GPU 加速能力。

**参数清单（YAML 路径）**
- `gpu.enabled`：是否启用 GPU。
- `gpu.prefer_fp64`：是否偏好双精度计算。
- `gpu.prefer_rule_gpu`：DSL 规则是否优先 GPU。
- `gpu.streams`：CUDA streams 数量。
- `gpu.batch_size_stocks`：指标计算批次股票数（也用于数据库批量拉取）。
- `gpu.max_shared_memory/occupancy_target`：预留字段，未被 GPU 管线读取。

**CLI 覆盖（存在时）**
- `--gpu-enable` → `gpu.enabled`
- `--gpu-prefer-fp64` → `gpu.prefer_fp64`
- `--gpu-streams` → `gpu.streams`
- `--gpu-batch-size-stocks` → `gpu.batch_size_stocks`

**内部流程（做了哪些步骤）**
1) 初始化 GPU 上下文（device/streams/memory pool）。
2) 若 GPU 不可用，记录原因并回退 CPU。
3) 指标计算按批次执行，优先 GPU。
4) DSL 规则评估若 `prefer_rule_gpu=true` 且 CuPy 可用则使用 GPU。

**输出与可观测性**
- `gpu_state` 会写入回测元数据 JSON（含 device/streams/memory）。
- 日志中会记录 GPU 初始化与回退原因。

**如何使用**
1) 安装 CuPy 与 CUDA 驱动。
2) `gpu.enabled: true` 并合理设置 `streams/batch_size_stocks`。

**边界与注意**
- 若 GPU 不可用，会自动回退 CPU，功能不受影响但性能下降。


### C.7 图表与导出（report/ + report/charts.py）
**用途**
- 导出回测结果 CSV/JSON，并生成单股票 HTML 报告图表。

**参数清单（YAML 路径）**
- `export.output_dir`：导出目录（支持 `${RUN_ID}`）。
- `export.trades_csv/equity_csv/summary_csv/summary_cn_csv/metadata_json`：导出开关。
- `charts.enabled`：是否生成图表。
- `charts.output_dir`：图表输出目录（支持 `${RUN_ID}`）。
- `charts.grid_rows/grid_cols/subplot_width/subplot_height/theme/indicators_on_chart/strategy_indicator_only`：图表配置。
  - `grid_cols/dual_axis` 当前未实际使用（预留）。

**CLI 覆盖（存在时）**
- `--export-dir` → `export.output_dir`
- `--export-csv` → `export.csv`（当前未被导出逻辑读取）
- `--export-json` → `export.json`（当前未被导出逻辑读取）
- `--chart-grid` → `charts.grid_rows/grid_cols`（形如 `3x1`）
- `--chart-size` → `charts.subplot_width/subplot_height`（形如 `1200x320`）
- `--chart-dual-axis` → `charts.dual_axis`（预留）

**输出内容与文件**
- `成交明细_<RUN_ID>.csv`：成交记录（含费用、顺延、信号原因等）。
- `权益曲线_<TS_CODE>_<RUN_ID>.csv`：每支股票权益曲线。
- `绩效指标_<RUN_ID>.csv`：汇总绩效指标。
- `股票表现汇总_<RUN_ID>.csv`：中文列版本汇总。
- `metadata_<RUN_ID>.json`：参数快照、版本、耗时、GPU 状态等。
- `report_<TS_CODE>_<RUN_ID>.html`：图表报告（pyecharts + echarts 资源内联/拷贝）。

**内部流程（做了哪些步骤）**
1) **导出 CSV/JSON**
   - 成交明细会尝试补充成交后 shares/cash/equity。
   - 列名映射为中文输出。
2) **生成图表**
   - K 线 + 指标 + 权益 + 交易点叠加。
   - 指标选择遵循 `charts.indicators_on_chart` 或 `strategy_indicator_only`。
   - 输出 HTML 并复制本地 `echarts.min.js`。

**如何使用**
1) 打开导出开关 `export.*`。
2) 若需图表：`charts.enabled: true` 并指定 `charts.output_dir`。

**边界与注意**
- `export.csv/json/parquet` 字段在导出逻辑中未被读取（预留）。
- 图表输出仅在 `charts.enabled=true` 时生成。


### C.8 日志与运行上下文（utils/run_context.py）
**用途**
- 管理 `run_id` 与日志输出路径，统一生成运行上下文。

**参数清单（YAML 路径）**
- `metadata.run_id`：可手动指定运行 ID。
- `metadata.config_filename`：用于生成默认 run_id 前缀。
- `logging.level`：日志等级。
- `logging.directory`：日志目录（支持 `${RUN_ID}`），输出文件固定 `run.log`。
- `logging.file/rotation`：预留字段，未实际生效。

**CLI 覆盖（存在时）**
- `--log-level` → `logging.level`

**内部流程（做了哪些步骤）**
1) 解析 `run_id`：
   - 若 `metadata.run_id` 为空，则使用环境变量 `RUN_ID`；否则生成 `config_filename + UTC timestamp`。
2) 日志初始化：
   - 控制台输出 + 可选文件输出（`logging.directory`）。

**如何使用**
- 设置 `logging.directory: logs/${RUN_ID}` 以按 run 保存日志。

**边界与注意**
- `logging.rotation` 仅提示，需要外部日志工具实现轮转。


### C.9 运行模式与参数扫参（engine/sweep.py）
**用途**
- 在同一配置模板上批量变更参数并汇总结果。

**参数清单（YAML 路径）**
- `runtime.mode`：`backtest` / `state_machine_trend_range`。
- `runtime.parameter_sweep`：非空时触发扫参。
  - `type`：`sma_window_range` 或 `sma_macd_threshold_grid`。
  - `start/end/step` 或 `windows`：窗口/阈值组合。
  - `label_template`：run_id 命名模板。
  - `continue_on_error`：失败是否继续。
  - `summary_csv`：是否导出 sweep 汇总。
  - `summary_output_dir/summary_filename/summary_column_locale`：汇总输出设置。
- `execution_graph`：可含 `{window}` 等模板字符串，用于 sweep 替换（不影响回测）。

**内部流程（做了哪些步骤）**
1) 生成参数组合（window 或 SMA/MACD 阈值网格）。
2) 对每组组合：
   - 深拷贝配置并写入参数；
   - 更新 `metadata.config_filename`；
   - 调用单次回测并收集汇总结果。
3) 生成 sweep 汇总 CSV（可中文化列名）。

**如何使用**
1) 在配置中设置 `runtime.parameter_sweep`。
2) 运行 `python main.py --config-path <sweep_config.yaml>`。
3) 查看 `exports/sweep_summary` 或自定义目录下的汇总 CSV。

**示例：`config/sma15_30_industry_sweep.yaml` 如何实现 15～30 全部跑**  
（该文件已包含完整配置，可直接运行）
1) 触发 sweep 的关键字段：  
   - `runtime.parameter_sweep.type: "sma_window_range"`  
   - `start: 15`、`end: 30`、`step: 1`  
   - `label_template: "sma_15_30_win{window}"`  
2) 生成窗口列表的规则（代码逻辑）：  
   - 使用 `range(start, end + 1, step)`，因此会包含 **15～30**（含 30）。  
3) 每个窗口会自动覆盖这些配置字段：  
   - `indicator_params.sma.window = window`  
   - `strategy.params.slow_window = window`  
   - 若 `execution_graph.signal_basis.ma` 存在，则改为 `SMA(window)`  
4) 每个窗口都会触发一次完整回测：  
   - 执行 `Backtester.run()` 并生成独立 `run_id`。  
   - `run_id` 来自 `label_template + 时间戳`，因此每个窗口输出目录不同。  
5) Sweep 汇总输出：  
   - 与 `export.*` 开关无关，仍会生成汇总 CSV。  
   - 默认目录 `exports/sweep_summary`，文件名 `<config>_sweep_<timestamp>.csv`。  
   - `summary_column_locale: "cn"` 会把列名中文化。  
6) 运行命令示例：  
```bash
python main.py --config-path config/sma15_30_industry_sweep.yaml
```

**Sweep 汇总 CSV 字段说明（默认输出）**  
> 汇总文件由 `engine/sweep.py` 生成；列名会根据 `summary_column_locale` 进行中文化（`cn` 时使用中文列名）。  
- `window` / `窗口`：当前回测使用的 SMA 窗口。  
- `sma_threshold` / `SMA阈值`：sma_macd_grid 模式下的阈值（非该模式可能为空）。  
- `macd_threshold` / `MACD阈值`：同上。  
- `run_id` / `运行ID`：该组合回测的 run_id。  
- `output_dir` / `输出目录`：该组合回测输出目录。  
- `total_return` / `总收益`：组合总收益。  
- `annualized_return` / `年化收益`：组合年化收益。  
- `avg_win_rate` / `平均胜率`：逐股胜率平均值。  
- `median_win_rate` / `胜率中位数`：逐股胜率中位数。  
- `sharpe` / `夏普比率`：组合夏普（来自回测汇总）。  
- `max_drawdown` / `最大回撤`：组合最大回撤。  
- `calmar` / `卡玛比率`：组合卡玛。  
- `total_trade_count` / `总成交次数`：逐股成交次数总和。  

**边界与注意**
- 主入口逻辑：当 `runtime.mode` 不是 `state_machine_trend_range` 且 `parameter_sweep` 非空时触发 sweep；若模式为状态机则优先执行状态机回测。
- 若 `continue_on_error=false`，遇到失败组合会中断整体 sweep。


### C.10 离线评估（report/evaluate_cli.py）
**用途**
- 汇总多个回测输出目录的绩效指标、评分卡与诊断报告，用于横向比较策略/参数组合。

**参数清单（CLI）**
- `--run-dir`：单个回测输出目录，可重复传入。
- `--runs-root`：扫描父目录下所有包含 `成交明细_*.csv` 的子目录。
- `--out`：评估输出目录（默认 `evaluation/<timestamp>`）。
- `--bps`：成本压力测试 bps 列表（如 `0,5,10,20`）。
- `--risk-free`：无风险利率（年化）。

**输入来源与加载规则**
- 【代码事实】优先读取：
  - `成交明细_<RUN_ID>.csv`
  - `权益曲线_<TS_CODE>_<RUN_ID>.csv`
  - `metadata_<RUN_ID>.json`
  - 以及可选的行情缓存 `*.parquet`（用于成交可执行性分析与权益重建）。
- 【代码事实】若权益曲线缺失，但存在成交明细与行情 parquet，将基于成交与行情重建权益曲线。
- 【代码事实】不解析日志文件。

**分析流程（做了哪些分析）**
1) **基础收益与风险指标（Core Metrics）**
   - 输入：权益曲线 + 由权益计算的收益率序列。
   - 计算：CAGR、年化波动、Sharpe、Sortino、Calmar、总收益、最大回撤/回撤持续期。
   - 年化因子：优先用 `metadata.parameters.time_range.frequency` 推断，否则根据权益时间间隔自动估计。
2) **月度统计（Monthly Stats）**
   - 计算月度收益率，输出月度胜率。
3) **成交质量（Trade Metrics）**
   - 基于成交明细重建逐笔盈亏：胜率、盈亏因子、平均盈亏、期望、平均持仓天数、最大单笔亏损、尾部亏损统计、换手率。
4) **成本压力测试（Cost Stress）**
   - 对每个 bps 情景，在成交名义金额上追加成本，重算净 CAGR/Sharpe/Calmar，并计算成本敏感度（CAGR 降幅）。
5) **可执行性（Executability）**
   - 成交失败率 = `quantity<=0` 的事件占比；并统计顺延原因分布（涨跌停/T+1/顺延）。
   - 若有行情与权益：统计停牌持仓天数（持仓>0 且成交量为 0）、涨跌停持仓天数（close 与 pre_close 比较）、成交额占比（notional/amount）均值与最大值。
6) **分段稳定性（Segment Metrics）**
   - 按年度切分权益，计算每年 CAGR/回撤/Sharpe，并给出年度稳定性（CAGR 方差）。
7) **评分卡与诊断**
   - 评分项：收益质量、风险控制、成本与可执行性、稳健性；权重与阈值在 `EvaluationConfig` 中定义。
   - 诊断规则：回撤过大/夏普偏低/成本敏感/成交失败偏多/分段波动等。

**输出内容与文件**
- `metrics_summary.csv`：核心指标汇总（字段已中文化）。
- `scorecard.csv`：评分卡与排名（字段已中文化）。
- `metrics_detail.json`：每个 run 的完整指标、分段表现、成本压力测试、可执行性统计与诊断明细。
- `report.md`：自动生成的 Markdown 报告，包含排名表、指标表、成本敏感度表、成交失败统计与分段表现。

**如何使用**
```bash
python -m report.evaluate_cli --run-dir exports/<RUN_ID> --out evaluation/<DATE>
python -m report.evaluate_cli --runs-root exports --out evaluation/<DATE>
```

**结果解读建议（非强制）**
- 成本敏感度（`cost_cagr_drop`）大且成交失败率高，通常表示策略对流动性/费用敏感。
- 年度分段稳定性（`segment_stability`）高说明收益分布不稳，可结合报告中的分段表进一步排查。


## D. 配置文件详解
### D.1 完整样例 YAML（可直接复制）
> 说明：示例覆盖代码读取的全部主要字段；需要数据库时请替换为真实值。

```yaml
database:
  host: null
  port: null
  dbname: null
  user: null
  password: null
  schema: "public"
  read_batch_size: 2000
  stocklist_local_path: "data/sample_stocklist.csv"
  market_data_local_dir: "data/sample_prices"

pg:
  host: null
  port: null
  db: null
  user: null
  pass: null
  schema: null
  auto_detect_wsl: false

stock_pool:
  mode: "full"
  tickers: []
  industries: []
  custom_definition_path: null
  multi_stock_groups: null

time_range:
  start: "2015-01-01"
  end: "2025-12-31"
  frequency: "1d"
  trading_calendar: null

indicator_params:
  sma: { window: 20 }
  ema: { window: 20, decay: null }
  wma: { window: 20 }
  rsi: { window: 14, upper: 70, lower: 30 }
  kdj: { n: 9, k: 3, d: 3 }
  stoch: { window: 14, k: 3, d: 3 }
  atr: { window: 14, multiplier: 2.0 }
  adx: { window: 14 }
  roc: { window: 12 }
  cci: { window: 20, constant: 0.015 }
  boll: { window: 20, band_width: 2.0 }
  macd_fast: { window: 12 }
  macd_slow: { window: 26 }
  macd_signal: { window: 9 }
  obv: { enabled: true }
  mfi: { window: 14 }
  vwap: { enabled: true }
  rvol: { window: 20 }
  state_machine:
    enabled: false
    sma_windows: [20, 50, 200]
    slope_window: 20
    trend_gap_threshold: 0.03
    slope_threshold: 0.015
  custom:
    definitions: null

strategy:
  name: "sma_cross"
  description: "股价站上 SMA20 时买入，跌破 SMA20 时卖出"
  params:
    price_key: "PRICE.close"
    fast_window: 1
    slow_window: 20
    confirmation: 0
    volume_filter_key: "RVOL20"
    volume_min: 1.0
  dsl_rules:
    entry: "(PRICE.close > SMA)"
    exit: "(PRICE.close < SMA)"
  weight_scheme: null
  failover_behavior: null

matching:
  fee_rate: 1.0
  slippage: 5.0
  t_plus_one: false
  limit_move_extension: "auto"
  halt_adjustment: null
  partial_fill: true

position_control:
  mode: "fixed_ratio"
  base_value: 1.0
  per_stock_capital: 100000.0
  max_position_ratio: null
  cash_buffer_ratio: null
  rebalancing_cycle: null
  pyramid:
    mode: "add"
    step: 0.1
    max_step: 3
    cooldown: 0
  rule_based:
    ma_indicator_key: "SMA"
    cci_indicator_key: "CCI.value"
    buy_price_ratio: 0.3
    buy_cci_ratio: 0.5
    sell_price_ratio: 0.4
    sell_cci_ratio: 0.5
    cci_upper: 100
    cci_lower: -100
  state_machine:
    ma_indicator_key: "SMA"
    cci_indicator_key: "CCI.value"
    ma_portion: 0.2
    cci_portion: 0.8
    cci_high_level: 100
    cci_low_level: -100
    cci_mid_floor: -99

risk_control:
  atr_multiplier: 0.0
  max_drawdown: -0.25
  take_profit: 0.0
  time_stop: 0
  time_take: 0

price_model:
  model: "open"
  slippage_bps: 5.0
  fee_bps: 1.0
  min_commission: 5.0
  stamp_duty_bps: 10.0

broker:
  limit_rule:
    rule: "auto"
    check_mode: "close"
    carry_forward_days: 2
  lot_size: 100
  order_execution_lag: 0

gpu:
  enabled: true
  prefer_fp64: false
  prefer_rule_gpu: false
  streams: 2
  batch_size_stocks: 16
  max_shared_memory: null
  occupancy_target: null

charts:
  enabled: false
  output_dir: "reports/${RUN_ID}"
  grid_rows: 2
  grid_cols: 1
  subplot_width: "1280px"
  subplot_height: "360px"
  dual_axis: false
  theme: "light"
  indicators_on_chart: "PRICE.close,SMA,CCI.value"
  strategy_indicator_only: true

export:
  output_dir: "exports/${RUN_ID}"
  trades_csv: true
  equity_csv: true
  summary_csv: true
  summary_cn_csv: true
  metadata_json: true
  csv: null
  json: null
  parquet: null

logging:
  level: "INFO"
  directory: "logs/${RUN_ID}"
  file: null
  rotation: null

runtime:
  mode: "backtest"
  checkpoint_path: null
  resume_flag: false
  parameter_sweep: null

profiling:
  position_warn_seconds: 2.0
  equity_rebuild_warn_seconds: 3.0
  performance_summary_warn_seconds: 1.5
  position_workers: 0
  matching_workers: 0
  broker_workers: 0

state_machine:
  warmup_bars: 220
  capital_per_stock: 200000
  commission_rate: 0.0003
  slippage_rate: 0.0005
  cancel_wait_buy_on_forced_exit: true
  can_fill:
    callable: null

execution_graph:
  title: "SMA20 执行图"
  initial_state: "flat"
  signal_basis:
    price: "PRICE.close"
    ma: "SMA(20)"
  execution_conventions:
    - "信号基于当日收盘确认"
  states:
    - id: "flat"
      label: "空仓"
      position_ratio: 0.0
      transitions:
        - branch: "enter_full"
          name: "站上 SMA20"
          trigger: "PRICE.close > SMA"
          formula: "(PRICE.close > SMA)"
          action: "次日开盘全仓买入"
          next_state: "full"
    - id: "full"
      label: "满仓"
      position_ratio: 1.0
      transitions:
        - branch: "exit_full"
          name: "跌破 SMA20"
          trigger: "PRICE.close < SMA"
          formula: "(PRICE.close < SMA)"
          action: "实时全仓卖出"
          next_state: "flat"

metadata:
  run_id: null
  config_filename: "example"
```

### D.2 字段逐项说明（按模块）
- 【代码事实】`database.*`：供数据加载使用（Stocklist 与行情）。`stocklist_local_path` 与 `market_data_local_dir` 为本地兜底路径；`read_batch_size` 当前未被 data 层读取（预留）。
- 【代码事实】`pg.*`：供 CLI 合并 PG 连接信息（`build_pg_config`），并会回写到 `database.*`。
- 【代码事实】`stock_pool.*`：股票池选择方式；`custom_definition_path` 为 SQL 文件路径。
- 【代码事实】`time_range.start/end`：用于裁剪统一交易日历；`frequency` 仅用于元数据/评估，不参与回测计算。
- 【代码事实】`indicator_params.*`：各指标窗口与参数；`state_machine` 为 STATE.* 辅助指标开关；`ema.decay` 与 `custom.definitions` 当前未被指标管线读取（预留）。
- 【代码事实】`strategy.name/params`：选择内置策略并传参；`dsl_rules` 控制最终入场/出场规则；`weight_scheme/failover_behavior` 当前未被策略执行流程读取（预留）。
- 【代码事实】`matching.*`：撮合别名字段，会映射到 `price_model` 与 `broker.limit_rule`；`partial_fill` 当前未被撮合引擎读取（预留）。
- 【代码事实】`position_control.mode`：`fixed_ratio/rule_based/ma20_cci_state`；其余子字段对应不同模式的参数，`max_position_ratio/cash_buffer_ratio/rebalancing_cycle` 当前未被仓位计算读取（预留）。
- 【代码事实】`risk_control.*`：风控阈值（ATR、回撤、止盈、时间止损）。
- 【代码事实】`price_model.*`：成交价模型与费率（bps）。
- 【代码事实】`broker.*`：涨跌停规则、最小交易单位与执行延迟。
- 【代码事实】`gpu.*`：GPU 开关、FP64 偏好、流与批次设置；`max_shared_memory/occupancy_target` 当前未被 GPU 管线读取（预留）。
- 【代码事实】`charts.*`：HTML 图表输出配置；`grid_cols/dual_axis` 当前在图表实现中未使用（预留）。
- 【代码事实】`export.*`：导出开关实际读取 `trades_csv/equity_csv/summary_csv/summary_cn_csv/metadata_json`；`csv/json/parquet` 目前未被导出逻辑读取（预留）。
- 【代码事实】`logging.*`：控制控制台与文件日志；`file/rotation` 当前未被真正用于日志轮转（仅提示），输出文件固定为 `run.log`。
- 【代码事实】`runtime.mode`：`backtest` 或 `state_machine_trend_range`；`parameter_sweep` 非空时走参数扫参；`checkpoint_path/resume_flag` 当前未被主流程读取（预留）。
- 【代码事实】`profiling.*`：阶段耗时告警阈值 + 进程池并发数。
- 【代码事实】`state_machine.*`：仅 `state_machine_trend_range` 模式下生效，可注入自定义 `can_fill` 钩子。
- 【代码事实】`execution_graph.*`：用于扫参模板字符串替换与文档展示，不参与回测计算。
- 【代码事实】`metadata.*`：`config_filename` 参与生成 `run_id`；`run_id` 为空则自动按时间生成。

## E. 常见问题与排错
- 【代码事实】报错“必要参数缺失”：来自 `cli.validate_required_parameters`，请补齐 `runtime.mode`、`strategy.dsl_rules`/`strategy.name`、`time_range.start/end`。
- 【代码事实】数据库参数缺失报错：来自 `build_pg_config`，必须提供 `PG_HOST/PG_PORT/PG_DB/PG_USER/PG_PASS`（CLI/ENV/YAML 之一）。
- 【代码事实】WSL 访问 Windows PostgreSQL：可加 `--pg-auto-detect-wsl true` 触发自动探测主机 IP。
- 【代码事实】GPU 不可用：`gpu.enabled=true` 但未安装/不可用 CuPy，会回退 CPU 并记录原因。
- 【代码事实】本地行情文件缺少 `trade_date` 或 `close`：会被跳过或导致指标/撮合无法正常运行。
- 【建议】若仅用本地 CSV，又不想反复尝试数据库连接，可在 `database.*` 留空并在 CLI/ENV 提供占位值通过校验（或直接使用真实数据库）。

## F. 目录结构说明（深度 3-4 层）
```
.
├── cli.py
├── main.py
├── config/
│   ├── template_default.yaml
│   ├── sma18_full.yaml
│   ├── state_machine_full_trend_range.yaml
│   └── ...
├── data/
│   ├── calendar.py
│   ├── db.py
│   ├── universe.py
│   ├── sample_stocklist.csv
│   └── sample_prices/
├── engine/
│   ├── backtester.py
│   ├── broker.py
│   ├── position.py
│   ├── sweep.py
│   └── pipeline/
│       ├── data_stage.py
│       └── indicator_stage.py
├── indicators/
│   └── indicators_cpu.py
├── gpu/
│   ├── context.py
│   ├── indicators_gpu.py
│   └── kernels.py
├── strategies/
│   ├── base.py
│   └── builtin.py
├── report/
│   ├── charts.py
│   ├── export.py
│   ├── evaluate_cli.py
│   └── evaluation.py
├── scripts/
│   └── generate_sample_prices.py
├── utils/
│   ├── config_io.py
│   ├── env.py
│   ├── pg.py
│   └── run_context.py
└── tests/
```

## G. 开发者指南
### G.1 新增指标（Indicators）
- 【代码事实】CPU 侧实现位置：`indicators/indicators_cpu.py`。
- 【代码事实】GPU 侧实现位置：`gpu/indicators_gpu.py` + `gpu/kernels.py`。
- 【代码事实】指标管线接入：`engine/pipeline/indicator_stage.py` 中将新指标加入计算计划与输出映射。

### G.2 新增策略（Strategies）
- 【代码事实】新增策略函数后需在 `strategies/builtin.py` 里调用 `strategy_registry.register(...)` 注册。
- 【代码事实】策略必须返回 `buy_signal`、`sell_signal` 两个字段（`strategies/base.py` 强制校验）。

### G.3 新增数据源（Data Sources）
- 【代码事实】数据加载主入口为 `engine/pipeline/data_stage.py`，如需扩展数据源可在此新增分支或新增数据加载器。
- 【建议】若扩展数据库结构，请同时更新 `data/db.py` 中的查询字段与缓存逻辑。

### G.4 测试与质量
- 【代码事实】测试位于 `tests/`，采用 pytest 风格。
- 【建议】运行测试：
```bash
pytest -q
```
