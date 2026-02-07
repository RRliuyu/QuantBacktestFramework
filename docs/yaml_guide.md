# YAML 配置编写指南（详细版）

本指南以当前代码实现为准（`cli.py`、`engine/*`、`report/*`、`data/*`），对每个配置段落和参数进行细化说明，并提供逐行中文注释示例，便于直接照抄修改。

---

## 0. 使用范围与核心规则

- 运行模式：
  - 常规回测：`runtime.mode = backtest`
  - 状态机回测：`runtime.mode = state_machine_trend_range`
  - 差异概览（简版）：
    - backtest：使用 `indicator_params` + `strategy` + `dsl_rules`，并应用 `position_control/risk_control/price_model/broker/matching/gpu` 等通用参数
    - state_machine_trend_range：使用内置状态机逻辑，仅 `state_machine.*` 生效，其余段落基本不参与计算（`strategy` 仅占位）
- 合并顺序：
  - CLI 覆盖 YAML 同名字段（`cli.py` → `utils/config_io.py`）
  - PostgreSQL 字段优先级：`CLI > 环境变量 > YAML`（`utils/env.py`）
- 占位符说明：
  - `"${PG_HOST}"` 只是普通字符串，不会自动替换为环境变量
  - `${RUN_ID}` 会在导出/日志路径中被自动替换（`utils/run_context.py`）
- 空值与占位：
  - `null` 表示“未提供”
  - `"SET_BY_CLI"` 表示“要求由 CLI/外部注入”，但不会自动阻止运行
- 布尔解析：
  - 多数开关字段使用 `true/false` 字符串或布尔值均可
  - 例如：`t_plus_one: false` 在撮合中会被识别为 False

## 0.1 YAML 文件编写要求

- 缩进统一使用 **2 个空格**，禁止使用 Tab
- 键值对使用 `key: value` 形式，冒号后必须有空格
- 字符串包含特殊字符、前导零或日期时请使用引号
- 列表使用 `- ` 形式，元素缩进与父级一致
- `null` 表示未配置，布尔值使用小写 `true/false`
- 尽量保持字段顺序与模板一致，新增字段需同步文档说明
- 本项目示例要求：**每行都有注释**，建议行末用 `#` 写简短说明且不改变值

### 0.2 示例模板（完整段落、每行注释）

```yaml
database: # 数据库连接
  host: "${PG_HOST}" # PG 主机
  port: "${PG_PORT}" # PG 端口
  dbname: "${PG_DB}" # 数据库名
  user: "${PG_USER}" # 用户名
  password: "${PG_PASS}" # 密码
  schema: "public" # schema
  read_batch_size: 2000 # 批量读取条数
  stocklist_local_path: "data/sample_stocklist.csv" # Stocklist 本地兜底
  market_data_local_dir: "data/sample_prices" # 行情本地兜底

stock_pool: # 股票池
  mode: "industry" # full/industry/custom/single/multi
  tickers: # single/multi 必填
    # - "000001.SZ" # 股票代码
  industries: # industry 必填
    - "银行" # 行业名称
  custom_definition_path: null # custom 必填，SQL 文件路径
  multi_stock_groups: null # 预留

time_range: # 回测时间
  start: "2015-01-01" # 起始日期
  end: "2025-12-31" # 结束日期
  frequency: "1d" # 频率
  trading_calendar: null # 交易日历（预留）

indicator_params: # 指标参数
  sma: # SMA
    window: 18 # SMA 窗口
  rsi: # RSI
    window: 14 # RSI 窗口
    upper: 70 # 超买阈值
    lower: 30 # 超卖阈值
  rvol: # RVOL
    window: 20 # RVOL 窗口

strategy: # 策略
  name: "sma_cross" # 策略名
  description: "股价站上 SMA18 时全仓买入，跌破 SMA18 时全仓卖出" # 描述
  params: # 参数
    price_key: "PRICE.close" # 价格字段
    slow_window: 18 # 慢线窗口
  dsl_rules: # 规则
    entry: "(PRICE.close > SMA)" # 入场
    exit: "(PRICE.close < SMA)" # 出场

matching: # 撮合
  fee_rate: 1.0 # 手续费
  slippage: 5.0 # 滑点
  t_plus_one: false # 是否 T+1
  partial_fill: true # 是否部分成交

position_control: # 仓位控制
  mode: "fixed_ratio" # 模式
  base_value: 1.0 # 基准仓位

risk_control: # 风控
  max_drawdown: -0.25 # 最大回撤
  take_profit: 0.0 # 止盈
  time_stop: 0 # 时间止损

price_model: # 成交价模型
  model: "open" # 成交价
  slippage_bps: 5.0 # 滑点（bps）
  fee_bps: 1.0 # 手续费（bps）

broker: # 券商规则
  limit_rule: # 涨跌停
    rule: "auto" # 规则
    check_mode: "close" # 检查价
  lot_size: 100 # 交易手数

gpu: # GPU
  enabled: true # 是否启用
  prefer_fp64: false # 是否 FP64
  batch_size_stocks: 16 # 批量股票数

charts: # 图表
  enabled: false # 是否输出图表
  output_dir: "reports/${RUN_ID}" # 输出目录
```

---

## 1. 配置结构总览

顶层常见字段如下（不是全部必填）：

```yaml
database: {}
pg: {}
stock_pool: {}
time_range: {}
indicator_params: {}
strategy: {}
matching: {}
position_control: {}
risk_control: {}
price_model: {}
broker: {}
gpu: {}
profiling: {}
charts: {}
export: {}
logging: {}
runtime: {}
state_machine: {}
execution_graph: {}
metadata: {}
```

---

## 2. 字段级详细说明（逐字段）

### 2.1 database（数据源）
用于连接 PostgreSQL 或指定本地 CSV。

- `host`（字符串）
  - 作用：PG 主机地址
  - 必填：使用数据库时必填
  - 代码：`data/db.py:build_db_config`
- `port`（字符串或数字）
  - 作用：PG 端口
- `dbname`（字符串）
  - 作用：PG 数据库名
- `user`（字符串）
  - 作用：PG 用户名
- `password`（字符串）
  - 作用：PG 密码
- `schema`（字符串，默认 `public`）
  - 作用：查询数据的 schema
  - 代码：`data/db.py:fetch_stock_data`
- `read_batch_size`（数字）
  - 作用：预留字段，当前未使用
- `stocklist_local_path`（字符串路径）
  - 作用：本地 Stocklist CSV，数据库不可用时使用
  - 代码：`engine/pipeline/data_stage.py:load_stocklist`
  - 需包含列：`ts_code`，可选 `industry/market/list_date/delist_date`
- `market_data_local_dir`（字符串路径）
  - 作用：本地行情 CSV 目录（数据库不可用时使用）
  - 代码：`engine/pipeline/data_stage.py:_load_local_market_data`
  - 文件命名：`<ts_code>.csv`，例如 `300308.SZ.csv`
  - 必需列：`trade_date/open/high/low/close`
  - 可选列：`volume` 或 `vol`、`amount`
  - 日期格式：`YYYYMMDD`

### 2.2 pg（数据库配置的别名段）
与 `database.*` 同义，适用于 `utils/env.py` 的合并逻辑。

- `host/port/schema`：同 `database.*`
- `db` / `dbname`
  - 作用：数据库名（`db` 与 `dbname` 二选一）
- `pass` / `password`
  - 作用：数据库密码（`pass` 与 `password` 二选一）
- `auto_detect_wsl`（bool）
  - 作用：WSL 下自动获取 Windows 主机 IP
  - 代码：`utils/env.py`

### 2.3 stock_pool（股票池）
代码入口：`data/universe.py:select_universe`

- `mode`（字符串，大小写不敏感）
  - **必填**，否则抛出 `ValueError`
  - 目前支持的完整模式列表：
    - `full`：使用 Stocklist 中全部股票（`ts_code` 全量）
    - `industry`：按行业过滤（使用 `industries` 列表）
    - `custom`：执行 SQL 取股票列表（使用 `custom_definition_path`）
    - `single`：单股模式（`tickers` 必须且仅 1 只）
    - `multi`：多股模式（`tickers` 至少 1 只）
- `tickers`（列表）
  - `single` / `multi` 模式必填
  - 元素格式：带交易所后缀，如 `000001.SZ`
  - 空列表会抛异常
- `industries`（列表）
  - `industry` 模式必填
  - 使用 Stocklist 中的 `industry` 列进行完全匹配
  - 空列表会抛异常
- `custom_definition_path`（字符串路径）
  - `custom` 模式必填
  - 文件内容为 SQL，执行后**取第一列**作为股票代码列表
  - 需要数据库连接，否则会抛异常
- `multi_stock_groups`（预留）
  - 当前未接入逻辑

### 2.4 time_range（时间范围）
代码入口：`data/calendar.py`

- `start`（字符串）
  - 必填：是
  - 格式：`YYYY-MM-DD`
- `end`（字符串）
  - 必填：是
- `frequency`（字符串）
  - 作用：评估模块年化因子推断
  - 典型值：`1d`
- `trading_calendar`
  - 当前未使用（预留）

### 2.5 indicator_params（指标参数）
入口：`engine/pipeline/indicator_stage.py`

**计算策略（重要）**
- 指标计算会根据以下来源自动“按需启用”：
  - `strategy.dsl_rules` 中引用到的字段
  - `strategy.params` 中的指标字段（如 `rsi_series_key`）
  - `position_control` / `risk_control` 所需指标
  - `charts.indicators_on_chart` / `charts.rvol_indicator_key`
- 未被引用的指标不会计算，也不需要配置对应窗口。
- 若引用了某指标但缺少必需窗口参数，会直接抛错。

**趋势类**
- `sma.window`（int）
  - SMA 窗口
- `ema.window`（int）
  - EMA 窗口
- `ema.decay`（float）
  - 仅用于策略阈值提示，计算仍使用 `window`
- `wma.window`（int）
  - WMA 窗口
- `macd_fast.window`（int）
  - MACD 快线窗口
- `macd_slow.window`（int）
  - MACD 慢线窗口
- `macd_signal.window`（int）
  - MACD 信号线窗口
- `adx.window`（int）
  - ADX 窗口

**动量类**
- `rsi.window`（int）
  - RSI 窗口
- `rsi.upper`（float）
  - RSI 超买阈值
- `rsi.lower`（float）
  - RSI 超卖阈值
- `kdj.n`（int）
  - KDJ N
- `kdj.k`（int）
  - KDJ K 平滑
- `kdj.d`（int）
  - KDJ D 平滑
- `stoch.window`（int）
  - STOCH 窗口
- `stoch.k`（int）
  - STOCH K 平滑
- `stoch.d`（int）
  - STOCH D 平滑
- `roc.window`（int）
  - ROC 窗口
- `cci.window`（int）
  - CCI 窗口
- `cci.constant`（float）
  - CCI 常数（默认 0.015）

**波动/通道**
- `atr.window`（int）
  - ATR 窗口
- `atr.multiplier`（float）
  - ATR 倍数（策略使用）
- `boll.window`（int）
  - BOLL 窗口
- `boll.band_width`（float）
  - BOLL 带宽倍数

**量价类**
- `obv.enabled`（bool）
  - 启用 OBV
- `mfi.window`（int）
  - MFI 窗口
- `vwap.enabled`（bool）
  - 启用 VWAP
- `rvol.window`（int）
  - RVOL 窗口

**状态机指标（STATE.*）**
- `state_machine.enabled`（bool）
  - 启用状态机派生指标
  - 若 DSL/图表引用 `STATE.*`，即使未显式开启也会自动计算
- `state_machine.sma_windows`（列表）
  - 额外计算的 SMA 窗口集合
- `state_machine.slope_window`（int）
  - SMA 斜率窗口
- `state_machine.trend_gap_threshold`（float）
  - 趋势间距阈值
- `state_machine.slope_threshold`（float）
  - 斜率阈值

**自定义指标（预留）**
- `custom.definitions`
  - 当前未接入执行流程

**输出字段示例**
- `SMA` / `SMA.fast` / `SMA.w{window}`
- `EMA.value`, `RSI.value`, `ATR.value`
- `MACD.diff`, `MACD.dea`, `MACD.hist`
- `BOLL.mid`, `BOLL.upper`, `BOLL.lower`
- `KDJ.K`, `KDJ.D`, `KDJ.J`
- `RVOL{window}`（例如 `RVOL20`）
- `STATE.TrendRegime`, `STATE.TrendFilter` 等

注意：
- 即便 `indicator_params.sma` 未设置，策略和状态机可能会强制生成 `SMA`（`_resolve_sma_plan`）
- `indicator_params.custom.definitions` 目前未接入执行流程

### 2.6 strategy（策略与 DSL）
入口：`strategies/builtin.py`、`engine/backtester.py`

- `name`（字符串）
  - 内置策略名称，默认 `sma_cross`
  - 影响策略 params 的必填项
- `params`（字典）
  - 由策略类型决定参数
  - 例如 `sma_cross` 需要 `price_key/fast_window/slow_window/confirmation`
- `dsl_rules`（字符串或字典）
  - 字符串：自动生成 `exit: !({entry})`
  - 字典：必须包含 `entry/exit`
  - 规则解析由 `engine/rules.py` 负责
- `description`
  - 仅文档用途，不参与逻辑
- `weight_scheme` / `failover_behavior`
  - 当前未使用（预留）

**DSL 支持语法**
- 逻辑：`&`、`|`、`!`、括号
- 比较：`< <= > >= == !=`
- 滞后：`PRICE.close.lag1` 或 `lag(1) PRICE.close`
- 持续：`hold_for(3) (COND)`
- 冷却：`cooldown(5) (COND)`
- 约束：`only_flat`

注意：
- `only_flat` 当前使用占位持仓序列（始终为 True），不会产生实际过滤

**内置策略参数明细（逐策略）**
- `sma_cross`
  - 必填：`price_key`、`fast_window`、`slow_window`、`confirmation`
  - 可选：`volume_filter_key`、`volume_min`（用于放量过滤）
- `ema_cross`
  - 必填：`price_key`、`fast_span`、`slow_span`、`adjust`、`confirmation`
- `rsi_threshold`
  - 必填：`rsi_series_key`、`upper`、`lower`、`compare`、`confirmation`
  - `compare` 取值：`strict`（严格）或其他（含等于）
- `kdj_cross`
  - 必填：`k_key`、`d_key`、`upper`、`lower`、`confirmation`
- `cci_threshold`
  - 必填：`cci_key`、`upper`、`lower`、`confirmation`
- `macd_signal`
  - 必填：`diff_key`、`dea_key`、`confirmation`
- `atr_breakout`
  - 必填：`close_key`、`atr_key`、`multiplier`、`confirmation`
- `boll_break`
  - 必填：`close_key`、`upper_key`、`lower_key`、`confirmation`
- `ma20_cci_full_toggle`
  - 可选（有默认）：`price_key`、`sma_key`、`cci_key`、`cci_upper`、`cci_lower`

### 2.7 matching（撮合别名）
入口：`cli.py:_apply_matching_aliases`

`matching.*` 会在 `price_model.*` 或 `broker.limit_rule.*` 未设置时填充。

- `fee_rate`（bps）
  - 同步到 `price_model.fee_bps`
- `slippage`（bps）
  - 同步到 `price_model.slippage_bps`
- `t_plus_one`（bool）
  - 同步到 `broker.t_plus_one`
  - 默认：若未设置则视为 `true`
- `limit_move_extension`
  - 同步到 `broker.limit_rule.rule`
  - 允许值：`auto` 或数值百分比
- `halt_adjustment`
  - 当前未接入撮合逻辑
- `partial_fill`
  - 当前未接入逻辑，但撮合会根据成交量限制成交数量（`engine/broker.py`）

### 2.8 position_control（仓位控制）
入口：`engine/backtester.py`、`engine/position.py`

**基础字段**
- `mode`（字符串）
  - `fixed_ratio`（默认）
  - `rule_based`
  - `ma20_cci_state`
- `base_value`（float）
  - `fixed_ratio`：目标仓位比例
  - 其他模式：最大仓位上限
- `per_stock_capital`（float）
  - 每只股票的初始资金
- `max_position_ratio/cash_buffer_ratio/rebalancing_cycle`
  - 当前未使用（预留）

**pyramid（金字塔加减仓）**
- `mode`: `add` 或 `reduce`
- `step`: 每次变动仓位比例
- `max_step`: 最大级数
- `cooldown`: 加减仓冷却期（bar 数）
  - 仅在 `fixed_ratio` 模式下生效

**rule_based 模式**
配置段：`position_control.rule_based`
- `ma_indicator_key`（默认 `SMA`）
- `cci_indicator_key`（默认 `CCI.value`）
- `buy_price_ratio/buy_cci_ratio`
- `sell_price_ratio/sell_cci_ratio`
- `cci_upper/cci_lower`

**ma20_cci_state 模式**
配置段：`position_control.state_machine`
- `ma_indicator_key`（默认 `SMA`）
- `cci_indicator_key`（默认 `CCI.value`）
- `ma_portion/cci_portion`
- `cci_high_level/cci_low_level/cci_mid_floor`

### 2.9 risk_control（风险控制）
入口：`engine/position.py`

- `atr_multiplier`：ATR 止损倍数
- `max_drawdown`：最大回撤（负数）
- `take_profit`：止盈比例（正数）
- `time_stop`：时间止损（bar 数）
- `time_take`：时间止盈（bar 数）

仅在 `fixed_ratio` 模式下生效。

### 2.10 price_model（成交价格与费用）
入口：`engine/broker.py`

- `model`：`open` / `mid` / `vwap` / `close`
  - `vwap` 仅在行情行包含 `vwap` 字段时生效
- `slippage_bps`：滑点（基点）
- `fee_bps`：佣金费率（基点）
- `min_commission`：最低佣金
- `stamp_duty_bps`：印花税（卖出）

### 2.11 broker（券商与涨跌停）
入口：`engine/broker.py`

- `limit_rule.rule`
  - `auto`：自动根据 `market/name` 判断 5%/10%/20%
  - 数字：直接当作百分比，如 `10` → 10%
- `limit_rule.check_mode`：`open` / `close` / `intraday`
- `limit_rule.carry_forward_days`：涨跌停顺延天数
- `lot_size`：最小成交股数
- `order_execution_lag`：执行滞后天数（1 = 次日成交）
- `halt_adjustment`
  - 当前未接入逻辑（由 `matching.halt_adjustment` 传递）

### 2.12 gpu（GPU 指标计算）
入口：`engine/pipeline/indicator_stage.py`

- `enabled`：是否启用 GPU
- `prefer_fp64`：GPU 计算是否偏向 FP64
- `prefer_rule_gpu`：DSL 规则是否尝试 GPU
- `streams`：CUDA streams 数量
- `batch_size_stocks`：每批股票数量
- `max_shared_memory/occupancy_target`：未使用

### 2.13 profiling（性能与并行）
入口：`engine/backtester.py`

- `position_warn_seconds`
- `equity_rebuild_warn_seconds`
- `performance_summary_warn_seconds`
- `position_workers`：仓位计算并行数
- `matching_workers`：订单生成并行数
- `broker_workers`：撮合并行数

### 2.14 charts（图表输出）
入口：`report/orchestrator.py`、`report/charts.py`

- `enabled`：启用图表
  - 若 `charts` 段存在但未显式设置 `enabled`，默认视为开启
- `output_dir`：图表输出目录（支持 `${RUN_ID}`）
- `grid_rows/grid_cols`：图表网格布局
- `subplot_width/subplot_height`：子图尺寸
- `dual_axis`：双轴开关
- `theme`：`light` / `dark`
- `indicators_on_chart`：逗号分隔指标名
- `strategy_indicator_only`
  - `true`：仅绘制策略相关指标
  - `false`：绘制 `indicators_on_chart` 或全部
- `rvol_indicator_key`：指定 RVOL 指标名（优先）

### 2.15 export（导出）
入口：`report/orchestrator.py`、`report/export.py`

- `output_dir`：输出目录（支持 `${RUN_ID}`，默认 `exports/${RUN_ID}`）
- `trades_csv`：是否导出成交明细
- `equity_csv`：是否导出权益曲线
- `summary_csv`：是否导出汇总
- `summary_cn_csv`：是否导出中文汇总
- `metadata_json`：是否导出元数据 JSON
- `csv/json/parquet`：当前未接入导出逻辑（预留）

### 2.16 logging（日志）
入口：`utils/run_context.py`

- `level`：日志等级
- `directory`：日志目录（支持 `${RUN_ID}`）
- `file`
  - 当前未接入逻辑（预留）
- `rotation`：仅提示，不执行轮转

### 2.17 runtime（运行模式）
入口：`main.py`

- `mode`：`backtest` / `state_machine_trend_range`
- `checkpoint_path`：预留
- `resume_flag`：预留
- `parameter_sweep`：参数扫参配置（见下）
  - 只要该字段存在（非空），会触发 sweep 路径

### 2.18 parameter_sweep（参数扫参）
入口：`engine/sweep.py`

通用字段：
- `type`
  - `sma_window_range`
  - `sma_window`
  - `sma_macd_threshold_grid`
  - `sma_macd_grid`
- `label_template`：输出标签模板，如 `sma_win{window}`
- `continue_on_error`：是否跳过失败组合
- `summary_csv`：是否输出汇总 CSV
- `summary_output_dir`：汇总输出目录
- `summary_filename`：文件名模板
- `summary_column_locale`：列名语言（`cn`/`en`）

`sma_window_range` 专属：
- `start/end/step`

`sma_macd_threshold_grid` 专属：
- `sma_thresholds`：可为 `{start,end,step}` 或 `values`
- `macd_thresholds`：同上

注意：
- `execution_graph` 中的 `{key}` 会在 sweep 时被替换
- `${VAR}` 形式的占位符不会替换

### 2.19 state_machine（状态机模式）
入口：`engine/state_machine_trend_range.py`

- `warmup_bars`：热身期 bar 数
- `capital_per_stock`：每股初始资金
- `commission_rate`：佣金比例
- `slippage_rate`：滑点比例
- `cancel_wait_buy_on_forced_exit`：强制退出时是否取消待成交买单
- `can_fill.callable`：自定义撮合钩子，格式 `"module:function"`

### 2.20 execution_graph（执行图）
仅用于文档与 sweep 模板替换，不参与回测逻辑。

### 2.21 metadata（元数据）
入口：`utils/run_context.py`

- `run_id`：若提供则直接使用
- `config_filename`：用于生成默认 run_id 前缀

---

## 3. 逐行中文注释示例（常规回测）

以下示例基于 `indicator_example_single_macd_rsi.yaml` 结构，每一行都附中文说明。

```yaml
database:  # 数据源配置
  host: "${PG_HOST}"  # PG 主机，占位符不会自动替换
  port: "${PG_PORT}"  # PG 端口，占位符不会自动替换
  dbname: "${PG_DB}"  # PG 数据库名
  user: "${PG_USER}"  # PG 用户名
  password: "${PG_PASS}"  # PG 密码
  schema: "public"  # 数据库 schema
  read_batch_size: 2000  # 预留字段，当前未使用
  stocklist_local_path: "data/sample_stocklist.csv"  # 本地 Stocklist CSV 路径
  market_data_local_dir: "data/sample_prices"  # 本地行情 CSV 目录

stock_pool:  # 股票池设置
  mode: "single"  # 模式：单股
  tickers:  # 单股模式必须提供一只股票
    - "300308.SZ"  # 股票代码
  industries: null  # 行业模式不用时填 null
  custom_definition_path: null  # 自定义 SQL 文件路径，不用时为 null
  multi_stock_groups: null  # 预留字段

time_range:  # 回测时间范围
  start: "2015-01-01"  # 开始日期
  end: "2025-12-31"  # 结束日期
  frequency: "1d"  # 频率，评估模块会用
  trading_calendar: null  # 预留字段

indicator_params:  # 指标参数
  ema:  # EMA 指标
    window: 20  # EMA 窗口
    decay: null  # 预留参数
  rsi:  # RSI 指标
    window: 14  # RSI 窗口
    upper: 70  # RSI 超买阈值
    lower: 30  # RSI 超卖阈值
  kdj:  # KDJ 指标
    n: 9  # KDJ N
    k: 3  # K 平滑
    d: 3  # D 平滑
  atr:  # ATR 指标
    window: 14  # ATR 窗口
    multiplier: 2.0  # ATR 倍数
  boll:  # BOLL 指标
    window: 20  # BOLL 窗口
    band_width: 2.0  # BOLL 带宽倍数
  macd_fast:  # MACD 快线
    window: 12  # 快线窗口
  macd_slow:  # MACD 慢线
    window: 26  # 慢线窗口
  macd_signal:  # MACD 信号线
    window: 9  # 信号线窗口

strategy:  # 策略配置
  name: "sma_cross"  # 使用内置策略名称
  description: "MACD 趋势方向 + RSI 动量共振"  # 文档说明，不影响逻辑
  params:  # 策略参数
    price_key: "PRICE.close"  # 价格字段
    fast_window: 1  # 快线窗口
    slow_window: 20  # 慢线窗口
    confirmation: 0  # 信号滞后
  dsl_rules:  # DSL 规则
    entry: "(MACD.diff > 0) & (RSI.value > 55)"  # 入场条件
    exit: "(MACD.diff < 0) | (RSI.value < 45)"  # 出场条件

matching:  # 撮合别名配置
  fee_rate: 1.0  # 手续费 bps
  slippage: 5.0  # 滑点 bps
  t_plus_one: false  # 是否 T+1
  limit_move_extension: null  # 涨跌停规则（未设置）
  halt_adjustment: null  # 预留字段
  partial_fill: true  # 预留字段

position_control:  # 仓位控制
  mode: "fixed_ratio"  # 固定比例模式
  base_value: 1.0  # 目标仓位比例
  per_stock_capital: 100000.0  # 单股资金

execution_graph:  # 执行图，仅文档用
  title: "MACD+RSI 示例"  # 标题
  initial_state: "flat"  # 初始状态
  signal_basis:  # 信号基准
    macd: "MACD.diff"  # MACD 指标
    rsi: "RSI.value"  # RSI 指标
  execution_conventions:  # 执行约定
    - "以当日收盘价确认信号"  # 约定说明
  states:  # 状态列表
    - id: "flat"  # 空仓状态
      label: "空仓"  # 中文标签
      position_ratio: 0.0  # 仓位比例
      transitions:  # 转移条件
        - branch: "enter_full"  # 分支名称
          name: "MACD>0 且 RSI>55"  # 触发条件名
          trigger: "MACD.diff > 0 且 RSI.value > 55"  # 触发说明
          formula: "(MACD.diff > 0) & (RSI.value > 55)"  # 公式
          action: "次日开盘全仓买入"  # 执行动作
          next_state: "full"  # 进入状态
    - id: "full"  # 满仓状态
      label: "满仓"  # 中文标签
      position_ratio: 1.0  # 仓位比例
      transitions:  # 转移条件
        - branch: "exit_full"  # 分支名称
          name: "MACD<0 或 RSI<45"  # 条件名
          trigger: "MACD.diff < 0 或 RSI.value < 45"  # 触发说明
          formula: "(MACD.diff < 0) | (RSI.value < 45)"  # 公式
          action: "实时全仓卖出"  # 动作
          next_state: "flat"  # 进入空仓

risk_control:  # 风险控制
  atr_multiplier: 0.0  # ATR 止损倍数
  max_drawdown: -0.25  # 最大回撤
  take_profit: 0.0  # 止盈比例
  time_stop: 0  # 时间止损
  time_take: 0  # 时间止盈

price_model:  # 成交价模型
  model: "open"  # 使用开盘价
  slippage_bps: 5.0  # 滑点 bps
  fee_bps: 1.0  # 佣金 bps
  min_commission: 5.0  # 最低佣金
  stamp_duty_bps: 10.0  # 印花税 bps

broker:  # 券商与涨跌停
  limit_rule:  # 涨跌停规则
    rule: "auto"  # 自动判断涨跌停幅度
    check_mode: "close"  # 以收盘价判断
    carry_forward_days: 2  # 顺延天数
  lot_size: 100  # 最小交易单位
  order_execution_lag: 1  # 执行延迟

gpu:  # GPU 配置
  enabled: true  # 是否启用
  prefer_fp64: false  # 是否偏好 FP64
  prefer_rule_gpu: true  # DSL 是否用 GPU
  streams: 4  # stream 数
  batch_size_stocks: 16  # 每批股票数
  max_shared_memory: null  # 预留字段
  occupancy_target: null  # 预留字段

profiling:  # 性能与并行
  position_warn_seconds: 2.0  # 仓位计算告警阈值
  equity_rebuild_warn_seconds: 3.0  # 权益重建告警阈值
  performance_summary_warn_seconds: 1.5  # 性能汇总告警阈值
  position_workers: 4  # 仓位并行数
  matching_workers: 4  # 撮合并行数
  broker_workers: 4  # 券商并行数

charts:  # 图表输出
  enabled: true  # 是否启用
  output_dir: "reports/${RUN_ID}"  # 输出目录
  grid_rows: 2  # 网格行数
  grid_cols: 1  # 网格列数
  subplot_width: "1280px"  # 子图宽
  subplot_height: "360px"  # 子图高
  dual_axis: false  # 是否双轴
  theme: "light"  # 主题
  indicators_on_chart: "MACD.diff,RSI.value"  # 指标列表
  strategy_indicator_only: true  # 是否仅显示策略相关指标

export:  # 导出配置
  output_dir: "exports/${RUN_ID}"  # 输出目录
  csv: true  # 预留字段
  json: false  # 预留字段
  parquet: false  # 预留字段
  trades_csv: true  # 是否导出成交
  equity_csv: false  # 是否导出权益
  summary_csv: false  # 是否导出汇总
  summary_cn_csv: true  # 是否导出中文汇总
  metadata_json: false  # 是否导出元数据

logging:  # 日志配置
  level: "INFO"  # 日志级别
  directory: "logs/${RUN_ID}"  # 日志目录
  rotation: "1 day"  # 仅提示，不自动轮转

runtime:  # 运行模式
  mode: "backtest"  # 常规回测模式
  checkpoint_path: null  # 预留字段
  resume_flag: false  # 预留字段
```

---

## 4. 逐行中文注释示例（状态机模式）

```yaml
database:  # 数据源配置
  host: "${PG_HOST}"  # PG 主机
  port: "${PG_PORT}"  # PG 端口
  dbname: "${PG_DB}"  # PG 数据库名
  user: "${PG_USER}"  # PG 用户名
  password: "${PG_PASS}"  # PG 密码
  schema: "public"  # schema
  read_batch_size: 2000  # 预留字段
  stocklist_local_path: "data/sample_stocklist.csv"  # 本地 stocklist
  market_data_local_dir: "data/sample_prices"  # 本地行情

stock_pool:  # 股票池
  mode: "full"  # 全量模式
  tickers: []  # 全量无需代码
  industries: null  # 行业未用
  custom_definition_path: null  # 自定义 SQL 未用
  multi_stock_groups: null  # 预留字段

time_range:  # 时间范围
  start: "2010-01-01"  # 开始
  end: "2025-12-31"  # 结束
  frequency: "1d"  # 频率
  trading_calendar: null  # 预留字段

state_machine:  # 状态机参数
  warmup_bars: 220  # 热身期
  capital_per_stock: 200000  # 单股资金
  commission_rate: 0.0003  # 手续费
  slippage_rate: 0.0005  # 滑点
  cancel_wait_buy_on_forced_exit: true  # 强制退出时是否取消买单
  can_fill:  # 可选撮合钩子
    callable: null  # 格式 "module:function"

charts:  # 图表配置
  enabled: false  # 关闭图表
  output_dir: "reports/${RUN_ID}"  # 输出目录
  grid_rows: 2  # 行数
  grid_cols: 1  # 列数
  subplot_width: "1280px"  # 宽
  subplot_height: "360px"  # 高
  dual_axis: false  # 双轴
  theme: "light"  # 主题
  indicators_on_chart: "PRICE.close,SMA.w20,SMA.w50,SMA.w200,MACD.hist,CCI.value"  # 指标列表
  strategy_indicator_only: false  # 不仅限策略指标

export:  # 导出配置
  output_dir: "exports/${RUN_ID}"  # 输出目录
  csv: true  # 预留字段
  json: false  # 预留字段
  parquet: false  # 预留字段
  trades_csv: true  # 导出成交
  equity_csv: true  # 导出权益
  summary_csv: true  # 导出汇总
  summary_cn_csv: true  # 导出中文汇总
  metadata_json: true  # 导出元数据

logging:  # 日志
  level: "INFO"  # 级别
  directory: "logs/${RUN_ID}"  # 目录
  rotation: "1 day"  # 仅提示

runtime:  # 运行模式
  mode: "state_machine_trend_range"  # 状态机模式
  checkpoint_path: null  # 预留字段
  resume_flag: false  # 预留字段
  parameter_sweep: null  # 不使用 sweep

strategy:  # 占位策略（仅为通过 CLI 校验）
  name: "placeholder"  # 占位名称
  params: {}  # 占位参数
  dsl_rules:  # 占位规则
    entry: "false"  # 占位入场
    exit: "false"  # 占位出场
```

---

## 5. 参考示例文件

- `config/indicator_example_single_macd_rsi.yaml`
- `config/ma20_cci84_full.yaml`
- `config/state_machine_full_trend_range.yaml`
- `config/sma_sweep_industry_full.yaml`
