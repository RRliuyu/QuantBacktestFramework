整体运行逻辑说明
以下命令示例均采用占位符（形如 `<参数名>`），使用者需在执行前通过 CLI 或 YAML 填充具体数值。所有示例均调用 `python main.py`（如采用 `cli.py` 获取完整参数快照，可将相同参数传给 `cli.py` 后再执行 `main.py`）。命令中的参数划分为策略指标、规则 DSL、仓位/风险、撮合（含 T+1 与涨跌停顺延）、图表布局等部分，并在命令后逐条进行解释。

---

场景 1：全行业，大于 18 日均线买入，小于 18 日均线卖出
```bash
python main.py \
  --config-path <CONFIG_PATH> \
  --mode full \
  --indicator-ema-window <EMA_WINDOW_FOR_PRICE> \
  --strategy-dsl "(PRICE.close > EMA.value) & (PRICE.close.lag1 <= EMA.value.lag1)" \
  --exit-dsl "(PRICE.close < EMA.value) & (PRICE.close.lag1 >= EMA.value.lag1)" \
  --position-base-mode fixed_ratio \
  --position-base-value <BASE_RATIO> \
  --capital-per-stock <CAPITAL_PER_STOCK> \
  --gpu-enable <GPU_FLAG> \
  --gpu-streams <GPU_STREAMS> \
  --gpu-batch-size-stocks <BATCH_SIZE> \
  --matching-tplus1 <T_PLUS_ONE_FLAG> \
  --limit-rule <LIMIT_RULE_VALUE> \
  --limit-check <LIMIT_CHECK_MODE> \
  --carry-forward-days <CARRY_FORWARD_DAYS> \
  --export-output-dir <EXPORT_DIR> \
  --charts-grid-rows <CHART_ROWS> \
  --charts-grid-cols <CHART_COLS> \
  --charts-subplot-width <SUBPLOT_WIDTH> \
  --charts-subplot-height <SUBPLOT_HEIGHT> \
  --charts-dual-axis <DUAL_AXIS_FLAG>
```
- 策略参数：`--indicator-ema-window` 通过配置或 CLI 注入真实窗口值；`--strategy-dsl`/`--exit-dsl` 采用 DSL 语法描述金叉/死叉逻辑。
- 仓位：`--position-base-mode fixed_ratio` 与 `--position-base-value` 控制基础仓位比例；`--capital-per-stock` 强调每股独立资金。
- GPU：`--gpu-enable`、`--gpu-streams`、`--gpu-batch-size-stocks` 决定是否启用 GPU、流数量、批次大小。
- T+1 与涨跌停顺延：`--matching-tplus1`、`--limit-rule`、`--limit-check`、`--carry-forward-days` 分别控制 T+1、涨跌停幅度、检测时点与顺延次数。
- 图表：`--charts-*` 参数化网格行列、子图尺寸、双轴。

---

场景 2：指定股票，大于 20 日均线买入 50% 仓位，小于 18 日均线卖出；生成 K 线 + 指标 + 买卖点报告
```bash
python main.py \
  --config-path <CONFIG_PATH> \
  --mode single \
  --stock-pool-tickers <TICKER_LIST> \
  --indicator-ema-window <EMA_FAST_WINDOW> \
  --indicator-ema-window-slow <EMA_SLOW_WINDOW> \
  --strategy-dsl "(PRICE.close > EMA_fast.value) & (PRICE.close.lag1 <= EMA_fast.value.lag1)" \
  --exit-dsl "(PRICE.close < EMA_slow.value) & (PRICE.close.lag1 >= EMA_slow.value.lag1)" \
  --position-base-mode fixed_ratio \
  --position-base-value <BASE_RATIO_50_PERCENT> \
  --capital-per-stock <CAPITAL_PER_STOCK> \
  --charts-grid-rows <GRID_ROWS> \
  --charts-grid-cols <GRID_COLS> \
  --charts-subplot-width <WIDTH> \
  --charts-subplot-height <HEIGHT> \
  --charts-dual-axis <DUAL_AXIS_FLAG> \
  --charts-indicators-on-chart SMA,EMA,RSI,KDJ,CCI,MACD,ATR,BOLL \
  --report-enable true \
  --matching-tplus1 <T_PLUS_ONE_FLAG> \
  --limit-rule <LIMIT_RULE_VALUE> \
  --limit-check <LIMIT_CHECK_MODE> \
  --carry-forward-days <CARRY_FORWARD_DAYS>
```
- 策略：使用两个 EMA（示例中将 `<EMA_FAST_WINDOW>`、`<EMA_SLOW_WINDOW>` 放入配置的 `indicator_params` 或单独 CLI 参数），买入/卖出规则分别引用其值。
- 仓位：`--position-base-value` 设置 0.5（用 `<BASE_RATIO_50_PERCENT>` 替换），确保参数化。
- 图表：`--charts-*` 控制 K 线 + 指标布局；`--charts-indicators-on-chart` 指定叠加指标集合；`--report-enable` 控制是否生成 HTML。
- 撮合/T+1/顺延参数同场景 1。

---

场景 3：指定行业，条件为 “大于 18 日均线且 CCI < 80 买入；小于 18 日均线且 CCI > 100 卖出”，并生成图表
```bash
python main.py \
  --config-path <CONFIG_PATH> \
  --mode industry \
  --stock-pool-scope <INDUSTRY_CODE> \
  --indicator-ema-window <EMA_WINDOW_18> \
  --indicator-cci-window <CCI_WINDOW> \
  --strategy-dsl "(PRICE.close > EMA.value) & (CCI.value < <CCI_BUY_THRESHOLD>)" \
  --exit-dsl "(PRICE.close < EMA.value) & (CCI.value > <CCI_SELL_THRESHOLD>)" \
  --position-base-mode fixed_ratio \
  --position-base-value <BASE_RATIO> \
  --capital-per-stock <CAPITAL_PER_STOCK> \
  --charts-grid-rows <GRID_ROWS> \
  --charts-grid-cols <GRID_COLS> \
  --charts-subplot-width <WIDTH> \
  --charts-subplot-height <HEIGHT> \
  --charts-dual-axis <DUAL_AXIS_FLAG> \
  --charts-indicators-on-chart SMA,EMA,RSI,KDJ,CCI,MACD,ATR,BOLL \
  --report-enable true \
  --matching-tplus1 <T_PLUS_ONE_FLAG> \
  --limit-rule <LIMIT_RULE_VALUE> \
  --limit-check <LIMIT_CHECK_MODE> \
  --carry-forward-days <CARRY_FORWARD_DAYS>
```
- 策略参数：CCI 阈值（`<CCI_BUY_THRESHOLD>`、`<CCI_SELL_THRESHOLD>`）从 CLI 注入。
- 其他说明同上。

---

场景 4：全行业 + 指定时间段（在场景 1 基础上添加时间过滤）
```bash
python main.py \
  --config-path <CONFIG_PATH> \
  --mode full \
  --time-start <START_DATE> \
  --time-end <END_DATE> \
  --indicator-ema-window <EMA_WINDOW_FOR_PRICE> \
  --strategy-dsl "(PRICE.close > EMA.value) & (PRICE.close.lag1 <= EMA.value.lag1)" \
  --exit-dsl "(PRICE.close < EMA.value) & (PRICE.close.lag1 >= EMA.value.lag1)" \
  --position-base-mode fixed_ratio \
  --position-base-value <BASE_RATIO> \
  --capital-per-stock <CAPITAL_PER_STOCK> \
  --gpu-enable <GPU_FLAG> \
  --gpu-streams <GPU_STREAMS> \
  --gpu-batch-size-stocks <BATCH_SIZE> \
  --matching-tplus1 <T_PLUS_ONE_FLAG> \
  --limit-rule <LIMIT_RULE_VALUE> \
  --limit-check <LIMIT_CHECK_MODE> \
  --carry-forward-days <CARRY_FORWARD_DAYS> \
  --export-output-dir <EXPORT_DIR> \
  --charts-grid-rows <CHART_ROWS> \
  --charts-grid-cols <CHART_COLS> \
  --charts-subplot-width <SUBPLOT_WIDTH> \
  --charts-subplot-height <SUBPLOT_HEIGHT> \
  --charts-dual-axis <DUAL_AXIS_FLAG>
```
- 时间范围由 `--time-start`、`--time-end` 控制；其余与场景 1 一致。

---

场景 5：复杂仓位（满足严格的 a/b 条件）
```bash
python main.py \
  --config-path <CONFIG_PATH> \
  --mode full \
  --indicator-ema-window <EMA_WINDOW_20> \
  --indicator-cci-window <CCI_WINDOW> \
  --strategy-dsl "((PRICE.close > EMA.value) & (CCI.value > <CCI_STRONG_THRESHOLD>)) | ((PRICE.close > EMA.value) & (CCI.value <= <CCI_STRONG_THRESHOLD>)) | ((PRICE.close <= EMA.value) & (CCI.value > <CCI_STRONG_THRESHOLD>))" \
  --exit-dsl "((PRICE.close < EMA.value) & (POSITION.current >= <EXIT_RATIO_PRICE_ONLY>)) | ((CCI.value < <CCI_NEG_THRESHOLD>) & (POSITION.current >= <EXIT_RATIO_CCI_ONLY>)) | ((PRICE.close < EMA.value) & (CCI.value < <CCI_NEG_THRESHOLD>))" \
  --position-base-mode rule_based \
  --position-rules "[(\"PRICE.close > EMA.value and CCI.value > <CCI_STRONG_THRESHOLD>\", 1.0), (\"PRICE.close > EMA.value\", 0.3), (\"CCI.value > <CCI_STRONG_THRESHOLD>\", 0.5)]" \
  --position-reduce-rules "[(\"PRICE.close < EMA.value\", 0.4), (\"CCI.value < <CCI_NEG_THRESHOLD>\", 0.5), (\"PRICE.close < EMA.value and CCI.value < <CCI_NEG_THRESHOLD>\", 1.0)]" \
  --position-per-stock <CAPITAL_PER_STOCK> \
  --matching-tplus1 <T_PLUS_ONE_FLAG> \
  --limit-rule <LIMIT_RULE_VALUE> \
  --limit-check <LIMIT_CHECK_MODE> \
  --carry-forward-days <CARRY_FORWARD_DAYS> \
  --charts-grid-rows <GRID_ROWS> \
  --charts-grid-cols <GRID_COLS> \
  --charts-subplot-width <WIDTH> \
  --charts-subplot-height <HEIGHT> \
  --charts-dual-axis <DUAL_AXIS_FLAG>
```
- 规则解释：
  - a 部分：当同时满足 `PRICE.close > EMA.value` 与 `CCI.value > <CCI_STRONG_THRESHOLD>` 时，将目标仓位设为 100%；仅满足均线条件将仓位调至 30%；仅 CCI 满足则调至 50%。
  - b 部分：当价格跌破均线时减仓 40%；当 CCI 小于 `<CCI_NEG_THRESHOLD>` 时减仓 50%；二者同时满足时直接归零。
- `--position-rules` / `--position-reduce-rules` 以 DSL + 目标比例组合，后出现的规则覆盖前面结果，确保冲突解决顺序清晰。

---

DSL 示例与冲突解决说明
- 基本语法：`&` 表示与、`|` 表示或、`!` 表示非，`lag(n)`、`hold_for(n)`、`cooldown(n)` 可在指标名后调用（如 `PRICE.close.lag(1)`）。
- 组合示例：
  - `"(PRICE.close > EMA.value) & (CCI.value < <CCI_BUY_THRESHOLD>)"`
  - `"hold_for(3, (PRICE.close > EMA.value)) | cooldown(2, (CCI.value < <CCI_NEG_THRESHOLD>))"`
- 冲突解决：
  - 在 `--position-rules`、`--position-reduce-rules` 等列表配置中，按顺序执行并逐条覆盖，后规则具有更高优先级。
  - 在 DSL 中，如多条规则同时为 True，最终仓位由最后生效的规则决定（可通过显式顺序或设置权重控制）。
  - 建议使用者将最严格的清仓或降仓规则置于最后，以确保覆盖效果明确。
