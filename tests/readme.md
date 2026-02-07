整体测试框架
本测试说明覆盖指标正确性、撮合边界用例、性能基准以及验收清单，所有测试需由 CLI 或 YAML 注入参数，以便复现测试场景并进行日志审计。

指标正确性测试（GPU vs CPU）
- 目标：确保 GPU 与 CPU 指标结果在容差范围内等价。
- 步骤：
  1. 选择样本股票集合 `<SAMPLE_TICKERS>`，时间区间 `<SAMPLE_START>` 至 `<SAMPLE_END>`，运行一次启用 GPU (`--gpu-enable true`) 的回测，记录指标输出。
  2. 在同样参数下执行 `--gpu-enable false`（或强制 CPU 回退），将 CPU 指标结果导出。
  3. 对比 EMA/RSI/KDJ/ATR/BOLL/MACD 等指标，计算最大绝对误差与相对误差，容差阈值由 CLI 参数 `<INDICATOR_TOLERANCE>` 指定。
  4. 日志需标明 GPU/CPU 路径与回退原因（见 `utils/logging.py`）。

撮合边界测试
- T+1：构造在买入当日尝试卖出的场景，确保成交被顺延并记录 `t_plus_one` 原因。
- 涨跌停顺延：针对 `--limit-check=open|intraday|close` 三种模式，分别设置行情数据在开盘/盘中/收盘触及涨跌停，验证订单顺延次数与说明。
- Carry-forward 上限：配置 `--carry-forward-days <MAX_DAYS>`，确保超过次数会记录失败并不再顺延。

性能基准
- 设定股票数量 `<NUM_STOCKS>`、时间长度 `<NUM_DAYS>` 与参数网格规模 `<PARAM_GRID_SIZE>`，评估在 GPU 与 CPU 下的运行耗时。
- 使用 `utils/timers.py` 收集 `load_data`、`indicator_calc`、`signal_generation`、`position_target`、`broker_execution`、`performance_aggregation` 等阶段耗时。
- 记录各 CUDA kernel 的毫秒级耗时与吞吐（见 `gpu/indicators_gpu.py` 与 `gpu/kernels.py` 的日志输出）。

验收清单（必须全部满足）
- [ ] 文件/函数/逐行注释齐备（中文）
- [ ] CLI `--help` 完整且包含占位示例
- [ ] GPU 优先，日志标注 GPU/CPU 路径与回退原因
- [ ] PyCUDA 单次扫描：EMA/RSI/KDJ/ATR
- [ ] 涨跌停顺延 + T+1 撮合逻辑完备
- [ ] 每股一笔资金、五大运行模式、Pyecharts 多坐标系支持
- [ ] CSV/JSON 导出、运行计时与 run_id 记录
- [ ] 任何数值阈值不可写死，均由 CLI/YAML/DSL 指定
