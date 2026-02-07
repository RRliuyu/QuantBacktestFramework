整体运行逻辑
本项目旨在提供多模式、可扩展的量化回测框架，强调 GPU 优先的指标计算与灵活的策略配置，同时确保所有关键参数均由 CLI 或外部配置注入，便于复现与审计。

项目目标
- 实现支持五大运行模式（全量、行业、自定义、单股、多股）的回测流程，满足每股独立资金与时间切片配置的需求。
- 利用 PyCUDA/CuPy 实现 EMA、RSI、KDJ、ATR 等指标的单次扫描 GPU 内核，必要时自动回退 CPU 并记录详尽日志。
- 所有技术指标（含 SMA/CCI/RVOL 等）必须通过 GPU/CPU 指标引擎实现，指标管线仅做调度与派生字段组装（如 STATE.*）。
- 通过 DSL 描述策略组合，支持 T+1、涨跌停顺延、交易撮合等机制，并输出 CSV/JSON/Pyecharts 图表。
- 提供参数化 CLI 与 YAML 配置，确保任何阈值、周期、仓位比例均可从外部传入，无硬编码默认值。

依赖
- Python 3.12
- PyCUDA
- CuPy
- psycopg2
- pyecharts
- PyYAML
- pandas
- numpy
- loguru
- tqdm

Windows/WSL 与 RTX 2080 Ti（WDDM）注意事项
- WSL 环境需要安装 NVIDIA CUDA Toolkit，并确保 `nvidia-smi` 在 WSL 中可用。
- 在 WDDM 驱动模式下，PyCUDA 初始化可能触发 TDR（Timeout Detection and Recovery），请在注册表中适当调整超时阈值，或在 CLI 中通过流/批大小参数控制资源使用。
- 若在 WSL 中使用 GPU，需要确保 WSL2 并启用 GPU 直通，并在 CLI 中明确声明 `--gpu-streams SET_BY_CLI` 等参数。

环境变量
- `PG_HOST` / `PG_PORT` / `PG_DB` / `PG_USER` / `PG_PASS`：PostgreSQL 数据源连接信息。
- `TS_TOKEN`：行情数据提供方的访问令牌。

WSL 访问 Windows 本机 PostgreSQL
- 默认情况下 Windows 上的 PostgreSQL 只监听 `127.0.0.1`，该地址在 WSL 中指向的是 WSL 内部回环而非 Windows 主机，因此需要在 `postgresql.conf` 中将 `listen_addresses` 调整为包含 WSL 网段（例如 `"0.0.0.0"` 或仅包含内网地址）。
- `pg_hba.conf` 示例：`host    all    all    172.16.0.0/12    md5`，请根据自己实际的 WSL 网段（可通过 `ip addr` 查询）缩小掩码范围，避免对整个私有网段放行。
- Windows 防火墙示例（PowerShell 手动运行）：`New-NetFirewallRule -DisplayName "Allow PostgreSQL From WSL" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 5432 -RemoteAddress 172.16.0.0/12`，请将 `RemoteAddress` 替换为实际的 WSL 网段再执行。
- 获取 Windows 主机 IP 的方式：
  1. 手动导出环境变量：`export PG_HOST=$(awk '/nameserver/{print $2; exit}' /etc/resolv.conf)`，该命令读取 WSL DNS 配置中的首个 nameserver。
  2. 启用自动探测：CLI 增加 `--pg-auto-detect-wsl true`，框架会在检测到 WSL 并缺省 `PG_HOST` 时自动调用 `utils.wsl.get_windows_host_ip`。

如何运行
```bash
python -m venv .venv
source .venv/bin/activate  # Windows 可使用 .venv\\Scripts\\activate
pip install -r requirements.txt  # 根据需要生成 requirements
python cli.py \
  --config-path config/template_default.yaml \
  --mode <由CLI传入> \
  --stock-pool-scope <由CLI传入> \
  --strategy-dsl <由CLI传入> \
  --time-start <由CLI传入> \
  --time-end <由CLI传入> \
  --indicator-ema-window <由CLI传入> \
  --gpu-enable true
```

Strategy Evaluation
本项目提供离线评估模块，用于对单次/多次回测结果统一计算指标、评分与排名。默认不影响原回测流程。

运行方式
```bash
python -m report.evaluate_cli --run-dir exports/<RUN_ID> --out evaluation/<DATE>
# 多个 run_dir
python -m report.evaluate_cli --run-dir exports/run_a --run-dir exports/run_b --out evaluation/<DATE>
# 扫描父目录
python -m report.evaluate_cli --runs-root exports --out evaluation/<DATE>
```

输出文件（位于评估输出目录）
- `metrics_summary.csv`：核心指标汇总（收益/风险/交易质量/执行性）
- `metrics_detail.json`：完整指标与分段表现/成本压力测试详情
- `scorecard.csv`：评分卡 + 排名 + 诊断摘要
- `report.md`：Markdown 报告（排名表、成本敏感度、成交失败统计等）

CSV 字段说明
- `metrics_summary.csv` 与 `scorecard.csv` 已中文化字段名，便于直接阅读与汇总。
- `metrics_detail.json` 仍保留英文 key，便于程序化解析与二次计算。

指标口径说明（摘要）
- 年化因子：默认日频 252；若频率非日线则基于时间差推断。
- 成本压力测试：在成交明细基础上追加 bps 成本，不改撮合逻辑。
- A 股约束统计：基于 `defer_note` 统计 T+1/涨跌停顺延；停牌/一字板基于行情字段近似。

指标参数（CLI 与 YAML 对齐）
- SMA: `--indicator-sma-window`
- EMA: `--indicator-ema-window`, `--indicator-ema-decay`
- WMA: `--indicator-wma-window`
- RSI: `--indicator-rsi-window`, `--indicator-rsi-upper`, `--indicator-rsi-lower`
- KDJ: `--indicator-kdj-n`, `--indicator-kdj-k`, `--indicator-kdj-d`
- STOCH: `--indicator-stoch-window`, `--indicator-stoch-k`, `--indicator-stoch-d`
- ATR: `--indicator-atr-window`, `--indicator-atr-multiplier`
- ADX: `--indicator-adx-window`
- ROC: `--indicator-roc-window`
- OBV: `--indicator-obv-enabled`
- MFI: `--indicator-mfi-window`
- VWAP: `--indicator-vwap-enabled`
- RVOL: `--indicator-rvol-window`
- BOLL: `--indicator-boll-window`, `--indicator-boll-band-width`
- MACD: `--indicator-macd-fast-window`, `--indicator-macd-slow-window`, `--indicator-macd-signal-window`
- CCI: `--indicator-cci-window`, `--indicator-cci-constant`
- 状态机指标: `--indicator-state-machine-enabled`, `--indicator-state-machine-sma-windows`, `--indicator-state-machine-slope-window`, `--indicator-state-machine-trend-gap-threshold`, `--indicator-state-machine-slope-threshold`
- 自定义指标: `--indicator-custom-definitions`

Technical Indicators
| Indicator | Category | Inputs | Params | Outputs | Notes | Example |
| --- | --- | --- | --- | --- | --- | --- |
| SMA | Trend | close | window | SMA | 窗口不足输出 NaN | `indicator_params: {sma: {window: 20}}` |
| EMA | Trend | close | window, decay | EMA.value | 窗口不足输出 NaN | `indicator_params: {ema: {window: 20}}` |
| WMA | Trend | close | window | WMA.value | 线性权重 | `indicator_params: {wma: {window: 10}}` |
| MACD | Trend | close | fast/slow/signal | MACD.diff/dea/hist | EMA 递推 | `indicator_params: {macd_fast: {window: 12}}` |
| ADX | Trend | high/low/close | window | ADX.value | 需要完整高低收 | `indicator_params: {adx: {window: 14}}` |
| ATR | Volatility | high/low/close | window | ATR.value | Wilder 平滑 | `indicator_params: {atr: {window: 14}}` |
| Bollinger | Volatility | close | window, band_width | BOLL.mid/upper/lower | 窗口不足 NaN | `indicator_params: {boll: {window: 20}}` |
| RSI | Momentum | close | window | RSI.value | Wilder 平滑 | `indicator_params: {rsi: {window: 14}}` |
| STOCH | Momentum | high/low/close | window, k, d | STOCH.K/D | K/D 平滑 | `indicator_params: {stoch: {window: 14}}` |
| KDJ | Momentum | high/low/close | n/k/d | KDJ.K/D/J | RSV 平滑 | `indicator_params: {kdj: {n: 9, k: 3, d: 3}}` |
| CCI | Momentum | high/low/close | window, constant | CCI.value | 典型价 | `indicator_params: {cci: {window: 84}}` |
| ROC | Momentum | close | window | ROC.value | 百分比变化 | `indicator_params: {roc: {window: 10}}` |
| OBV | Volume | close/volume | enabled | OBV.value | 缺口当日 NaN | `indicator_params: {obv: {enabled: true}}` |
| MFI | Volume | high/low/close/volume | window | MFI.value | 资金流窗口 | `indicator_params: {mfi: {window: 14}}` |
| VWAP | Volume | amount/volume | enabled | VWAP.value | 日频 = amount/volume | `indicator_params: {vwap: {enabled: true}}` |
| RVOL | Volume | volume | window | RVOL{window} | 缺口输出 NaN | `indicator_params: {rvol: {window: 20}}` |

详细公式与边界处理说明见 `docs/indicators.md`。

目录结构
- `cli.py`：参数解析入口，读取 YAML 并接受 CLI 覆盖。
- `config/`：存放默认配置与场景样例。
- `main.py`：主运行入口，负责 orchestrate 整个回测流程。
- `utils/pg.py`：数据库连通性自检（CLI 使用）。
- `utils/version.py`：统一版本号读取工具。
- `docs/indicators.md`：技术指标公式、输入输出与示例说明。
- `logs/`：推荐存放运行日志（需 CLI 指定目录）。
- `exports/`：推荐存放 CSV/JSON 输出（需 CLI 指定目录）。
- `charts/`：推荐存放 Pyecharts 图表（需 CLI 指定目录）。

性能优化提示
- 启用 CuPy 的内存池以减少频繁的 GPU 内存分配开销。
- 通过 CUDA streams 配合批次化股票处理，提升吞吐。
- 将 EMA/RSI/KDJ/ATR 指标计算融合在单次扫描内核中，减少数据在 CPU/GPU 间往返。
- 对 CPU 回退路径保持矢量化实现，并记录日志以便后续优化。
- 新增指标需在 `gpu/indicators_gpu.py` 与 `indicators/indicators_cpu.py` 同步实现，并在 `engine/pipeline/indicator_stage.py` 中接入调度。
- 需要在 CPU 上大量迭代的仓位与撮合准备阶段，可在配置中设置 `profiling.position_workers`、`profiling.matching_workers`>1 以启用进程池并行，按股票维度自动拆分任务。
- 撮合执行阶段同样支持并行，可通过 `profiling.broker_workers` 控制单支股票撮合在多进程中并发运行。
- 若策略需要精确的分仓状态管理，可将 `position_control.mode` 设为 `ma20_cci_state`，框架会按 0/20/80/100% 状态机执行 MA20/CCI 条件并确保同一信号只触发一次加仓。
- 若已经安装 CuPy，可将 `gpu.prefer_rule_gpu` 置为 `true`，DSL 规则引擎会尝试在 GPU 上计算布尔表达式，CPU 自动作为回退路径。

安全提示
- 不要在代码库或配置文件中写入任何真实密钥或账户信息。
- 通过环境变量或安全存储服务提供敏感参数，并在 CLI/日志中避免明文输出。
- 定期检查权限与访问控制，确保数据库与行情服务凭证仅在必要范围内使用。
