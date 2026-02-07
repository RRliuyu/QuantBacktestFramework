# 技术指标说明

## 通用约定
- 输入字段默认来自 A 股日频数据：`close`、`high`、`low`、`volume`、`amount`。
- 指标不做复权处理，复权应由上游数据提供。
- 停牌/缺失值：窗口内任一必要字段为 NaN 时，输出为 NaN。
- 成交量为 0 或 `amount` 缺失：量价类指标输出 NaN。
- 样本不足：窗口不足时输出 NaN（除非另有说明）。
- 输出字段命名与回测内置一致，例如 `EMA.value`、`KDJ.K`、`BOLL.upper`。

## 指标目录表
| Indicator | Category | Formula/Explain | Params | Outputs | Example |
| --- | --- | --- | --- | --- | --- |
| SMA | Trend | mean(close) | window | SMA/SMA.fast/SMA.w{window} | `indicator_params: {sma: {window: 20}}` |
| EMA | Trend | EMA alpha=2/(n+1) | window | EMA.value | `indicator_params: {ema: {window: 20}}` |
| WMA | Trend | weighted mean 1..n | window | WMA.value | `indicator_params: {wma: {window: 10}}` |
| MACD | Trend | diff/dea/hist | fast/slow/signal | MACD.diff/dea/hist | `indicator_params: {macd_fast: {window: 12}}` |
| ADX | Trend | Wilder +DI/-DI | window | ADX.value | `indicator_params: {adx: {window: 14}}` |
| ATR | Volatility | Wilder TR | window | ATR.value | `indicator_params: {atr: {window: 14}}` |
| Bollinger | Volatility | mid ± band_width*std | window, band_width | BOLL.mid/upper/lower | `indicator_params: {boll: {window: 20}}` |
| RSI | Momentum | Wilder gains/losses | window | RSI.value | `indicator_params: {rsi: {window: 14}}` |
| STOCH | Momentum | RSV → K/D | window, k, d | STOCH.K/D | `indicator_params: {stoch: {window: 14}}` |
| KDJ | Momentum | K/D/J | n, k, d | KDJ.K/D/J | `indicator_params: {kdj: {n: 9, k: 3, d: 3}}` |
| CCI | Momentum | (TP-MA)/(0.015*MAD) | window, constant | CCI.value | `indicator_params: {cci: {window: 84}}` |
| ROC | Momentum | (close/prev -1)*100 | window | ROC.value | `indicator_params: {roc: {window: 10}}` |
| OBV | Volume | cumulative volume | enabled | OBV.value | `indicator_params: {obv: {enabled: true}}` |
| MFI | Volume | money flow ratio | window | MFI.value | `indicator_params: {mfi: {window: 14}}` |
| VWAP | Volume | amount/volume | enabled | VWAP.value | `indicator_params: {vwap: {enabled: true}}` |
| RVOL | Volume | volume/mean(prev) | window | RVOL{window} | `indicator_params: {rvol: {window: 20}}` |

## 趋势类
### SMA
- 定义：`SMA_t = mean(close_{t-window+1..t})`
- 输入：`close`
- 参数：`window`
- 输出：`SMA`/`SMA.fast`/`SMA.w{window}`
- 示例：
```yaml
indicator_params:
  sma:
    window: 20
```

### EMA
- 定义：`EMA_t = alpha*close_t + (1-alpha)*EMA_{t-1}`, `alpha = 2/(window+1)`
- 输入：`close`
- 参数：`window`（`decay` 仅用于策略侧阈值）
- 输出：`EMA.value`
- 示例：
```yaml
indicator_params:
  ema:
    window: 20
```

### WMA
- 定义：线性加权均值，权重 1..window
- 输入：`close`
- 参数：`window`
- 输出：`WMA.value`
- 示例：
```yaml
indicator_params:
  wma:
    window: 10
```

### MACD
- 定义：`diff = EMA_fast - EMA_slow`，`dea = EMA(diff, signal)`，`hist = diff - dea`
- 输入：`close`
- 参数：`fast/slow/signal`
- 输出：`MACD.diff`、`MACD.dea`、`MACD.hist`
- 示例：
```yaml
indicator_params:
  macd_fast: {window: 12}
  macd_slow: {window: 26}
  macd_signal: {window: 9}
```

### ADX
- 定义：基于 TR、+DM、-DM 的 Wilder 平滑与 `DX` 平均
- 输入：`high`、`low`、`close`
- 参数：`window`
- 输出：`ADX.value`
- 备注：需要足够样本（约 `2*window-1` 后才有值）
- 示例：
```yaml
indicator_params:
  adx:
    window: 14
```

## 波动/通道
### ATR
- 定义：`TR = max(high-low, abs(high-prev_close), abs(low-prev_close))`，`ATR` 为 Wilder 平滑
- 输入：`high`、`low`、`close`
- 参数：`window`
- 输出：`ATR.value`
- 示例：
```yaml
indicator_params:
  atr:
    window: 14
```

### Bollinger Bands
- 定义：`mid = SMA(window)`，`upper/lower = mid ± band_width*std(window)`
- 输入：`close`
- 参数：`window`、`band_width`
- 输出：`BOLL.mid`、`BOLL.upper`、`BOLL.lower`
- 示例：
```yaml
indicator_params:
  boll:
    window: 20
    band_width: 2.0
```

## 动量类
### RSI
- 定义：`RSI = 100 - 100/(1+RS)`，`RS` 来自 Wilder 平滑涨跌幅
- 输入：`close`
- 参数：`window`
- 输出：`RSI.value`
- 示例：
```yaml
indicator_params:
  rsi:
    window: 14
```

### Stochastic (K/D)
- 定义：`RSV = (close - low_n)/(high_n - low_n) * 100`，`K/D` 为平滑序列
- 输入：`high`、`low`、`close`
- 参数：`window`、`k`、`d`
- 输出：`STOCH.K`、`STOCH.D`
- 示例：
```yaml
indicator_params:
  stoch:
    window: 14
    k: 3
    d: 3
```

### KDJ
- 定义：在 K/D 基础上 `J = 3K - 2D`
- 输入：`high`、`low`、`close`
- 参数：`n`、`k`、`d`
- 输出：`KDJ.K`、`KDJ.D`、`KDJ.J`
- 示例：
```yaml
indicator_params:
  kdj:
    n: 9
    k: 3
    d: 3
```

### CCI
- 定义：`TP = (high+low+close)/3`，`CCI = (TP - MA(TP)) / (0.015 * MAD(TP))`
- 输入：`high`、`low`、`close`
- 参数：`window`、`constant`
- 输出：`CCI.value`
- 示例：
```yaml
indicator_params:
  cci:
    window: 84
    constant: 0.015
```

### ROC
- 定义：`ROC = (close/close_{t-window} - 1) * 100`
- 输入：`close`
- 参数：`window`
- 输出：`ROC.value`
- 示例：
```yaml
indicator_params:
  roc:
    window: 10
```

## 量价类
### OBV
- 定义：上涨日加量、下跌日减量、平盘不变
- 输入：`close`、`volume`
- 参数：`enabled`
- 输出：`OBV.value`
- 示例：
```yaml
indicator_params:
  obv:
    enabled: true
```

### MFI
- 定义：`TP = (high+low+close)/3`，`MoneyFlow = TP*volume`，计算正/负流后得 MFI
- 输入：`high`、`low`、`close`、`volume`
- 参数：`window`
- 输出：`MFI.value`
- 示例：
```yaml
indicator_params:
  mfi:
    window: 14
```

### VWAP（日频）
- 定义：日频采用 `VWAP = amount / volume`（非日内累积）
- 输入：`amount`、`volume`
- 参数：`enabled`
- 输出：`VWAP.value`
- 示例：
```yaml
indicator_params:
  vwap:
    enabled: true
```

### RVOL
- 定义：`RVOL_t = volume_t / mean(volume_{t-window..t-1})`
- 输入：`volume`
- 参数：`window`
- 输出：`RVOL{window}`
- 示例：
```yaml
indicator_params:
  rvol:
    window: 20
```

## 指标样例策略
### 示例 1：SMA + CCI 趋势过滤
```yaml
indicator_params:
  sma: {window: 20}
  cci: {window: 84, constant: 0.015}
strategy:
  name: "sma_cross"
  params:
    fast_window: 1
    slow_window: 20
  dsl_rules:
    entry: "(PRICE.close > SMA) & (CCI.value > 100)"
    exit: "(PRICE.close < SMA) | (CCI.value < 0)"
```

### 示例 2：MACD + RSI 动量共振
```yaml
indicator_params:
  macd_fast: {window: 12}
  macd_slow: {window: 26}
  macd_signal: {window: 9}
  rsi: {window: 14}
strategy:
  name: "sma_cross"
  params:
    fast_window: 1
    slow_window: 20
  dsl_rules:
    entry: "(MACD.diff > 0) & (RSI.value > 55)"
    exit: "(MACD.diff < 0) | (RSI.value < 45)"
```

### 示例 3：BOLL 突破 + ATR 波动过滤
```yaml
indicator_params:
  boll: {window: 20, band_width: 2.0}
  atr: {window: 14}
strategy:
  name: "sma_cross"
  params:
    fast_window: 1
    slow_window: 20
  dsl_rules:
    entry: "(PRICE.close > BOLL.upper) & (ATR.value > 0)"
    exit: "(PRICE.close < BOLL.mid)"
```

### 示例 4：放量 + VWAP 上穿 + OBV 过滤
```yaml
indicator_params:
  rvol: {window: 20}
  vwap: {enabled: true}
  obv: {enabled: true}
strategy:
  name: "sma_cross"
  params:
    fast_window: 1
    slow_window: 20
  dsl_rules:
    entry: "(RVOL20 > 1.5) & (PRICE.close > VWAP.value) & (OBV.value > OBV.value.lag1)"
    exit: "(PRICE.close < VWAP.value) | (RVOL20 < 1.0)"
```

## 对照验证表
说明：表中 t=0 表示第一个样本点，所有数值为 CPU 参考结果，GPU 应与 CPU 保持同数量级一致。

| Indicator | Sample Input | Params | Expected Check |
| --- | --- | --- | --- |
| SMA | close=[1,2,3,4] | window=2 | t=1..3 SMA=[1.5,2.5,3.5] |
| EMA | close=[1,2,3] | window=2 | t=0=1.0，t=1≈1.6667，t=2≈2.5556 |
| WMA | close=[1,2,3,4,5] | window=3 | t=2..4 WMA=[2.3333,3.3333,4.3333] |
| MACD | close=[1,1,1,1] | fast=2, slow=3, signal=2 | diff/dea/hist 全部为 0 |
| ADX | high=[2,3,4,5], low=[1,2,3,4], close=[1.5,2.5,3.5,4.5] | window=2 | t=3 ADX=100 |
| ATR | high=[2,3], low=[1,2], close=[1.5,2.5] | window=1 | ATR=[1.0,1.5] |
| Bollinger | close=[1,1,1] | window=3, band_width=2.0 | t=2 mid=1, upper=1, lower=1 |
| RSI | close=[1,2,3] | window=2 | t=1,2 RSI=100 |
| STOCH | high=low=close=[1,1,1,1] | window=3,k=3,d=3 | t=2 K=33.333,D=44.444；t=3 K=22.222,D=37.037 |
| KDJ | high=low=close=[1,1,1,1] | n=3,k=3,d=3 | t=2 K=33.333,D=44.444,J=11.111；t=3 K=22.222,D=37.037,J=-7.407 |
| CCI | high=low=close=[1,1,1] | window=3 | t=2 输出 NaN（MAD=0） |
| ROC | close=[100,110,121] | window=1 | t=1,2 ROC=10 |
| OBV | close=[1,2,1,1], volume=[10,10,10,10] | enabled=true | OBV=[0,10,0,0] |
| MFI | high=low=close=[1,2,1], volume=[10,10,10] | window=2 | t=2 MFI≈66.6667 |
| VWAP | volume=[10,0,20], amount=[100,50,400] | enabled=true | VWAP=[10, NaN, 20] |
| RVOL | volume=[10,10,20] | window=2 | t=2 RVOL=2 |
