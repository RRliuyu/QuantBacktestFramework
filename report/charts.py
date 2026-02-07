import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from pyecharts import options as opts
from pyecharts.charts import Grid, Kline, Line, Scatter
from pyecharts.commons.utils import JsCode
from pyecharts.globals import ThemeType

_DATAZOOM_SCRIPT_MARKER = "<!-- sync-datazoom -->"
_LINKED_ZOOM_SCRIPT = """
<script>
(function () {
    if (typeof window === 'undefined' || typeof echarts === 'undefined') {
        return;
    }
    var chartKeys = Object.keys(window).filter(function (key) {
        return (
            key.indexOf('chart_') === 0 &&
            window[key] &&
            typeof window[key].getDom === 'function' &&
            typeof window[key].getOption === 'function' &&
            typeof window[key].setOption === 'function'
        );
    });
    if (!chartKeys.length) {
        return;
    }
    var charts = chartKeys
        .map(function (key) {
            return window[key];
        })
        .filter(Boolean);
    charts.sort(function (a, b) {
        var domA = a.getDom && a.getDom();
        var domB = b.getDom && b.getDom();
        if (!domA || !domB) {
            return 0;
        }
        return domA.getBoundingClientRect().top - domB.getBoundingClientRect().top;
    });
    var primary = charts[0];
    var collectAxisIndex = function (chart) {
        if (!chart || typeof chart.getOption !== 'function') {
            return [];
        }
        var option = chart.getOption() || {};
        var xAxis = option.xAxis;
        if (typeof xAxis === 'undefined') {
            return [];
        }
        if (!Array.isArray(xAxis)) {
            xAxis = [xAxis];
        }
        var result = [];
        for (var i = 0; i < xAxis.length; i += 1) {
            result.push(i);
        }
        return result;
    };
    var applyZoom = function (chart, showSlider) {
        var axisIndex = collectAxisIndex(chart);
        if (!axisIndex.length) {
            return;
        }
        var dataZooms = [
            {
                type: 'inside',
                xAxisIndex: axisIndex,
                zoomOnMouseWheel: false,
                moveOnMouseWheel: true,
                moveOnMouseMove: true
            }
        ];
        if (showSlider) {
            dataZooms.push({
                type: 'slider',
                xAxisIndex: axisIndex,
                show: true,
                realtime: true,
                left: '5%',
                right: '5%',
                bottom: 6,
                filterMode: 'filter',
                brushSelect: false
            });
        }
        chart.setOption({ dataZoom: dataZooms });
    };
    var groupId = 'global_datazoom_sync';
    charts.forEach(function (chart) {
        applyZoom(chart, chart === primary);
        chart.group = groupId;
    });
    if (charts.length > 1) {
        echarts.connect(groupId);
    }
})();
</script>
""".strip()

def generate_stock_report(
    run_id: str,
    ts_code: str,
    data: pd.DataFrame,
    indicators: Dict[str, pd.Series],
    indicator_keys: List[str],
    equity_table: pd.DataFrame,
    trades: pd.DataFrame,
    output_dir: str,
    chart_cfg: Dict[str, Any],
) -> None:
    data = data.copy()
    if "trade_date" in data.columns and not pd.api.types.is_datetime64_any_dtype(data["trade_date"]):
        data["trade_date"] = pd.to_datetime(data["trade_date"])
    theme = chart_cfg.get("theme", "light")
    width = chart_cfg.get("subplot_width", "1200px")
    height = chart_cfg.get("subplot_height", "320px")
    grid_rows = int(chart_cfg.get("grid_rows", 3))
    target_index = pd.Index(data["trade_date"])
    normalized_index = target_index
    if isinstance(normalized_index, pd.DatetimeIndex) and normalized_index.tz is not None:
        normalized_index = normalized_index.tz_convert(None)
    normalized_dates = list(normalized_index)

    price_frame = data[["open", "close", "low", "high"]].apply(pd.to_numeric, errors="coerce")
    candle_values = price_frame.values.tolist()
    close_values = price_frame["close"].tolist()

    equity_column = equity_table.get("equity", pd.Series(0.0, index=target_index, dtype=float))
    equity_series = pd.to_numeric(equity_column, errors="coerce")
    equity_aligned = equity_series.reindex(target_index)
    if len(equity_aligned) > 0:
        equity_aligned = equity_aligned.ffill().bfill()
        if equity_aligned.isna().all():
            equity_aligned = pd.Series([0.0] * len(target_index), index=target_index, dtype=float)
    equity_values = [None if pd.isna(val) else float(val) for val in equity_aligned] if len(equity_aligned) > 0 else []

    shares_series = pd.to_numeric(equity_table.get("shares", pd.Series(0.0, index=target_index)), errors="coerce")
    shares_series = shares_series.reindex(target_index).ffill().fillna(0.0)
    share_series = shares_series.tolist()
    cash_series_raw = pd.to_numeric(equity_table.get("cash", pd.Series(0.0, index=target_index)), errors="coerce")
    cash_series = cash_series_raw.reindex(target_index).ffill().fillna(0.0).clip(lower=0.0).tolist()

    cci_base_series = None
    for key, series in indicators.items():
        if isinstance(series, pd.Series) and key.lower().startswith("cci"):
            cci_base_series = series
            break
    if cci_base_series is not None:
        cci_aligned = cci_base_series.reindex(target_index)
        cci_values_for_tooltip = [None if pd.isna(val) else float(val) for val in cci_aligned]
    else:
        cci_values_for_tooltip = [None] * len(target_index)

    price_values: List[Dict[str, Any]] = []
    for idx, values in enumerate(candle_values):
        normalized_values = [float(val) if pd.notna(val) else None for val in values]
        entry: Dict[str, Any] = {
            "value": normalized_values,
        }
        if normalized_values:
            entry["tooltip_open"] = normalized_values[0]
        if len(normalized_values) > 1:
            entry["tooltip_close"] = normalized_values[1]
        if len(normalized_values) > 2:
            entry["tooltip_low"] = normalized_values[2]
        if len(normalized_values) > 3:
            entry["tooltip_high"] = normalized_values[3]
        cci_val = cci_values_for_tooltip[idx] if idx < len(cci_values_for_tooltip) else None
        if cci_val is not None:
            entry["tooltip_cci"] = cci_val
        if idx < len(cash_series) and pd.notna(cash_series[idx]):
            entry["cash"] = float(cash_series[idx])
        if idx < len(share_series) and pd.notna(share_series[idx]):
            entry["shares"] = float(share_series[idx])
        price_values.append(entry)

    kline = Kline(
        init_opts=opts.InitOpts(
            width=width,
            height=height,
            theme=ThemeType.LIGHT if theme == "light" else ThemeType.DARK,
        )
    )
    xaxis_labels = data["trade_date"].dt.strftime("%Y-%m-%d").tolist()
    kline.add_xaxis(xaxis_labels)
    kline.add_yaxis(
        "K线",
        price_values,
        itemstyle_opts=opts.ItemStyleOpts(color="#ec0000", color0="#00da3c"),
    )
    legend_entries = ["K线"]
    legend_selected = {"K线": True}

    rvol_indicator_name = None
    rvol_series = None
    rvol_cfg = chart_cfg.get("rvol_indicator_key")
    rvol_candidates: List[str] = []
    if isinstance(rvol_cfg, str):
        rvol_candidates.extend([item.strip() for item in rvol_cfg.split(",") if item.strip()])
    elif isinstance(rvol_cfg, (list, tuple, set)):
        rvol_candidates.extend([str(item).strip() for item in rvol_cfg if str(item).strip()])
    if not rvol_candidates:
        rvol_candidates = [key for key in indicators.keys() if key.lower().startswith("rvol")]
    for candidate in rvol_candidates:
        candidate_series = indicators.get(candidate)
        if isinstance(candidate_series, pd.Series):
            rvol_indicator_name = candidate
            rvol_series = candidate_series
            break

    indicator_line = Line()
    indicator_line.add_xaxis(xaxis_labels)
    plotted_indicators: List[str] = []
    for name in indicator_keys or []:
        if rvol_indicator_name and name == rvol_indicator_name:
            continue
        if name.lower().startswith("cci"):
            continue
        series = indicators.get(name)
        if series is None or not isinstance(series, pd.Series):
            continue
        aligned = series.reindex(target_index)
        values = [None if pd.isna(val) else float(val) for val in aligned]
        indicator_line.add_yaxis(
            name,
            values,
            is_smooth=True,
            label_opts=opts.LabelOpts(is_show=False),
            linestyle_opts=opts.LineStyleOpts(width=2),
        )
        plotted_indicators.append(name)
    if indicator_line.options.get("series"):
        kline = kline.overlap(indicator_line)
    for name in plotted_indicators:
        if name not in legend_entries:
            legend_entries.append(name)
            legend_selected.setdefault(name, True)

    lookup_index = normalized_index
    date_pos = {ts: idx for idx, ts in enumerate(lookup_index)}
    if not trades.empty:
        trades = trades.copy()
        trades["trade_date"] = pd.to_datetime(trades["trade_date"])
        buy_vals = [None] * len(target_index)
        sell_vals = [None] * len(target_index)
        for _, row in trades.iterrows():
            trade_dt = pd.to_datetime(row["trade_date"])
            if trade_dt.tzinfo is not None:
                trade_dt = trade_dt.tz_convert(None)
            if trade_dt not in date_pos:
                continue
            idx = date_pos[trade_dt]
            price_val = float(row["price"])
            side = str(row["side"]).lower()
            if side == "buy":
                buy_vals[idx] = price_val
            elif side == "sell":
                sell_vals[idx] = price_val
        if any(v is not None for v in buy_vals):
            buy_scatter = Scatter()
            buy_scatter.add_xaxis(xaxis_labels)
            buy_scatter.add_yaxis(
                "买入点",
                buy_vals,
                symbol="triangle",
                symbol_size=10,
                label_opts=opts.LabelOpts(is_show=False),
                itemstyle_opts=opts.ItemStyleOpts(color="#ff6b6b"),
            )
            kline = kline.overlap(buy_scatter)
            legend_entries.append("买入点")
            legend_selected.setdefault("买入点", True)
        if any(v is not None for v in sell_vals):
            sell_scatter = Scatter()
            sell_scatter.add_xaxis(xaxis_labels)
            sell_scatter.add_yaxis(
                "卖出点",
                sell_vals,
                symbol="diamond",
                symbol_size=10,
                label_opts=opts.LabelOpts(is_show=False),
                itemstyle_opts=opts.ItemStyleOpts(color="#3ba272"),
            )
            kline = kline.overlap(sell_scatter)
            legend_entries.append("卖出点")
            legend_selected.setdefault("卖出点", True)

    tooltip_formatter = JsCode(
        """
        function (params) {
            var items = Array.isArray(params) ? params : [params];
            if (items.length === 0) {
                return '';
            }
            var lines = [];
            var header = items[0].axisValueLabel || items[0].axisValue || '';
            if (header) {
                lines.push(header);
            }
            var cashValue = null;
            var shareValue = null;
            var cciValue = null;
            var resolveOhlc = function (item) {
                if (!item) {
                    return null;
                }
                if (item.data) {
                    if (
                        item.data.tooltip_open !== undefined &&
                        item.data.tooltip_close !== undefined &&
                        item.data.tooltip_low !== undefined &&
                        item.data.tooltip_high !== undefined
                    ) {
                        return {
                            open: item.data.tooltip_open,
                            close: item.data.tooltip_close,
                            low: item.data.tooltip_low,
                            high: item.data.tooltip_high
                        };
                    }
                }
                if (item.data && Array.isArray(item.data.value)) {
                    return item.data.value;
                }
                if (Array.isArray(item.value)) {
                    return item.value;
                }
                if (Array.isArray(item.data)) {
                    return item.data;
                }
                return null;
            };
            var formatNumber = function (val) {
                if (val === null || val === undefined || isNaN(val)) {
                    return '--';
                }
                return Number(val).toFixed(2);
            };
            items.forEach(function (item) {
                var marker = item.marker || '';
                var name = item.seriesName || '';
                if (item.seriesType === 'candlestick') {
                    var ohlcData = resolveOhlc(item);
                    var open = null;
                    var close = null;
                    var low = null;
                    var high = null;
                    if (Array.isArray(ohlcData)) {
                        open = ohlcData.length > 0 ? ohlcData[0] : null;
                        close = ohlcData.length > 1 ? ohlcData[1] : null;
                        low = ohlcData.length > 2 ? ohlcData[2] : null;
                        high = ohlcData.length > 3 ? ohlcData[3] : null;
                    } else if (ohlcData && typeof ohlcData === 'object') {
                        open = ohlcData.open;
                        close = ohlcData.close;
                        low = ohlcData.low;
                        high = ohlcData.high;
                    }
                    lines.push(
                        marker +
                            name +
                            ' 开:' + formatNumber(open) +
                            ' 收:' + formatNumber(close) +
                            ' 低:' + formatNumber(low) +
                            ' 高:' + formatNumber(high)
                    );
                } else if (item.value !== undefined && item.value !== null) {
                    var rawVal = item.value;
                    var candidate = rawVal;
                    if (Array.isArray(rawVal)) {
                        candidate = rawVal[rawVal.length - 1];
                    }
                    if (candidate === null || candidate === undefined || (typeof candidate === 'number' && !isFinite(candidate))) {
                        return;
                    }
                    var displayValue = candidate;
                    if (typeof displayValue === 'number' && isFinite(displayValue)) {
                        displayValue = displayValue.toFixed(2);
                    }
                    lines.push(marker + name + ': ' + displayValue);
                } else {
                    return;
                }
                if (cashValue === null && item.seriesType === 'candlestick' && item.data && item.data.cash !== undefined) {
                    cashValue = item.data.cash;
                }
                if (shareValue === null && item.seriesType === 'candlestick' && item.data && item.data.shares !== undefined) {
                    shareValue = item.data.shares;
                }
                if (cciValue === null && item.seriesType === 'candlestick' && item.data && item.data.tooltip_cci !== undefined) {
                    cciValue = item.data.tooltip_cci;
                }
            });
            if (cashValue !== null && cashValue !== undefined) {
                var cashText = (typeof cashValue === 'number' && isFinite(cashValue)) ? cashValue.toFixed(2) : cashValue;
                lines.push('剩余资金: ' + cashText);
            }
            if (shareValue !== null && shareValue !== undefined) {
                var shareText = (typeof shareValue === 'number' && isFinite(shareValue)) ? shareValue.toFixed(2) : shareValue;
                lines.push('持股数: ' + shareText);
            }
            if (cciValue !== null && cciValue !== undefined) {
                var cciText = (typeof cciValue === 'number' && isFinite(cciValue)) ? cciValue.toFixed(2) : cciValue;
                lines.push('CCI: ' + cciText);
            }
            return lines.join('<br/>');
        }
        """
    )

    kline.set_global_opts(
        title_opts=opts.TitleOpts(title=f"{ts_code} 回测报告", subtitle=f"run_id={run_id}", pos_top="1%"),
        legend_opts=opts.LegendOpts(pos_left="center", pos_top="6%", selected_map=legend_selected),
        tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="cross", formatter=tooltip_formatter),
        xaxis_opts=opts.AxisOpts(type_="category"),
        yaxis_opts=opts.AxisOpts(type_="value"),
    )

    equity_chart = None
    has_equity_overlay = any(val is not None for val in equity_values)
    if has_equity_overlay:
        equity_chart = Line()
        equity_chart.add_xaxis(xaxis_labels)
        equity_chart.add_yaxis(
            "权益曲线",
            equity_values,
            is_smooth=True,
            label_opts=opts.LabelOpts(is_show=False),
            linestyle_opts=opts.LineStyleOpts(width=2, color="#5470C6"),
        )
        equity_chart.set_global_opts(
            yaxis_opts=opts.AxisOpts(type_="value", name="权益"),
            legend_opts=opts.LegendOpts(pos_left="40%", pos_top="2%"),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
            xaxis_opts=opts.AxisOpts(type_="category"),
        )

    cci_chart = None
    if isinstance(cci_base_series, pd.Series):
        cci_chart = Line()
        cci_chart.add_xaxis(xaxis_labels)
        cci_series_aligned = cci_base_series.reindex(target_index)
        cci_values = [None if pd.isna(val) else float(val) for val in cci_series_aligned]
        cci_chart.add_yaxis(
            "CCI",
            cci_values,
            is_smooth=True,
            label_opts=opts.LabelOpts(is_show=False),
            linestyle_opts=opts.LineStyleOpts(width=2, color="#d14a61"),
        )
        cci_chart.set_global_opts(
            legend_opts=opts.LegendOpts(pos_left="70%", pos_top="2%"),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
            xaxis_opts=opts.AxisOpts(type_="category", axislabel_opts=opts.LabelOpts(is_show=False)),
            yaxis_opts=opts.AxisOpts(type_="value"),
        )

    rvol_chart = None
    if isinstance(rvol_series, pd.Series):
        rvol_chart = Line()
        rvol_chart.add_xaxis(xaxis_labels)
        rvol_aligned = rvol_series.reindex(target_index)
        rvol_values = [None if pd.isna(val) else float(val) for val in rvol_aligned]
        rvol_display_name = rvol_indicator_name or "RVOL"
        rvol_chart.add_yaxis(
            rvol_display_name,
            rvol_values,
            is_smooth=True,
            label_opts=opts.LabelOpts(is_show=False),
            linestyle_opts=opts.LineStyleOpts(width=2, color="#6f4ef2"),
        )
        rvol_chart.set_global_opts(
            legend_opts=opts.LegendOpts(pos_left="5%", pos_top="2%"),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
            xaxis_opts=opts.AxisOpts(type_="category", axislabel_opts=opts.LabelOpts(is_show=False)),
            yaxis_opts=opts.AxisOpts(type_="value", name=rvol_display_name),
        )

    volume_chart = Line()
    volume_chart.add_xaxis(xaxis_labels)
    vol_values = data["vol"].fillna(0).tolist() if "vol" in data.columns else [0] * len(xaxis_labels)
    volume_chart.add_yaxis(
        "成交量",
        vol_values,
        is_smooth=True,
        areastyle_opts=opts.AreaStyleOpts(opacity=0.2),
        label_opts=opts.LabelOpts(is_show=False),
        linestyle_opts=opts.LineStyleOpts(width=2, color="#91cc75"),
    )
    volume_chart.set_global_opts(
        yaxis_opts=opts.AxisOpts(type_="value", name="成交量"),
        legend_opts=opts.LegendOpts(pos_left="35%", pos_top="2%"),
        tooltip_opts=opts.TooltipOpts(trigger="axis"),
        xaxis_opts=opts.AxisOpts(type_="category"),
    )

    sections: list[tuple[object, float]] = [(kline, 35.0)]
    if rvol_chart is not None:
        sections.append((rvol_chart, 15.0))
    if equity_chart is not None:
        sections.append((equity_chart, 18.0))
    if cci_chart is not None:
        sections.append((cci_chart, 18.0))
    sections.append((volume_chart, 15.0))
    total_percent = sum(weight for _, weight in sections) or 1.0
    scaled_sections = [(chart, weight * 100.0 / total_percent) for chart, weight in sections]

    height_text = str(height)
    if isinstance(height, (int, float)):
        base_height_px = int(height)
    else:
        digits = "".join(ch for ch in height_text if ch.isdigit())
        base_height_px = int(digits) if digits else 320
    grid_pixel_height = base_height_px * len(sections)

    grid = Grid(init_opts=opts.InitOpts(width=width, height=f"{grid_pixel_height}px"))
    current_top = 0.0
    for chart, pct in scaled_sections:
        grid.add(
            chart,
            grid_opts=opts.GridOpts(
                pos_left="5%",
                pos_right="5%",
                pos_top=f"{current_top}%",
                height=f"{pct}%",
                is_contain_label=True,
            ),
        )
        current_top += pct

    report_path = Path(output_dir) / f"report_{ts_code}_{run_id}.html"
    grid.render(str(report_path))
    _inject_post_render_scripts(report_path)
    _inline_echarts_assets(report_path)


def _inject_post_render_scripts(report_path: Path) -> None:
    if not report_path.exists():
        return
    try:
        html = report_path.read_text(encoding="utf-8")
    except OSError:
        return
    original = html
    html = _ensure_marker(html, _DATAZOOM_SCRIPT_MARKER, _LINKED_ZOOM_SCRIPT)
    if html != original:
        try:
            report_path.write_text(html, encoding="utf-8")
        except OSError:
            pass


_CDN_SCRIPT_TAG = '<script type="text/javascript" src="https://assets.pyecharts.org/assets/v5/echarts.min.js"></script>'
_LOCAL_ECHARTS_MARKER = "<!-- local-echarts-inline -->"
_INLINE_BLOCK_PATTERN = re.compile(
    r"<!-- local-echarts-inline -->\s*<script type=\"text/javascript\">.*?</script>",
    re.S,
)
_LOCAL_SCRIPT_TAG = '<script type="text/javascript" src="echarts.min.js"></script>'


def _inline_echarts_assets(report_path: Path) -> None:
    """确保报告目录包含本地 echarts.min.js，并将引用改为相对路径"""
    assets_root = Path(__file__).parent / "assets"
    js_path = assets_root / "echarts.min.js"
    if not js_path.exists():
        return
    target_path = report_path.parent / js_path.name
    try:
        src_stat = js_path.stat()
        need_copy = True
        if target_path.exists():
            dst_stat = target_path.stat()
            need_copy = (dst_stat.st_size != src_stat.st_size) or (dst_stat.st_mtime < src_stat.st_mtime)
        if need_copy:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(js_path, target_path)
    except OSError:
        return
    try:
        html = report_path.read_text(encoding="utf-8")
    except OSError:
        return
    original = html
    html = _INLINE_BLOCK_PATTERN.sub("", html)
    html = html.replace(_LOCAL_ECHARTS_MARKER, "")
    if _CDN_SCRIPT_TAG in html:
        html = html.replace(_CDN_SCRIPT_TAG, _LOCAL_SCRIPT_TAG, 1)
    elif _LOCAL_SCRIPT_TAG not in html:
        html = html.replace("</head>", f"    {_LOCAL_SCRIPT_TAG}\n\n</head>", 1)
    if html != original:
        try:
            report_path.write_text(html, encoding="utf-8")
        except OSError:
            pass


def _ensure_marker(html: str, marker: str, script: str) -> str:
    if marker in html:
        return html
    injection = f"{marker}\n{script}\n"
    lower_html = html.lower()
    body_idx = lower_html.rfind("</body>")
    if body_idx == -1:
        return html + "\n" + injection
    return html[:body_idx] + "\n" + injection + html[body_idx:]
