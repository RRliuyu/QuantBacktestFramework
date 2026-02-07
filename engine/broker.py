# 整体运行逻辑: 根据策略信号生成逐笔成交，支持多种成交价模型、费用、T+1 与涨跌停顺延机制
import logging  # 本行作用: 引入 logging 以记录成交日志
import math  # 本行作用: 引入 math 进行最小交易单位处理
from dataclasses import dataclass  # 本行作用: 引入 dataclass 方便定义配置数据结构
from typing import Dict, List, Optional, Tuple  # 本行作用: 引入类型提示增强可读性

import numpy as np  # 本行作用: 引入 numpy 进行数值运算
import pandas as pd  # 本行作用: 引入 pandas 处理时间序列行情

LOGGER = logging.getLogger("engine.broker")  # 本行作用: 初始化券商引擎日志记录器


@dataclass
class PriceModelConfig:
    """函数作用+运行流程: 定义成交价模型与费用参数"""

    price_model: str  # 本行作用: 指定成交价模型 open/mid/vwap
    slippage_bps: float  # 本行作用: 记录滑点（基点）
    fee_bps: float  # 本行作用: 记录佣金费率（基点）
    min_commission: float  # 本行作用: 记录单笔最低佣金
    stamp_duty_bps: float  # 本行作用: 记录卖出印花税率（基点）


@dataclass
class LimitRuleConfig:
    """函数作用+运行流程: 定义涨跌停顺延相关参数"""

    rule: str  # 本行作用: 指定涨跌停幅度获取方式
    check_mode: str  # 本行作用: 指定涨跌停检测时点 open/intraday/close
    carry_forward_days: int  # 本行作用: 设置顺延天数上限


@dataclass
class BrokerConfig:
    """函数作用+运行流程: 汇总券商执行相关参数"""

    capital_per_stock: float  # 本行作用: 每支股票独立资金规模
    price: PriceModelConfig  # 本行作用: 成交价与费用配置
    limit: LimitRuleConfig  # 本行作用: 涨跌停顺延配置
    t_plus_one: bool  # 本行作用: 是否启用 T+1 限制
    lot_size: int = 100  # 本行作用: 单笔成交的最小股数
    order_lag_days: int = 0  # 本行作用: 下单执行延迟（等于 1 表示次日执行）


@dataclass
class TradeOrder:
    """函数作用+运行流程: 描述策略发出的下单指令"""

    trade_date: pd.Timestamp  # 本行作用: 记录下单日期
    ts_code: str  # 本行作用: 记录标的代码
    side: str  # 本行作用: 标记买入或卖出
    target_ratio: float  # 本行作用: 指定目标仓位比例
    reason: str = ""  # 本行作用: 记录下单原因


@dataclass
class TradeEvent:
    """函数作用+运行流程: 记录最终成交事件"""

    trade_date: pd.Timestamp  # 本行作用: 成交日期
    ts_code: str  # 本行作用: 标的代码
    side: str  # 本行作用: 买卖方向
    quantity: float  # 本行作用: 成交数量
    price: float  # 本行作用: 成交价格
    notional: float  # 本行作用: 成交金额
    fee: float  # 本行作用: 佣金费用
    stamp_duty: float  # 本行作用: 印花税
    slippage: float  # 本行作用: 滑点金额
    defer_note: str  # 本行作用: 顺延说明
    signal_reason: str = ""  # 本行作用: 下单原因说明


class BrokerEngine:
    """函数作用+运行流程: 根据订单与行情逐日撮合，输出逐笔成交事件并处理各类约束"""

    def __init__(self, config: BrokerConfig, market_data: Dict[str, pd.DataFrame]):
        self.config = config  # 本行作用: 保存券商配置
        self.market_data: Dict[str, pd.DataFrame] = {}  # 本行作用: 保存预处理后的行情
        self.market_index_cache: Dict[str, np.ndarray] = {}  # 本行作用: 缓存每支股票的日期索引
        for ts_code, frame in market_data.items():
            prepared = self._prepare_market_frame(frame)
            if prepared.empty:
                LOGGER.warning("行情缺失: %s", ts_code)
                continue
            self.market_data[ts_code] = prepared
            self.market_index_cache[ts_code] = prepared.index.view("int64")
        self.t1_records: Dict[str, pd.Timestamp] = {}  # 本行作用: 记录 T+1 的最近买入日期
        self.defer_queue: List[Tuple[TradeOrder, int]] = []  # 本行作用: 队列存储因涨跌停顺延的订单
        self.account_state: Dict[str, Dict[str, float]] = {}  # 本行作用: 跟踪每个标的的现金与持股

    def process_orders(self, orders: List[TradeOrder]) -> pd.DataFrame:
        """函数作用+运行流程: 顺序处理订单与顺延队列，输出成交结果表"""
        sorted_orders = sorted(orders, key=lambda o: (o.trade_date, o.ts_code))  # 本行作用: 按时间与代码排序
        events: List[TradeEvent] = []  # 本行作用: 存放成交事件
        for order in sorted_orders:  # 本行作用: 遍历订单
            self._process_single_order(order, events, defer_round=0)  # 本行作用: 逐笔处理订单
        result = pd.DataFrame([event.__dict__ for event in events])  # 本行作用: 将事件列表转换为 DataFrame
        if not result.empty:  # 本行作用: 判断是否存在成交数据
            result.sort_values(["trade_date", "ts_code"], inplace=True)  # 本行作用: 按时间与代码排序输出
        return result  # 本行作用: 返回成交结果

    def _process_single_order(self, order: TradeOrder, events: List[TradeEvent], defer_round: int) -> None:
        """函数作用+运行流程: 在当前交易日撮合订单，必要时顺延"""
        md = self.market_data.get(order.ts_code)  # 本行作用: 取出标的行情
        if md is None:
            LOGGER.warning("行情缺失: %s %s", order.ts_code, order.trade_date)
            return
        order_ts = self._normalize_timestamp(order.trade_date)
        row_pos = self._locate_index(order.ts_code, order_ts)
        if row_pos is None:
            LOGGER.warning("行情缺失: %s %s", order.ts_code, order.trade_date)
            return
        row = md.iloc[row_pos]
        price, slippage = self._determine_price(row, order.side)  # 本行作用: 计算成交价与滑点
        if not (math.isfinite(price) and price > 0):
            LOGGER.warning("无效成交价，跳过: %s %s price=%s", order.ts_code, order.trade_date, price)
            return
        if not self._pass_limit_check(row, price):  # 本行作用: 检查涨跌停限制
            self._schedule_defer(order, defer_round, reason="limit_reject", events=events)  # 本行作用: 记录顺延并入队
            return  # 本行作用: 当日无法成交
        if self.config.t_plus_one and not self._pass_t_plus_one(order):  # 本行作用: 检查 T+1 限制
            self._schedule_defer(order, defer_round, reason="t_plus_one", events=events)  # 本行作用: 顺延至下一交易日
            return  # 本行作用: 当日无法成交
        state = self.account_state.setdefault(
            order.ts_code,
            {"cash": float(self.config.capital_per_stock), "shares": 0.0},
        )
        side_lower = order.side.lower()
        if side_lower == "buy":
            available_cash = max(state["cash"], 0.0)
            desired_cash = available_cash * max(min(order.target_ratio, 1.0), 0.0)
            quantity = desired_cash / price if price > 0 else 0.0
        else:
            available_shares = max(state["shares"], 0.0)
            desired_shares = available_shares * max(min(order.target_ratio, 1.0), 0.0)
            quantity = desired_shares
        quantity = max(0.0, quantity)  # 本行作用: 避免负数
        volume_field = "volume" if "volume" in row.index else ("vol" if "vol" in row.index else None)
        if volume_field:  # 本行作用: 若有成交量信息则用于模拟部分成交
            volume_value = float(row[volume_field])
            if not math.isfinite(volume_value):
                volume_value = 0.0
            max_quantity = max(volume_value, 0.0)  # 本行作用: 取当日成交量作为上限
            quantity = min(quantity, max_quantity)  # 本行作用: 限制成交数量
        quantity = self._apply_lot_size(quantity)
        if side_lower == "buy":
            max_qty_by_cash = self._apply_lot_size(state["cash"] / price if price > 0 else 0.0)
            quantity = min(quantity, max_qty_by_cash)
        else:
            quantity = min(quantity, state["shares"])
        if quantity <= 0:
            LOGGER.info(
                "因不足最小交易单位放弃成交: 标的=%s 日期=%s lot=%s",
                order.ts_code,
                order.trade_date,
                self.config.lot_size,
            )
            return
        notional = quantity * price  # 本行作用: 计算成交金额
        fee = max(self.config.price.min_commission, notional * self.config.price.fee_bps / 1e4)  # 本行作用: 计算佣金并应用最低限制
        stamp = notional * self.config.price.stamp_duty_bps / 1e4 if side_lower == "sell" else 0.0  # 本行作用: 卖出收取印花税
        if side_lower == "buy":
            total_cost = notional + fee + stamp
            if total_cost > state["cash"] and quantity > 0:
                max_affordable = self._apply_lot_size((state["cash"] - fee) / price if price > 0 else 0.0)
                quantity = min(quantity, max_affordable)
                notional = quantity * price
                fee = max(self.config.price.min_commission, notional * self.config.price.fee_bps / 1e4)
                stamp = 0.0
                total_cost = notional + fee + stamp
                if quantity <= 0 or total_cost > state["cash"]:
                    LOGGER.info("现金不足，放弃成交: %s %s", order.ts_code, order.trade_date)
                    return
        defer_note = f"success_defer_round_{defer_round}" if defer_round > 0 else "filled"  # 本行作用: 生成顺延说明
        event = TradeEvent(  # 本行作用: 构造成交事件
            trade_date=order.trade_date,  # 本行作用: 记录成交日期
            ts_code=order.ts_code,  # 本行作用: 记录代码
            side=order.side,  # 本行作用: 记录方向
            quantity=quantity,  # 本行作用: 记录数量
            price=price,  # 本行作用: 记录价格
            notional=notional,  # 本行作用: 记录金额
            fee=fee,  # 本行作用: 记录佣金
            stamp_duty=stamp,  # 本行作用: 记录印花税
            slippage=slippage,  # 本行作用: 记录滑点金额
            defer_note=defer_note,  # 本行作用: 记录顺延说明
            signal_reason=getattr(order, "reason", ""),  # 本行作用: 记录下单原因
        )
        events.append(event)  # 本行作用: 将事件加入列表
        if side_lower == "buy":
            state["cash"] = max(state["cash"] - (notional + fee + stamp), 0.0)
            state["shares"] += quantity
        else:
            state["shares"] = max(state["shares"] - quantity, 0.0)
            state["cash"] += max(notional - fee - stamp, 0.0)
        LOGGER.info(
            "成交成功: 日期=%s 标的=%s 方向=%s 数量=%.2f 价格=%.4f 顺延=%s",
            order.trade_date,
            order.ts_code,
            order.side,
            quantity,
            price,
            defer_note,
        )  # 本行作用: 打印成交日志
        if order.side.lower() == "buy":  # 本行作用: 更新 T+1 记录
            self.t1_records[order.ts_code] = order.trade_date  # 本行作用: 记录最新买入日

    def _apply_lot_size(self, quantity: float) -> float:
        """函数作用+运行流程: 将成交数量量化为最小交易单位的整数倍"""
        lot = max(int(self.config.lot_size or 1), 1)
        if not math.isfinite(quantity) or quantity <= 0:
            return 0.0
        quantized = math.floor(quantity / lot) * lot
        return float(max(0.0, quantized))

    def _determine_price(self, row: pd.Series, side: str) -> Tuple[float, float]:
        """函数作用+运行流程: 根据成交模型与滑点规则计算成交价"""
        model = self.config.price.price_model  # 本行作用: 读取成交模型
        if model == "open":  # 本行作用: 选择开盘价
            raw_price = row["open"]  # 本行作用: 使用开盘价
        elif model == "mid":  # 本行作用: 选择中间价
            raw_price = (row["high"] + row["low"]) / 2  # 本行作用: 取高低均值
        elif model == "vwap" and "vwap" in row:  # 本行作用: 选择成交均价
            raw_price = row["vwap"]  # 本行作用: 使用 vwap
        else:
            raw_price = row["close"]  # 本行作用: 默认使用收盘价
        slippage_rate = self.config.price.slippage_bps / 1e4  # 本行作用: 将滑点转换为比例
        direction = 1 if side.lower() == "buy" else -1  # 本行作用: 买为正卖为负
        adjusted_price = raw_price * (1 + direction * slippage_rate)  # 本行作用: 应用滑点
        slippage_amount = abs(adjusted_price - raw_price)  # 本行作用: 计算滑点金额
        return adjusted_price, slippage_amount  # 本行作用: 返回价格与滑点

    def _pass_limit_check(self, row: pd.Series, price: float) -> bool:
        """函数作用+运行流程: 检查当前价格是否突破涨跌停限制"""
        limit_up, limit_down = self._determine_limits(row)  # 本行作用: 获取涨跌停价格
        check_mode = self.config.limit.check_mode  # 本行作用: 读取检测模式
        if check_mode == "open":
            compare_price = row["open"]
        elif check_mode == "close":
            compare_price = row["close"]
        else:
            compare_price = price
        if compare_price >= limit_up or compare_price <= limit_down:
            LOGGER.info("触发涨跌停限制: 标的=%s 日期=%s", row.get("ts_code", "unknown"), row["trade_date"])
            return False
        return True

    def _determine_limits(self, row: pd.Series) -> Tuple[float, float]:
        """函数作用+运行流程: 根据配置推导涨跌停价格"""
        rule = self.config.limit.rule  # 本行作用: 读取规则
        prev_close = row.get("pre_close", row["close"])  # 本行作用: 获得昨收
        if isinstance(rule, str) and rule == "auto":  # 本行作用: 自动推断
            limit_pct = self._infer_auto_limit(row)  # 本行作用: 推断涨跌停幅度
        else:
            limit_pct = float(rule) / 100 if isinstance(rule, (int, float)) else 0.1  # 本行作用: 使用显式百分比
        limit_up = prev_close * (1 + limit_pct)  # 本行作用: 计算涨停价
        limit_down = prev_close * (1 - limit_pct)  # 本行作用: 计算跌停价
        return limit_up, limit_down  # 本行作用: 返回涨跌停价格

    def _infer_auto_limit(self, row: pd.Series) -> float:
        """函数作用+运行流程: 基于板块特征自动推断涨跌停幅度"""
        name = row.get("name", "")  # 本行作用: 获取股票名称
        if "ST" in name.upper():  # 本行作用: ST 股票限幅 5%
            return 0.05  # 本行作用: 返回 5%
        board = row.get("market", "")  # 本行作用: 获取板块信息
        if "创业板" in board or "科创" in board:  # 本行作用: 创业板或科创板 20%
            return 0.2  # 本行作用: 返回 20%
        return 0.1  # 本行作用: 默认 10%

    def _schedule_defer(self, order: TradeOrder, defer_round: int, reason: str, events: List[TradeEvent]) -> None:
        """函数作用+运行流程: 将无法成交的订单顺延并记录日志"""
        max_rounds = max(int(self.config.limit.carry_forward_days or 0), 0)
        if defer_round >= max_rounds:
            LOGGER.warning("顺延失败: 超出最大顺延天数 标的=%s 日期=%s 原因=%s", order.ts_code, order.trade_date, reason)
            return
        next_round = defer_round + 1
        self._record_defer_event(order, order.trade_date, reason, next_round, events)
        if reason == "limit_reject":
            self._fast_forward_limit(order, next_round, max_rounds, events)
            return
        next_date = self._next_trade_date(order.ts_code, order.trade_date)
        if next_date is None:
            LOGGER.warning("顺延失败: 无后续交易日 标的=%s 日期=%s", order.ts_code, order.trade_date)
            return
        deferred_order = TradeOrder(
            trade_date=next_date,
            ts_code=order.ts_code,
            side=order.side,
            target_ratio=order.target_ratio,
            reason=getattr(order, "reason", ""),
        )
        self._process_single_order(deferred_order, events, next_round)

    def _fast_forward_limit(self, order: TradeOrder, current_round: int, max_rounds: int, events: List[TradeEvent]) -> None:
        """当触发涨跌停顺延时，快速跳过连续受限的交易日以减少重复计算"""
        ts_code = order.ts_code
        side = order.side
        target_ratio = order.target_ratio
        current_date = order.trade_date
        while current_round <= max_rounds:
            next_date = self._next_trade_date(ts_code, current_date)
            if next_date is None:
                LOGGER.warning("顺延失败: 无后续交易日 标的=%s 日期=%s", ts_code, current_date)
                return
            row = self._get_market_row(ts_code, next_date)
            if row is None:
                LOGGER.warning("顺延失败: 行情缺失 标的=%s 日期=%s", ts_code, next_date)
                return
            price, _ = self._determine_price(row, side)
            if self._pass_limit_check(row, price):
                deferred_order = TradeOrder(
                    trade_date=next_date,
                    ts_code=ts_code,
                    side=side,
                    target_ratio=target_ratio,
                    reason=getattr(order, "reason", ""),
                )
                self._process_single_order(deferred_order, events, current_round)
                return
            current_round += 1
            if current_round > max_rounds:
                LOGGER.warning("顺延失败: 超出最大顺延天数 标的=%s 日期=%s 原因=limit_reject", ts_code, next_date)
                return
            self._record_defer_event(order, next_date, "limit_reject", current_round, events)
            current_date = next_date

    def _record_defer_event(
        self,
        order: TradeOrder,
        trade_date: pd.Timestamp,
        reason: str,
        round_index: int,
        events: List[TradeEvent],
    ) -> None:
        """辅助函数: 统一记录顺延事件并写入日志"""
        defer_note = f"{reason}_round_{round_index}"
        events.append(
            TradeEvent(
                trade_date=trade_date,
                ts_code=order.ts_code,
                side=order.side,
                quantity=0.0,
                price=0.0,
                notional=0.0,
                fee=0.0,
                stamp_duty=0.0,
                slippage=0.0,
                defer_note=defer_note,
                signal_reason=getattr(order, "reason", ""),
            )
        )
        LOGGER.info(
            "订单顺延: 标的=%s 日期=%s 原因=%s 轮次=%s",
            order.ts_code,
            trade_date,
            reason,
            round_index,
        )

    def _pass_t_plus_one(self, order: TradeOrder) -> bool:
        """函数作用+运行流程: 检查 T+1 限制是否允许卖出"""
        if order.side.lower() != "sell":  # 本行作用: 买入不受限制
            return True  # 本行作用: 直接允许
        last_buy = self.t1_records.get(order.ts_code)  # 本行作用: 获取最近买入日
        if last_buy is None:  # 本行作用: 若没有记录
            return True  # 本行作用: 可卖出
        return order.trade_date > last_buy  # 本行作用: 必须在买入次日及以后才能卖出

    def _next_trade_date(self, ts_code: str, current_date: pd.Timestamp) -> Optional[pd.Timestamp]:
        """函数作用+运行流程: 在行情中寻找下一交易日"""
        dates = self.market_index_cache.get(ts_code)
        if dates is None or len(dates) == 0:
            return None
        normalized = self._normalize_timestamp(current_date)
        target = normalized.value
        idx = np.searchsorted(dates, target)
        if idx >= len(dates) or dates[idx] != target or idx + 1 >= len(dates):
            return None
        return pd.Timestamp(dates[idx + 1], tz="UTC")

    @staticmethod
    def _normalize_timestamp(value: pd.Timestamp) -> pd.Timestamp:
        """统一转换为 UTC，保证比较一致"""
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    def _locate_index(self, ts_code: str, trade_date: pd.Timestamp) -> Optional[int]:
        """利用缓存索引快速定位交易数据行"""
        dates = self.market_index_cache.get(ts_code)
        if dates is None:
            return None
        target = trade_date.value
        idx = np.searchsorted(dates, target)
        if idx >= len(dates) or dates[idx] != target:
            return None
        return int(idx)

    def _get_market_row(self, ts_code: str, trade_date: pd.Timestamp) -> Optional[pd.Series]:
        """根据交易日快速获取行情行"""
        normalized = self._normalize_timestamp(trade_date)
        idx = self._locate_index(ts_code, normalized)
        if idx is None:
            return None
        frame = self.market_data.get(ts_code)
        if frame is None or idx >= len(frame):
            return None
        return frame.iloc[idx]

    def _prepare_market_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """对行情表进行排序、去重并设置 trade_date 索引"""
        work = frame.copy()
        if "trade_date" in work.columns:
            work["trade_date"] = pd.to_datetime(work["trade_date"], utc=True, errors="coerce")
            work = work.dropna(subset=["trade_date"])
            work.sort_values("trade_date", inplace=True)
            work.set_index("trade_date", inplace=True, drop=False)
        else:
            work.index = pd.to_datetime(work.index, utc=True, errors="coerce")
            work.dropna(axis=0, how="any", inplace=True)
            work["trade_date"] = work.index
        if work.index.tz is None:
            work.index = work.index.tz_localize("UTC")
        work.sort_index(inplace=True)
        return work
