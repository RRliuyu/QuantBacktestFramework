# 整体运行逻辑: 解析策略 DSL，支持逻辑组合、比较、滞后与持仓约束，并可选择在 GPU 上评估布尔向量
import logging  # 本行作用: 引入 logging 用于输出解析与评估日志
import re  # 本行作用: 引入正则表达式辅助解析
from dataclasses import dataclass  # 本行作用: 使用 dataclass 简化语法树节点
from typing import Any, Dict, List, Optional, Tuple  # 本行作用: 引入类型提示说明结构

import numpy as np  # 本行作用: 引入 numpy 处理 CPU 布尔向量
import pandas as pd  # 本行作用: 引入 pandas 对齐索引与时间序列

try:  # 本行作用: 尝试导入 CuPy 以加速布尔计算
    import cupy as cp  # 本行作用: 引入 CuPy
    try:  # 本行作用: 触发一次 CUDA 调用以验证设备可用
        _ = cp.cuda.runtime.getDeviceCount()
        GPU_AVAILABLE = True  # 本行作用: 标记 GPU 可用
        GPU_INIT_ERROR = ""  # 本行作用: 初始化 GPU 错误信息为空
    except Exception as exc:  # 本行作用: 捕获 CUDA 运行时不可用
        GPU_AVAILABLE = False  # 本行作用: 标记 GPU 不可用
        GPU_INIT_ERROR = str(exc)  # 本行作用: 记录失败原因
except Exception as exc:  # 本行作用: 捕获导入失败
    cp = None  # type: ignore  # 本行作用: 将 cp 设置为 None 以避免引用错误
    GPU_AVAILABLE = False  # 本行作用: 标记 GPU 不可用
    GPU_INIT_ERROR = str(exc)  # 本行作用: 记录失败原因

LOGGER = logging.getLogger("engine.rules")  # 本行作用: 创建模块级日志记录器


LAGGED_SYMBOL_PATTERN = re.compile(r"^(?P<base>[A-Za-z_][A-Za-z0-9_.:=@]*)\.lag(?P<period>\d+)$")

TOKEN_PATTERN = re.compile(
    r"""
    (?P<SPACE>\s+)|
    (?P<NUMBER>[+-]?\d+(\.\d+)?)|
    (?P<LAG>lag\(\s*\d+\s*\))|
    (?P<HOLD>hold_for\(\s*\d+\s*\))|
    (?P<COOLDOWN>cooldown\(\s*\d+\s*\))|
    (?P<ONLYFLAT>only_flat)|
    (?P<OP>[&|!()])|
    (?P<COMP><=|>=|==|!=|<|>)|
    (?P<SYMBOL>[A-Za-z_][A-Za-z0-9_.:=@]*)|
    (?P<COMMA>,)
""",
    re.VERBOSE,
)  # 本行作用: 定义 DSL 词法分析器使用的正则表达式


@dataclass
class Token:
    """函数作用+运行流程: 表示单个词法 token"""

    type: str  # 本行作用: token 类型
    value: str  # 本行作用: token 文本值


def tokenize(expression: str) -> List[Token]:
    """函数作用+运行流程: 将 DSL 表达式转换为 token 列表"""
    tokens: List[Token] = []  # 本行作用: 初始化 token 列表
    position = 0  # 本行作用: 跟踪解析进度
    while position < len(expression):  # 本行作用: 遍历整个表达式
        match = TOKEN_PATTERN.match(expression, position)  # 本行作用: 匹配当前位置 token
        if not match:  # 本行作用: 如果无法匹配则报错
            raise SyntaxError(f"无法解析表达式于位置 {position}: {expression[position:position+10]}")  # 本行作用: 抛出语法错误
        if match.lastgroup != "SPACE":  # 本行作用: 忽略空白
            tokens.append(Token(match.lastgroup, match.group()))  # 本行作用: 添加 token
        position = match.end()  # 本行作用: 移动到下一个匹配位置
    return tokens  # 本行作用: 返回 token 列表


class Parser:
    """函数作用+运行流程: 将 token 序列解析为语法树，并支持逻辑、比较以及函数式修饰符"""

    def __init__(self, tokens: List[Token]):
        self.tokens = tokens  # 本行作用: 存储 token 序列
        self.position = 0  # 本行作用: 初始化解析位置

    def peek(self) -> Optional[Token]:
        """函数作用+运行流程: 查看当前 token"""
        return self.tokens[self.position] if self.position < len(self.tokens) else None  # 本行作用: 返回当前 token 或 None

    def pop(self) -> Token:
        """函数作用+运行流程: 取出当前 token 并移动位置"""
        token = self.peek()  # 本行作用: 获取当前 token
        if token is None:  # 本行作用: 检查是否越界
            raise SyntaxError("意外结束的表达式")  # 本行作用: 抛出语法错误
        self.position += 1  # 本行作用: 向前移动
        return token  # 本行作用: 返回 token

    def parse(self):
        """函数作用+运行流程: 入口解析函数"""
        node = self.parse_or()  # 本行作用: 从最低优先级的 OR 开始解析
        if self.peek() is not None:  # 本行作用: 如果解析完仍有 token 表示语法错误
            raise SyntaxError("表达式未完全解析")  # 本行作用: 抛出语法错误
        return node  # 本行作用: 返回语法树

    def parse_or(self):
        """函数作用+运行流程: 解析 OR 表达式"""
        node = self.parse_and()  # 本行作用: 先解析 AND 部分
        while self.peek() and self.peek().value == "|":  # 本行作用: 检查 OR 运算符
            self.pop()  # 本行作用: 消费 OR
            right = self.parse_and()  # 本行作用: 解析右侧表达式
            node = ("OR", node, right)  # 本行作用: 构建 OR 节点
        return node  # 本行作用: 返回解析结果

    def parse_and(self):
        """函数作用+运行流程: 解析 AND 表达式"""
        node = self.parse_not()  # 本行作用: 解析 NOT 表达式
        while self.peek() and self.peek().value == "&":  # 本行作用: 检查 AND 运算符
            self.pop()  # 本行作用: 消费 AND
            right = self.parse_not()  # 本行作用: 解析右侧表达式
            node = ("AND", node, right)  # 本行作用: 构建 AND 节点
        return node  # 本行作用: 返回解析结果

    def parse_not(self):
        """函数作用+运行流程: 解析 NOT 表达式"""
        if self.peek() and self.peek().value == "!":  # 本行作用: 检查是否有 NOT 前缀
            self.pop()  # 本行作用: 消费 NOT
            operand = self.parse_not()  # 本行作用: 递归解析操作数
            return ("NOT", operand)  # 本行作用: 返回 NOT 节点
        return self.parse_comparison()  # 本行作用: 回退到比较解析

    def parse_comparison(self):
        """函数作用+运行流程: 解析比较运算"""
        left = self.parse_primary()  # 本行作用: 解析左侧表达式
        token = self.peek()  # 本行作用: 查看下一个 token
        if token and token.type == "COMP":  # 本行作用: 检查是否为比较符
            op = self.pop().value  # 本行作用: 取出比较符
            right = self.parse_primary()  # 本行作用: 解析右侧表达式
            return ("COMP", op, left, right)  # 本行作用: 返回比较节点
        return left  # 本行作用: 无比较符则返回原节点

    def parse_primary(self):
        """函数作用+运行流程: 解析基础表达式（括号、函数修饰或信号引用）"""
        token = self.pop()  # 本行作用: 取出当前 token
        if token.value == "(":
            node = self.parse_or()  # 本行作用: 解析括号内部表达式
            if self.pop().value != ")":  # 本行作用: 确保括号匹配
                raise SyntaxError("括号未闭合")  # 本行作用: 抛出错误
            return node  # 本行作用: 返回括号内容
        if token.type in {"LAG", "HOLD", "COOLDOWN"}:  # 本行作用: 检测函数修饰符
            number_match = re.search(r"\d+", token.value)  # 本行作用: 提取参数数值
            n = int(number_match.group()) if number_match else 0  # 本行作用: 解析数字参数
            child = self.parse_primary()  # 本行作用: 解析被修饰的表达式
            return (token.type, n, child)  # 本行作用: 返回修饰符节点
        if token.type == "ONLYFLAT":  # 本行作用: 处理 only_flat 条件
            return ("ONLYFLAT",)  # 本行作用: 返回持仓约束节点
        if token.type == "NUMBER":  # 本行作用: 解析数值常量
            return ("CONST", float(token.value))  # 本行作用: 返回常量节点
        if token.type == "SYMBOL":  # 本行作用: 解析信号引用，例如 SMA.cross_up
            return ("SYMBOL", token.value)  # 本行作用: 返回信号节点
        raise SyntaxError(f"无法解析 token: {token}")  # 本行作用: 抛出错误


def _array_module(array: Any):
    """函数作用+运行流程: 根据输入数组类型返回对应的 numpy 或 cupy 模块"""
    if GPU_AVAILABLE and isinstance(array, cp.ndarray):  # 本行作用: 如果是 CuPy 数组
        return cp  # 本行作用: 返回 CuPy 模块
    return np  # 本行作用: 默认返回 numpy


def lag_vector(vector: Any, periods: int) -> Any:
    """函数作用+运行流程: 对布尔向量执行滞后操作，缺失填 False"""
    if periods <= 0:  # 本行作用: 若滞后期数非正数则直接返回原向量
        return vector  # 本行作用: 返回原向量
    xp = _array_module(vector)  # 本行作用: 获取适用的数组模块
    result = xp.zeros_like(vector, dtype=bool)  # 本行作用: 创建 False 向量
    if periods < vector.shape[0]:  # 本行作用: 检查滞后期数是否小于向量长度
        result[periods:] = vector[:-periods]  # 本行作用: 将原向量右移
    return result  # 本行作用: 返回滞后结果


def hold_for(vector: Any, periods: int) -> Any:
    """函数作用+运行流程: 将 True 信号保持指定期数"""
    xp = _array_module(vector)  # 本行作用: 获取数组模块
    result = vector.copy()  # 本行作用: 初始化结果为原向量
    for i in range(1, periods + 1):  # 本行作用: 遍历保持期
        shifted = lag_vector(vector, i)  # 本行作用: 计算滞后 i 的向量
        result = xp.logical_or(result, shifted)  # 本行作用: 将保持期内的 True 合并
    return result  # 本行作用: 返回保持结果


def apply_cooldown(vector: Any, periods: int) -> Any:
    """函数作用+运行流程: 对 True 信号施加冷却期，确保连续触发之间隔至少 periods"""
    if periods <= 0:  # 本行作用: 冷却期非正时直接返回
        return vector  # 本行作用: 返回原向量
    xp = _array_module(vector)  # 本行作用: 获取数组模块
    if xp is cp:  # 本行作用: 如果使用 GPU，则转换为 CPU 计算冷却再回传
        LOGGER.debug("cooldown 运算暂不支持 GPU 原生实现，回退 CPU 计算")  # 本行作用: 记录回退日志
        cpu_vec = cp.asnumpy(vector.astype(bool))  # 本行作用: 转换为 CPU 布尔数组
        cooled = apply_cooldown(cpu_vec, periods)  # 本行作用: 递归使用 CPU 版本
        return cp.asarray(cooled)  # 本行作用: 转回 GPU 数组
    result = np.zeros_like(vector, dtype=bool)  # 本行作用: 初始化输出 False
    last_trigger = -periods - 1  # 本行作用: 初始化上次触发位置
    for idx, value in enumerate(vector):  # 本行作用: 遍历向量
        if value and idx - last_trigger > periods:  # 本行作用: 检查冷却条件
            result[idx] = True  # 本行作用: 允许当前触发
            last_trigger = idx  # 本行作用: 更新上次触发位置
    return result  # 本行作用: 返回冷却后的向量


def evaluate_node(
    node,
    signals: Dict[str, pd.Series],
    holdings: pd.Series,
    prefer_gpu: bool,
) -> Tuple[Any, bool, Dict[str, float]]:
    """函数作用+运行流程: 递归评估语法树节点，返回布尔向量、是否使用 GPU、子表达式命中率"""
    use_gpu = prefer_gpu and GPU_AVAILABLE  # 本行作用: 判断是否启用 GPU
    if node[0] == "CONST":  # 本行作用: 处理常量节点
        value = float(node[1])  # 本行作用: 按原始数值构造常量序列
        if use_gpu:  # 本行作用: 当启用 GPU 时构造浮点常量向量
            vector = cp.full(len(holdings), value, dtype=cp.float64)
        else:
            vector = np.full(len(holdings), value, dtype=float)  # 本行作用: 构造浮点常量向量
        return vector, use_gpu, {"CONST": value}  # 本行作用: 直接记录常量数值
    if node[0] == "SYMBOL":  # 本行作用: 处理信号引用
        symbol_name = node[1]
        signal_series = signals.get(symbol_name)  # 本行作用: 获取对应信号
        if signal_series is None:  # 本行作用: 若信号不存在尝试解析 lag 派生字段
            lag_match = LAGGED_SYMBOL_PATTERN.match(symbol_name)
            if lag_match:
                base_key = lag_match.group("base")
                lag_period = int(lag_match.group("period"))
                base_series = signals.get(base_key)
                if base_series is None:
                    raise KeyError(f"信号未找到: {base_key}")
                signal_series = base_series.shift(lag_period)
            else:
                raise KeyError(f"信号未找到: {symbol_name}")  # 本行作用: 抛出错误
        series = signal_series.copy()  # 本行作用: 拷贝以免修改原始数据
        if series.dtype == bool or series.dropna().isin([True, False]).all():  # 本行作用: 判断是否布尔序列
            series = series.fillna(False)  # 本行作用: 填充缺失为 False
            numpy_vector = series.astype(bool).to_numpy()  # 本行作用: 转换为布尔向量
            if use_gpu:
                vector = cp.asarray(numpy_vector)  # 本行作用: 转为 GPU 数组
                metric = float(cp.mean(vector).get())  # 本行作用: 计算命中率
            else:
                vector = numpy_vector  # 本行作用: 使用 CPU 数组
                metric = float(vector.mean())  # 本行作用: 统计命中率
        else:
            numpy_vector = series.astype(float).to_numpy()  # 本行作用: 转换为浮点向量
            if use_gpu:
                vector = cp.asarray(numpy_vector)  # 本行作用: 转换为 GPU 数组
                metric_val = cp.nanmean(vector)  # 本行作用: 计算平均值
                metric = float(metric_val.get()) if not cp.isnan(metric_val) else float("nan")  # 本行作用: 转换为 float
            else:
                vector = numpy_vector  # 本行作用: 使用 CPU 数组
                metric = float(np.nanmean(vector)) if not np.isnan(vector).all() else float("nan")  # 本行作用: 计算平均值
        stats = {node[1]: metric}  # 本行作用: 记录统计
        return vector, use_gpu, stats  # 本行作用: 返回结果
    if node[0] == "AND":
        left, gpu_left, stats_left = evaluate_node(node[1], signals, holdings, prefer_gpu)  # 本行作用: 递归评估左节点
        right, gpu_right, stats_right = evaluate_node(node[2], signals, holdings, prefer_gpu)  # 本行作用: 递归评估右节点
        xp = _array_module(left)  # 本行作用: 获取数组模块
        if xp is cp and not isinstance(right, cp.ndarray):  # 本行作用: 确保右侧与左侧同模块
            right = cp.asarray(right)
        if xp is np and isinstance(right, cp.ndarray):  # 本行作用: 将右侧转换为 numpy
            right = cp.asnumpy(right)
        vector = xp.logical_and(left, right)  # 本行作用: 执行逻辑与
        stats_left.update(stats_right)  # 本行作用: 合并统计
        return vector, gpu_left or gpu_right, stats_left  # 本行作用: 返回结果
    if node[0] == "OR":
        left, gpu_left, stats_left = evaluate_node(node[1], signals, holdings, prefer_gpu)  # 本行作用: 递归评估左节点
        right, gpu_right, stats_right = evaluate_node(node[2], signals, holdings, prefer_gpu)  # 本行作用: 递归评估右节点
        xp = _array_module(left)  # 本行作用: 获取数组模块
        if xp is cp and not isinstance(right, cp.ndarray):  # 本行作用: 对齐模块
            right = cp.asarray(right)
        if xp is np and isinstance(right, cp.ndarray):  # 本行作用: 转换为 numpy
            right = cp.asnumpy(right)
        vector = xp.logical_or(left, right)  # 本行作用: 执行逻辑或
        stats_left.update(stats_right)  # 本行作用: 合并统计
        return vector, gpu_left or gpu_right, stats_left  # 本行作用: 返回结果
    if node[0] == "NOT":
        operand, gpu_flag, stats = evaluate_node(node[1], signals, holdings, prefer_gpu)  # 本行作用: 评估被取反表达式
        xp = _array_module(operand)  # 本行作用: 获取数组模块
        return xp.logical_not(operand), gpu_flag, stats  # 本行作用: 返回取反结果
    if node[0] == "COMP":
        op = node[1]  # 本行作用: 读取比较符
        left_val, gpu_left, stats_left = evaluate_node(node[2], signals, holdings, prefer_gpu)  # 本行作用: 计算左向量
        right_val, gpu_right, stats_right = evaluate_node(node[3], signals, holdings, prefer_gpu)  # 本行作用: 计算右向量
        xp = _array_module(left_val)  # 本行作用: 获取数组模块
        if xp is cp and not isinstance(right_val, cp.ndarray):  # 本行作用: 对齐模块
            right_val = cp.asarray(right_val)
        if xp is np and isinstance(right_val, cp.ndarray):  # 本行作用: 转回 numpy
            right_val = cp.asnumpy(right_val)
        left = left_val.astype(float)  # 本行作用: 转换为浮点数组
        right = right_val.astype(float)  # 本行作用: 转换为浮点数组
        if op == "<":
            vector = left < right
        elif op == "<=":
            vector = left <= right
        elif op == ">":
            vector = left > right
        elif op == ">=":
            vector = left >= right
        elif op == "==":
            vector = left == right
        elif op == "!=":
            vector = left != right
        else:
            raise ValueError(f"未知比较符: {op}")
        stats_left.update(stats_right)  # 本行作用: 合并统计
        metric_val = xp.mean(vector)  # 本行作用: 计算平均命中率
        if xp is cp:
            metric = float(metric_val.get())
        else:
            metric = float(metric_val)
        stats_left[f"COMP_{op}"] = metric  # 本行作用: 添加比较统计
        return vector, gpu_left or gpu_right, stats_left
    if node[0] == "LAG":
        vector, gpu_flag, stats = evaluate_node(node[2], signals, holdings, prefer_gpu)  # 本行作用: 计算被滞后表达式
        result = lag_vector(vector, node[1])  # 本行作用: 应用滞后
        return result, gpu_flag, stats  # 本行作用: 返回结果
    if node[0] == "HOLD":
        vector, gpu_flag, stats = evaluate_node(node[2], signals, holdings, prefer_gpu)  # 本行作用: 计算被保持表达式
        result = hold_for(vector, node[1])  # 本行作用: 应用保持操作
        return result, gpu_flag, stats  # 本行作用: 返回结果
    if node[0] == "COOLDOWN":
        vector, gpu_flag, stats = evaluate_node(node[2], signals, holdings, prefer_gpu)  # 本行作用: 计算被冷却表达式
        result = apply_cooldown(vector, node[1])  # 本行作用: 应用冷却操作
        return result, gpu_flag, stats  # 本行作用: 返回结果
    if node[0] == "ONLYFLAT":
        use_gpu = prefer_gpu and GPU_AVAILABLE  # 本行作用: 判断是否使用 GPU
        base = holdings.astype(bool).to_numpy()  # 本行作用: 将持仓转换为布尔数组
        if use_gpu:
            gpu_vec = cp.asarray(base)
            vector = cp.logical_not(gpu_vec)
            metric = float(cp.mean(vector).get())
            return vector, True, {"only_flat": metric}
        vector = np.logical_not(base)  # 本行作用: 仅在持仓为空时为 True
        return vector, False, {"only_flat": float(vector.mean())}  # 本行作用: 返回结果
    raise ValueError(f"未知语法节点: {node}")  # 本行作用: 对未知节点抛出错误


def evaluate_rule(
    expression: str,
    signals: Dict[str, pd.Series],
    holdings: pd.Series,
    prefer_gpu: bool,
) -> Tuple[pd.Series, Dict[str, float], bool]:
    """函数作用+运行流程: 解析并评估 DSL 表达式，返回触发序列、统计与 GPU 使用情况"""
    tokens = tokenize(expression)  # 本行作用: 对表达式进行词法分析
    ast = Parser(tokens).parse()  # 本行作用: 构建语法树
    if prefer_gpu and not GPU_AVAILABLE:  # 本行作用: 若请求 GPU 但当前不可用则记录提示
        LOGGER.warning("GPU 不可用，规则将在 CPU 上计算，原因: %s", GPU_INIT_ERROR)  # 本行作用: 输出回退日志
    vector, gpu_used, stats = evaluate_node(ast, signals, holdings, prefer_gpu)  # 本行作用: 评估语法树
    if GPU_AVAILABLE and isinstance(vector, cp.ndarray):  # 本行作用: 若结果为 GPU 数组则转换到 CPU
        vector_cpu = cp.asnumpy(vector)  # 本行作用: 转换为 numpy
    else:
        vector_cpu = vector  # 本行作用: 直接使用 numpy 数组
    result_series = pd.Series(vector_cpu, index=holdings.index)  # 本行作用: 将布尔向量转换为 Series 与持仓对齐
    LOGGER.info("规则评估完成，GPU=%s，子表达式命中率=%s", gpu_used, stats)  # 本行作用: 输出日志
    return result_series, stats, gpu_used  # 本行作用: 返回结果
