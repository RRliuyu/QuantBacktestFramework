# 整体运行逻辑: 统一创建回测运行所需的目录结构，确保所有输出均落入按 run_id 划分的子目录
from pathlib import Path  # 本行作用: 引入 Path 以处理文件路径
from typing import Dict  # 本行作用: 引入类型提示声明目录映射类型


def prepare_run_directories(base_root: str, run_id: str, subdir_map: Dict[str, str]) -> Dict[str, Path]:
    """函数作用+运行流程: 校验输入并创建包含 run_id 的目录结构，返回关键路径映射"""
    if not base_root:  # 本行作用: 校验根目录是否提供
        raise ValueError("缺少基础输出目录，请使用 CLI 指定")  # 本行作用: 抛出缺失提示
    if not run_id:  # 本行作用: 校验 run_id 是否提供
        raise ValueError("缺少 run_id，无法创建隔离目录")  # 本行作用: 抛出错误提示
    if not subdir_map:  # 本行作用: 校验子目录映射是否提供
        raise ValueError("缺少子目录映射，请通过配置指定 out/reports/cache/logs 等路径")  # 本行作用: 提示缺失映射
    root_path = Path(base_root).expanduser().resolve()  # 本行作用: 解析基础目录为绝对路径
    root_path.mkdir(parents=True, exist_ok=True)  # 本行作用: 确保基础目录存在
    run_root = root_path / run_id  # 本行作用: 构造 run_id 子目录
    run_root.mkdir(parents=True, exist_ok=True)  # 本行作用: 创建 run_id 目录
    created_paths: Dict[str, Path] = {"root": run_root}  # 本行作用: 初始化返回映射包含根路径
    for logical_name, relative_dir in subdir_map.items():  # 本行作用: 遍历子目录映射
        if not relative_dir:  # 本行作用: 校验子目录名称是否有效
            raise ValueError(f"子目录 {logical_name} 未配置具体路径")  # 本行作用: 抛出缺失提示
        target_path = run_root / relative_dir  # 本行作用: 构造子目录路径
        target_path.mkdir(parents=True, exist_ok=True)  # 本行作用: 创建子目录
        created_paths[logical_name] = target_path  # 本行作用: 记录子目录路径
    return created_paths  # 本行作用: 返回所有创建的路径映射
