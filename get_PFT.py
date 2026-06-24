#提供pft参数提取工具
import json
import numpy as np
from typing import Dict, Any, Optional
# ============================================================================
# PFT 参数管理（全局缓存）
# ============================================================================

# 全局 PFT 参数缓存
_PFT_PARAMS = None
# def _load_pft_params(self, pft_param_file: str) -> Dict:
    #     """
    #     加载PFT参数文件
    #     参数:pft_param_file: JSON格式的PFT参数文件路径
    #     返回:包含所有PFT参数的字典
    #     """
    #     try:
    #         with open(pft_param_file, 'r') as f:
    #             pft_params = json.load(f)
    #         # 转换键为整数类型
    #         pft_params_int = {}
    #         for key, value in pft_params.items():
    #             pft_params_int[int(key)] = value
    #         return pft_params_int
    #     except FileNotFoundError:
    #         print(f"警告: 找不到PFT参数文件 {pft_param_file}，使用默认参数")
    #         return {1: {"xl": 0.01, "rhol": [0.07, 0.35], "rhos": [0.16, 0.39],
    #                     "taul": [0.05, 0.1], "taus": [0.001, 0.001], "clump_fac": 1.0}}
    #
def _load_pft_params(pft_param_file: str) -> Dict:
    """
    加载PFT参数文件并设置为全局参数
    参数:pft_param_file: JSON格式的PFT参数文件路径

    返回:包含所有PFT参数的字典
    """
    global _PFT_PARAMS
    try:
        with open(pft_param_file, 'r', encoding='utf-8') as f:
            pft_params = json.load(f)
        # 转换键为整数类型
        _PFT_PARAMS = {}
        for key, value in pft_params.items():
            _PFT_PARAMS[int(key)] = value
        print(f"成功加载 PFT 参数，共 {len(_PFT_PARAMS)} 个 PFT")
        return _PFT_PARAMS
    except FileNotFoundError:
        print(f"警告: 找不到PFT参数文件 {pft_param_file}，使用默认参数")
        _PFT_PARAMS = {1: {"xl": 0.01, "rhol": [0.07, 0.35], "rhos": [0.16, 0.39], "taul": [0.05, 0.1],
                "taus": [0.001, 0.001],"clump_fac": 1.0}}
        return _PFT_PARAMS


def _get_pft_param(pft_type: int, param_name: str, ib: int = None) -> Any:
    """
    获取PFT参数（使用全局缓存的参数）

    参数:
    pft_type: PFT类型ID
    param_name: 参数名称
    ib: 波段索引 (0: VIS, 1: NIR)，仅对波段相关参数有效

    返回:
    参数值

    示例:
        xl = get_pft_param(1, 'xl')
        rhol_vis = get_pft_param(1, 'rhol', 0)
        rhol_nir = get_pft_param(1, 'rhol', 1)
        clump_fac = get_pft_param(1, 'clump_fac')
    """
    global _PFT_PARAMS

    if _PFT_PARAMS is None:
        raise ValueError("PFT 参数未初始化，请先调用 load_pft_params()")

    # 【关键修改】：强制转换为纯 Python int，并剥离任何 numpy 类型干扰
    clean_pft_type = int(pft_type.item()) if hasattr(pft_type, 'item') else int(pft_type)

    # 1. 尝试获取，如果不存在，不仅使用 PFT 1，还打印警告方便排查
    if clean_pft_type not in _PFT_PARAMS:
        print(f"警告: PFT ID {clean_pft_type} 未定义，自动回退到 PFT 1", flush=True)
        pft_data = _PFT_PARAMS.get(1)
    else:
        pft_data = _PFT_PARAMS.get(clean_pft_type)
    # 2. 获取参数值
    val = pft_data.get(param_name)
    if val is None:
        raise ValueError(f"参数 {param_name} 在 PFT {pft_type} 中未定义")

    # 如果是列表（波段参数），根据ib返回；否则直接返回标量
    if isinstance(val, list):
        # 如果提供了有效的ib则取对应值，否则默认取第一个(VIS)
        idx = ib if (ib is not None and 0 <= ib < len(val)) else 0
        return val[idx]
    return val


def check_pft_config():
    """打印当前加载的所有 PFT ID 和可用的参数名，用于调试"""
    global _PFT_PARAMS
    if _PFT_PARAMS is None:
        print("PFT 参数未加载。")
        return

    print(f"\n=== 当前加载的 PFT 配置信息 ===")
    for pft_id, params in _PFT_PARAMS.items():
        keys = list(params.keys())
        print(f"PFT ID: {pft_id} | 包含参数: {keys}")
    print("===============================\n")
