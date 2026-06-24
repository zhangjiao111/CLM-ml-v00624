"""
模块：CanopyNitrogenProfileMod
描述：冠层氮素和光合能力剖面
"""
import numpy as np
from typing import List
from CanopyFluxesMultilayerType import MLCanopyType
from get_PFT import _load_pft_params,_get_pft_param

class CanopyNitrogenProfileMod:
    def __init__(self, pft_param_file):
        self.tfrz = 273.15  # 冻结温度 (K)
        self.pft_params = _load_pft_params(pft_param_file)
        self.use_clm45kn = False
        self.use_acclim = False
    def canopy_nitrogen_profile(self,num_exposedvegp,filter_exposedvegp: List[int],
            mlcanopy: 'MLCanopyType',
    ):
        """
        冠层氮素和光合能力剖面计算

        参数
        ----------
        num_exposedvegp : int
            无雪覆盖植被的 CLM 补丁过滤器中的点数
        filter_exposedvegp : List[int]
            无雪覆盖植被的 CLM 补丁过滤器索引列表
        mlcanopy_inst : MLCanopyInst
            多层冠层实例（包含输入输出数据）
        patch : PatchType
            补丁类型信息
        pftcon : PFTCon
            PFT 常量数据
        use_clm45kn : bool, optional
            是否使用 CLM4.5 的氮衰减系数
        use_acclim : bool, optional
            是否使用适应机制（Kattge and Knorr 2007）
        tfrz : float, optional
            水的冰点温度 (K)，默认 273.15
        """
        print("\n[调试] 开始计算氮素剖面")
        print(f"  num_exposedvegp: {num_exposedvegp}")
        print(f"  filter_exposedvegp: {filter_exposedvegp}")

        # 遍历暴露的植被补丁
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            print(f"\n[调试] 处理 patch {p}")

            # 获取冠层顶部的 Vcmax (25°C)
            pft_type = mlcanopy.patch_itype[p]
            print(f"  PFT 类型: {pft_type}")
            vcmax25top = _get_pft_param(pft_type, 'vcmaxpft')
            mlcanopy.vcmax25top[p] = vcmax25top

            c3psn = _get_pft_param(pft_type, 'c3psn')
            print(f"  vcmax25top: {vcmax25top}")
            print(f"  c3psn: {c3psn}")
            # 检查参数是否有效
            if vcmax25top is None or np.isnan(vcmax25top):
                print(f"  ⚠ 警告: vcmax25top 无效，使用默认值 50.0")
                vcmax25top = 50.0

            if c3psn is None:
                print(f"  ⚠ 警告: c3psn 无效，使用默认值 1.0 (C3)")
                c3psn = 1.0


            if int(c3psn) == 1:
                # C3 植物
                print("  C3 植物")
                if self.use_acclim:
                    # 温度适应计算 Jmax
                    t_acclim = mlcanopy.tacclim[p] - mlcanopy.tfrz
                    t_acclim = max(11.0, min(t_acclim, 35.0))
                    jmax25top = (2.59 - 0.035 * t_acclim) * vcmax25top
                else:
                    jmax25top = 1.67 * vcmax25top
                rd25top = 0.015 * vcmax25top  # 叶片呼吸速率
                kp25top = 0.0  # C4 参数为 0
            else:
                # C4 植物
                print("  C4 植物")
                jmax25top = 0.0
                rd25top = 0.025 * vcmax25top
                kp25top = 0.02 * vcmax25top
            print(f"  jmax25top: {jmax25top}")
            print(f"  rd25top: {rd25top}")
            print(f"  kp25top: {kp25top}")
            # 计算叶片氮衰减系数 kn
            if self.use_clm45kn:
                kn = 0.3
            else:
                kn = np.exp(0.00963 * vcmax25top - 2.43)
            print(f"  kn: {kn}")
            print(f"  mlcanopy.ncan[p]: {mlcanopy.ncan[p]}")

            # 分层计算冠层各层的氮和光合参数
            for ic in range(mlcanopy.ncan[p]):
                if mlcanopy.dpai[p, ic] > 0.0:
                    # 有叶子的层：根据累积叶面积指数缩放
                    nscale = np.exp(-kn * mlcanopy.sumpai[p, ic])
                    print(nscale)
                    mlcanopy.vcmax25[p, ic] = vcmax25top * nscale
                    mlcanopy.jmax25[p, ic] = jmax25top * nscale
                    mlcanopy.rd25[p, ic] = rd25top * nscale
                    mlcanopy.kp25[p, ic] = kp25top * nscale
                    print(
                        f"    ic={ic}, sumpai={mlcanopy.sumpai[p, ic]:.3f}, nscale={nscale:.3f}, vcmax={mlcanopy.vcmax25[p, ic]:.2f}")

                else:
                    # 无叶层：参数置零
                    mlcanopy.vcmax25[p, ic] = 0.0
                    mlcanopy.jmax25[p, ic] = 0.0
                    mlcanopy.rd25[p, ic] = 0.0
                    mlcanopy.kp25[p, ic] = 0.0
                    print(f"    ic={ic}: dpai=0，设置为 0")
        print("\n[调试] 氮素剖面计算完成")


# ==========================================
# Main 验证函数
# ==========================================
# if __name__ == "__main__":
#     print("\n" + "=" * 50)
#     print("6、冠层氮素和光合能力剖面")
#     print("=" * 50)
#
#
#     # 1. 设置模拟参数
#     num_patch = 1
#     nlev = 5
#     numrad = 2
#     nleaf = 2
#     nlevgrnd = 8
#
#     # 2. 模拟 pftcon 数据 (通常来自外部参数文件)
#     # 假设 PFT 0 是 C3 森林，PFT 1 是 C4 草地
#     pftcon = {
#         1: {'vcmaxpft': 62.5, 'c3psn': 1.0},
#     }
#
#     # 3. 初始化多层冠层结构
#     ml = MLCanopyType(num_patch, nlev, nleaf, numrad, nlevgrnd)
#     ml.patch_itype[:] = 1
#     ml.vcmax25 = np.zeros((num_patch, nlev+1))
#     ml.jmax25 = np.zeros((num_patch, nlev))
#     ml.rd25 = np.zeros((num_patch, nlev))
#     ml.kp25 = np.zeros((num_patch, nlev))
#
#
#     # 初始化冠层结构数组
#     ml.dpai = np.zeros((num_patch, nlev))
#     ml.sumpai = np.zeros((num_patch, nlev))
#
#     # 设置冠层参数
#     ml.lai[0] = 3.0
#     ml.sai[0] = 0.5
#     ml.ncan[0] = nlev  # 关键：设置冠层有效层数
#     ml.nbot[0] = 0
#     ml.ntop[0] = nlev - 1
#
#     # 叶面积垂直分布（均匀分布）
#     dpai = 3.0 / nlev
#     for ic in range(nlev):
#         ml.dpai[0, ic] = dpai
#
#     # 计算累积叶面积指数（从冠层顶部到底部）
#     cum = 0.0
#     for ic in range(nlev - 1, -1, -1):
#         ml.sumpai[0, ic] = cum
#         cum += ml.dpai[0, ic]
#
#     print("\n冠层结构初始化:")
#     print(f"  LAI: {ml.lai[0]}")
#     print(f"  ncan: {ml.ncan[0]}")
#     print(f"  dpai: {ml.dpai[0]}")
#     print(f"  sumpai: {ml.sumpai[0]}")
#
#     # 4. 运行模块
#     nitrprof = CanopyNitrogenProfileMod(pft_param_file="E:/研究工作/CLM/pft_params.json")
#     filter_exposedvegp = [0]
#     num_exposedvegp = 1
#     nitrprof.canopy_nitrogen_profile(
#         num_exposedvegp,
#         filter_exposedvegp,
#         ml
#     )
#     # 5. 打印结果验证
#     # 5. 打印结果验证
#     print("\n[结果检查 - Vcmax25 垂直剖面]")
#     print("层索引 | Vcmax25 (μmol/m²/s)")
#     print("-" * 30)
#     for i in range(nlev):  # 只打印冠层层数，不是土壤层数
#         print(f"层 {i:2d}   | {ml.vcmax25[0, i]:.2f}")
#
#     # # 简单物理逻辑检查
#     # assert ml.vcmax25[0, 0] == 60, "顶层 Vcmax 应该等于 VcmaxPFT"
#     # assert ml.vcmax25[0, 7] < ml.vcmax25[0, 0], "底层 Vcmax 应该由于养分衰减而变小"
#     # print("\n验证通过：剖面数值符合指数衰减趋势。")
#     # 获取实际计算值
#     vcmax_bottom = ml.vcmax25[0, 0]  # 冠层底部
#     vcmax_top = ml.vcmax25[0, nlev - 1]  # 冠层顶部
#
#     # 检查1：顶部 Vcmax 应该接近 VcmaxPFT（考虑衰减）
#     vcmaxpft_value = pftcon[ml.patch_itype[0]]['vcmaxpft']  # 62.5
#     print(f"VcmaxPFT (输入值): {vcmaxpft_value}")
#     print(f"冠层顶部 Vcmax (计算值): {vcmax_top:.2f}")
#     print(f"冠层底部 Vcmax (计算值): {vcmax_bottom:.2f}")