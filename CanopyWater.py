"""
模块：CanopyWaterMod
描述：冠层水分截留和蒸发
"""
import numpy as np
from typing import List
from CanopyFluxesMultilayerType import MLCanopyType

class CanopyWaterMod:
    def __init__(self, dtime_sub=1800.0, use_h2ocan=True):
    # 初始化冠层水分模块
        """
        参数
        dtime_sub : float模型时间步长（秒），默认1800秒（30分钟）
        use_h2ocan : bool是否使用冠层水分存储，默认True
        """
        self.dtime = dtime_sub
        self.use_h2ocan = use_h2ocan
        self.dewmx = 0.1  # 最大截留量 (kg H2O/m2 leaf)
        self.maximum_leaf_wetted_fraction = 0.05  # 叶片最大湿润比例
        self.mmh2o = 18.0e-6  # 水的摩尔质量 (kg/mmol)，转换为mol H2O to kg

    def canopy_interception(self, num_exposedvegp: int, filter_exposedvegp: List[int],
                            mlcanopy: 'MLCanopyType'):
        """
        冠层截留和穿透降水
        参数
        num_exposedvegp : int 无雪覆盖植被的CLM补丁过滤器中的点数
        filter_exposedvegp : List[int]无雪覆盖植被的CLM补丁过滤器索引列表
        """
        print("\n1. 测试冠层截留")
        print(f"测试冠层截留")
        # 遍历暴露的植被补丁
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            print(f"\n[调试] 处理 patch {p}")
            # 获取降水数据
            qflx_rain = mlcanopy.qflx_rain[p]
            qflx_snow = mlcanopy.qflx_snow[p]
            print(f"  降雨量: {qflx_rain:.6f} kg/m²/s")
            print(f"  降雪量: {qflx_snow:.6f} kg/m²/s")

            # 计算降雨和降雪的比例
            total_precip = qflx_snow + qflx_rain
            if total_precip > 0.0:
                fracrain = qflx_rain / total_precip
                fracsnow = qflx_snow / total_precip
            else:
                fracrain = 0.0
                fracsnow = 0.0

            # 计算截留比例 (CLM5方法)
            # fpi = 截留分数 * tanh(LAI + SAI)
            interception_fraction = 1.0
            lai_sai_sum = mlcanopy.lai[p] + mlcanopy.sai[p]
            fpi = interception_fraction * np.tanh(lai_sai_sum)
            print(f"  LAI+SAI: {lai_sai_sum:.3f}")
            print(f"  截留比例: {fpi:.3f}")

            # 直接穿透降水
            qflx_through_rain = qflx_rain * (1.0 - fpi)
            qflx_through_snow = qflx_snow * (1.0 - fpi)

            # 截留的降水
            qflx_prec_intr = total_precip * fpi
            mlcanopy.qflx_prec_intr[p] = qflx_prec_intr

            # 计算有叶子的层数
            n = 0
            for ic in range(mlcanopy.ncan[p]):
                if mlcanopy.dpai[p, ic] > 0.0:
                    n += 1

            print(f"  有叶子的层数: {n}")

            # 逐层计算水量平衡
            qflx_candrip = 0.0

            for ic in range(mlcanopy.ncan[p]):
                if mlcanopy.dpai[p, ic] > 0.0:
                    # 叶片层

                    # 该层最大持水量 (kg H2O/m2)
                    h2ocanmx = self.dewmx * mlcanopy.dpai[p, ic]

                    # 添加截留的降水，均匀分配到各层
                    if self.use_h2ocan:
                        mlcanopy.h2ocan[p, ic] += qflx_prec_intr * self.dtime / float(n)

                    # 检查是否超过最大容量
                    # 超出部分成为滴落水
                    xrun = (mlcanopy.h2ocan[p, ic] - h2ocanmx) / self.dtime
                    if xrun > 0.0:
                        qflx_candrip += xrun
                        mlcanopy.h2ocan[p, ic] = h2ocanmx

                    # 计算冠层湿润比例
                    if h2ocanmx > 0.0:
                        fwet_val = (mlcanopy.h2ocan[p, ic] / h2ocanmx) ** 0.67
                    else:
                        fwet_val = 0.0
                    mlcanopy.fwet[p, ic] = min(fwet_val, self.maximum_leaf_wetted_fraction)

                    # 计算绿色干燥冠层比例
                    if mlcanopy.dpai[p, ic] > 0.0:
                        mlcanopy.fdry[p, ic] = (1.0 - mlcanopy.fwet[p, ic]) * (
                                mlcanopy.dlai[p, ic] / mlcanopy.dpai[p, ic]
                        )
                    else:
                        mlcanopy.fdry[p, ic] = 0.0

                    print(f"    ic={ic}: dpai={mlcanopy.dpai[p, ic]:.3f}, "
                          f"h2ocan={mlcanopy.h2ocan[p, ic]:.6f}, "
                          f"fwet={mlcanopy.fwet[p, ic]:.3f}")

                else:
                    # 非叶片层
                    mlcanopy.h2ocan[p, ic] = 0.0
                    mlcanopy.fwet[p, ic] = 0.0
                    mlcanopy.fdry[p, ic] = 0.0

            # 计算到达地面的总穿透水
            qflx_prec_grnd_rain = qflx_through_rain + qflx_candrip * fracrain
            qflx_prec_grnd_snow = qflx_through_snow + qflx_candrip * fracsnow

            mlcanopy.qflx_prec_grnd_rain[p] = qflx_prec_grnd_rain
            mlcanopy.qflx_prec_grnd_snow[p] = qflx_prec_grnd_snow

            print(f"  地面降雨穿透: {qflx_prec_grnd_rain:.6f} kg/m²/s")
            print(f"  地面降雪穿透: {qflx_prec_grnd_snow:.6e} kg/m²/s")
            print(f"  冠层滴落: {qflx_candrip:.6f} kg/m²/s")
        print(f"冠层截留总量: {np.sum(mlcanopy.h2ocan[0, :]):.6f} kg/m²")
        print(f"地面降雨穿透: {mlcanopy.qflx_prec_grnd_rain[0]:.6e} kg/m²/s")


    def canopy_evaporation(self, p: int, mlcanopy: 'MLCanopyType'):
        """
        更新冠层截留水的蒸发和结露

        参数
        ----------
        p : int
            补丁索引
        mlcanopy : MLCanopyType
            多层冠层实例
        """
        # 定义太阳和阴影叶片索引
        isun = 0  # 阳叶
        isha = 1  # 阴叶

        for ic in range(mlcanopy.ncan[p]):
            if mlcanopy.dpai[p, ic] > 0.0:
                # 添加结露水（来自蒸发和蒸腾的负通量）
                # 阳叶部分
                dew_sun = (mlcanopy.evleaf[p, ic, isun] + mlcanopy.trleaf[p, ic, isun]) * \
                          mlcanopy.fracsun[p, ic] * mlcanopy.dpai[p, ic] * self.mmh2o * self.dtime
                if dew_sun < 0.0:  # 负通量表示水汽凝结
                    mlcanopy.h2ocan[p, ic] -= dew_sun
                # 阴叶部分
                dew_sha = (mlcanopy.evleaf[p, ic, isha] + mlcanopy.trleaf[p, ic, isha]) * \
                          mlcanopy.fracsha[p, ic] * mlcanopy.dpai[p, ic] * self.mmh2o * self.dtime
                if dew_sha < 0.0:
                    mlcanopy.h2ocan[p, ic] -= dew_sha
                # 蒸发截留水（正通量）
                if mlcanopy.evleaf[p, ic, isun] > 0.0:
                    mlcanopy.h2ocan[p, ic] -= mlcanopy.evleaf[p, ic, isun] * \
                                              mlcanopy.fracsun[p, ic] * mlcanopy.dpai[p, ic] * self.mmh2o * self.dtime

                if mlcanopy.evleaf[p, ic, isha] > 0.0:
                    mlcanopy.h2ocan[p, ic] -= mlcanopy.evleaf[p, ic, isha] * \
                                              mlcanopy.fracsha[p, ic] * mlcanopy.dpai[p, ic] * self.mmh2o * self.dtime
                # 确保截留水不为负
                mlcanopy.h2ocan[p, ic] = max(0.0, mlcanopy.h2ocan[p, ic])

                # 如果不使用冠层水分存储，强制清零
                if not self.use_h2ocan:
                    mlcanopy.h2ocan[p, ic] = 0.0

        for ic in range(mlcanopy.ncan[0]):
            print(f"  ic={ic}: 剩余 h2ocan={mlcanopy.h2ocan[0, ic]:.6f}")

# ==========================================
# 简单验证脚本
# ==========================================
# if __name__ == "__main__":
#     print("\n" + "=" * 50)
#     print("冠层水分模块验证")
#     print("=" * 50)
#
#     # 导入依赖模块
#     try:
#         # 创建测试实例
#         num_patch = 1
#         nlev = 5
#         numrad = 2
#         nleaf = 2
#         nlevgrnd = 8
#
#         ml = MLCanopyType(num_patch, nlev, nleaf, numrad, nlevgrnd)
#
#         # 初始化冠层参数
#         ml.lai[0] = 3.0
#         ml.sai[0] = 0.5
#         ml.ncan[0] = 5
#
#         # 设置叶面积垂直分布
#         dlai = 3.0 / nlev
#         for ic in range(nlev):
#             ml.dlai[0, ic] = dlai
#             ml.dpai[0, ic] = dlai  # 简化：假设没有茎面积
#
#         # 设置降水
#         ml.qflx_rain[0] = 0.00001  #
#         ml.qflx_snow[0] = 0.0
#
#         # 初始化水分数组
#         ml.h2ocan = np.zeros((num_patch, nlev))
#         ml.fwet = np.zeros((num_patch, nlev))
#         ml.fdry = np.zeros((num_patch, nlev))
#         ml.qflx_prec_intr = np.zeros(num_patch)
#         ml.qflx_prec_grnd_rain = np.zeros(num_patch)
#         ml.qflx_prec_grnd_snow = np.zeros(num_patch)
#
#         # 初始化蒸发和蒸腾（用于测试）
#         ml.evleaf = np.zeros((num_patch, nlev, 2))
#         ml.trleaf = np.zeros((num_patch, nlev, 2))
#         ml.fracsun = np.zeros((num_patch, nlev))
#         ml.fracsha = np.zeros((num_patch, nlev))
#
#         # 设置一些测试值
#         for ic in range(nlev):
#             ml.fracsun[0, ic] = 0.8
#             ml.fracsha[0, ic] = 0.2
#
#         # 创建水分模块实例
#         water_mod = CanopyWaterMod(dtime_sub=1800.0, use_h2ocan=True)
#
#         # 测试截留
#         print("\n1. 测试冠层截留")
#         filter_exposedvegp = [0]
#         water_mod.canopy_interception(1, filter_exposedvegp, ml)
#
#         # 测试蒸发
#         print("\n2. 测试冠层蒸发")
#         # 设置一些正的蒸发通量
#         for ic in range(nlev):
#             ml.evleaf[0, ic, 0] = 0.002  # 阳叶蒸发
#             ml.evleaf[0, ic, 1] = 0.001  # 阴叶蒸发
#
#         water_mod.canopy_evaporation(0, ml)
#
#
#         # 输出结果
#         print("\n3. 最终结果")
#         print(f"冠层截留总量: {np.sum(ml.h2ocan[0, :]):.6f} kg/m²")
#         print(f"地面降雨穿透: {ml.qflx_prec_grnd_rain[0]:.6e} kg/m²/s")
#         print("\n[调试] 蒸发后的冠层水分状态:")
#         for ic in range(ml.ncan[0]):
#             print(f"  ic={ic}: 剩余 h2ocan={ml.h2ocan[0, ic]:.6f}")
#
#     except ImportError as e:
#         print(f"无法导入 MLCanopyType: {e}")
#         print("跳过验证测试")