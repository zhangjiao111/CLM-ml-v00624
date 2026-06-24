import numpy as np
from scipy.optimize import brentq  # 对应 Fortran 的 zbrent
from WaterVapor import sat_vap, lat_vap
from get_PFT import _get_pft_param


class StomataOptimizationMod:
    """
    Python version of CLM StomataOptimizationMod.F90
    基于水分利用效率优化和水分限制的气孔导度计算
    """

    def __init__(self, dtime_sub, leaf_temp_iter=True):
        self.dtime_sub = dtime_sub
        self.leaf_temp_iter = leaf_temp_iter
        self.gs_min = 0.002  # 最小气孔导度 (mol H2O/m2/s)
        self.gs_max = 2.0  # 最大气孔导度
        self.tol = 0.004  # 优化精度

    def stomata_optimization(self, p, ic, il, mlcanopy):
        """主入口：计算特定层和类型的气孔导度"""

        if mlcanopy.dpai[p, ic] > 0.0:
            # 初始化叶片水势为上一时刻值
            # psil (patch, layer, leaf_type)
            # lwp 是上一层/上一时刻的参考值
            mlcanopy.psil[p, ic, il] = mlcanopy.lwp[p, ic]

            # 检查边界点的效率
            check1 = self.stomata_efficiency(self.gs_min, p, ic, il, mlcanopy)
            check2 = self.stomata_efficiency(self.gs_max, p, ic, il, mlcanopy)

            if check1 * check2 < 0:
                # 使用 Brent 算法在区间内寻找根
                mlcanopy.gs[p, ic, il] = brentq(
                    self.stomata_efficiency,
                    self.gs_min, self.gs_max,
                    args=(p, ic, il, mlcanopy),
                    xtol=self.tol
                )
            else:
                # 低光或干旱胁迫，设为最小值
                mlcanopy.gs[p, ic, il] = self.gs_min
        else:
            mlcanopy.gs[p, ic, il] = 0.0

        # 最后根据确定的 gs 更新最终的通量状态[cite: 13]
        self.stomata_fluxes(mlcanopy.gs[p, ic, il], p, ic, il, mlcanopy)

    def stomata_efficiency(self, gs_val, p, ic, il, mlcanopy):
        """优化目标函数：结合 WUE 和 栓塞检查[cite: 13]"""
        delta = 0.001
        pft_type = int(mlcanopy.patch_itype[p])
        iota = _get_pft_param(pft_type, 'iota_SPA')
        minlwp = _get_pft_param(pft_type, 'minlwp')

        # IMPORTANT:
        # stomata_fluxes() 会更新叶片水势 psil。做端点检查/夹根时必须保证每次评估
        # 都从同一个初始 psil 出发，否则第二个端点会继承第一个端点更新后的状态，
        # 导致 brentq 的夹根判定不一致，进而经常退化到 gs_min。
        psil0 = mlcanopy.psil[p, ic, il]

        # (1) 评估 An(gs - delta)
        mlcanopy.psil[p, ic, il] = psil0
        self.stomata_fluxes(gs_val - delta, p, ic, il, mlcanopy)
        an2 = mlcanopy.an[p, ic, il]

        # (2) 评估 An(gs)，并记录此时的约束状态
        mlcanopy.psil[p, ic, il] = psil0
        self.stomata_fluxes(gs_val, p, ic, il, mlcanopy)
        an1 = mlcanopy.an[p, ic, il]
        psil_at_gs = mlcanopy.psil[p, ic, il]
        vpd_at_gs = mlcanopy.vpd[p, ic, il]

        # 恢复 psil，保持调用方状态一致（优化器会在外层控制初值）
        mlcanopy.psil[p, ic, il] = psil0

        # 1) WUE 检查: d(An)/d(gs) < iota * vpd / pref
        wue = (an1 - an2) - iota * delta * (vpd_at_gs / mlcanopy.pref[p])

        # 2) 栓塞检查: 叶片水势不能低于最小限制
        minpsi = psil_at_gs - minlwp
        return min(wue, minpsi)

    def stomata_fluxes(self, gs_val, p, ic, il, mlcanopy):
        """计算指定 gs 下的所有叶片状态[cite: 13]"""
        mlcanopy.gs[p, ic, il] = gs_val

        # 调用叶温迭代 (如果开启)[cite: 13, 14]
        if self.leaf_temp_iter and hasattr(mlcanopy, 'leaf_temperature_mod'):
            mlcanopy.leaf_temperature_mod.leaf_temperature(p, ic, il, mlcanopy)

        # 调用光合计算[cite: 13, 14]
        if hasattr(mlcanopy, 'leaf_photosynthesis_mod'):
            mlcanopy.leaf_photosynthesis_mod.leaf_photosynthesis(p, ic, il, mlcanopy)

        # 显式计算蒸腾 (trleaf)[cite: 13]
        self.leaf_transpiration(p, ic, il, mlcanopy)

        # 更新叶片水势 (psil)[cite: 13]
        self.leaf_water_potential(p, ic, il, mlcanopy)

    def leaf_water_potential(self, p, ic, il, mlcanopy):
        """计算当前蒸腾速率下的叶片水势[cite: 13]"""
        pft_type = int(mlcanopy.patch_itype[p])
        capac = _get_pft_param(pft_type, 'capac_SPA')
        head = 1000.0 * 9.80665 * 1e-6  # MPa/m (约 0.01)

        if mlcanopy.dpai[p, ic] > 0.0:
            y0 = mlcanopy.psil[p, ic, il]
            # psis 来自 PlantHydraulicsMod, trleaf 单位为 mol/m2/s
            # lsc 单位为 mmol/m2/s/MPa[cite: 11, 13]
            a = mlcanopy.psis[p] - head * mlcanopy.zs[p, ic] - (
                        1000.0 * mlcanopy.trleaf[p, ic, il] / mlcanopy.lsc[p, ic])
            b = capac / mlcanopy.lsc[p, ic]

            # 积分步长更新[cite: 13]
            dy = (a - y0) * (1.0 - np.exp(-self.dtime_sub / b))
            mlcanopy.psil[p, ic, il] = y0 + dy
        else:
            mlcanopy.psil[p, ic, il] = 0.0

    def leaf_transpiration(self, p, ic, il, mlcanopy):
        """计算叶片蒸腾通量[cite: 13]"""
        if mlcanopy.dpai[p, ic] > 0.0:
            # 使用 WaterVaporMod 计算饱和水汽压[cite: 12, 13]
            esat, _ = sat_vap(mlcanopy.tleaf[p, ic, il])

            # 叶片总传导度 (串联阻力: gs 与 gbv)[cite: 13]
            gs = mlcanopy.gs[p, ic, il]
            gbv = mlcanopy.gbv[p, ic, il]
            gleaf = gs * gbv / (gs + gbv) if (gs + gbv) > 0 else 0

            # trleaf = g * dry_fraction * (esat - eair) / p[cite: 13]
            # mlcanopy.trleaf[p, ic, il] = gleaf * mlcanopy.fdry[p, ic] * \
            #                              (esat - mlcanopy.eair[p, ic]) / mlcanopy.pref[p]
            offset = int(getattr(mlcanopy, "air_index_offset", 0))
            ia = min(ic + offset, int(mlcanopy.ncan[p]))

            eair = mlcanopy.eair[p, ia]

            mlcanopy.trleaf[p, ic, il] = (
                    gleaf
                    * mlcanopy.fdry[p, ic]
                    * (esat - eair)
                    / mlcanopy.pref[p]
            )
        else:
            mlcanopy.trleaf[p, ic, il] = 0.0
    # ============================================================
    # Numerical root finder (Brent)
    # ============================================================

    def zbrent(self, func, x1, x2, tol, max_iter=50):

        f1 = func(x1)
        f2 = func(x2)

        if f1 * f2 > 0:
            return x1

        for _ in range(max_iter):

            xm = 0.5 * (x1 + x2)
            fm = func(xm)

            if abs(fm) < tol:
                return xm

            if f1 * fm < 0:
                x2 = xm
                f2 = fm
            else:
                x1 = xm
                f1 = fm

        return xm

