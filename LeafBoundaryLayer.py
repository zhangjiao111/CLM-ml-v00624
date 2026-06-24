import numpy as np
from CanopyFluxesMultilayerType import MLCanopyType
from get_PFT import _load_pft_params,_get_pft_param
class LeafBoundaryLayerMod:

    def __init__(self,pft_param_file):
        # 模拟 clm_varcon 的常量
        self.tfrz = 273.15
        self.grav = 9.80665
        self.visc0 = 1.48e-5
        self.dh0 = 2.15e-5
        self.dv0 = 2.26e-5
        self.dc0 = 1.47e-5
        self.pft_params = _load_pft_params(pft_param_file)

    def leaf_boundary_layer(self, p, ic, il,
                            mlcan: 'MLCanopyType'):
        """
        p: Patch index
        ic: Aboveground layer index
        il: Sunlit(0)/Shaded(1) index (注意Python从0开始索引)
        """
        # 从 mlcanopy_inst 获取数据引用 (假设这些是 numpy 数组)
        pft_type = mlcan.patch_itype[p]
        char_len = _get_pft_param(pft_type, "dleaf")

        dpai = mlcan.dpai
        tref = mlcan.tref
        pref = mlcan.pref
        rhomol = mlcan.rhomol
        wind = mlcan.wind
        tair = mlcan.tair
        tleaf = mlcan.tleaf



        # 假设 gbh, gbv, gbc 是可写的 numpy 数组
        gbh = mlcan.gbh #热导度 (heat)
        gbv = mlcan.gbv #水汽导度 (vapor)
        gbc = mlcan.gbc  #CO2导度 (carbon)

        b1 = 1.5

        if dpai[p, ic] > 0.0:
            # 1. 调整扩散系数
            fac = 101325.0 / pref[p] * (tref[p] / self.tfrz) ** 1.81
            visc = self.visc0 * fac
            dh = self.dh0 * fac
            dv = self.dv0 * fac
            dc = self.dc0 * fac

            # 2. 计算无量纲数
            pr = visc / dh
            scv = visc / dv
            scc = visc / dc


            # Grashof 数
            offset = int(getattr(mlcan, "air_index_offset", 0))
            ia = min(ic + offset, int(mlcan.ncan[p]))
            u_air = max(float(wind[p, ia]), 0.0)
            t_air = float(tair[p, ia])
            t_leaf = float(tleaf[p, ic, il])
            print("ic =", ic, "ia =", ia)
            print("wind_air =", wind[p, ia])
            print("tair_air =", tair[p, ia])

            # re = wind[p, ic] * char_len / visc
            # temp_diff = max(tleaf[p, ic, il] - tair[p, ic], 0.0)
            # gr = self.grav * (char_len ** 3) * temp_diff / (tair[p, ic] * visc ** 2)
            re = u_air * char_len / visc
            temp_diff = max(t_leaf - t_air, 0.0)
            gr = self.grav * (char_len ** 3) * temp_diff / (max(t_air, 200.0) * visc ** 2)
            # 3. 强制对流
            # 层流 (Laminar)
            nu_lam = b1 * 0.66 * pr ** 0.33 * re ** 0.5
            shv_lam = b1 * 0.66 * scv ** 0.33 * re ** 0.5
            shc_lam = b1 * 0.66 * scc ** 0.33 * re ** 0.5

            # 湍流 (Turbulent)
            nu_turb = b1 * 0.036 * pr ** 0.33 * re ** 0.8
            shv_turb = b1 * 0.036 * scv ** 0.33 * re ** 0.8
            shc_turb = b1 * 0.036 * scc ** 0.33 * re ** 0.8

            nu_forced = max(nu_lam, nu_turb)
            shv_forced = max(shv_lam, shv_turb)
            shc_forced = max(shc_lam, shc_turb)

            # 4. 自然对流 (Free convection)
            nu_free = 0.54 * pr ** 0.25 * gr ** 0.25
            shv_free = 0.54 * scv ** 0.25 * gr ** 0.25
            shc_free = 0.54 * scc ** 0.25 * gr ** 0.25

            # 5. 合并 regimes
            nu = nu_forced + nu_free
            shv = shv_forced + shv_free
            shc = shc_forced + shc_free

            # 6. 计算导度 (m/s)
            gbh[p, ic, il] = dh * nu / char_len
            gbv[p, ic, il] = dv * shv / char_len
            gbc[p, ic, il] = dc * shc / char_len

            # 7. 转换为 mol/m2/s
            gbh[p, ic, il] *= rhomol[p]
            gbv[p, ic, il] *= rhomol[p]
            gbc[p, ic, il] *= rhomol[p]

        else:
            gbh[p, ic, il] = 0.0
            gbv[p, ic, il] = 0.0
            gbc[p, ic, il] = 0.0
        print("ic =", ic, "ia =", ia)
        print("wind_air =", u_air)
        print("tair_air =", t_air)
        print("gbh =", gbh[p, ic, il])
        print("gbv =", gbv[p, ic, il])
        print("gbc =", gbc[p, ic, il])
        print("Re =", re)
        print("Gr =", gr)
        print("Pr =", pr)
        print("Scv =", scv)
        print("Scc =", scc)
        print("nu_forced =", nu_forced)
        print("nu_free   =", nu_free)


# if __name__ == "__main__":
#     print("\n" + "=" * 50)
#     print("6、叶片边界层模块验证")
#     print("=" * 50)
#     #创建测试实例
#     num_patch = 1
#     nlev = 5
#     numrad = 2
#     nleaf = 2
#     nlevgrnd = 8
#
#
#     ml = MLCanopyType(num_patch, nlev, nleaf, numrad, nlevgrnd)
#
#     ml.dpai = np.ones((num_patch, nlev)) * 0.7
#
#     ml.tref = np.array([298.15])
#     ml.pref = np.array([101325.0])
#     ml.rhomol = np.array([41.0])
#
#     ml.wind = np.ones((num_patch, nlev)) * 1.5
#     ml.tair = np.ones((num_patch, nlev)) * 298.15
#
#     ml.tleaf = np.zeros((num_patch, nlev, nleaf))
#     ml.tleaf[:, :, 0] = 299.15  # sun
#     ml.tleaf[:, :, 1] = 298.15  # shade
#
#     # 输出数组
#     ml.gbh = np.zeros((num_patch, nlev, nleaf))
#     ml.gbv = np.zeros((num_patch, nlev, nleaf))
#     ml.gbc = np.zeros((num_patch, nlev, nleaf))
#     ml.patch_itype[:] = 7
#     Leaf_BoundaryLayer_mod=LeafBoundaryLayerMod(pft_param_file = r"E:/clm-ml_v0/data/pft_params.json")
#     p = 0
#     ic = 2
#     for il in range(nleaf):
#
#         Leaf_BoundaryLayer_mod.leaf_boundary_layer(p, ic, il,ml)
#         print("\n" +"\n" )
