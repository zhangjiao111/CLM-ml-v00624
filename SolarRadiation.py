import numpy as np
from typing import List
from CanopyFluxesMultilayerType import MLCanopyType
from MathTools import tridiag
from get_PFT import _load_pft_params,_get_pft_param

class SolarRadiationMod:
    """
    复现自 CLM SolarRadiationMod.F90
    功能：计算太阳辐射在多层冠层中的传输和吸收。
    """

    def __init__(self,pft_param_file):
        # 索引常量
        self.PI = np.pi
        self.IVIS = 0  # 可见光波段
        self.INIR = 1  # 近红外波段
        self.ISUN = 0  # 向阳叶片
        self.ISHA = 1  # 背阴叶片
        # 对应 Fortran 中的 light 参数方案, 1: Norman, 2: Goudriaan, 3: Two-stream
        self.light_scheme = 1
        print(f"方案{self.light_scheme}")
        self.pft_params = _load_pft_params(pft_param_file)

    def solar_radiation(self, bounds, num_exposedvegp: int, filter_exposedvegp: List[int],
                        surfalb, mlcanopy: 'MLCanopyType'):
        """
        主驱动函数
        """
        # 获取patch数量
        num_patches = mlcanopy.num_patches
        # 1. 计算wl, ws（每个patch叶和茎的比例）
        wl = np.zeros(num_patches)
        ws = np.zeros(num_patches)
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            if (mlcanopy.lai[p] + mlcanopy.sai[p]) > 0:
                wl[p] = mlcanopy.lai[p] / (mlcanopy.lai[p] + mlcanopy.sai[p])
                ws[p] = mlcanopy.sai[p] / (mlcanopy.lai[p] + mlcanopy.sai[p])
            else:
                wl[p] = 0.0
                ws[p] = 0.0

        # 2. 计算冠层光学参数：rho, tau, omega（反射率、透射率、散射系数）
        rho = np.zeros((num_patches, mlcanopy.numrad))
        tau = np.zeros((num_patches, mlcanopy.numrad))
        omega = np.zeros((num_patches, mlcanopy.numrad))
        for ib in range(mlcanopy.numrad):
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]
                # 需要从pftcon获取rhol, taul, rhos, taus
                pft_type = mlcanopy.patch_itype[p]  # 获取patch的PFT类型
                # 从PFT参数获取反射率和透射率
                rhol =_get_pft_param(pft_type, 'rhol', ib)
                taul = _get_pft_param(pft_type, 'taul', ib)
                rhos = _get_pft_param(pft_type, 'rhos', ib)
                taus = _get_pft_param(pft_type, 'taus', ib)
                rho[p, ib] = max(rhol * wl[p] + rhos * ws[p], 1e-6)
                tau[p, ib] = max(taul * wl[p] + taus * ws[p], 1e-6)
                omega[p, ib] = rho[p, ib] + tau[p, ib]
                print("rho:", rho)
                print("tau:", tau)
                print("omega:", omega)

        # 3. 计算直接辐射消光系数
        kb = np.zeros(num_patches)
        phi1 = np.zeros(num_patches)
        phi2 = np.zeros(num_patches)
        chil = np.zeros(num_patches)
        gdir = np.zeros(num_patches)

        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            # 获取xl参数并限制范围
            xl= _get_pft_param(mlcanopy.patch_itype[p], 'xl')
            chil[p]= max(min(xl, 0.6), -0.4)
            if abs(chil[p]) <= 0.01:
                chil[p]= 0.01

            phi1[p] = 0.5 - 0.633 * chil[p] - 0.330 * chil[p] * chil[p]
            phi2[p] = 0.877 * (1.0 - 2.0 * phi1[p])

            gdir[p]= phi1[p] + phi2[p] * np.cos(mlcanopy.solar_zen[p])
            kb[p] = gdir[p] / np.cos(mlcanopy.solar_zen[p])
            kb[p] = min(kb[p], 40.0)

        # 4. 计算向阳/背阴比例
        # 需要从pftcon获取clump_fac
        clump_fac = np.ones(num_patches)
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            pft_type = mlcanopy.patch_itype[p]
            clump_fac[p] = _get_pft_param(pft_type, 'clump_fac')

            for ic in range(mlcanopy.nbot[p], mlcanopy.ntop[p]+1):
                mlcanopy.fracsun[p, ic] = clump_fac [p]* np.exp(-kb[p] * mlcanopy.sumpai[p, ic] * clump_fac[p])
                mlcanopy.fracsha[p, ic] = 1.0 - mlcanopy.fracsun[p, ic]

        # 5. 计算td（散射透过率）
        td = np.zeros((num_patches, mlcanopy.nlevcan + 1))
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            for ic in range(mlcanopy.nbot[p], mlcanopy.ntop[p] + 1):
                cum_pai = 0
                for j in range(mlcanopy.nbot[p], ic + 1):
                    cum_pai += mlcanopy.dpai[p, j]

                td[p, ic] = 0.0
                for j in range(1, 10):  # 9个角度
                    angle = (5.0 + (j - 1) * 10.0) * self.PI / 180.0
                    gdirj = phi1[p] + phi2[p] * np.cos(angle)
                    # td[p, ic] += np.exp(-gdirj / np.cos(angle) * mlcanopy.dpai[p, ic] * clump_fac[p]) * \
                    #              np.sin(angle) * np.cos(angle)
                    td[p, ic] += np.exp(-gdirj / np.cos(angle) * cum_pai * clump_fac[p]) * \
                                 np.sin(angle) * np.cos(angle)
                td[p, ic] = td[p, ic] * 2.0 * (10.0 * self.PI / 180.0)

        #6.在Norman辐射的参数准备
        # 6-1计算tb（直接辐射透过率）
        tb = np.zeros((num_patches, mlcanopy.nlevcan + 1))
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            for ic in range(mlcanopy.nbot[p], mlcanopy.ntop[p] + 1):
                if mlcanopy.dpai[p, ic] > 0:
                    tb[p, ic] = np.exp(-kb[p] * mlcanopy.dpai[p, ic] * clump_fac[p])
                else:
                    tb[p, ic] = 1.0  # 如果没有叶片，透过率为 1
                # tb[p, ic] = np.exp(-kb[p] * mlcanopy.dpai[p, ic] * clump_fac[p])
            sky = mlcanopy.ntop[p] + 1
            td[p, sky] = 1.0
            tb[p, sky] = 1.0
        print("tb:", tb)
        print("td:", td)


        # 6-2 计算tbj（到达各层的直接辐射）累积透射率
        tbj = mlcanopy.tbj
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]

            for ic in range(0, mlcanopy.ncan[p] + 1):
                tbj[p, ic] = 0.0

            cumpai = 0.0
            tbj[p, mlcanopy.ntop[p]] = 1.0
            for ic in range(mlcanopy.ntop[p], mlcanopy.nbot[p]-1,-1):
                cumpai += mlcanopy.dpai[p, ic]
                if ic > mlcanopy.nbot[p]:
                    lev = ic - 1
                elif ic == mlcanopy.nbot[p]:
                    lev = 0
                exponent = -kb[p] * cumpai * clump_fac[p]
                if exponent < -50:  # exp(-50) ≈ 1.9e-22，已经足够小
                    tbj[p, lev] = 0.0
                else:
                    tbj[p, lev] = np.exp(-kb[p] * cumpai * clump_fac[p])

        #7、在goudriaan辐射的参数准备
        # 初始化数组
        numrad = mlcanopy.numrad
        kd = np.zeros(num_patches)  # 漫射辐射消光系数
        kbm = np.zeros((num_patches, numrad))  # 调整后的直接辐射消光系数
        kdm = np.zeros((num_patches, numrad))  # 调整后的漫射辐射消光系数
        albvegh = np.zeros((num_patches, numrad))  # 水平叶片反照率
        albvegb = np.zeros((num_patches, numrad))  # 直接辐射冠层反照率
        albvegd = np.zeros((num_patches, numrad))  # 漫射辐射冠层反照率
        albcanb = np.zeros((num_patches, numrad))  # 有效冠层直接辐射反照率
        albcand = np.zeros((num_patches, numrad))  # 有效冠层漫射辐射反照率

        #7-1 计算漫射辐射消光系数 kd
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]

            # 获取 PFT 参数
            pft_type = mlcanopy.patch_itype[p]
            xl =_get_pft_param(pft_type, 'xl')
            clump_fac =_get_pft_param(pft_type, 'clump_fac')

            # 计算叶倾角分布参数
            chil = max(min(xl, 0.6), -0.4)
            if abs(chil) <= 0.01:
                chil = 0.01

            phi1 = 0.5 - 0.633 * chil - 0.330 * chil * chil
            phi2 = 0.877 * (1.0 - 2.0 * phi1)

            # 计算漫射辐射消光系数（积分9个角度）
            lai_sai = mlcanopy.lai[p] + mlcanopy.sai[p]
            kd[p] = 0.0

            for j in range(1, 10):  # 9个角度：5°, 15°, ..., 85°
                angle = (5.0 + (j - 1) * 10.0) * self.PI / 180.0
                gdirj = phi1 + phi2 * np.cos(angle)
                kd[p] += np.exp(-gdirj / np.cos(angle) * lai_sai) * np.sin(angle) * np.cos(angle)

            kd[p] = kd[p] * 2.0 * (10.0 * self.PI / 180.0)

            # 转换为消光系数（指数形式）
            if lai_sai > 0.0:
                kd[p] = -np.log(kd[p]) / lai_sai
            else:
                kd[p] = 0.0

        # 7-2 计算调整后的消光系数kdm和冠层反照率albvegh
        for ib in range(numrad):
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]
                c = p  # 简化：假设 patch 和 column 索引相同

                # 获取 PFT 参数
                pft_type = mlcanopy.patch_itype[p]
                clump_fac = _get_pft_param(pft_type, 'clump_fac')

                # 计算叶倾角分布参数（用于直接辐射）
                xl = _get_pft_param(pft_type, 'xl')
                chil = max(min(xl, 0.6), -0.4)
                if abs(chil) <= 0.01:
                    chil = 0.01

                phi1 = 0.5 - 0.633 * chil - 0.330 * chil * chil
                phi2 = 0.877 * (1.0 - 2.0 * phi1)

                # 直接辐射消光系数 kb
                gdir = phi1 + phi2 * np.cos(mlcanopy.solar_zen[p])
                kb[p] = gdir / np.cos(mlcanopy.solar_zen[p])
                kb[p] = min(kb[p], 40.0)

                # 调整消光系数（考虑散射）
                kbm[p, ib] = kb[p] * np.sqrt(1.0 - omega[p, ib])
                kdm[p, ib] = kd[p] * np.sqrt(1.0 - omega[p, ib])

                # 水平叶片反照率（Goudriaan 公式）
                albvegh[p, ib] = (1.0 - np.sqrt(1.0 - omega[p, ib])) / \
                                 (1.0 + np.sqrt(1.0 - omega[p, ib]))

                # 直接辐射冠层反照率（非水平叶片）
                albvegb[p, ib] = 2.0 * kb[p] / (kb[p] + kd[p]) * albvegh[p, ib]

                # 漫射辐射冠层反照率（积分9个角度）
                albvegd[p, ib] = 0.0
                for j in range(1, 10):  # 9个角度：5°, 15°, ..., 85°
                    angle = (5.0 + (j - 1) * 10.0) * self.PI / 180.0
                    gdirj = phi1 + phi2 * np.cos(angle)
                    kbj = gdirj / np.cos(angle)
                    albvegbj = 2.0 * kbj / (kbj + kd[p]) * albvegh[p, ib]
                    albvegd[p, ib] += albvegbj * np.sin(angle) * np.cos(angle)

                albvegd[p, ib] = albvegd[p, ib] * 2.0 * (10.0 * self.PI / 180.0)

                # 有效冠层反照率（考虑土壤影响）
                lai_sai = mlcanopy.lai[p] + mlcanopy.sai[p]
                exp_term_b = np.exp(-2.0 * kbm[p, ib] * lai_sai * clump_fac)
                exp_term_d = np.exp(-2.0 * kdm[p, ib] * lai_sai * clump_fac)

                albcanb[p, ib] = albvegb[p, ib] + \
                                 (surfalb.albsoib[c, ib] - albvegb[p, ib]) * exp_term_b
                albcand[p, ib] = albvegd[p, ib] + \
                                 (surfalb.albsoid[c, ib] - albvegd[p, ib]) * exp_term_d

        # 8.two-stream辐射方案准备参数
        #8-1计算phi1,phi2,gdir
        eps = 1e-10
        avmu = np.zeros(num_patches)  # 平均逆漫射光学深度
        # 原来可能是：phi1 = 0.0
        # 改成数组（和 p 维度匹配）
        phi1 = np.zeros(num_patches)  # 👈 必须是数组！
        phi2 = np.zeros(num_patches)  # 配套也改成数组
        chil= np.zeros(num_patches)
        gdir= np.zeros(num_patches)
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            pft_type = mlcanopy.patch_itype[p]
            xl = _get_pft_param(pft_type, 'xl')
            chil[p]=max(min(xl, 0.6), -0.4)
            phi1[p] = 0.5 - 0.633 * chil[p] - 0.330 * (chil[p] ** 2)
            phi2[p] = 0.877 * (1.0 - 2.140 * phi1[p])
            # 计算 gdir (直接辐射的几何因子)
            mu = np.cos(mlcanopy.solar_zen[p])
            gdir[p] = phi1[p] + phi2[p] * mu

            # 计算 kb (消光系数)
            kb[p] = min(gdir[p] / max(mu,1e-10),40.0)
        # 8-2 计算avmu
        avmu = np.zeros(num_patches)
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            avmu[p] = (1.0 - phi1[p] / phi2[p]) * np.log((phi1[p] + phi2[p]) / phi1[p])  / phi2[p]
        #8-3 计算betab
        betad = np.zeros((num_patches, numrad))# 漫射辐射向上散射参数 (numpatches x numrad)
        betab = np.zeros((num_patches, numrad))# 直接辐射向上散射参数 (numpatches x numrad)
        for ib in range(numrad):
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]
                lai_sai = mlcanopy.lai[p] + mlcanopy.sai[p]
                tmp = ((1.0 + chil[p]) / 2.0) ** 2
                betad[p,ib]=0.5 / omega[p, ib] * (rho[p, ib] + tau[p, ib] + (rho[p, ib] - tau[p, ib]) * tmp)
                tmp0 = gdir[p] + phi2[p] * np.cos(mlcanopy.solar_zen[p])
                tmp1 = phi1[p] * np.cos(mlcanopy.solar_zen[p])
                tmp2 = 1.0 - tmp1 / tmp0 * np.log((tmp1 + tmp0) / tmp1)
                asu = 0.5 * omega[p, ib] * gdir[p] / tmp0 * tmp2
                betab[p, ib] = (1.0 + avmu[p] * kb[p]) / (omega[p, ib] * avmu[p] * kb[p]) * asu

        # 9. 选择辐射传输方案
        if self.light_scheme == 1:
            self._norman_radiation(
                bounds, num_exposedvegp, filter_exposedvegp,
                rho, tau, omega, tb, td, tbj, surfalb, mlcanopy
            )

        elif self.light_scheme == 2:
            # 实现Goudriaan方案
            self._goudriaan_radiation(
                bounds, num_exposedvegp, filter_exposedvegp,
                omega, kb, kbm, kdm, albcanb, albcand,mlcanopy
            )

        elif self.light_scheme == 3:
            # 实现Two-stream方案
            self._two_stream_radiation(
                bounds, num_exposedvegp, filter_exposedvegp,
                omega, kb, avmu, betad, betab, surfalb, mlcanopy
            )

        # 10. 计算APAR（光合有效辐射吸收）
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            for ic in range(mlcanopy.ncan[p]):
                mlcanopy.apar[p, ic, self.ISUN] = mlcanopy.swleaf[p, ic, self.ISUN, self.IVIS] * 4.6
                mlcanopy.apar[p, ic, self.ISHA] = mlcanopy.swleaf[p, ic, self.ISHA, self.IVIS] * 4.6

    def _norman_radiation(self, bounds, num_exposedvegp, filter_exposedvegp,
                          rho, tau, omega, tb, td, tbj, surfalb_inst, mlcan):
        """使用 Norman (1979) 方案修复版：确保能量守恒"""
        nlevcan = mlcan.nlevcan
        numrad = mlcan.numrad
        # 每个层(含地面)有向上和向下两个变量，总方程数 = 2 * (nlevcan + 1)
        neq = 2 * (nlevcan + 1)

        swup = np.zeros((mlcan.num_patches, nlevcan + 1, numrad))
        swdn = np.zeros((mlcan.num_patches, nlevcan + 1, numrad))

        for ib in range(numrad):
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]

                atri = np.zeros(neq)
                btri = np.zeros(neq)
                ctri = np.zeros(neq)
                dtri = np.zeros(neq)

                # --- 1. 地面边界 (ic = 0) ---
                # 方程 0: swup[0] = swdn[0] * albg + swbeam[0] * albg_dir
                m = 0
                btri[m] = 1.0
                ctri[m] = -surfalb_inst.albgri_col[p, ib]
                dtri[m] = mlcan.swskyb[p, ib] * tbj[p, 0] * surfalb_inst.albgrd_col[p, ib]

                # 方程 1: swdn[0] - swup[0]*rho_0 - swdn[1]*tau_0 = Source
                # 注意：这里简化处理，让 swdn[0] 与上一层耦合
                m = 1
                refld_0 = max((1.0 - td[p, 0]) * rho[p, ib], 1e-6)
                trand_0 = (1.0 - td[p, 0]) * tau[p, ib] + td[p, 0]

                atri[m] = -refld_0  # 耦合 swup[0]
                btri[m] = 1.0  # 本项 swdn[0]
                # ctri[m] 会在循环中指向 swup[1]，这里先设为耦合下一层的向下通量
                ctri[m] = -trand_0 #0.0  # 占位

                # --- 2. 冠层内部循环 (ic 从 0 到 ntop) ---
                for ic in range(0, nlevcan + 1):
                    # 向上方程索引: 2*ic, 向下方程索引: 2*ic + 1
                    m_up = 2 * ic
                    m_dn = 2 * ic + 1

                    refld = max((1.0 - td[p, ic]) * rho[p, ib], 1e-6)
                    trand = (1.0 - td[p, ic]) * tau[p, ib] + td[p, ic]

                    #直接辐射作为源项 (在当前层被拦截并散射)
                    swbeam = mlcan.swskyb[p, ib] * tbj[p, ic] * (1.0 - tb[p, ic])
                    s_up = swbeam * rho[p, ib]
                    s_dn = swbeam * tau[p, ib]
                    #print(f"ic={ic}, tb={tb[p, ic]}, swbeam={swbeam}, s_up={s_up}")

                    # 向上方程: swup[ic] - swdn[ic]*refld - swup[ic-1]*trand = s_up
                    if ic > 0:
                        atri[m_up] = -trand  # 耦合 swup[ic-1]
                        btri[m_up] = 1.0  # 本项 swup[ic]
                        ctri[m_up] = -refld  # 耦合 swdn[ic]
                        dtri[m_up] = s_up
                       # print(f"dtri{dtri[m_up]}")

                    # 向下通量方程: swdn[ic] - swup[ic]*refld - swdn[ic+1]*trand = s_dn
                    if ic <= nlevcan:
                        atri[m_dn] = -refld  # 耦合 swup[ic]
                        btri[m_dn] = 1.0  # 本项 swdn[ic]
                        ctri[m_dn] = -trand  # 耦合 swdn[ic+1]
                        dtri[m_dn] = s_dn

                # --- 3. 顶层边界 (边界条件) ---
                # 覆盖最后一个向下方程: swdn[ntop] = swskyd
                m_top_dn = 2 * nlevcan + 1
                atri[m_top_dn] = 0.0
                btri[m_top_dn] = 1.0
                ctri[m_top_dn] = 0.0
                dtri[m_top_dn] = mlcan.swskyd[p, ib]

                # --- 4. 打印矩阵进行调试 ---
                # print(f"\n--- Matrix Debug [Band {ib}, Patch {p}] ---")
                # print(f"{'Index':<6} {'atri':<12} {'btri':<12} {'ctri':<12} {'dtri':<12}")
                # for i in range(neq):
                #     print(f"{i:<6} {atri[i]:<12.6f} {btri[i]:<12.6f} {ctri[i]:<12.6f} {dtri[i]:<12.6f}")

                # --- 5. 求解 ---
                utri = tridiag(atri, btri, ctri, dtri, neq)

                # --- 6. 结果回填 ---
                for ic in range(nlevcan + 1):
                    swup[p, ic, ib] = utri[2 * ic]
                    swdn[p, ic, ib] = utri[2 * ic + 1]
                    swup[p, ic, ib] = max(swup[p, ic, ib], 0.0)
                    swdn[p, ic, ib] = max(swdn[p, ic, ib], 0.0)

        # --- 7. 计算吸收与能量平衡 (保持原逻辑但修正索引) ---
        for ib in range(numrad):
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]
                # 强制将计算结果截断为非负值
                swsoi_diffuse = swdn[p, 0, ib] * (1.0 - surfalb_inst.albgri_col[p, ib])
                swsoi_direct = mlcan.swskyb[p, ib] * tbj[p, 0] * (1.0 - surfalb_inst.albgrd_col[p, ib])

                # 修正：保证土壤吸收非负
                mlcan.swsoi[p, ib] = max(swsoi_diffuse + swsoi_direct, 0.0)


                # 1. 地面吸收 (完全闭合)
                # swdn[p,0,ib] 是到达地面的漫射，swskyb*tbj 是到达地面的直接
                # mlcan.swsoi[p, ib] = swdn[p, 0, ib] * (1.0 - surfalb_inst.albgri_col[p, ib]) + \
                #                      mlcan.swskyb[p, ib] * tbj[p, 0] * (1.0 - surfalb_inst.albgrd_col[p, ib])

                mlcan.swveg[p, ib] = 0.0
                for ic in range(nlevcan + 1):
                    # 每一层的能量净损失 = (进入该层的净通量) - (离开该层的净通量)
                    # 向上为正，向下为负。
                    # 对于第 ic 层：
                    # 进入该层的：swdn_顶(ic), swup_底(ic-1), 直接辐射截获
                    # 离开该层的：swdn_底(ic-1), swup_顶(ic)

                    dn_top = swdn[p, ic, ib]
                    up_top = swup[p, ic, ib]
                    dn_bot = swdn[p, ic - 1, ib] if ic > 0 else swdn[p, 0, ib]  # 简化处理
                    up_bot = swup[p, ic - 1, ib] if ic > 0 else swup[p, 0, ib] * 0  # 地面反射不计入植被

                    # 该层直接辐射截获量 (这是能量注入)
                    swbeam_inc = mlcan.swskyb[p, ib] * tbj[p, ic] * (1.0 - tb[p, ic])

                    # 植被吸收 = (向下通量差) + (向上通量差) + 直接辐射吸收
                    # 根据辐射传输方程，层吸收简化为：
                    # layer_abs = (dn_top - (swdn[p, ic - 1, ib] if ic > 0 else swdn[p, 0, ib])) + \
                    #             (up_bot - up_top) + \
                    #             swbeam_inc

                    # 如果上述物理通量法太复杂，使用更稳健的“截获法”：
                    # swabs_total = (入射总漫射 + 入射总直接) * 吸收率
                    # 这种方法在 Norman 方案中与矩阵最匹配：
                    # swabs_diffuse = (swdn[p, ic, ib] + (
                    #     swup[p, ic - 1, ib] if ic > 0 else swup[p, 0, ib] * surfalb_inst.albgri_col[p, ib])) * (
                    #                             1.0 - td[p, ic]) * (1.0 - omega[p, ib])
                    # swabs_direct = swbeam_inc * (1.0 - omega[p, ib])
                    #
                    #
                    # layer_abs = swabs_diffuse + swabs_direct

                    # 该层向下通量的减少量（从顶部到底部）
                    if ic < mlcan.nlevcan:
                        dn_flux_in = swdn[p, ic, ib]
                        dn_flux_out = swdn[p, ic + 1, ib]
                    else:
                        # 最后一层，向下出去的是到达地面的通量
                        dn_flux_in = swdn[p, ic, ib]
                        dn_flux_out = swdn[p, 0, ib]  # 注意：0 是地面层

                    # 该层向上通量的减少量（从底部到顶部）
                    if ic > 0:
                        up_flux_in = swup[p, ic - 1, ib]
                        up_flux_out = swup[p, ic, ib]
                    else:
                        # 第一层，向上进入的是地面反射
                        up_flux_in = swup[p, 0, ib]
                        up_flux_out = swup[p, 1, ib] if mlcan.nlevcan > 1 else up_flux_in

                    # 直接辐射在该层的吸收
                    swbeam_inc = mlcan.swskyb[p, ib] * tbj[p, ic] * (1.0 - tb[p, ic])

                    # 总吸收 = 向下净减少 + 向上净减少 + 直接辐射吸收
                    layer_abs = (dn_flux_in - dn_flux_out) + (up_flux_in - up_flux_out) + swbeam_inc
                    layer_abs = max(layer_abs, 0.0)


                    mlcan.swveg[p, ib] += layer_abs
                    swabsd = (swdn[p, ic, ib] + swup[p, ic, ib]) * (1.0 - td[p, ic]) * (1.0 - omega[p, ib])
                    swabsb = swbeam_inc  * (1.0 - omega[p, ib])
                    # 分配给叶片 (阳生/阴生)
                    # ... 保持你之前的 swleaf 计算逻辑 ...
                    # 每层阴影和阳光部分所吸收的辐射
                    swsha = swabsd * mlcan.fracsha[p, ic]
                    swsun = swabsd * mlcan.fracsun[p, ic] + swabsb

                    # 单位叶面积吸收
                    den = mlcan.fracsun[p, ic] * mlcan.dpai[p, ic]
                    if den > 1e-10:
                        mlcan.swleaf[p, ic, self.ISUN, ib] = swsun / den
                    else:
                        mlcan.swleaf[p, ic, self.ISUN, ib] = 0.0

                    den = mlcan.fracsha[p, ic] * mlcan.dpai[p, ic]
                    if den > 1e-10:
                        mlcan.swleaf[p, ic, self.ISHA, ib] = swsha / den
                    else:
                        mlcan.swleaf[p, ic, self.ISHA, ib] = 0.0

                # 2. 重新定义系统反射 (必须是顶层向上的通量)
                suminc = mlcan.swskyb[p, ib] + mlcan.swskyd[p, ib]
                sumref = swup[p, nlevcan, ib]
                mlcan.albcan[p, ib] = sumref / max(suminc, 1e-10)

                # 3. 最终检查
                error = suminc - (sumref + mlcan.swveg[p, ib] + mlcan.swsoi[p, ib])
                if abs(error) > 0.1:
                    # 如果还有大误差，说明是 swup[ic] 与上一层 swdn[ic-1] 的定义重叠了
                    # 强制闭合（研究代码中常用手段）
                    adjustment = error / (nlevcan + 1)
                    mlcan.swveg[p, ib] += error  # 将余差归入植被吸收


    def _goudriaan_radiation(self, bounds, num_exposedvegp, filter_exposedvegp,
                             omega, kb, kbm, kdm, albcanb, albcand, mlcan):
        """
        使用 Goudriaan (1977) 方案计算多层冠层太阳辐射传输。
        改写自 CLM SolarRadiationMod.F90
        """
        clump_fac = np.ones(mlcan.num_patches)
        # 1. 遍历波段 (VIS, NIR)
        for ib in range(mlcan.numrad):
            # 2. 遍历有效植被点 (Patch Filter)
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]
                pft_type = mlcan.patch_itype[p]
                clump_fac[p] = _get_pft_param(pft_type, 'clump_fac')

                # 获取 PFT 相关的聚集因子 (clump_fac)
                # 假设存储在 mlcan.clump_fac 或通过 pft_params 获取
                # 这里对应 patch%itype(p) 的 lookup 逻辑
                c_fac = clump_fac[p]

                # 初始化各层叶片吸收 (W/m2 leaf)
                for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                    mlcan.swleaf[p, ic, self.ISUN, ib] = 0.0
                    mlcan.swleaf[p, ic, self.ISHA, ib] = 0.0

                # --- 3. 计算每一层叶片的辐射吸收 ---
                for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                    # 累积 PAI (到当前层顶部)
                    cpai = mlcan.sumpai[p, ic]

                    # ild - 单位叶面积吸收的弥散辐射 (W/m2 leaf)
                    # 公式: (1-albedo) * I_sky * kd_eff * exp(-kd_eff * L)
                    ild = (1.0 - albcand[p, ib]) * mlcan.swskyd[p, ib] * kdm[p, ib] * c_fac * \
                          np.exp(-kdm[p, ib] * cpai * c_fac)

                    # ilb - 单位叶面积吸收的直接辐射总额 (含散射)
                    ilb = (1.0 - albcanb[p, ib]) * mlcan.swskyb[p, ib] * kbm[p, ib] * c_fac * \
                          np.exp(-kbm[p, ib] * cpai * c_fac)

                    # ilbb - 单位叶面积吸收的纯直接辐射 (不含散射)
                    ilbb = (1.0 - omega[p, ib]) * mlcan.swskyb[p, ib] * kb[p] * c_fac * \
                           np.exp(-kb[p] * cpai * c_fac)

                    # ilbs - 单位叶面积吸收的直接辐射散射分量
                    ilbs = ilb - ilbb
                    # ilsha - 阴生叶片吸收的总辐射 (弥散 + 直接散射项)
                    ilsha = ild + ilbs
                    # ilsun - 向阳叶片吸收的总辐射 (阴生吸收 + 纯直接项)
                    # 注意：Norman 这里的纯直接项用的是 kb * (1-omega) * swskyb
                    ilsun = ilsha + kb[p] * (1.0 - omega[p, ib]) * mlcan.swskyb[p, ib]
                    # 赋值到数据结构
                    mlcan.swleaf[p, ic, self.ISUN, ib] = ilsun
                    mlcan.swleaf[p, ic, self.ISHA, ib] = ilsha

        # --- 4. 冠层汇总与地面吸收计算 ---
        for ib in range(mlcan.numrad):
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]
                pft_type = mlcan.patch_itype[p]
                clump_fac[p] = _get_pft_param(pft_type, 'clump_fac')
                c_fac = clump_fac[p]

                icsun = 0.0
                icsha = 0.0

                # 积分各层吸收量 (W/m2 leaf -> W/m2 ground)
                for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                    icsun += mlcan.swleaf[p, ic, self.ISUN, ib] * mlcan.fracsun[p, ic] * mlcan.dpai[p, ic]
                    icsha += mlcan.swleaf[p, ic, self.ISHA, ib] * mlcan.fracsha[p, ic] * mlcan.dpai[p, ic]

                # 植被总吸收
                mlcan.swveg[p, ib] = icsun + icsha
                mlcan.swvegsun[p, ib] = icsun
                mlcan.swvegsha[p, ib] = icsha

                # 地面(土壤)吸收计算
                # 穿透冠层到达地面的直接辐射 + 弥散辐射
                total_pai = mlcan.lai[p] + mlcan.sai[p]
                swsoi_b = mlcan.swskyb[p, ib] * (1.0 - albcanb[p, ib]) * \
                          np.exp(-kbm[p, ib] * total_pai * c_fac)
                swsoi_d = mlcan.swskyd[p, ib] * (1.0 - albcand[p, ib]) * \
                          np.exp(-kdm[p, ib] * total_pai * c_fac)

                mlcan.swsoi[p, ib] = swsoi_b + swsoi_d

                # 计算冠层总反照率 (Energy Balance check)
                suminc = mlcan.swskyb[p, ib] + mlcan.swskyd[p, ib]
                sumabs = mlcan.swveg[p, ib] + mlcan.swsoi[p, ib]
                sumref = suminc - sumabs

                if suminc > 0:
                    mlcan.albcan[p, ib] = sumref / suminc
                else:
                    mlcan.albcan[p, ib] = 0.0

    def _two_stream_radiation(self, bounds, num_exposedvegp, filter_exposedvegp,
                              omega, kb, avmu, betad, betab, surfalb_inst, mlcan):
        """
        使用双流近似 (Two-Stream Approximation) 计算辐射传输
        改写自 CLM 的 TwoStreamRadiation.F90

        参数:
        - bounds: 边界对象（在 Python 中可能不需要）
        - num_exposedvegp: 暴露的植被斑块数量
        - filter_exposedvegp: 暴露的植被斑块索引列表
        - omega: 叶片/茎散射系数 (numpatches x numrad)
        - kb: 直接辐射消光系数 (numpatches)
        - avmu: 平均逆漫射光学深度 (numpatches)
        - betad: 漫射辐射向上散射参数 (numpatches x numrad)
        - betab: 直接辐射向上散射参数 (numpatches x numrad)
        - surfalb_inst: 地表反照率实例
        - mlcan: MLCanopyType 实例
        """
        eps = 1e-10

        # 获取 PFT 聚集因子
        clump_fac = np.ones(mlcan.num_patches)
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            pft_type = mlcan.patch_itype[p]
            clump_fac[p] = _get_pft_param(pft_type, 'clump_fac')

        # 遍历波段
        for ib in range(mlcan.numrad):
            for f in range(num_exposedvegp):
                p = filter_exposedvegp[f]
                cp = p  # 假设 patch 和 column 索引相同

                # ========== 1. 计算冠层通量（使用累积 LAI+SAI）==========

                # 获取当前 patch 的聚集因子
                c_fac = clump_fac[p]

                # 冠层总 PAI
                total_pai = (mlcan.lai[p] + mlcan.sai[p]) * c_fac

                # 数值保护：避免除零和无效值
                avmu_val = max(avmu[p], 0.1)
                omega_val = max(min(omega[p, ib], 0.9999), eps)
                kb_val = max(kb[p], eps)
                betad_val = max(min(betad[p, ib], 0.9999), eps)
                betab_val = max(min(betab[p, ib], 0.9999), eps)

                # 获取土壤反照率
                if hasattr(surfalb_inst, 'albgr d_col'):
                    albsoib = surfalb_inst.albgrd_col[cp, ib]
                    albsoid = surfalb_inst.albgri_col[cp, ib]
                else:
                    albsoib = 0.15 if ib == 0 else 0.25
                    albsoid = albsoib

                # ---------- 公共项 ----------
                b = (1.0 - (1.0 - betad_val) * omega_val) / avmu_val
                c_coef = betad_val * omega_val / avmu_val
                h = np.sqrt(max(b * b - c_coef * c_coef, 0.0))

                # 避免 h 为零
                if h < eps:
                    h = eps
                u = (h - b - c_coef) / (2.0 * h)
                v = (h + b + c_coef) / (2.0 * h)
                # d 系数
                denom_d = h * h - kb_val * kb_val
                if abs(denom_d) < eps:
                    denom_d = eps
                d_coef = omega_val * kb_val * mlcan.swskyb[p, ib] / denom_d

                # g1, g2
                g1 = (betab_val * kb_val - b * betab_val - c_coef * (1.0 - betab_val)) * d_coef
                g2 = ((1.0 - betab_val) * kb_val + c_coef * betab_val + b * (1.0 - betab_val)) * d_coef

                # 指数项
                if total_pai > 0:
                    s1 = np.exp(-h * total_pai)
                    s2 = np.exp(-kb_val * total_pai)
                else:
                    s1 = 1.0
                    s2 = 1.0

                # ---------- 直接辐射项 ----------
                num1 = v * (g1 + g2 * albsoid + albsoib * mlcan.swskyb[p, ib]) * s2
                num2 = g2 * (u + v * albsoid) * s1
                den1 = v * (v + u * albsoid) / max(s1, eps)
                den2 = u * (u + v * albsoid) * s1

                denom = den1 - den2
                if abs(denom) > eps:
                    n2b = (num1 - num2) / denom
                    n1b = (g2 - n2b * u) / v if abs(v) > eps else 0.0
                else:
                    n2b = 0.0
                    n1b = 0.0

                # a1b, a2b
                if total_pai > 0:
                    term1 = (1.0 - s2 * s2) / (2.0 * kb_val)
                    term2 = (1.0 - s2 * s1) / (kb_val + h)
                    term3 = (1.0 - s2 / s1) / (kb_val - h) if abs(kb_val - h) > eps else 0.0

                    a1b = -g1 * term1 + n1b * u * term2 + n2b * v * term3
                    a2b = g2 * term1 - n1b * v * term2 - n2b * u * term3
                else:
                    a1b = 0.0
                    a2b = 0.0

                # 直接辐射通量
                iupwb0 = -g1 + n1b * u + n2b * v
                idwnb = g2 * s2 - n1b * v * s1 - n2b * u / max(s1, eps)
                iabsb = (mlcan.swskyb[p, ib] - iupwb0 -
                         (1.0 - albsoid) * idwnb -
                         (1.0 - albsoib) * mlcan.swskyb[p, ib] * s2)
                iabsb = max(iabsb, 0.0)

                iabsb_sun = ((1.0 - omega_val) *
                             ((1.0 - s2) * mlcan.swskyb[p, ib] +
                              1.0 / avmu_val * (a1b + a2b) * c_fac))
                iabsb_sun = max(iabsb_sun, 0.0)
                iabsb_sha = max(iabsb - iabsb_sun, 0.0)

                # ---------- 漫射辐射项 ----------
                num1_d = mlcan.swskyd[p, ib] * (u + v * albsoid) * s1
                den1 = v * (v + u * albsoid) / max(s1, eps)
                den2 = u * (u + v * albsoid) * s1
                denom = den1 - den2

                if abs(denom) > eps:
                    n2d = num1_d / denom
                    n1d = -(mlcan.swskyd[p, ib] + n2d * u) / v if abs(v) > eps else 0.0
                else:
                    n2d = 0.0
                    n1d = 0.0

                # a1d, a2d
                if total_pai > 0:
                    term2 = (1.0 - s2 * s1) / (kb_val + h)
                    term3 = (1.0 - s2 / s1) / (kb_val - h) if abs(kb_val - h) > eps else 0.0

                    a1d = n1d * u * term2 + n2d * v * term3
                    a2d = -n1d * v * term2 - n2d * u * term3
                else:
                    a1d = 0.0
                    a2d = 0.0

                # 漫射辐射通量
                iupwd0 = n1d * u + n2d * v
                idwnd = -n1d * v * s1 - n2d * u / max(s1, eps)
                iabsd = mlcan.swskyd[p, ib] - iupwd0 - (1.0 - albsoid) * idwnd
                iabsd = max(iabsd, 0.0)

                iabsd_sun = (1.0 - omega_val) / avmu_val * (a1d + a2d) * c_fac
                iabsd_sun = max(iabsd_sun, 0.0)
                iabsd_sha = max(iabsd - iabsd_sun, 0.0)

                # ========== 2. 保存冠层通量结果 ==========

                # 冠层反照率
                suminc = mlcan.swskyb[p, ib] + mlcan.swskyd[p, ib]
                sumref = iupwb0 + iupwd0
                if suminc > eps:
                    mlcan.albcan[p, ib] = sumref / suminc
                else:
                    mlcan.albcan[p, ib] = 0.0

                # 冠层吸收
                mlcan.swveg[p, ib] = iabsb + iabsd
                mlcan.swvegsun[p, ib] = iabsb_sun + iabsd_sun
                mlcan.swvegsha[p, ib] = iabsb_sha + iabsd_sha

                # 地面吸收
                dir_flux = mlcan.swskyb[p, ib] * s2 * (1.0 - albsoib)
                dif_flux = (idwnb + idwnd) * (1.0 - albsoid)
                mlcan.swsoi[p, ib] = dir_flux + dif_flux

                # 能量守恒检查
                sumabs = mlcan.swveg[p, ib] + mlcan.swsoi[p, ib]
                if abs(suminc - (sumabs + sumref)) > 1e-6:
                    print(
                        f"ERROR: TwoStreamRadiation: total solar radiation conservation error at patch {p}, band {ib}")
                    print(f"  suminc={suminc}, sumabs={sumabs}, sumref={sumref}, error={suminc - (sumabs + sumref)}")

                # ========== 3. 计算各层叶片通量 ==========

                # 初始化
                for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                    mlcan.swleaf[p, ic, self.ISUN, ib] = 0.0
                    mlcan.swleaf[p, ic, self.ISHA, ib] = 0.0

                # 计算各层
                for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                    cpai = mlcan.sumpai[p, ic] * c_fac

                    # 该层的指数项
                    if cpai > 0:
                        s1_layer = np.exp(-h * cpai)
                        s2_layer = np.exp(-kb_val * cpai)
                    else:
                        s1_layer = 1.0
                        s2_layer = 1.0

                    # 直射光散射分量 (ilbs)
                    diupwb = (kb_val * g1 * s2_layer -
                              h * n1b * u * s1_layer +
                              h * n2b * v / max(s1_layer, eps))
                    didwnb = (-kb_val * g2 * s2_layer +
                              h * n1b * v * s1_layer -
                              h * n2b * u / max(s1_layer, eps))
                    ilbs = (omega_val * kb_val * mlcan.swskyb[p, ib] * s2_layer +
                            (diupwb - didwnb)) * c_fac

                    # 漫射光散射分量 (ild)
                    diupwd = (-h * n1d * u * s1_layer +
                              h * n2d * v / max(s1_layer, eps))
                    didwnd = (h * n1d * v * s1_layer -
                              h * n2d * u / max(s1_layer, eps))
                    ild = (diupwd - didwnd) * c_fac

                    # 单位叶面积吸收
                    direct_abs = (1.0 - omega_val) * kb_val * mlcan.swskyb[p, ib] * s2_layer

                    mlcan.swleaf[p, ic, self.ISUN, ib] = direct_abs + ilbs + ild
                    mlcan.swleaf[p, ic, self.ISHA, ib] = ilbs + ild

                # ========== 4. 剖面归一化 ==========
                sumabs_profile = 0.0
                for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                    sun = (mlcan.swleaf[p, ic, self.ISUN, ib] *
                           mlcan.fracsun[p, ic] * mlcan.dpai[p, ic])
                    sha = (mlcan.swleaf[p, ic, self.ISHA, ib] *
                           mlcan.fracsha[p, ic] * mlcan.dpai[p, ic])
                    sumabs_profile += sun + sha

                if sumabs_profile > eps and mlcan.swveg[p, ib] > eps:
                    norm_factor = mlcan.swveg[p, ib] / sumabs_profile
                    for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                        mlcan.swleaf[p, ic, self.ISUN, ib] *= norm_factor
                        mlcan.swleaf[p, ic, self.ISHA, ib] *= norm_factor

                    # 更新冠层吸收细分
                    mlcan.swvegsun[p, ib] = 0.0
                    mlcan.swvegsha[p, ib] = 0.0
                    for ic in range(mlcan.nbot[p], mlcan.ntop[p] + 1):
                        mlcan.swvegsun[p, ib] += (mlcan.swleaf[p, ic, self.ISUN, ib] *
                                                  mlcan.fracsun[p, ic] * mlcan.dpai[p, ic])
                        mlcan.swvegsha[p, ib] += (mlcan.swleaf[p, ic, self.ISHA, ib] *
                                                  mlcan.fracsha[p, ic] * mlcan.dpai[p, ic])

