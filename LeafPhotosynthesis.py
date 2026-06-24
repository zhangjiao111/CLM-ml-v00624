# LeafPhotosynthesis.py
import numpy as np

from MathTools import hybrid, quadratic
from WaterVapor import sat_vap
from get_PFT import _load_pft_params, _get_pft_param


class LeafPhotosynthesisMod:
    def __init__(
        self,
        pft_param_file,
        gstyp=0,
        use_colim=False,
        use_acclim=False,
    ):
        self.pft_params = _load_pft_params(pft_param_file)

        self.gstyp = gstyp
        self.use_colim = use_colim
        self.use_acclim = use_acclim

        self.tfrz = 273.15
        self.rgasc = 8.314
        self.vpd_min = 100.0

        # 25C biochemical constants
        self.kc25 = 404.9
        self.ko25 = 278.4
        self.cp25_base = 42.75

        # activation energy
        self.kcha = 79430.0
        self.koha = 36380.0
        self.cpha = 37830.0
        self.vcmaxha = 65330.0
        self.jmaxha = 43540.0
        self.rdha = 46390.0

        # high-temp inhibition
        self.vcmaxhd = 150000.0
        self.jmaxhd = 150000.0
        self.rdhd = 150000.0
        self.vcmaxse = 490.0
        self.jmaxse = 490.0
        self.rdse = 490.0

        self.vcmaxc = self.fth25(self.vcmaxhd, self.vcmaxse)
        self.jmaxc = self.fth25(self.jmaxhd, self.jmaxse)
        self.rdc = self.fth25(self.rdhd, self.rdse)

        self.qe_c4 = 0.05
        self.phi_psii = 0.70
        self.theta_j = 0.90

        # 这些是每次 leaf_photosynthesis 内部更新的临时变量
        self.kc = None
        self.ko = None
        self.cp = None
        self.vcmax = None
        self.jmax = None
        self.je = None
        self.rdleaf = None
        self.kp = None
        self.g0 = None
        self.g1 = None
        self.ceair = None
        self.esat = None

    def photosynthesis_param(self, p, mlcanopy):
        """
        对应 Fortran PhotosynthesisParam。
        当前 Python 版本多数参数在 __init__ 中设置。
        这里主要根据 o2ref 修正 cp25。
        """
        o2ref = mlcanopy.o2ref[p]
        if not np.isfinite(o2ref) or o2ref <= 0.0:
            o2ref = 210.0
            mlcanopy.o2ref[p] = o2ref

        sco = 0.5 * 0.209 / (self.cp25_base * 1.0e-6)
        self.cp25 = 0.5 * o2ref / sco * 1000.0

    def leaf_photosynthesis(self, p, ic, il, mlcanopy):
        """
        对应 Fortran LeafPhotosynthesis(p, ic, il, mlcanopy_inst)
        """

        if mlcanopy.dpai[p, ic] <= 0.0:
            self._zero_leaf_outputs(p, ic, il, mlcanopy)
            return
        offset = int(getattr(mlcanopy, "air_index_offset", 0))
        ia = min(ic + offset, int(mlcanopy.ncan[p]))

        self.photosynthesis_param(p, mlcanopy)

        pft_type = int(mlcanopy.patch_itype[p])

        c3psn = self._pft(pft_type, "c3psn", default=1.0)
        g0opt = self._pft(pft_type, "g0opt", default=0.01)
        g1opt = self._pft(pft_type, "g1opt", default=4.0)

        btran = mlcanopy.btran[p]
        if not np.isfinite(btran):
            btran = 1.0
            mlcanopy.btran[p] = btran

        tleaf = mlcanopy.tleaf[p, ic, il]

        vcmax25 = self._safe(mlcanopy.vcmax25[p, ic], 50.0)
        jmax25 = self._safe(mlcanopy.jmax25[p, ic], 1.67 * vcmax25)
        rd25 = self._safe(mlcanopy.rd25[p, ic], 0.015 * vcmax25)
        kp25 = self._safe(mlcanopy.kp25[p, ic], 0.0)

        # C3 temperature response
        self.kc = self.kc25 * self.ft(tleaf, self.kcha)
        self.ko = self.ko25 * self.ft(tleaf, self.koha)
        self.cp = self.cp25 * self.ft(tleaf, self.cpha)

        self.vcmax = (
            vcmax25
            * self.ft(tleaf, self.vcmaxha)
            * self.fth(tleaf, self.vcmaxhd, self.vcmaxse, self.vcmaxc)
        )

        self.jmax = (
            jmax25
            * self.ft(tleaf, self.jmaxha)
            * self.fth(tleaf, self.jmaxhd, self.jmaxse, self.jmaxc)
        )

        self.rdleaf = (
            rd25
            * self.ft(tleaf, self.rdha)
            * self.fth(tleaf, self.rdhd, self.rdse, self.rdc)
        )

        # C4 temperature response
        if int(round(c3psn)) == 0:
            self.vcmax = vcmax25 * 2.0 ** ((tleaf - (self.tfrz + 25.0)) / 10.0)
            self.vcmax /= 1.0 + np.exp(0.2 * ((self.tfrz + 15.0) - tleaf))
            self.vcmax /= 1.0 + np.exp(0.3 * (tleaf - (self.tfrz + 40.0)))

            self.rdleaf = rd25 * 2.0 ** ((tleaf - (self.tfrz + 25.0)) / 10.0)
            self.rdleaf /= 1.0 + np.exp(1.3 * (tleaf - (self.tfrz + 55.0)))

        self.kp = kp25 * 2.0 ** ((tleaf - (self.tfrz + 25.0)) / 10.0)

        # soil water stress
        if self.gstyp == 0:
            self.vcmax *= btran
            self.g0 = g0opt
        elif self.gstyp == 1:
            self.vcmax *= btran
            self.g0 = max(g0opt * btran, 1.0e-6)
        else:
            self.g0 = g0opt

        self.g1 = g1opt

        mlcanopy.rd[p, ic, il] = self.rdleaf

        self.esat, _ = sat_vap(tleaf)
        eair = mlcanopy.eair[p, ia]
        if not np.isfinite(eair):
            eair = 0.7 * self.esat
            mlcanopy.eair[p, ia] = eair

        self.ceair = min(max(eair, 0.20 * self.esat), self.esat)

        # Electron transport
        apar = self._safe(mlcanopy.apar[p, ic, il], 0.0)
        qabs = 0.5 * self.phi_psii * apar

        try:
            r1, r2 = quadratic(self.theta_j, -(qabs + self.jmax), qabs * self.jmax)
            self.je = min(r1, r2)
        except Exception:
            self.je = 0.0

        # Ci iteration
        cair = self._safe(mlcanopy.cair[p, ia], self._safe(mlcanopy.co2ref[p], 400.0))
        mlcanopy.cair[p, ia] = cair

        if self.gstyp <= 1:
            ci0 = 0.7 * cair if int(round(c3psn)) == 1 else 0.4 * cair
            ci1 = ci0 * 0.99

            mlcanopy.ci[p, ic, il] = hybrid(
                self.ci_func,
                ci0,
                ci1,
                0.1,
                args=(p, ic, il, mlcanopy),
            )
        else:
            mlcanopy.ci[p, ic, il] = self.ci_func_gs(p, ic, il, mlcanopy)

        if mlcanopy.gs[p, ic, il] < 0.0:
            raise RuntimeError("LeafPhotosynthesisMod: negative stomatal conductance")

        # humidity and VPD at leaf surface
        gbv = max(mlcanopy.gbv[p, ic, il], 1.0e-12)
        gs = max(mlcanopy.gs[p, ic, il], 1.0e-12)

        hs = (gbv * eair + gs * self.esat) / ((gbv + gs) * self.esat)
        hs = min(max(hs, 0.0), 1.0)

        mlcanopy.hs[p, ic, il] = hs
        mlcanopy.vpd[p, ic, il] = max(self.esat - hs * self.esat, 0.1)

    def ci_func(self, ci_val, p, ic, il, mlcanopy):
        """
        对应 Fortran CiFunc。
        MathTools.hybrid 要求 func(x, *args)，所以 ci_val 放第一个参数。
        """

        if mlcanopy.dpai[p, ic] <= 0.0:
            self._zero_leaf_outputs(p, ic, il, mlcanopy)
            return 0.0

        pft_type = int(mlcanopy.patch_itype[p])
        c3psn = self._pft(pft_type, "c3psn", default=1.0)
        offset = int(getattr(mlcanopy, "air_index_offset", 0))
        ia = min(ic + offset, int(mlcanopy.ncan[p]))

        cair = self._safe(mlcanopy.cair[p, ia], self._safe(mlcanopy.co2ref[p], 400.0))
        o2ref = self._safe(mlcanopy.o2ref[p], 210.0)
        apar = self._safe(mlcanopy.apar[p, ic, il], 0.0)

        gbv = max(mlcanopy.gbv[p, ic, il], 1.0e-12)
        gbc = max(mlcanopy.gbc[p, ic, il], 1.0e-12)

        # metabolic demand
        if int(round(c3psn)) == 1:
            mlcanopy.ac[p, ic, il] = self.vcmax * max(ci_val - self.cp, 0.0) / (
                ci_val + self.kc * (1.0 + o2ref / self.ko)
            )

            mlcanopy.aj[p, ic, il] = self.je * max(ci_val - self.cp, 0.0) / (
                4.0 * ci_val + 8.0 * self.cp
            )

            mlcanopy.ap[p, ic, il] = 0.0
        else:
            mlcanopy.ac[p, ic, il] = self.vcmax
            mlcanopy.aj[p, ic, il] = self.qe_c4 * apar
            mlcanopy.ap[p, ic, il] = self.kp * max(ci_val, 0.0)

        self._combine_assimilation(p, ic, il, mlcanopy, c3psn)

        mlcanopy.an[p, ic, il] = mlcanopy.ag[p, ic, il] - self.rdleaf

        # leaf surface CO2
        mlcanopy.cs[p, ic, il] = cair - mlcanopy.an[p, ic, il] / gbc
        mlcanopy.cs[p, ic, il] = max(mlcanopy.cs[p, ic, il], 1.0)

        cs = mlcanopy.cs[p, ic, il]
        an = mlcanopy.an[p, ic, il]

        # stomatal conductance
        if self.gstyp == 1:
            if an > 0.0:
                try:
                    a = cs
                    b = cs * (gbv - self.g0) - self.g1 * an
                    c = -gbv * (cs * self.g0 + self.g1 * an * self.ceair / self.esat)
                    r1, r2 = quadratic(a, b, c)
                    mlcanopy.gs[p, ic, il] = max(r1, r2)
                except Exception:
                    mlcanopy.gs[p, ic, il] = self.g0
            else:
                mlcanopy.gs[p, ic, il] = self.g0

        elif self.gstyp == 0:
            if an > 0.0:
                try:
                    vpd_term = max(self.esat - self.ceair, self.vpd_min) * 0.001
                    term = 1.6 * an / cs
                    a = 1.0
                    b = -(
                        2.0 * (self.g0 + term)
                        + (self.g1 * term) ** 2 / (gbv * vpd_term)
                    )
                    c = (
                        self.g0 * self.g0
                        + (2.0 * self.g0 + term * (1.0 - self.g1 * self.g1 / vpd_term))
                        * term
                    )
                    r1, r2 = quadratic(a, b, c)
                    mlcanopy.gs[p, ic, il] = max(r1, r2)
                except Exception:
                    mlcanopy.gs[p, ic, il] = self.g0
            else:
                mlcanopy.gs[p, ic, il] = self.g0

        gs = max(mlcanopy.gs[p, ic, il], 1.0e-12)

        gleaf = 1.0 / (1.0 / gbc + 1.6 / gs)
        cinew = cair - an / gleaf

        ci_dif = cinew - ci_val
        if an < 0.0:
            ci_dif = 0.0

        return ci_dif

    def ci_func_gs(self, p, ic, il, mlcanopy):
        """
        gstyp == 2:
        给定 gs，用 Fortran CiFuncGs 的二次方程方法计算 An 和 Ci。
        """

        pft_type = int(mlcanopy.patch_itype[p])
        c3psn = self._pft(pft_type, "c3psn", default=1.0)

        cair = self._safe(
            mlcanopy.cair[p, ic],
            self._safe(mlcanopy.co2ref[p], 400.0),
        )
        o2ref = self._safe(mlcanopy.o2ref[p], 210.0)
        apar = self._safe(mlcanopy.apar[p, ic, il], 0.0)

        gbc = max(mlcanopy.gbc[p, ic, il], 1.0e-12)
        gs = max(mlcanopy.gs[p, ic, il], 1.0e-12)

        gleaf = 1.0 / (1.0 / gbc + 1.6 / gs)

        if int(round(c3psn)) == 1:
            # C3 Rubisco-limited
            a0 = self.vcmax
            e0 = 1.0
            d0 = self.kc * (1.0 + o2ref / self.ko)

            aquad = e0 / gleaf
            bquad = -(e0 * cair + d0) - (a0 - e0 * self.rdleaf) / gleaf
            cquad = a0 * (cair - self.cp) - self.rdleaf * (e0 * cair + d0)

            try:
                r1, r2 = quadratic(aquad, bquad, cquad)
                mlcanopy.ac[p, ic, il] = min(r1, r2) + self.rdleaf
            except Exception:
                mlcanopy.ac[p, ic, il] = 0.0

            # C3 RuBP-limited
            a0 = self.je
            e0 = 4.0
            d0 = 8.0 * self.cp

            aquad = e0 / gleaf
            bquad = -(e0 * cair + d0) - (a0 - e0 * self.rdleaf) / gleaf
            cquad = a0 * (cair - self.cp) - self.rdleaf * (e0 * cair + d0)

            try:
                r1, r2 = quadratic(aquad, bquad, cquad)
                mlcanopy.aj[p, ic, il] = min(r1, r2) + self.rdleaf
            except Exception:
                mlcanopy.aj[p, ic, il] = 0.0

            mlcanopy.ap[p, ic, il] = 0.0

        else:
            # C4
            mlcanopy.ac[p, ic, il] = self.vcmax
            mlcanopy.aj[p, ic, il] = self.qe_c4 * apar
            mlcanopy.ap[p, ic, il] = self.kp * (cair * gleaf + self.rdleaf) / (
                    gleaf + self.kp
            )

        self._combine_assimilation(p, ic, il, mlcanopy, c3psn)

        mlcanopy.an[p, ic, il] = mlcanopy.ag[p, ic, il] - self.rdleaf
        mlcanopy.cs[p, ic, il] = cair - mlcanopy.an[p, ic, il] / gbc


        ci_val = cair - mlcanopy.an[p, ic, il] / gleaf
        # if mlcanopy.an[p, ic, il] >= 0.0:
        #     # 白天净吸收 CO2：ci 应在 0 ~ cair
        #     ci_val = min(max(ci_val, 1.0), cair)
        # else:
        #     # 弱光/夜间净释放 CO2：ci 可以高于 cair，但不能无限大
        #     ci_val = min(max(ci_val, cair), 1.2 * cair)

        mlcanopy.ci[p, ic, il] = ci_val



        return ci_val

    def _combine_assimilation(self, p, ic, il, mlcanopy, c3psn):
        mlcanopy.ac[p, ic, il] = max(mlcanopy.ac[p, ic, il], 0.0)
        mlcanopy.aj[p, ic, il] = max(mlcanopy.aj[p, ic, il], 0.0)
        mlcanopy.ap[p, ic, il] = max(mlcanopy.ap[p, ic, il], 0.0)

        if self.use_colim:
            if int(round(c3psn)) == 1:
                a = 0.98
            else:
                a = 0.80

            b = -(mlcanopy.ac[p, ic, il] + mlcanopy.aj[p, ic, il])
            c = mlcanopy.ac[p, ic, il] * mlcanopy.aj[p, ic, il]

            try:
                r1, r2 = quadratic(a, b, c)
                ai = min(r1, r2)
            except Exception:
                ai = min(mlcanopy.ac[p, ic, il], mlcanopy.aj[p, ic, il])

            if int(round(c3psn)) == 1:
                mlcanopy.ag[p, ic, il] = ai
            else:
                a = 0.95
                b = -(ai + mlcanopy.ap[p, ic, il])
                c = ai * mlcanopy.ap[p, ic, il]
                try:
                    r1, r2 = quadratic(a, b, c)
                    mlcanopy.ag[p, ic, il] = min(r1, r2)
                except Exception:
                    mlcanopy.ag[p, ic, il] = min(ai, mlcanopy.ap[p, ic, il])
        else:
            if int(round(c3psn)) == 1:
                mlcanopy.ag[p, ic, il] = min(mlcanopy.ac[p, ic, il], mlcanopy.aj[p, ic, il])
            else:
                mlcanopy.ag[p, ic, il] = min(
                    mlcanopy.ac[p, ic, il],
                    mlcanopy.aj[p, ic, il],
                    mlcanopy.ap[p, ic, il],
                )

        mlcanopy.ag[p, ic, il] = max(mlcanopy.ag[p, ic, il], 0.0)

    def _zero_leaf_outputs(self, p, ic, il, mlcanopy):
        for name in ["rd", "ci", "hs", "vpd", "ac", "aj", "ap", "ag", "an", "cs", "gs"]:
            if hasattr(mlcanopy, name):
                getattr(mlcanopy, name)[p, ic, il] = 0.0

    def ft(self, tl, ha):
        return np.exp(ha / (self.rgasc * (self.tfrz + 25.0)) * (1.0 - (self.tfrz + 25.0) / tl))

    def fth(self, tl, hd, se, c):
        return c / (1.0 + np.exp((-hd + se * tl) / (self.rgasc * tl)))

    def fth25(self, hd, se):
        return 1.0 + np.exp((-hd + se * (self.tfrz + 25.0)) / (self.rgasc * (self.tfrz + 25.0)))

    def _pft(self, pft_type, name, default):
        try:
            val = _get_pft_param(pft_type, name)
            if val is None or not np.isfinite(val):
                return default
            return val
        except Exception:
            return default

    @staticmethod
    def _safe(value, default):
        if value is None or not np.isfinite(value):
            return default
        return value