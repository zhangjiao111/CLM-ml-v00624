import numpy as np


class SoilFluxesMultilayerMod:
    """
    功能：
    - 计算地表净辐射 rnsoi
    - 计算土壤感热 shsoi
    - 计算土壤潜热 lhsoi
    - 计算土壤热通量 gsoi
    - 计算土壤蒸发 etsoi
    - 更新地表温度 tg、地表水汽压 eg、土壤表面相对湿度 rhg
    """
    def __init__(self):
        self.IVIS = 0
        self.INIR = 1

        self.MMH2O = 0.018016  #水的摩尔质量 (kg/mol)
        self.MMH2O_G = 18.016  # g/mol H2O, for CLM-like kg/m2/s if needed
        self.RGAS = 8.314  # 通用气体常数 (J/mol/K)
        self.GRAV = 9.80665
        self.HVAP = 2.501e6  # 水的汽化潜热 (J/kg)

        self.min_conductance = 1.0e-8
        self.min_den = 1.0e-12

    @staticmethod
    def sat_vap(tk):
        """
        计算饱和水汽压 (Pa) 和 斜率 (Pa/K)

        Returns
        饱和水汽压esat : Pa
        斜率desat : Pa/K
        """
        tc = tk - 273.15
        esat = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
        desat = esat * 17.67 * 243.5 / ((tc + 243.5) ** 2)
        return esat, desat

    @staticmethod
    def lat_vap(tk):
        """
        计算摩尔汽化潜热 J/mol .
        """
        tc = tk - 273.15
        lambda_kg = (2.501 - 0.002361 * tc) * 1.0e6  # J/kg
        return lambda_kg * 0.018016  # J/mol

    def _ensure_mlcanopy_fields(self, ml):
        """
        给 mlcanopy 动态补齐 SoilFluxesMultilayer 需要的输出字段。
        """
        n = ml.num_patches

        defaults_1d = {
            "rnsoi": 0.0,
            "shsoi": 0.0,
            "lhsoi": 0.0,
            "gsoi": 0.0,
            "etsoi": 0.0,
            "eg": 0.0,
            "rhg": 1.0,
            "eflx_sh_grnd": 0.0,
            "eflx_sh_snow": 0.0,
            "eflx_sh_h2osfc": 0.0,
            "eflx_sh_soil": 0.0,
            "qflx_evap_soi": 0.0,
            "qflx_ev_snow": 0.0,
            "qflx_ev_h2osfc": 0.0,
            "qflx_ev_soil": 0.0,
            "cgrnds": 0.0,
            "cgrndl": 0.0,
            "cgrnd": 0.0,
        }

        for name, val in defaults_1d.items():
            if not hasattr(ml, name):
                setattr(ml, name, np.ones(n) * val)

        # tg 你已有，但保险处理
        if not hasattr(ml, "tg"):
            ml.tg = np.ones(n) * 298.15

        # ga_prof: 当前还没接 CanopyTurbulence，先补一个地表空气动力导度
        if not hasattr(ml, "ga_prof"):
            ml.ga_prof = np.ones((n, ml.nlevcan + 1)) * 1.0

    def soil_fluxes_multilayer(
        self,
        p,
        soilstate_inst,
        temperature_inst,
        energyflux_inst,
        waterflux_inst,
        mlcanopy_inst,
        col=None,
    ):
        """
        Parameters
        ----------
        p : int
            patch index
        mlcanopy : MLCanopyType
            当前多层冠层状态
        soilstate : object or None
            兼容 Fortran soilstate_inst。
            可包含：
            - soilresis_col[c]
            - thk_col[c, j]
            - smp_l_col[c, j]
        temperature : object or None
            可包含：
            - t_soisno_col[c, j]
        col : object or None
            可包含：
            - z[c, j]
            - zi[c, j]
            - dz[c, j]
            - snl[c]
        """
        ml = mlcanopy_inst
        self._ensure_mlcanopy_fields(ml)
        c = p
        # --------------------------
        # 1. 设置默认参数（如果外部没传入土壤状态）
        # --------------------------
        soilresis = 100.0  # 土壤蒸发阻力 (s/m)
        thk = 1.0          # 土壤导热系数 (W/m/K)
        smp_l = -1000.0    # 土壤基质势 (mm)，用于计算表面湿度
        tsoil = ml.tg[p] if np.isfinite(ml.tg[p]) else ml.tref[p] # 深层土壤温度（假设为第一层中心温度）
        dz_eff = 0.05      # m 地表到第一层土壤中心的距离 (m)

        if soilstate_inst  is not None:
            if hasattr(soilstate_inst, "soilresis_col"):
                soilresis = float(soilstate.soilresis_col[c])
            if hasattr(soilstate_inst, "thk_col"):
                thk = float(soilstate.thk_col[c, 0])
            if hasattr(soilstate_inst, "smp_l_col"):
                smp_l = float(soilstate.smp_l_col[c, 0])

        if temperature_inst is not None and hasattr(temperature, "t_soisno_col"):
            tsoil = float(temperature_inst.t_soisno_col[c, 0])

        if energyflux_inst is not None:
            for name in [
                "rnsoi", "shsoi", "lhsoi", "gsoi",
                "eflx_sh_grnd", "eflx_sh_snow",
                "eflx_sh_h2osfc", "eflx_sh_soil",
                "cgrnds", "cgrndl", "cgrnd",
            ]:
                if hasattr(energyflux_inst, name):
                    getattr(energyflux_inst, name)[p] = getattr(ml, name)[p]

        # 写入 waterflux_inst
        if waterflux_inst is not None:
            for name in [
                "etsoi",
                "qflx_evap_soi",
                "qflx_ev_snow",
                "qflx_ev_h2osfc",
                "qflx_ev_soil",
            ]:
                if hasattr(waterflux_inst, name):
                    getattr(waterflux_inst, name)[p] = getattr(ml, name)[p]

        if col is not None:
            if hasattr(col, "dz"):
                dz_eff = float(col.dz[c, 0])
            elif hasattr(col, "z") and hasattr(col, "zi"):
                dz_eff = float(col.z[c, 0] - col.zi[c, 0])

        dz_eff = max(dz_eff, 1.0e-4)
        soilresis = max(soilresis, 1.0)

        # --------------------------
        # 2. 当前地表温度初值
        # Fortran: tg(p) = tair_old(p,0)
        # Python 里如果没有 tair_old，用 tg 或 tref
        # --------------------------
        if hasattr(ml, "tair_old") and np.isfinite(ml.tair_old[p, 0]):
            tg_old = float(ml.tair_old[p, 0])
        elif np.isfinite(ml.tg[p]):
            tg_old = float(ml.tg[p])
        else:
            tg_old = float(ml.tref[p])

        ml.tg[p] = tg_old

        # --------------------------
        # 3. 地表吸收的净辐射 rnsoi(W/m2)
        # --------------------------
        sw_vis = float(ml.swsoi[p, self.IVIS])
        sw_nir = float(ml.swsoi[p, self.INIR])
        irsoi = float(ml.irsoi[p]) # swsoi 是土壤吸收的短波，irsoi 是吸收的长波净值
        ml.rnsoi[p] = sw_vis + sw_nir + irsoi

        # --------------------------
        # 4. 潜热、土壤表面 RH
        # --------------------------
        lamb = self.lat_vap(float(ml.tref[p]))  # J/mol
        rhg = np.exp(
            self.GRAV * self.MMH2O * smp_l * 1.0e-3
            / (self.RGAS * max(tsoil, 200.0))
        )
        rhg = float(np.clip(rhg, 0.0, 1.0))
        ml.rhg[p] = rhg

        # --------------------------
        # 5. 土壤水汽导度
        # --------------------------
        gws = 1.0 / soilresis              # m/s
        gws *= float(ml.rhomol[p])         # mol/m2/s

        # ga_prof[p,0] 是地表空气动力导度
        ga0 = self.min_conductance
        if hasattr(ml, "ga_prof"):
            ga0 = float(ml.ga_prof[p, 0])
        elif hasattr(ml, "gbv"):
            ga0 = float(np.nanmean(ml.gbv[p, :int(ml.ncan[p]), :]))

        ga0 = max(ga0, self.min_conductance)
        gws = max(gws, self.min_conductance)
        gw = ga0 * gws / (ga0 + gws)

        # --------------------------
        # 6. 饱和水汽压
        # --------------------------
        esat, desat = self.sat_vap(ml.tg[p])
        qsat = esat / float(ml.pref[p])
        dqsat = desat / float(ml.pref[p])

        # --------------------------
        # 7. 显式解地表温度
        # --------------------------
        tair0 = float(ml.tair[p, 0]) if ml.tair.ndim == 2 else float(ml.tref[p])
        eair0 = float(ml.eair[p, 0]) if ml.eair.ndim == 2 else rhg * esat

        num1 = float(ml.cpair[p]) * ga0
        num2 = lamb * gw
        num3 = thk / dz_eff

        num4 = (
            ml.rnsoi[p]
            - num2 * rhg * (qsat - dqsat * ml.tg[p])
            + num3 * tsoil
        )

        den = num1 + num2 * dqsat * rhg + num3
        den = max(den, self.min_den)

        ml.tg[p] = (num1 * tair0 + num2 * eair0 / ml.pref[p] + num4) / den

        # --------------------------
        # 8. 地表通量
        # --------------------------
        ml.shsoi[p] = float(ml.cpair[p]) * (ml.tg[p] - tair0) * ga0

        ml.eg[p] = rhg * (esat + desat * (ml.tg[p] - tg_old))
        ml.lhsoi[p] = lamb / float(ml.pref[p]) * (ml.eg[p] - eair0) * gw

        ml.gsoi[p] = thk * (ml.tg[p] - tsoil) / dz_eff

        err = ml.rnsoi[p] - ml.shsoi[p] - ml.lhsoi[p] - ml.gsoi[p]

        # 不直接 endrun，先打印警告，方便调试
        if abs(err) > 1.0e-3:
            print(
                f"[WARN SoilFluxes] p={p}, energy_err={err:.4e}, "
                f"rn={ml.rnsoi[p]:.3f}, H={ml.shsoi[p]:.3f}, "
                f"LE={ml.lhsoi[p]:.3f}, G={ml.gsoi[p]:.3f}, tg={ml.tg[p]:.2f}"
            )

        # W/m2 -> mol H2O/m2/s
        ml.etsoi[p] = ml.lhsoi[p] / lamb

        # --------------------------
        # 9. 兼容 CLM 输出字段
        # --------------------------
        ml.eflx_sh_grnd[p] = ml.shsoi[p]
        ml.eflx_sh_snow[p] = ml.shsoi[p]
        ml.eflx_sh_h2osfc[p] = 0.0
        ml.eflx_sh_soil[p] = ml.shsoi[p]

        # kg/m2/s
        ml.qflx_evap_soi[p] = ml.etsoi[p] * self.MMH2O
        ml.qflx_ev_snow[p] = ml.etsoi[p] * self.MMH2O
        ml.qflx_ev_h2osfc[p] = 0.0
        ml.qflx_ev_soil[p] = ml.etsoi[p] * self.MMH2O

        dshsoi = float(ml.cpair[p]) * ga0
        dlhsoi = lamb / float(ml.pref[p]) * gw * rhg * desat
        detsoi = dlhsoi / lamb

        ml.cgrnds[p] = dshsoi
        ml.cgrndl[p] = detsoi * self.MMH2O
        ml.cgrnd[p] = ml.cgrnds[p] + ml.cgrndl[p] * self.HVAP

        return {
            "rnsoi": ml.rnsoi[p],
            "shsoi": ml.shsoi[p],
            "lhsoi": ml.lhsoi[p],
            "gsoi": ml.gsoi[p],
            "etsoi": ml.etsoi[p],
            "tg": ml.tg[p],
            "eg": ml.eg[p],
            "rhg": ml.rhg[p],
            "energy_err": err,
        }
if __name__ == "__main__":
    class DummyMLCanopy:
        def __init__(self):
            self.num_patches = 1
            self.nlevcan = 5
            self.ncan = np.array([5])

            self.tref = np.array([298.15])
            self.pref = np.array([101325.0])
            self.rhref = np.array([0.6])
            self.rhomol = np.array([101325.0 / (8.314 * 298.15)])
            self.cpair = np.array([29.3])

            self.tg = np.array([298.15])
            self.tair = np.ones((1, 5)) * 298.15
            self.eair = np.ones((1, 5)) * 2000.0

            self.swsoi = np.array([[80.0, 60.0]])   # VIS, NIR
            self.irsoi = np.array([-30.0])           # W/m2
            self.ga_prof = np.ones((1, 6)) * 0.15    # mol/m2/s

    class DummyCol:
        def __init__(self):
            self.dz = np.ones((1, 8)) * 0.05

    class DummySoilState:
        def __init__(self):
            self.soilresis_col = np.array([100.0])
            self.thk_col = np.ones((1, 8)) * 1.0
            self.smp_l_col = np.ones((1, 8)) * -1000.0

    class DummyTemperature:
        def __init__(self):
            self.t_soisno_col = np.ones((1, 8)) * 296.15

    ml = DummyMLCanopy()
    col = DummyCol()
    soilstate = DummySoilState()
    temperature = DummyTemperature()

    soil_flux_mod = SoilFluxesMultilayerMod()

    out = soil_flux_mod.soil_fluxes_multilayer(
        p=0,
        soilstate_inst=soilstate,
        temperature_inst=temperature,
        energyflux_inst=None,
        waterflux_inst=None,
        mlcanopy_inst=ml,
        col=col,
    )

    print("\n" + "=" * 50)
    print("SoilFluxesMultilayer 单模块测试")
    print("=" * 50)
    for k, v in out.items():
        print(f"{k}: {v}")

    print("\n[写回 mlcanopy 的变量]")
    print("tg =", ml.tg[0])
    print("rnsoi =", ml.rnsoi[0])
    print("shsoi =", ml.shsoi[0])
    print("lhsoi =", ml.lhsoi[0])
    print("gsoi =", ml.gsoi[0])
    print("etsoi =", ml.etsoi[0])
    print("rhg =", ml.rhg[0])
    print(
        "energy_err =",
        ml.rnsoi[0] - ml.shsoi[0] - ml.lhsoi[0] - ml.gsoi[0],
    )