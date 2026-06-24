import numpy as np
from CanopyFluxesMultilayerType import MLCanopyType
from get_PFT import _load_pft_params,_get_pft_param
from MathTools import hybrid
from LeafTemperature import LeafTemperatureMod
from LeafPhotosynthesis import LeafPhotosynthesisMod
from StomataOptimization import StomataOptimizationMod
class LeafFluxesMod:
    """
    Python version of CLM LeafFluxesMod.F90

    功能：
    - 叶温迭代
    - 调用 LeafPhotosynthesis 计算光合和气孔导度
    - 调用 LeafTemperature 计算叶片能量通量
    """
    def __init__(
        self,
        leaf_photosynthesis_mod=None,
        leaf_temperature_mod=None,
        stomata_optimization_mod=None,
        gstyp=0,
        leaf_temp_iter=True,
    ):
        self.gstyp = gstyp
        self.leaf_temp_iter = leaf_temp_iter

        self.leaf_photosynthesis_mod = leaf_photosynthesis_mod
        self.leaf_temperature_mod = leaf_temperature_mod
        self.stomata_optimization_mod = stomata_optimization_mod

        self.tol = 0.1  # K

    def leaf_fluxes(self, p, ic, il, mlcanopy):
        """
        对应 Fortran:
        subroutine LeafFluxes(p, ic, il, mlcanopy_inst)

        参数
        ----
        p  : patch index
        ic : canopy layer index, Python 0-based
        il : leaf type index, 0=sunlit, 1=shaded
        mlcanopy : MLCanopyType
        """

        if mlcanopy.dpai[p, ic] > 0.0:

            if self.gstyp <= 1:
                t0 = mlcanopy.tleaf[p, ic, il] - 1.0
                t1 = mlcanopy.tleaf[p, ic, il] + 1.0

                hybrid(
                    self.tleaf_func,
                    t0,
                    t1,
                    self.tol,
                    args=(p, ic, il, mlcanopy),
                )

            elif self.gstyp == 2:
                if self.stomata_optimization_mod is None:
                    raise RuntimeError("gstyp == 2 requires StomataOptimization module")

                mlcanopy.leaf_photosynthesis_mod = self.leaf_photosynthesis_mod
                mlcanopy.leaf_temperature_mod = self.leaf_temperature_mod
                self.stomata_optimization_mod.stomata_optimization(
                    p, ic, il, mlcanopy
                )

        else:
            # non-leaf layer
            if self.gstyp <= 1:
                offset = int(getattr(mlcanopy, "air_index_offset", 0))
                ia = min(ic + offset, int(mlcanopy.ncan[p]))
                self.tleaf_func(
                    mlcanopy.tair[p, ia],
                    p,
                    ic,
                    il,
                    mlcanopy,
                )

            elif self.gstyp == 2:
                if self.stomata_optimization_mod is None:
                    raise RuntimeError("gstyp == 2 requires StomataOptimization module")
                self.stomata_optimization_mod.stomata_optimization(
                    p, ic, il, mlcanopy
                )

    def tleaf_func(self, tleaf_val, p, ic, il, mlcanopy):
        """
        对应 Fortran:
        function TleafFunc(p, ic, il, mlcanopy_inst, tleaf_val)

        注意：
        MathTools.hybrid 要求 func(x, *args)，
        所以 Python 版本把 tleaf_val 放在第一个参数。
        """

        if tleaf_val < 0.0:
            raise RuntimeError("LeafFluxesMod: TleafFunc error: tleaf_val < 0 K")

        # 输入叶温
        mlcanopy.tleaf[p, ic, il] = tleaf_val

        # 1. Leaf photosynthesis and stomatal conductance
        if self.leaf_photosynthesis_mod is not None:
            self.leaf_photosynthesis_mod.leaf_photosynthesis(
                p, ic, il, mlcanopy
            )
        else:
            self._leaf_photosynthesis_placeholder(p, ic, il, mlcanopy)

        # 2. Leaf temperature and energy fluxes
        if self.leaf_temp_iter:
            if self.leaf_temperature_mod is not None:
                self.leaf_temperature_mod.leaf_temperature(
                    p, ic, il, mlcanopy
                )
            else:
                self._leaf_temperature_placeholder(p, ic, il, mlcanopy)

        # 3. 返回新旧叶温差
        tleaf_dif = mlcanopy.tleaf[p, ic, il] - tleaf_val

        return tleaf_dif

    def _leaf_photosynthesis_placeholder(self, p, ic, il, mlcanopy):
        """
        临时占位：
        等 LeafPhotosynthesis.py 改写完成后删除。
        """
        if hasattr(mlcanopy, "an"):
            mlcanopy.an[p, ic, il] = 0.0

        if hasattr(mlcanopy, "ag"):
            mlcanopy.ag[p, ic, il] = 0.0

        if hasattr(mlcanopy, "gs"):
            mlcanopy.gs[p, ic, il] = 0.01
            A = 10.0  # 假光合
            gs = 0.02

        mlcanopy.an[p, ic, il] = A
        mlcanopy.ag[p, ic, il] = A
        mlcanopy.gs[p, ic, il] = gs

    def _leaf_temperature_placeholder(self, p, ic, il, mlcanopy):
        """
        临时占位：
        等 LeafTemperature.py 改写完成后删除。

        这里不能真正更新叶温，否则 hybrid 没有物理意义。
        当前只保持叶温不变，使 tleaf_dif = 0。
        """
        tleaf = mlcanopy.tleaf[p, ic, il]
        # tair = mlcanopy.tair[p, ic]
        offset = int(getattr(mlcanopy, "air_index_offset", 0))
        ia = min(ic + offset, int(mlcanopy.ncan[p]))
        tair = mlcanopy.tair[p, ia]

        H = 10.0 * (tleaf - tair)  # 假显热
        LE = 50.0  # 假潜热

        mlcanopy.shleaf[p, ic, il] = H
        mlcanopy.lhleaf[p, ic, il] = LE
        return

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("7、叶片通量模块验证")
    print("=" * 50)

    num_patch = 1
    nlev = 5
    numrad = 2
    nleaf = 2
    nlevgrnd = 8

    ml = MLCanopyType(num_patch, nlev, nleaf, numrad, nlevgrnd)
    ml.ncan[:] = nlev
    ml.dpai[:] = 0.7

    ml.tleaf[:] = 298.15
    ml.tair[:] = 297.15

    # 给个简单通量环境
    ml.rnleaf[:] = 100.0  # 净辐射

    # 初始化输出变量
    ml.shleaf[:] = 0.0
    ml.lhleaf[:] = 0.0
    ml.gs[:] = 0.0
    ml.an[:] = 0.0

    ml.tleaf_old[:] = ml.tleaf[:]
    ml.cpair[:] = 29.3

    ml.pref[:] = 101325.0
    ml.tref[:] = 297.15
    ml.eair[:] = 0.7 * 2000.0
    ml.eair[:] = 0.7 * ml.pref[:, None] * 0.02  # 临时测试值，正式应由大气/水汽廓线给出

    ml.fwet[:] = 0.0
    ml.fdry[:] = 1.0
    ml.gs[:] = 0.02
    ml.gbh[:] = 1.0
    ml.gbv[:] = 1.0
    ml.rnleaf[:] = 100.0

    ml.apar[:] = 800.0  # 必须有光，否则 Ag=0
    ml.gbc[:] = 1.0  # 必须有 CO2 边界层导度，否则 cs=nan
    ml.cair[:] = 400.0  # 冠层空气 CO2
    ml.co2ref[:] = 400.0
    ml.o2ref[:] = 210.0

    ml.vcmax25[:] = 50.0
    ml.jmax25[:] = 85.0
    ml.rd25[:] = 0.75
    ml.kp25[:] = 0.0
    ml.btran[:] = 1.0

    # StomataOptimization 需要的水力学输入
    ml.psis[:] = -0.3  # soil/root water potential, MPa
    ml.lwp[:] = -0.5  # previous leaf water potential, MPa
    ml.psil[:] = -0.5  # current leaf water potential, MPa
    ml.lsc[:] = 5.0  # leaf-specific hydraulic conductance
    ml.zs[:] = 1.0  # canopy height/depth placeholder

    ml.patch_itype[:] = 7

    leaf_photo_mod = LeafPhotosynthesisMod(
        pft_param_file=r"E:/clm-ml_v0/data/pft_params.json",
        gstyp=2,
        use_colim=False,
        use_acclim=False,
    )

    leaf_temp_mod = LeafTemperatureMod(
        pft_param_file=r"E:/clm-ml_v0/data/pft_params.json",
        dtime_sub=300.0,
        no_storage=False,
    )

    stomata_mod = StomataOptimizationMod(
        dtime_sub=300.0,
        leaf_temp_iter=True,
    )

    leaf_flux_mod = LeafFluxesMod(
        leaf_photosynthesis_mod=leaf_photo_mod,
        leaf_temperature_mod=leaf_temp_mod,
        stomata_optimization_mod=stomata_mod,
        gstyp=2,
        leaf_temp_iter=True,
    )



    for p in range(ml.num_patches):
        for ic in range(int(ml.ncan[p])):
            leaf_temp_mod.leaf_heat_capacity(p, ic, ml)

    for p in range(ml.num_patches):
        for ic in range(int(ml.ncan[p])):
            for il in range(ml.nleaf):
                leaf_flux_mod.leaf_fluxes(p, ic, il, ml)

    print("\n" + "=" * 50)
    print("LeafFluxes 输出")
    print("=" * 50)

    for p in range(ml.num_patches):
        print(f"\npatch {p}")
        for ic in range(int(ml.ncan[p])):
            for il in range(ml.nleaf):
                leaf = "sun" if il == 0 else "shade"

                print(
                    f"layer={ic}, {leaf}: "
                    f"Tleaf={ml.tleaf[p, ic, il]:.2f}, "
                    f"An={ml.an[p, ic, il]:.3f}, "#总光合
                    f"Ag={ml.ag[p, ic, il]:.3f}, "
                    f"ci={ml.ci[p, ic, il]:.2f}, "
                    f"cs={ml.cs[p, ic, il]:.2f}, "
                    f"gs={ml.gs[p, ic, il]:.3f}, "
                    f"VPD={ml.vpd[p, ic, il]:.2f}, "#Pa
                    f"H={ml.shleaf[p, ic, il]:.3f}, "
                    f"LE={ml.lhleaf[p, ic, il]:.3f},"
                    f"ST={ml.stleaf[p, ic, il]:.3f}, "

                )
                print("psil =", ml.psil[p, ic, il])
                print("trleaf =", ml.trleaf[p, ic, il])
                print("energy_err =",
                      ml.rnleaf[p, ic, il] - ml.shleaf[p, ic, il] - ml.lhleaf[p, ic, il] - ml.stleaf[p, ic, il])