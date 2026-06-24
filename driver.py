import numpy as np
from CanopyFluxesMultilayerType import MLCanopyType
from SolarRadiation import SolarRadiationMod
from PlantHydraulics import PlantHydraulicsMod, SoilStateType, WaterStateType
from CanopyNitrogenProfile import CanopyNitrogenProfileMod
# ============================
# 1. Bounds
# ============================
class Bounds:
    def __init__(self):
        self.begp = 0
        self.endp = 0
# ============================
# 2. SurfAlb
# ============================
class SurfAlb:
    def __init__(self, num_patch, numrad):
        self.albgri_col = np.ones((num_patch, numrad)) * 0.15
        self.albgrd_col = np.ones((num_patch, numrad)) * 0.15
        self.albsoib = np.zeros((num_patch, numrad))
        self.albsoid = np.zeros((num_patch, numrad))

class ColumnState:
    def __init__(self, num_col, nlevsoi):

        self.dz = np.zeros((num_col, nlevsoi))
        # 初始化土壤厚度
        for j in range(nlevsoi):
            self.dz[:, j] = 0.1

class PatchState:
    def __init__(self, num_patch):
        self.column = np.zeros(num_patch, dtype=int)
        for p in range(num_patch):
            self.column[p] = 0

# ============================
# 3. 构造 MLCanopy
# ============================
def init_mlcanopy(num_patch, nlev, numrad, nleaf, nlevgrnd):
    mlcan = MLCanopyType(num_patch, nlev, nleaf, numrad, nlevgrnd)
    mlcan.lai[:] = 3.0
    mlcan.sai[:] = 0.5
    mlcan.patch_itype[:] = 1
    mlcan.solar_zen[:] = np.radians(30.0)
    mlcan.nbot[:] = 0
    mlcan.ntop[:] = nlev - 1
    mlcan.ncan[:] = nlev
    dpai = 3.0 / nlev
    mlcan.dpai[0, :nlev] = dpai

    cum = 0
    for ic in range(nlev - 1, -1, -1):
        cum += mlcan.dpai[0, ic]
        mlcan.sumpai[0, ic] = cum

    mlcan.swskyb[0, :] = 300
    mlcan.swskyd[0, :] = 200
    mlcan.fracsun[:] = 0.4
    mlcan.fracsha[:] = 0.6
    mlcan.swleaf[:] = 0
    mlcan.swveg[:] = 0
    mlcan.swsoi[:] = 0
    mlcan.albcan[:] = 0

    #植物水力
    mlcan.root_biomass = np.array([500.0])  # 根生物量 (g biomass/m2)
    mlcan.root_biomass = np.array([500.0])  # 根生物量 (g biomass/m2)
    mlcan.rsoil = np.zeros(1)  # 将在 soil_resistance 中计算
    mlcan.dpai[0, :5] = 0.6
    return mlcan
# ============================
# 4.太阳辐射模块
# ============================
def solar_radiation(bounds, surfalb, mlcan):
    print("\n" + "=" * 50)
    print("1、太阳辐射计算")
    print("=" * 50)
    solar = SolarRadiationMod("E:/研究工作/CLM/pft_params.json")
    num_exposedvegp = 1
    filter_exposedvegp = [0]
    solar.solar_radiation(
        bounds,
        num_exposedvegp,
        filter_exposedvegp,
        surfalb,
        mlcan
    )
    for ib, band in enumerate(["VIS", "NIR"]):
        incident = mlcan.swskyb[0, ib] + mlcan.swskyd[0, ib]
        absorbed = mlcan.swveg[0, ib] + mlcan.swsoi[0, ib]
        reflected = mlcan.albcan[0, ib] * incident
        error = incident - (absorbed + reflected)
        print(f"\n{band}")
        print(f"  入射: {incident:.2f}")
        print(f"  吸收: {absorbed:.2f}")
        print(f"  反射: {reflected:.2f}")
        print(f"  误差: {error:.6f}")
        if abs(error) < 1.0:
            print("  ✓ 平衡")
        else:
            print("  ✗ 不平衡")

# ============================
# 5 .植物水力学
# ============================
def plantHydraulics(mlcan):
    print("\n" + "=" * 50)
    print("2、植物水力学计算")
    print("=" * 50)
    # 获取参数
    num_patch = mlcan.num_patches
    nlevsoi = mlcan.nlevgrnd  # 土壤层数
    nlevcan = mlcan.nlevcan  # 冠层层数
    PlantHydr=PlantHydraulicsMod(pft_param_file="E:/研究工作/CLM/pft_params.json")
    # 创建土壤状态实例
    soilstate=SoilStateType(num_patch, nlevsoi)
    waterstate =WaterStateType(num_patch, nlevsoi)
    col = ColumnState(num_patch, nlevsoi)


    # 设置土壤参数（示例值，实际应该从输入文件读取）
    print("\n设置土壤参数...")
    for j in range(nlevsoi):
        soilstate.watsat_col[0, j] = 0.4  # 饱和含水量
        soilstate.hksat_col[0, j] = 0.01  # 饱和导水率 (mm/s)
        soilstate.bsw_col[0, j] = 4.0  # Clapp-Hornberger b参数
        soilstate.smp_l_col[0, j] = -1000.0  # 土壤基质势 (mm)
        soilstate.rootfr_patch[0, j] = 0.1  # 根系分布分数
        waterstate.h2osoi_vol_col[0, j] = 0.3  # 体积含水量
        waterstate.h2osoi_ice_col[0, j] = 0.0  # 冰含量

    # 设置斑块到列的映射
    patch = {'column': {i: i for i in range(num_patch)}}
    # 创建植物水力学实例
    print("初始化植物水力学模块...")
    # 计算暴露植被过滤器
    num_exposedvegp = num_patch
    filter_exposedvegp = list(range(num_patch))
    # 步骤 1: 计算土壤阻力
    print("\n[步骤 1] 计算土壤阻力...")
    psis, rsoil, soil_et_loss = PlantHydr.soil_resistance(
        num_exposedvegp=num_exposedvegp,
        filter_exposedvegp=filter_exposedvegp,
        soilstate_inst=soilstate,
        waterstate_inst=waterstate,
        mlcanopy=mlcan,
        patch=patch,
        col=col
    )
    print(f"  土壤水势 (psis): {psis[0]:.6f} MPa")
    print(f"  土壤阻力 (rsoil): {rsoil[0]:.6f} MPa.s.m2/mmol H2O")
    print(f"  分层蒸腾占比: {soil_et_loss[0]}")

    # 更新冠层实例
    mlcan.rsoil = rsoil
    mlcan.psis = psis

    # ============================================================
    # 步骤 2: 计算植物阻力（叶片比导度）
    # ============================================================
    print("\n[步骤 2] 计算植物阻力...")
    pftcon = {
        1: {
            'minlwp': -2.5,  # 最小叶片水势 (MPa)
            'root_radius': 0.0005,  # 细根半径 (m)
            'root_density': 200000.0,  # 细根密度 (g biomass/m3 root)
            'root_resist': 0.01,  # 根系水力阻率 (MPa.s.g/mmol H2O)
            'gplant': 0.5,  # 茎水力导度 (mmol H2O/m2 leaf/s/MPa)
        }
    }
    lsc = PlantHydr.plant_resistance(
        num_exposedvegp=num_exposedvegp,
        filter_exposedvegp=filter_exposedvegp,
        mlcanopy=mlcan,
        pftcon=pftcon
    )
    print(f"  叶片比导度 (lsc) 前5层: {lsc[0, :min(5, nlevcan)]}")
    # 保存结果
    mlcan.lsc = lsc
    # ============================================================
    # 步骤 4: 诊断输出
    # ============================================================
    print("\n[诊断] 植物水力学状态")
    print(f"  根生物量: {mlcan.root_biomass[0]} g biomass/m2")
    print(f"  冠层总 LAI: {mlcan.lai[0]}")
    print(f"  冠层有效层数: {mlcan.ncan[0]}")

    # 计算各层的水力贡献
    total_lsc = np.sum(lsc[0, :mlcan.ncan[0]])
    print(f"  总叶片比导度: {total_lsc:.6f} mmol H2O/m2 leaf/s/MPa")

    print("\n" + "=" * 50)

    return {
        'psis': psis,
        'rsoil': rsoil,
        'soil_et_loss': soil_et_loss,
        'lsc': lsc,
    }
# ============================
# 6 .氮素廓线
# ============================
def canopy_nitrogen(mlcanopy):
    """
    driver.py 调用的第 6 模块入口函数
    """
    print("\n" + "=" * 50)
    print("6、氮素廓线")
    print("=" * 50)
    # 1. 初始化模块实例
    nitrprof = CanopyNitrogenProfileMod(pft_param_file="E:/研究工作/CLM/pft_params.json")

    # 2. 准备过滤器（通常由前面的模块生成，这里模拟全覆盖）
    # 在实际 driver 中，这一步可能根据雪盖情况从 mlcanopy 提取
    filter_exposedvegp = list(range(mlcanopy.num_patches))
    num_exposedvegp = len(filter_exposedvegp)

    # 3. 执行核心计算
    nitrprof.canopy_nitrogen_profile(
        num_exposedvegp,
        filter_exposedvegp,
        mlcanopy,
    )
    return nitrprof

# ============================
# 7. 主函数
# ============================
def main():
    print("=" * 50)
    print("多层冠层模型")
    print("=" * 50)

    num_patch = 1
    nlev = 5
    numrad = 2
    nleaf = 2
    nlevgrnd = 8

    bounds = Bounds()
    surfalb = SurfAlb(num_patch, numrad)

    mlcan = init_mlcanopy(
        num_patch,
        nlev,
        numrad,
        nleaf,
        nlevgrnd
    )

    solar_radiation(
        bounds,
        surfalb,
        mlcan
    )

    plantHydraulics(mlcan)
    canopy_nitrogen(mlcan)


# ============================
#.运行入口
# ============================
if __name__ == "__main__":
    main()