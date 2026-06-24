import os
import numpy as np
import pandas as pd
import xarray as xr

from CanopyFluxesMultilayerType import MLCanopyType
from SolarRadiation import SolarRadiationMod
from PlantHydraulics import PlantHydraulicsMod, SoilStateType, WaterStateType
from CanopyNitrogenProfile import CanopyNitrogenProfileMod
from CanopyWater import CanopyWaterMod
from LongwaveRadiation import LongwaveRadiationMod
from LeafBoundaryLayer import LeafBoundaryLayerMod
from LeafFluxes import LeafFluxesMod
from LeafTemperature import LeafTemperatureMod
from LeafPhotosynthesis import LeafPhotosynthesisMod
from StomataOptimization import StomataOptimizationMod
from get_PFT import check_pft_config, _load_pft_params

# ============================
# 1. 基础类
# ============================

CONST = {
    "LAI": 3.0,
    "SAI": 0.5,
    "COSZEN": 0.7,
    "TG": 298.15,
    "BTRAN": 1.0,
    "SWC": 0.25,
    "PRESSURE": 101325.0,
    "IRSKY": 400.0,
    "NLEVSOI": 8,
    "DZS": [0.02, 0.04, 0.06, 0.08, 0.12, 0.20, 0.30, 0.50],
}

class Bounds:
    def __init__(self):
        self.begp = 0
        self.endp = 0

class SurfAlb:
    def __init__(self, num_patch, numrad):
        self.albgri_col = np.ones((num_patch, numrad)) * 0.15
        self.albgrd_col = np.ones((num_patch, numrad)) * 0.15
        self.albsoib = np.ones((num_patch, numrad)) * 0.2
        self.albsoid = np.ones((num_patch, numrad)) * 0.2

class ColumnState:
    def __init__(self, num_col, nlevsoi):
        self.dz = np.zeros((num_col, nlevsoi))

# ============================
# 2. 通用工具函数
# ============================
def _open_dataset_robust(path: str) -> xr.Dataset:
    if not os.path.exists(path):
        raise FileNotFoundError(f"NetCDF not found: {path}")
    try:
        return xr.open_dataset(path)
    except (FileNotFoundError, OSError):
        return xr.open_dataset(path, engine="scipy")


# def compute_soil_dz(levgrnd):
#     nlevsoi = len(levgrnd)
#     dz = np.zeros(nlevsoi)
#     dz[0] = levgrnd[0] * 2.0
#     for j in range(1, nlevsoi):
#         dz[j] = levgrnd[j] - levgrnd[j - 1]
#     return dz

def recompute_sumpai(mlcan):
    for p in range(mlcan.num_patches):
        cum = 0.0
        for ic in range(mlcan.ncan[p] - 1, -1, -1):
            mlcan.sumpai[p, ic] = cum
            cum += mlcan.dpai[p, ic]

# ============================
# 3. 初始化冠层状态
# ============================
def init_mlcanopy(num_patch, nlev, numrad, nleaf, nlevgrnd):
    mlcan = MLCanopyType(num_patch, nlev, nleaf, numrad, nlevgrnd)

    mlcan.lai[:] = CONST["LAI"]
    mlcan.sai[:] = CONST["SAI"]
    mlcan.patch_itype[:] = 7
    mlcan.nbot[:] = 0
    mlcan.ntop[:] = nlev - 1
    mlcan.ncan[:] = nlev

    update_canopy_structure_constant(mlcan)

    mlcan.fracsun[:] = 0.4
    mlcan.fracsha[:] = 0.6
    mlcan.swleaf[:] = 0.0
    mlcan.swveg[:] = 0.0
    mlcan.swsoi[:] = 0.0
    mlcan.albcan[:] = 0.0

    mlcan.root_biomass = np.array([500.0])
    mlcan.rsoil = np.zeros(num_patch)
    # 【新增】显式初始化水分相关变量，确保模型冷启动从 0 开始
    mlcan.h2ocan[:] = 0.0
    mlcan.fwet[:] = 0.0
    mlcan.fdry[:] = 1.0
    # mlcan.fwet = np.zeros((num_patch, nlev))
    # mlcan.fdry = np.zeros((num_patch, nlev))
    mlcan.qflx_prec_intr = np.zeros(num_patch)
    mlcan.qflx_prec_grnd_rain = np.zeros(num_patch)
    mlcan.qflx_prec_grnd_snow = np.zeros(num_patch)

    return mlcan

def update_canopy_structure_constant(mlcan):
    lai = CONST["LAI"]
    sai = CONST["SAI"]
    ncan = mlcan.ncan[0]

    mlcan.lai[0] = lai
    mlcan.sai[0] = sai

    dlai = lai / ncan
    dsai = sai / ncan
    dpai = dlai + dsai

    for ic in range(ncan):
        mlcan.dlai[0, ic] = dlai
        mlcan.dpai[0, ic] = dpai

    recompute_sumpai(mlcan)

    mlcan.tg[0] = CONST["TG"]
    mlcan.btran[0] = CONST["BTRAN"]
# ============================
# 4. 数据与配置加载
# ============================
def load_config_and_data():
    pft_param_file = r"E:/clm-ml_v0/data/pft_params.json"
    forcing_path = r"E:\clm-ml_v0\data\inputfile\tower-forcing\US-UMB\2006-07.nc"

    _load_pft_params(pft_param_file)
    check_pft_config()

    ds_forcing = _open_dataset_robust(forcing_path)
    return pft_param_file, ds_forcing

# ============================
# 5. 模块入口
# ============================
def solar_radiation_step(bounds, surfalb, mlcan, solar_mod):
    print("\n" + "=" * 50)
    print("1、太阳辐射计算")
    print("=" * 50)
    solar_mod.solar_radiation(
        bounds,
        mlcan.num_patches,
        list(range(mlcan.num_patches)),
        surfalb,
        mlcan
    )

def plant_hydraulics_step(mlcan, current_soil_moisture, col, plant_hydr_mod):
    print("\n" + "=" * 50)
    print("2、植物水力学计算")
    print("=" * 50)
    num_patch = mlcan.num_patches
    nlevsoi = mlcan.nlevgrnd
    nlevcan = mlcan.nlevcan

    waterstate = WaterStateType(num_patch, nlevsoi)
    soilstate = SoilStateType(num_patch, nlevsoi)
    #设置土壤参数...
    for j in range(nlevsoi):
        soilstate.watsat_col[0, j] = 0.4
        soilstate.hksat_col[0, j] = 0.01
        soilstate.bsw_col[0, j] = 4.0
        soilstate.smp_l_col[0, j] = -1000.0
        soilstate.rootfr_patch[0, j] = 1.0 / nlevsoi
        waterstate.h2osoi_vol_col[0, j] = current_soil_moisture[j]
        waterstate.h2osoi_ice_col[0, j] = 0.0

    patch = {"column": {i: i for i in range(num_patch)}}

    psis, rsoil, soil_et_loss = plant_hydr_mod.soil_resistance(
        num_exposedvegp=num_patch,
        filter_exposedvegp=list(range(num_patch)),
        soilstate_inst=soilstate,
        waterstate_inst=waterstate,
        mlcanopy=mlcan,
        patch=patch,
        col=col
    )

    mlcan.rsoil = rsoil
    mlcan.psis = psis

    pftcon = {
        1: {
            "minlwp": -2.5,
            "root_radius": 0.0005,
            "root_density": 200000.0,
            "root_resist": 0.01,
            "gplant": 0.5,
        }
    }

    lsc = plant_hydr_mod.plant_resistance(
        num_exposedvegp=num_patch,
        filter_exposedvegp=list(range(num_patch)),
        mlcanopy=mlcan,
        pftcon=pftcon
    )

    # 如果 psis 也是 nan，那么问题在 soil_resistance
    # 如果 lsc 是 nan，问题在 plant_resistance


    mlcan.lsc = lsc

    return {
        "psis": psis,
        "rsoil": rsoil,
        "soil_et_loss": soil_et_loss,
        "lsc": lsc,
        "lsc_total": np.sum(lsc[0, :min(nlevcan, mlcan.ncan[0])]),
    }


def canopy_nitrogen_step(mlcan, nitr_mod):
    print("\n" + "=" * 50)
    print("3、氮素廓线")
    print("=" * 50)

    nitr_mod.canopy_nitrogen_profile(
        mlcan.num_patches,
        list(range(mlcan.num_patches)),
        mlcan
    )


def canopy_water_step(mlcan, water_mod):
    print("\n" + "=" * 50)
    print("4、冠层水分")
    print("=" * 50)
    water_mod.canopy_interception(
        num_exposedvegp=mlcan.num_patches,
        filter_exposedvegp=list(range(mlcan.num_patches)),
        mlcanopy=mlcan
    )
    # water_mod.canopy_evaporation(
    #     p=0,
    #     mlcanopy=mlcan)

# def lw_radiation_step(bounds,mlcan,lw_mod):
#     print("\n" + "=" * 50)
#     print("5、长波辐射")
#     print("=" * 50)
#
#     ncan = int(mlcan.ncan[0])
#     # 保存原来的 0-based 层索引，避免影响其他模块
#     old_nbot = mlcan.nbot.copy()
#     old_ntop = mlcan.ntop.copy()
#
#     old_dpai = mlcan.dpai.copy()
#     old_dlai = mlcan.dlai.copy()
#     old_fracsun = mlcan.fracsun.copy()
#     old_fracsha = mlcan.fracsha.copy()
#
#     # 有些 MLCanopyType 里可能已经有这些数组；这里统一重建成 longwave 需要的 ncan+1
#     old_td = mlcan.td.copy() if hasattr(mlcan, "td") else None
#     old_tleaf = mlcan.tleaf.copy() if hasattr(mlcan, "tleaf") else None
#     old_irleaf = mlcan.irleaf.copy() if hasattr(mlcan, "irleaf") else None
#
#     # LongwaveRadiationMod 使用：
#     # 0 = soil/ground
#     # 1..ncan = canopy layers
#     mlcan.nbot[:] = 1
#     mlcan.ntop[:] = ncan
#
#     # 把主程序 0..ncan-1 的层变量复制到长波 1..ncan
#     mlcan.dpai[:, 1:ncan + 1] = old_dpai[:, :ncan]
#     mlcan.dlai[:, 1:ncan + 1] = old_dlai[:, :ncan]
#     mlcan.fracsun[:, 1:ncan + 1] = old_fracsun[:, :ncan]
#     mlcan.fracsha[:, 1:ncan + 1] = old_fracsha[:, :ncan]
#
#     # 长波透过率，先用测试通过的经验公式
#     mlcan.td[:, 1:ncan + 1] = np.exp(-0.5 * mlcan.dpai[:, 1:ncan + 1])
#
#     # 叶温：如果主程序还没有叶温模块，先用 tref 附近经验值
#     # tref 是 K
#     for p in range(mlcan.num_patches):
#         air_temp = mlcan.tref[p]
#         print("tref =", mlcan.tref[0])
#         mlcan.tleaf[p, 1:ncan + 1, 0] = air_temp + 1.0  # sunlit leaf
#         mlcan.tleaf[p, 1:ncan + 1, 1] = air_temp  # shaded leaf
#
#         # ==============================
#         # 长波模块输入检查
#         # ==============================
#     print("[长波输入检查]")
#     print("tref =", mlcan.tref[0])
#     print("tg =", mlcan.tg[0])
#     print("irsky =", mlcan.irsky[0])
#     print("nbot, ntop =", mlcan.nbot[0], mlcan.ntop[0])
#     print("dpai_lw =", mlcan.dpai[0, 1:ncan + 1])
#     print("td_lw =", mlcan.td[0, 1:ncan + 1])
#     print("fracsun_lw =", mlcan.fracsun[0, 1:ncan + 1])
#     print("fracsha_lw =", mlcan.fracsha[0, 1:ncan + 1])
#     print("tleaf_sun =", mlcan.tleaf[0, 1:ncan + 1, 0])
#     print("tleaf_sha =", mlcan.tleaf[0, 1:ncan + 1, 1])
#
#     lw_mod.longwave_radiation(
#         bounds,
#         num_exposedvegp=mlcan.num_patches,
#         filter_exposedvegp=list(range(mlcan.num_patches)),
#         mlcan=mlcan,
#     )
#     lw_mod.longwave_radiation_driver(
#         bounds=bounds,
#         num_exposedvegp=mlcan.num_patches,
#         filter_exposedvegp=list(range(mlcan.num_patches)),
#         mlcan=mlcan,
#     )
#
#     # 保存长波结果
#     irveg = mlcan.irveg.copy()
#     irsoi = mlcan.irsoi.copy()
#     ircan = mlcan.ircan.copy()
#     irleaf_lw = mlcan.irleaf[:, 1:ncan + 1].copy()
#
#     # 恢复主程序原来的 0-based 结构，避免影响后面模块
#     mlcan.nbot[:] = old_nbot
#     mlcan.ntop[:] = old_ntop
#     mlcan.dpai = old_dpai
#     mlcan.dlai = old_dlai
#     mlcan.fracsun = old_fracsun
#     mlcan.fracsha = old_fracsha
#
#     if old_td is not None:
#         mlcan.td = old_td
#
#     mlcan.tleaf[:, :ncan, :] = mlcan.tleaf[:, 1:ncan+1, :]  # mlcan.tleaf = old_tleaf
#
#
#     # 把长波输出写回
#     mlcan.irveg[:] = irveg
#     mlcan.irsoi[:] = irsoi
#     mlcan.ircan[:] = ircan
def lw_radiation_step(bounds, mlcan, lw_mod):
    print("\n" + "=" * 50)
    print("5、长波辐射")
    print("=" * 50)

    lw_mod.lw_radiation_driver(
        bounds=bounds,
        num_exposedvegp=mlcan.num_patches,
        filter_exposedvegp=list(range(mlcan.num_patches)),
        mlcan=mlcan,
    )

    # 可选：检查长波输出
    print("[长波输出检查]")
    print("irsky =", mlcan.irsky[0])
    print("ircan =", mlcan.ircan[0])
    print("irveg =", mlcan.irveg[0])
    print("irsoi =", mlcan.irsoi[0])

    if hasattr(mlcan, "tleaf"):
        ncan = int(mlcan.ncan[0])
        print("tleaf_sun =", mlcan.tleaf[0, :ncan, 0])
        print("tleaf_sha =", mlcan.tleaf[0, :ncan, 1])

def leaf_bl_step(mlcan,leaf_bl_mod):
    print("\n" + "=" * 50)
    print("6、叶片边界层模块验证")
    print("=" * 50)
    ncan = int(mlcan.ncan[0])
    #mlcan.rhomol = np.array([41.0])
    #mlcan.wind = np.ones((mlcan.num_patches, ncan)) * mlcan.uref[0]

    # mlcan.tair = np.ones((mlcan.num_patches, ncan)) * 289.15#或者mlcan.tref[0]
    # # 输出数组
    # mlcan.gbh = np.zeros((mlcan.num_patches, ncan, mlcan.nleaf))
    # mlcan.gbv = np.zeros((mlcan.num_patches, ncan, mlcan.nleaf))
    # mlcan.gbc = np.zeros((mlcan.num_patches, ncan, mlcan.nleaf))
    mlcan.rhomol[:] = mlcan.pref / (8.314 * mlcan.tref)
    mlcan.wind[:, :ncan] = mlcan.uref[:, None]
    mlcan.tair[:, :ncan] = mlcan.tref[:, None]
    mlcan.gbh[:, :ncan, :] = 0.0
    mlcan.gbv[:, :ncan, :] = 0.0
    mlcan.gbc[:, :ncan, :] = 0.0

    mlcan.patch_itype[:] = 7
    p = 0

    for ic in range(ncan):
        for il in range(mlcan.nleaf):
            leaf_bl_mod.leaf_boundary_layer(p, ic, il, mlcan)
            print("\n" + "\n")


def leaf_fluxes_step(mlcan,leaf_fluxes_mod,leaf_temp_mod,):
    print("\n" + "=" * 50)
    print("7、叶片气象通量模块")
    print("=" * 50)
    ncan = int(mlcan.ncan[0])

    # LeafTemperature 需要上一子步叶温
    if not np.all(np.isfinite(mlcan.tleaf[:, :ncan, :])):
        for p in range(mlcan.num_patches):
            mlcan.tleaf[p, :ncan, 0] = mlcan.tref[p] + 1.0
            mlcan.tleaf[p, :ncan, 1] = mlcan.tref[p]

    mlcan.tleaf_old[:, :ncan, :] = mlcan.tleaf[:, :ncan, :]

    # LeafPhotosynthesis 需要 cair / apar
    for p in range(mlcan.num_patches):
        mlcan.cair[p, :ncan] = mlcan.co2ref[p]

    # 如果 SolarRadiation 已经算了 apar，就不要覆盖；
    # 如果 apar 还是 nan，就用 swleaf VIS 临时生成
    if not np.all(np.isfinite(mlcan.apar[:, :ncan, :])):
        mlcan.apar[:, :ncan, :] = mlcan.swleaf[:, :ncan, :, 0] * 4.6

    # LeafTemperature 需要 eair
    for p in range(mlcan.num_patches):
        if not np.all(np.isfinite(mlcan.eair[p, :ncan])):
            rh = mlcan.rhref[p]
            if rh > 1.0:
                rh = rh / 100.0
            rh = np.clip(rh, 0.05, 1.0)
            mlcan.eair[p, :ncan] = rh * 2000.0

    # 空气热容
    mlcan.cpair[:] = 29.3

    # 先算叶片热容量
    for p in range(mlcan.num_patches):
        for ic in range(ncan):
            leaf_temp_mod.leaf_heat_capacity(p, ic, mlcan)

    for p in range(mlcan.num_patches):
        for ic in range(ncan):
            for il in range(mlcan.nleaf):
                sw = np.nansum(mlcan.swleaf[p, ic, il, :])
                ir = mlcan.irleaf[p, ic]

                if not np.isfinite(ir):
                    ir = 0.0

                mlcan.rnleaf[p, ic, il] = sw + ir
    mlcan.psis[:] = -0.3  # soil/root water potential, MPa
    mlcan.lwp[:] = -0.5  # previous leaf water potential, MPa
    mlcan.psil[:] = -0.5  # current leaf water potential, MPa
    mlcan.lsc[:] = 5.0  # leaf-specific hydraulic conductance
    mlcan.zs[:] = 1.0  # canopy height/depth placeholder






    # 再逐层、逐 sun/shade 调用 LeafFluxes
    for p in range(mlcan.num_patches):
        for ic in range(ncan):
            for il in range(mlcan.nleaf):
                leaf_fluxes_mod.leaf_fluxes(p, ic, il, mlcan)

    print("[LeafFluxes 输出检查]")
    print("An mean =", np.nanmean(mlcan.an[:, :ncan, :]))
    print("vpd=",mlcan.vpd[:, ncan-1, :])
    print("gs mean =", np.nanmean(mlcan.gs[:, :ncan, :]))
    print("Tleaf mean =", np.nanmean(mlcan.tleaf[:, :ncan, :]))
    print("H mean =", np.nanmean(mlcan.shleaf[:, :ncan, :]))
    print("LE mean =", np.nanmean(mlcan.lhleaf[:, :ncan, :]))
    print("APAR mean =", np.nanmean(mlcan.apar[:, :ncan, :]))
    print("rnleaf mean =", np.nanmean(mlcan.rnleaf[:, :ncan, :]))
    print("swleaf mean =", np.nanmean(mlcan.swleaf[:, :ncan, :, :]))
    print("irleaf mean =", np.nanmean(mlcan.irleaf[:, :ncan]))
    print("stleaf mean =", np.nanmean(mlcan.stleaf[:, :ncan, :]))
    print("energy err mean =", np.nanmean(
        mlcan.rnleaf[:, :ncan, :]
        - mlcan.shleaf[:, :ncan, :]
        - mlcan.lhleaf[:, :ncan, :]
        - mlcan.stleaf[:, :ncan, :]
    ))

    print("\n" + "=" * 50)
    print("LeafFluxes 每层输出")
    print("=" * 50)

    for p in range(mlcan.num_patches):
        print(f"\npatch {p}")

        for ic in range(ncan):
            for il in range(mlcan.nleaf):
                leaf = "sun" if il == 0 else "shade"

                energy_err = (
                        mlcan.rnleaf[p, ic, il]
                        - mlcan.shleaf[p, ic, il]
                        - mlcan.lhleaf[p, ic, il]
                        - mlcan.stleaf[p, ic, il]
                )

                print(
                    f"layer={ic + 1}, {leaf}: "
                    f"Tleaf={mlcan.tleaf[p, ic, il]:.2f}, "
                    f"An={mlcan.an[p, ic, il]:.3f}, "
                    f"Ag={mlcan.ag[p, ic, il]:.3f}, "
                    f"ci={mlcan.ci[p, ic, il]:.2f}, "
                    f"cs={mlcan.cs[p, ic, il]:.2f}, "
                    f"gs={mlcan.gs[p, ic, il]:.3f}, "
                    f"VPD={mlcan.vpd[p, ic, il]:.2f}, "
                    f"H={mlcan.shleaf[p, ic, il]:.3f}, "
                    f"LE={mlcan.lhleaf[p, ic, il]:.3f}, "
                    f"ST={mlcan.stleaf[p, ic, il]:.3f}, "
                    f"psil={mlcan.psil[p, ic, il]:.6f}, "
                    f"trleaf={mlcan.trleaf[p, ic, il]:.6f}, "
                    f"APAR={mlcan.apar[p, ic, il]:.6f},"
                    f"energy_err={energy_err:.3e}"
                )

    # 每层叶温简表
    print("[每层叶温检查 (K)]")
    for ic in range(ncan):
        t_sun = mlcan.tleaf[0, ic, 0]
        t_sha = mlcan.tleaf[0, ic, 1]
        print(f"层 {ic + 1}: 阳叶={t_sun:.2f}, 阴叶={t_sha:.2f}")



# ============================
# 7. 每步状态更新
# ============================
def update_forcing_state(mlcan, ds_forcing, t):
    forc_ta = ds_forcing["TBOT"].isel(time=t).values.item()
    forc_rh = ds_forcing["RH"].isel(time=t).values.item()
    forc_pbot = ds_forcing["PSRF"].isel(time=t).values.item()
    forc_wind = ds_forcing["WIND"].values[t, 0, 0]
    forc_flds = ds_forcing["FLDS"].values[t, 0, 0]
    forc_prect = ds_forcing["PRECTmms"].isel(time=t).values.item() if "PRECTmms" in ds_forcing else 0.0

    mlcan.tref[0] = forc_ta
    mlcan.rhref[0] = forc_rh
    mlcan.pref[0] = forc_pbot
    mlcan.uref[0] = forc_wind
    mlcan.irsky[0] = forc_flds

    if forc_ta <= 273.15:
        mlcan.qflx_snow[0] = forc_prect
        mlcan.qflx_rain[0] = 0.0
    else:
        mlcan.qflx_rain[0] = forc_prect
        mlcan.qflx_snow[0] = 0.0

    coszen = 0.7


    if coszen <= 0.0:
        mlcan.swskyb[0, :] = 0.0
        mlcan.swskyd[0, :] = 0.0
        mlcan.solar_zen[0] = np.pi / 2
    else:
        mlcan.solar_zen[0] = np.arccos(coszen)
        fsds = ds_forcing["FSDS"].values[t, 0, 0]
        mlcan.swskyb[0, 0] = fsds * 0.5 * 0.7
        mlcan.swskyd[0, 0] = fsds * 0.5 * 0.3
        mlcan.swskyb[0, 1] = fsds * 0.5 * 0.7
        mlcan.swskyd[0, 1] = fsds * 0.5 * 0.3


def update_canopy_structure(mlcan):
    elai = 3.0
    lai_val = 3.0
    sai_val = 0.5
    mlcan.lai[0] = lai_val
    mlcan.sai[0] = sai_val

    ncan = mlcan.ncan[0]
    dlai = lai_val / ncan
    dpai = (lai_val + sai_val) / ncan

    for ic in range(ncan):
        mlcan.dlai[0, ic] = dlai
        mlcan.dpai[0, ic] = dpai

    recompute_sumpai(mlcan)

    mlcan.tg[0] =298.15 #K
    mlcan.btran[0] = 1.0


# ============================
# 8. 输出收集
# ============================
def collect_step_output(mlcan, time_value, t):
    ncan = int(mlcan.ncan[0])

    output= {
        "timestamp": str(time_value),
        "time_step": t,

        "sw_in_vis": mlcan.swskyb[0, 0] + mlcan.swskyd[0, 0],#入射短波辐射（可见光/近红外），单位 $W/m^2$
        "sw_in_nir": mlcan.swskyb[0, 1] + mlcan.swskyd[0, 1],

        "sw_absorbed_veg_vis": mlcan.swveg[0, 0],#冠层植被（叶片+茎）吸收的短波辐射
        "sw_absorbed_veg_nir": mlcan.swveg[0, 1],

        "sw_absorbed_soil_vis": mlcan.swsoi[0, 0],#穿透冠层后，被地面土壤吸收的短波辐射
        "sw_absorbed_soil_nir": mlcan.swsoi[0, 1],

        "irsky": mlcan.irsky[0],
        "ircan": mlcan.ircan[0],
        "irveg": mlcan.irveg[0],
        "irsoi": mlcan.irsoi[0],

        "albedo_vis": mlcan.albcan[0, 0],#冠层反照率（反射率）
        "albedo_nir": mlcan.albcan[0, 1],

        "lai": mlcan.lai[0],#叶面积指数 (Leaf Area Index)
        "sai": mlcan.sai[0],# 茎面积指数 (Stem Area Index)

        "psis": mlcan.psis[0],#植物叶片水势 (Leaf Water Potential)，MPa
        "rsoil": mlcan.rsoil[0],#土壤阻抗 (Soil Resistance)
        "lsc_total": np.sum(mlcan.lsc[0, :mlcan.ncan[0]]),#植物总液压导度

        "vcmax_top": mlcan.vcmax25[0, mlcan.ncan[0] - 1],
        "vcmax_bottom": mlcan.vcmax25[0, 0],

        "fracsun": np.mean(mlcan.fracsun[0, :mlcan.ncan[0]]),
        "fracsha": np.mean(mlcan.fracsha[0, :mlcan.ncan[0]]),

        "coszen": np.cos(mlcan.solar_zen[0]),
        "dpai_mean": np.mean(mlcan.dpai[0, :mlcan.ncan[0]]),#冠层平均分层面积指数
        # ======================
        # 🌡 边界层导度（⭐核心新增）
        # ======================
        "gbh_sun_mean": np.mean(mlcan.gbh[0, :mlcan.ncan[0], 0]),
        "gbh_sha_mean": np.mean(mlcan.gbh[0, :mlcan.ncan[0], 1]),

        "gbv_sun_mean": np.mean(mlcan.gbv[0, :mlcan.ncan[0], 0]),
        "gbv_sha_mean": np.mean(mlcan.gbv[0, :mlcan.ncan[0], 1]),

        "gbc_sun_mean": np.mean(mlcan.gbc[0, :mlcan.ncan[0], 0]),
        "gbc_sha_mean": np.mean(mlcan.gbc[0, :mlcan.ncan[0], 1]),

        # 总体平均（推荐用于画图）
        "gbh_mean": np.mean(mlcan.gbh[0, :mlcan.ncan[0], :]),
        "gbv_mean": np.mean(mlcan.gbv[0, :mlcan.ncan[0], :]),
        "gbc_mean": np.mean(mlcan.gbc[0, :mlcan.ncan[0], :]),


        "qflx_rain": mlcan.qflx_rain[0],#输入的降水/降雪通量，kg/m^2/s
        "qflx_snow": mlcan.qflx_snow[0],
        "qflx_prec_intr": mlcan.qflx_prec_intr[0] if hasattr(mlcan, "qflx_prec_intr") else np.nan,#被冠层截留并拦截的降水通量（截留水）
        "qflx_prec_grnd_rain": mlcan.qflx_prec_grnd_rain[0] if hasattr(mlcan, "qflx_prec_grnd_rain") else np.nan,#到达地面的穿透降水/降雪量
        "qflx_prec_grnd_snow": mlcan.qflx_prec_grnd_snow[0] if hasattr(mlcan, "qflx_prec_grnd_snow") else np.nan,
        "h2ocan_total": np.sum(mlcan.h2ocan[0, :mlcan.ncan[0]]) if hasattr(mlcan, "h2ocan") else np.nan,#冠层持水总量 (Canopy Water Storage)，kg/m^2
        "fwet_mean": np.mean(mlcan.fwet[0, :mlcan.ncan[0]]) if hasattr(mlcan, "fwet") else np.nan,
        "fdry_mean": np.mean(mlcan.fdry[0, :mlcan.ncan[0]]) if hasattr(mlcan, "fdry") else np.nan,

        "an_mean": np.nanmean(mlcan.an[0, :mlcan.ncan[0], :]),
        "ag_mean": np.nanmean(mlcan.ag[0, :mlcan.ncan[0], :]),
        "gs_mean": np.nanmean(mlcan.gs[0, :mlcan.ncan[0], :]),
        "ci_mean": np.nanmean(mlcan.ci[0, :mlcan.ncan[0], :]),
        "vpd_mean": np.nanmean(mlcan.vpd[0, :mlcan.ncan[0], :]),

        "tleaf_mean": np.nanmean(mlcan.tleaf[0, :mlcan.ncan[0], :]),
        "shleaf_mean": np.nanmean(mlcan.shleaf[0, :mlcan.ncan[0], :]),
        "lhleaf_mean": np.nanmean(mlcan.lhleaf[0, :mlcan.ncan[0], :]),
        "stleaf_mean": np.nanmean(mlcan.stleaf[0, :mlcan.ncan[0], :]),
    }
    # --- 🌡 核心修改：记录每一层的叶温 ---
    # mlcan.tleaf 的维度通常是 [patch, layer, sun/shade]
    for ic in range(ncan):
        # 阳叶温度 (sunlit, 索引为 0)
        output[f"Tleaf_L{ic + 1}_sun"] = mlcan.tleaf[0, ic, 0]
        # 阴叶温度 (shaded, 索引为 1)
        output[f"Tleaf_L{ic + 1}_sha"] = mlcan.tleaf[0, ic, 1]

        # 如果你还想保存每层的光合作用或蒸腾，也可以类似操作：
        output[f"An_L{ic + 1}_sun"] = mlcan.an[0, ic, 0]
        output[f"An_L{ic + 1}_sha"] = mlcan.an[0, ic, 1]

    return output


# ============================
# 9. 模型初始化
# ============================
def setup_model():
    pft_param_file, ds_forcing = load_config_and_data()

    num_patch = 1
    numrad = 2
    nlevcan = 5
    nleaf = 2


    nlevsoi = CONST["NLEVSOI"] #len(levgrnd)

    dz = np.array(CONST["DZS"])
    col = ColumnState(num_patch, nlevsoi)
    for j in range(nlevsoi):
        col.dz[:, j] = dz[j]

    bounds = Bounds()
    surfalb = SurfAlb(num_patch, numrad)
    mlcan = init_mlcanopy(
        num_patch=num_patch,
        nlev=nlevcan,
        numrad=numrad,
        nleaf=nleaf,
        nlevgrnd=nlevsoi
    )

    mlcan.co2ref[:] = 400.0
    mlcan.o2ref[:] = 210.0

    leaf_photo_mod = LeafPhotosynthesisMod(
        pft_param_file=pft_param_file,
        gstyp=2,
        use_colim=False,
        use_acclim=False,
    )

    leaf_temp_mod = LeafTemperatureMod(
        pft_param_file=pft_param_file,
        dtime_sub=300.0,
        no_storage=False,
    )
    stomata_mod = StomataOptimizationMod(
        dtime_sub=300.0,
        leaf_temp_iter=True,
    )

    model = {
        "pft_param_file": pft_param_file,
        "ds_forcing": ds_forcing,

        "bounds": bounds,
        "surfalb": surfalb,
        "col": col,
        "mlcan": mlcan,

        "ntim": len(ds_forcing.time),

        # 模块实例只建一次
        "solar_mod": SolarRadiationMod(pft_param_file),
        "plant_hydr_mod": PlantHydraulicsMod(pft_param_file=pft_param_file),
        "nitr_mod": CanopyNitrogenProfileMod(pft_param_file=pft_param_file),
        "water_mod": CanopyWaterMod(dtime_sub=1800.0, use_h2ocan=True),
        "lw_mod": LongwaveRadiationMod(),
        "leaf_bl_mod":LeafBoundaryLayerMod(pft_param_file=pft_param_file),
        "leaf_photo_mod": leaf_photo_mod,
        "leaf_temp_mod": leaf_temp_mod,
        "stomata_mod": stomata_mod,
        "leaf_fluxes_mod": LeafFluxesMod(leaf_photosynthesis_mod=leaf_photo_mod,leaf_temperature_mod=leaf_temp_mod,stomata_optimization_mod=stomata_mod,gstyp=2,leaf_temp_iter=True, ),
    }

    return model


# ============================
# 10. 单时间步
# ============================
def run_one_timestep(model, t):
    ds_forcing = model["ds_forcing"]
    mlcan = model["mlcan"]

    update_forcing_state(mlcan, ds_forcing, t)
    update_canopy_structure(mlcan)

    current_soil_moisture = np.ones(mlcan.nlevgrnd) * CONST["SWC"]

    solar_radiation_step(
        model["bounds"],
        model["surfalb"],
        mlcan,
        model["solar_mod"]
    )

    plant_hydraulics_step(
        mlcan=mlcan,
        current_soil_moisture=current_soil_moisture,
        col=model["col"],
        plant_hydr_mod=model["plant_hydr_mod"]
    )

    mlcan.evleaf[:] = 0.0001
    mlcan.trleaf[:] = 0.0002
    canopy_nitrogen_step(mlcan, model["nitr_mod"])

    #print(f"【DEBUG】计算前 h2ocan总计: {np.sum(mlcan.h2ocan)}")
    canopy_water_step(mlcan, model["water_mod"])
    #print(f"【DEBUG】计算后 h2ocan总计: {np.sum(mlcan.h2ocan)}")

    lw_radiation_step( model["bounds"],mlcan,model["lw_mod"])

    leaf_bl_step(mlcan,model["leaf_bl_mod"])

    leaf_fluxes_step(mlcan,model["leaf_fluxes_mod"], model["leaf_temp_mod"])


    return collect_step_output(mlcan, ds_forcing["time"].values[t], t)



# ============================
# 11. 时间循环
# ============================
def run_simulation(model):
    output_results = []
    ntim = model["ntim"]
    mlcan = model["mlcan"]
    mlcan.h2ocan[:] = 0.0
    for t in range(ntim):
        print(f"\n>>> 正在计算时间步: {t}/{ntim}")
        step_data = run_one_timestep(model, t)
        output_results.append(step_data)

    return output_results


# ============================
# 12. 保存结果
# ============================
def save_results(results, out_path):
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    print(f"\n模拟完成，结果已保存至 {out_path}")


# ============================
# 13. 主函数
# ============================
def main():
    print("=" * 50)
    print("多层冠层模型")
    print("=" * 50)

    model = setup_model()
    results = run_simulation(model)
    save_results(results,"simulation_results_const.csv")


# ============================
# 14. 运行入口
# ============================
if __name__ == "__main__":
    main()