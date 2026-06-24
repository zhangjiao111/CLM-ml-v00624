# CLM-v0 NetCDF Inputs: Forcing + Surface

你现在接入的两份 NetCDF（`forcing` + `surf/history`）在代码里的作用可以按“**大气驱动**”和“**陆面状态**”两类来分。下面按你当前仓库里的调用方式（主要参考 `driver0416.py`）把**哪些模块需要哪些输入**、以及 **driver 主循环每步需要喂哪些字段**梳理成清单。

## 1) 两份 nc 的职责

- Forcing（塔基/大气驱动，示例变量见 `data/inputfile/tower-forcing/US-UMB/2006-07.nc`）
  - 典型字段：`TBOT`, `RH`, `PSRF`, `WIND`, `FSDS`, `FLDS`, `PRECTmms`, `LATIXY`, `LONGXY`, `ZBOT`
  - 用途：参考高度处的大气状态 + 入射短波/长波 + 降水

- Surface / history（陆面状态/诊断，示例变量见 `data/inputfile/clm4_5/US-UMB/*.h1.2006.nc`）
  - 典型字段：`COSZEN`, `ELAI`, `ESAI`, `H2OSOI`, `TG`, `TSOI`, `BTRAN`, `SNOW`, 以及坐标 `levgrnd`
  - 用途：太阳天顶角（或其余弦）、冠层结构（LAI/SAI）、土壤含水量剖面、地表/土壤温度等

## 2) driver 主循环：每个时间步“必须读/更新”的输入

按 `driver0416.py` 当前已经连上的模块，建议把每步最少更新项固定成下面这组（其余可后续逐步补齐）：

### A. 大气驱动（来自 forcing nc）

- `TBOT` -> `mlcan.tref`（K）
- `RH` -> `mlcan.rhref`（%）
- `PSRF` -> `mlcan.pref`（Pa）
- `WIND` -> `mlcan.uref`（m/s）
- `FLDS` -> `mlcan.irsky`（W/m2，供长波/能量平衡用）
- `FSDS` -> `mlcan.swskyb`, `mlcan.swskyd`（W/m2，需要你在 driver 里拆分直射/散射 + VIS/NIR）
- `PRECTmms` -> `mlcan.qflx_rain` / `mlcan.qflx_snow`（kg/m2/s；最简可用温度阈值区分雨雪）

### B. 陆面状态（来自 surf/history nc）

- `COSZEN` -> `mlcan.solar_zen`（rad；`solar_zen = arccos(COSZEN)`，并处理夜间 `COSZEN<=0`）
- `ELAI` -> `mlcan.lai`（m2/m2；并更新 `dpai/sumpai`）
- `ESAI` -> `mlcan.sai`（m2/m2）
- `H2OSOI(:,levgrnd)` -> 传给植物水力学（`waterstate.h2osoi_vol_col` 的剖面输入）
- `TG`（可选）-> `mlcan.tg`（K；长波/地表通量会用到）
- `BTRAN`（可选）-> `mlcan.btran`（水分胁迫因子；后续气孔/光合会用到）

### C. 一次性读取（初始化时读一次即可）

- `levgrnd` -> 计算每层厚度 `dz`，写入 `ColumnState.dz`
- PFT 参数 JSON（`pft_params.json`）-> 光学参数、植物水力/光合参数等（`_get_pft_param`）
- 站点经纬度 `LATIXY/LONGXY`（通常只用于派生天文量或记录）

## 3) 模块级依赖：哪些模块需要哪些输入

以你当前仓库文件为准（括号内给出关键变量落点）：

- `SolarRadiationMod.solar_radiation`（`SolarRadiation.py`）
  - 必需：`mlcan.solar_zen`, `mlcan.swskyb/swskyd`, `mlcan.lai/sai`, `mlcan.dpai/sumpai`, `mlcan.patch_itype`
  - 以及：`surfalb.albsoib/albsoid`（现在你用常数；后续可从 surfdata/雪/土壤状态派生）

- `PlantHydraulicsMod.soil_resistance / plant_resistance`（`PlantHydraulics.py`）
  - 每步需要：土壤含水量剖面（`WaterStateType.h2osoi_vol_col`），可选冰含量（`h2osoi_ice_col`）
  - 一次性/慢变：土壤水力参数（`SoilStateType.watsat/hksat/bsw/smp_l`）、根系分布（`rootfr_patch`）、土层厚度（`ColumnState.dz`）、PFT 水力参数（从 JSON）

- `CanopyNitrogenProfileMod.canopy_nitrogen_profile`（`CanopyNitrogenProfile.py`）
  - 需要：`mlcan.dpai/sumpai/ncan/patch_itype` + PFT 生理参数（`vcmaxpft/c3psn` 等）
  - 建议触发时机：当 `LAI` 改变明显时更新；不一定每个时间步都跑

- `LongwaveRadiationMod.longwave_radiation`（`LongwaveRadiation.py`，你后续接入时）
  - 需要：`mlcan.irsky`（forcing `FLDS`）、`mlcan.tleaf`/`mlcan.tg`、地表发射率 `mlcan.emg`、PFT 发射率

- `CanopyFluxesMultilayerMod.canopy_fluxes_multilayer`（`CanopyFluxesMultilayer.py`，你后续完整耦合时）
  - 汇总需要：大气驱动（t/rh/p/u/辐射/降水）、冠层结构（LAI/SAI/层结构）、土壤水热状态（H2OSOI/TSOI/TG/参数）、以及上面各子模块的输出（辐射、阻抗、温度等）

## 4) 推荐接线方式（避免“模块各读各的”）

建议你把读 nc + 时间步切片做成一个“数据层”，driver 每步只做三件事：

1. `forcing_step = get_forcing(t)`：从 forcing nc 提取本步字段并做单位/拆分
2. `surface_step = get_surface(t)`：从 surf nc 提取本步 LAI/SAI/COSZEN/H2OSOI/TG...
3. `apply_to_state(mlcan, soilstate, waterstate, col, forcing_step, surface_step)`：把字段写进状态对象，然后依次调用模块

这样你后续加 `LongwaveRadiation / Photosynthesis / Stomata` 时，只是扩展 `apply_to_state` 和模块调用顺序，不会到处散落 `ds['xxx']`。

