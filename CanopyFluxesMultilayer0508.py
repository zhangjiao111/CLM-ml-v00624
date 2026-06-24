import os
import io
import math
import contextlib
from dataclasses import dataclass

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
from SoilFluxesMultilayer import SoilFluxesMultilayerMod
from CanopyTurbulence0512 import LookupPsihatINI, CanopyTurbulence

from get_PFT import _load_pft_params, _get_pft_param


@dataclass
class Bounds:
    begp: int = 0
    endp: int = 0

class SurfAlb:
    def __init__(self, num_patch: int, numrad: int):
        self.albgri_col = np.ones((num_patch, numrad)) * 0.15
        self.albgrd_col = np.ones((num_patch, numrad)) * 0.15
        self.albsoib = np.ones((num_patch, numrad)) * 0.2
        self.albsoid = np.ones((num_patch, numrad)) * 0.2


class ColumnState:
    def __init__(self, num_col: int, nlevsoi: int):
        self.dz = np.zeros((num_col, nlevsoi))

class SoilStateForScalar:
    def __init__(self, num_col: int, nlevsoi: int):
        self.thk_col = np.ones((num_col, nlevsoi)) * 1.5
        self.soilresis_col = np.ones(num_col) * 100.0

        self.z_col = np.zeros((num_col, nlevsoi))
        self.zi_col = np.zeros((num_col, nlevsoi))

        # ScalarProfile 当前会从 soilstate_inst 读取 snl_col
        self.snl_col = np.zeros(num_col, dtype=int)

        dz = 0.1
        for c in range(num_col):
            for j in range(nlevsoi):
                self.z_col[c, j] = (j + 0.5) * dz
                self.zi_col[c, j] = j * dz

class TemperatureStateForScalar:
    def __init__(self, num_col: int, nlevsoi: int):
        self.t_soisno_col = np.ones((num_col, nlevsoi)) * 298.15
        self.snl_col = np.zeros(num_col, dtype=int)

def _open_dataset_robust(path: str) -> xr.Dataset:
    if not os.path.exists(path):
        raise FileNotFoundError(f"NetCDF not found: {path}")
    try:
        return xr.open_dataset(path)
    except (FileNotFoundError, OSError):
        return xr.open_dataset(path, engine="scipy")


class CanopyFluxesMultilayer:
    """
    A single-timestep wrapper that follows the CLM CanopyFluxesMultilayer calling
    pattern:
    update_forcing_state -> update_canopy_structure -> prepare_leaf_environment
    -> solar_radiation_step -> plant_hydraulics_step -> canopy_nitrogen_step
    -> (substep循环)
    -> canopy_water_step
    -> longwave_radiation_step
    -> leaf_boundary_layer_step
    -> leaf_fluxes_step
    -> soil_fluxes_step
    -> canopy_turbulence_step
    -> canopy_evaporation
    -> 累积 sum
    All driver-like control flow is contained here; driver0508.py only handles IO.
    """
    def __init__(
        self,
        pft_param_file: str,
        forcing_path: str,
        history_path: str | None = None,
        num_patch: int = 1,
        nlevcan: int = 120,
        nleaf: int = 2,
        numrad: int = 2,
        nlevsoi: int = 8,
        dzs=None,
        canopy_height_m: float = 21.0,
        dz_tall: float = 0.5,
        dz_short: float = 0.1,
        dz_param: float = 5.0,
        integration_sub_layers: int = 100,
        dtime_sub: float = 300.0,
        dtime: float = 1800.0,
        gstyp: int = 2,
        leaf_temp_iter: bool = True,
        use_h2ocan: bool = True,
        debug: bool = True,

        #8、turbulance
        use_turbulence: bool = True,
        turb_type: int = 3,
        use_scalar_profile: bool = True,
        psihat_data_dir: str | None = None,
    ):
        self.pft_param_file = pft_param_file
        self.forcing_path = forcing_path
        self.history_path = history_path
        self.num_patch = num_patch
        self.nlevcan = nlevcan
        self.nleaf = nleaf
        self.numrad = numrad
        self.nlevsoi = nlevsoi
        self.canopy_height_m = float(canopy_height_m)
        self.dz_tall = float(dz_tall)
        self.dz_short = float(dz_short)
        self.dz_param = float(dz_param)
        self.integration_sub_layers = int(integration_sub_layers)

        self.dtime = float(dtime)
        self.dtime_sub = float(dtime_sub)
        self.num_sub_steps = max(1, int(round(self.dtime / self.dtime_sub)))

        self.gstyp = gstyp
        self.debug = debug
        self.leaf_temp_iter = leaf_temp_iter
        self.use_h2ocan = use_h2ocan

        self.pft_params = _load_pft_params(pft_param_file)
        self.ds_forcing = _open_dataset_robust(forcing_path)
        self.ds_history = _open_dataset_robust(history_path) if history_path else None
        self._history_time = None
        self._forcing_time = None
        self._history_has_time = False
        self._forcing_has_time = False
        self._soil_moisture_profile = None

        self.bounds = Bounds()
        self.surfalb = SurfAlb(num_patch, numrad)
        self.col = ColumnState(num_patch, nlevsoi)

        #8.turbulance
        self.use_turbulence = use_turbulence
        self.turb_type = turb_type
        self.use_scalar_profile = use_scalar_profile
        self.soilstate_scalar = SoilStateForScalar(num_patch, nlevsoi)
        self.temperature_scalar = TemperatureStateForScalar(num_patch, nlevsoi)

        if dzs is None:
            dzs = [0.02, 0.04, 0.06, 0.08, 0.12, 0.20, 0.30, 0.50]
        dz = np.array(dzs, dtype=float)
        if len(dz) != nlevsoi:
            raise ValueError(f"dzs length ({len(dz)}) != nlevsoi ({nlevsoi})")
        for j in range(nlevsoi):
            self.col.dz[:, j] = dz[j]

        self.mlcan = MLCanopyType(num_patch, nlevcan, nleaf, numrad, nlevsoi)
        self._init_mlcanopy_constant()

        self.solar_mod = SolarRadiationMod(pft_param_file)
        self.plant_hydr_mod = PlantHydraulicsMod(pft_param_file=pft_param_file)
        self.nitr_mod = CanopyNitrogenProfileMod(pft_param_file=pft_param_file)
        self.water_mod = CanopyWaterMod(dtime_sub=dtime_sub, use_h2ocan=use_h2ocan)
        self.lw_mod = LongwaveRadiationMod()
        self.leaf_bl_mod = LeafBoundaryLayerMod(pft_param_file=pft_param_file)

        self.leaf_photo_mod = LeafPhotosynthesisMod(
            pft_param_file=pft_param_file,
            gstyp=gstyp,
            use_colim=False,
            use_acclim=False,
        )
        self.leaf_temp_mod = LeafTemperatureMod(
            pft_param_file=pft_param_file,
            dtime_sub=dtime_sub,
            no_storage=False,
        )
        self.stomata_mod = StomataOptimizationMod(dtime_sub=dtime_sub, leaf_temp_iter=leaf_temp_iter)

        self.leaf_fluxes_mod = LeafFluxesMod(
            leaf_photosynthesis_mod=self.leaf_photo_mod,
            leaf_temperature_mod=self.leaf_temp_mod,
            stomata_optimization_mod=self.stomata_mod,
            gstyp=gstyp,
            leaf_temp_iter=leaf_temp_iter,
        )

        self.soil_fluxes_mod = SoilFluxesMultilayerMod()

        if self.use_turbulence and self.turb_type in (1, 3):
            try:
                LookupPsihatINI(data_dir=psihat_data_dir)
            except Exception as e:
                print(f"[WARN] LookupPsihatINI failed ({e}); fallback turb_type=2")
                self.turb_type = 2

        self.ntim = int(self.ds_forcing.sizes.get("time", len(self.ds_forcing["time"])))
        self._init_time_axes()

    def _init_time_axes(self):
        def _get_time(ds):
            if ds is None:
                return None, False
            if "time" not in ds:
                return None, False
            t = np.asarray(ds["time"].values)
            return t, True

        self._forcing_time, self._forcing_has_time = _get_time(self.ds_forcing)
        self._history_time, self._history_has_time = _get_time(self.ds_history)

        # Ensure increasing order if possible (expected for hourly series)
        if self._history_has_time and self._history_time.size > 1:
            try:
                if self._history_time[1] < self._history_time[0]:
                    self._history_time = self._history_time[::-1]
            except Exception:
                pass

    def _history_index_for_forcing_step(self, t: int) -> int:
        """
        Map forcing time index -> history time index.
        - If either dataset lacks a usable time axis, fall back to min(t, ntime-1).
        - If time axes exist, use nearest-match on history time.
        """
        if self.ds_history is None:
            return -1

        n_hist = int(self.ds_history.sizes.get("time", 0))
        if n_hist <= 0:
            return -1

        if not (self._forcing_has_time and self._history_has_time):
            return int(min(t, n_hist - 1))

        ft = self._forcing_time[int(min(t, self._forcing_time.size - 1))]
        ht = self._history_time

        # Convert to datetime64[ns] when possible for robust comparisons
        try:
            ft64 = np.datetime64(ft, "ns")
            ht64 = ht.astype("datetime64[ns]", copy=False)
            j = int(np.searchsorted(ht64, ft64))
            if j <= 0:
                return 0
            if j >= ht64.size:
                return int(ht64.size - 1)
            # pick nearest neighbor
            before = ht64[j - 1]
            after = ht64[j]
            return int(j - 1 if (ft64 - before) <= (after - ft64) else j)
        except Exception:
            return int(min(t, n_hist - 1))

    def _read_history_scalar(self, var: str, ti: int) -> float | None:
        if self.ds_history is None or ti < 0:
            return None
        if var not in self.ds_history:
            return None
        da = self.ds_history[var]
        try:
            if "time" in da.dims:
                if "lndgrid" in da.dims:
                    return float(da.isel(time=ti, lndgrid=0).values.item())
                return float(da.isel(time=ti).values.item())
            return float(da.values.item())
        except Exception:
            return None

    def _read_history_profile(self, var: str, ti: int) -> np.ndarray | None:
        if self.ds_history is None or ti < 0:
            return None
        if var not in self.ds_history:
            return None
        da = self.ds_history[var]
        try:
            if "time" in da.dims and "levgrnd" in da.dims:
                if "lndgrid" in da.dims:
                    prof = np.asarray(da.isel(time=ti, lndgrid=0).values, dtype=float)
                else:
                    prof = np.asarray(da.isel(time=ti).values, dtype=float)
                return prof
        except Exception:
            return None
        return None

    def _apply_history_inputs(self, t: int) -> None:
        """
        Apply history(fin2)-like inputs each time step (if history_path provided):
          - BTRAN -> ml.btran
          - ELAI/ESAI -> ml.lai/ml.sai (+ updates dpai/sumpai and layer heights)
          - H2OSOI -> saved as soil moisture profile for PlantHydraulics step
          - COSZEN -> ml.solar_zen (optional; only used by some radiation code paths)
        """
        if self.ds_history is None:
            return

        ml = self.mlcan
        ti = self._history_index_for_forcing_step(t)

        btran = self._read_history_scalar("BTRAN", ti)
        elai = self._read_history_scalar("ELAI", ti)
        esai = self._read_history_scalar("ESAI", ti)
        coszen = self._read_history_scalar("COSZEN", ti)

        # Soil moisture profile (volumetric)
        h2osoi = self._read_history_profile("H2OSOI", ti)

        # Apply canopy structure + btran through the existing updater (keeps dpai/sumpai consistent)
        # Fallback to current values when history var missing.
        lai_val = float(elai) if elai is not None and np.isfinite(elai) else float(ml.lai[0])
        sai_val = float(esai) if esai is not None and np.isfinite(esai) else float(ml.sai[0])
        btran_val = float(btran) if btran is not None and np.isfinite(btran) else float(getattr(ml, "btran", np.ones(ml.num_patches))[0])

        self.update_canopy_structure(lai_val=lai_val, sai_val=sai_val, tg_k=None, btran=btran_val)

        if coszen is not None and np.isfinite(coszen):
            # Keep behavior compatible with legacy expectations: solar_zen = arccos(coszen).
            # Clamp to [-1,1] to avoid NaNs.
            cz = float(np.clip(coszen, -1.0, 1.0))
            ml.solar_zen[:] = np.arccos(cz) if cz > 0.0 else np.pi / 2

        if h2osoi is not None:
            # Map levgrnd profile (often length 15) to our soil levels (nlevsoi).
            src = np.asarray(h2osoi, dtype=float).reshape(-1)
            nsrc = src.size
            ndst = int(ml.nlevgrnd)
            if nsrc == ndst:
                self._soil_moisture_profile = src.copy()
            else:
                # simple depth-index resample (uniform index space)
                xi = np.linspace(0.0, 1.0, nsrc)
                xo = np.linspace(0.0, 1.0, ndst)
                self._soil_moisture_profile = np.interp(xo, xi, src)

    @contextlib.contextmanager
    def _maybe_silence_stdout(self):
        """
        Many legacy modules print diagnostic text that can contain non-ASCII
        characters (e.g., 'm²') which may crash on Windows consoles using GBK.
        For batch runs, default to silencing those prints.
        """
        if self.debug:
            yield
            return
        with contextlib.redirect_stdout(io.StringIO()):
            yield

    # ----------------------------
    # 状态初始化
    # ----------------------------
    def _init_mlcanopy_constant(self):
        ml = self.mlcan
        ml.patch_itype[:] = 7#要不要写死
        ml.nbot[:] = 0
        ml.ntop[:] = self.nlevcan - 1
        ml.ncan[:] = self.nlevcan

        ml.lai[:] = 3.0
        ml.sai[:] = 0.5
        self.update_canopy_structure()

        ml.fracsun[:] = 0.4
        ml.fracsha[:] = 0.6
        ml.swleaf[:] = 0.0
        ml.swveg[:] = 0.0
        ml.swsoi[:] = 0.0
        ml.albcan[:] = 0.0

        ml.root_biomass = np.array([500.0])
        ml.rsoil[:] = 0.0

        ml.h2ocan[:] = 0.0
        ml.fwet[:] = 0.0
        ml.fdry[:] = 1.0
        ml.qflx_prec_intr[:] = 0.0
        ml.qflx_prec_grnd_rain[:] = 0.0
        ml.qflx_prec_grnd_snow[:] = 0.0

        ml.co2ref[:] = 400.0
        ml.o2ref[:] = 210.0

        ml.tg[:] = 298.15

        # SoilFluxesMultilayer fields
        ml.rnsoi = np.zeros(ml.num_patches)
        ml.shsoi = np.zeros(ml.num_patches)
        ml.lhsoi = np.zeros(ml.num_patches)
        ml.gsoi = np.zeros(ml.num_patches)
        ml.etsoi = np.zeros(ml.num_patches)
        ml.eg = np.zeros(ml.num_patches)
        ml.rhg = np.ones(ml.num_patches)

        ml.eflx_sh_grnd = np.zeros(ml.num_patches)
        ml.eflx_sh_snow = np.zeros(ml.num_patches)
        ml.eflx_sh_h2osfc = np.zeros(ml.num_patches)
        ml.eflx_sh_soil = np.zeros(ml.num_patches)

        ml.qflx_evap_soi = np.zeros(ml.num_patches)
        ml.qflx_ev_snow = np.zeros(ml.num_patches)
        ml.qflx_ev_h2osfc = np.zeros(ml.num_patches)
        ml.qflx_ev_soil = np.zeros(ml.num_patches)

        ml.cgrnds = np.zeros(ml.num_patches)
        ml.cgrndl = np.zeros(ml.num_patches)
        ml.cgrnd = np.zeros(ml.num_patches)

        ml.ga_prof = np.ones((ml.num_patches, ml.nlevcan + 1)) * 0.1

        #8.canopyturbulance

        ml.z0mg = np.zeros(ml.num_patches)
        ml.Lc = np.zeros(ml.num_patches)
        ml.obu = np.ones(ml.num_patches) * 100.0
        ml.obu_gah = np.ones(ml.num_patches) * 100.0
        ml.obuold = np.zeros(ml.num_patches)
        ml.nmozsgn = np.zeros(ml.num_patches, dtype=int)
        ml.ustar = np.zeros(ml.num_patches)
        ml.tstar = np.zeros(ml.num_patches)
        ml.qstar = np.zeros(ml.num_patches)
        ml.PrSc = np.ones(ml.num_patches)
        ml.zdisp = np.zeros(ml.num_patches)
        ml.uaf = np.ones(ml.num_patches) * 0.1
        ml.taf = np.copy(ml.tref)
        ml.eaf = np.ones(ml.num_patches) * 2000.0
        ml.qaf = np.zeros(ml.num_patches)
        ml.gah = np.ones(ml.num_patches) * 0.1
        ml.wind_most = np.zeros((ml.num_patches, ml.nlevcan + 1))
        ml.tair_most = np.zeros((ml.num_patches, ml.nlevcan + 1))

    def recompute_sumpai(self):
        ml = self.mlcan
        for p in range(ml.num_patches):
            cum = 0.0
            for ic in range(int(ml.ncan[p]), -1, -1):
                ml.sumpai[p, ic] = cum
                cum += ml.dpai[p, ic]

    def update_canopy_structure(self,
                                lai_val: float = 3.0,
                                sai_val: float = 0.5,
                                tg_k: float  | None = None,#= 298.15,
                                btran: float = 1.0
                                ):
        ml = self.mlcan
        ml.lai[:] = lai_val
        ml.sai[:] = sai_val

        if tg_k is not None:
            ml.tg[:] = tg_k

        ml.btran[:] = btran

        self._update_layer_heights(canopy_height_m=self.canopy_height_m)
        self.recompute_sumpai()

    #zs:canopy air profile 的高度坐标,层中心高度
    #zw:layer boundary height上部边界高度
    def _update_layer_heights(self, canopy_height_m: float):
        ml = self.mlcan

        for p in range(ml.num_patches):
            hc = max(float(canopy_height_m), 0.01)
            zref = float(ml.zref[p]) if np.isfinite(ml.zref[p]) else hc + 10.0
            zref = max(zref, hc + 0.01)

            dz_within = self.dz_tall if hc > self.dz_param else self.dz_short
            ntop_count = max(1, int(np.rint(hc / dz_within)))
            dz_within = hc / float(ntop_count)

            ztop_to_zref = max(zref - hc, dz_within)
            dz_above = dz_within
            nabove = max(1, int(np.rint(ztop_to_zref / dz_above)))
            dz_above = ztop_to_zref / float(nabove)

            ntop = ntop_count - 1
            ncan = ntop + nabove
            if ncan + 1 >= ml.zs.shape[1]:
                raise ValueError(
                    f"ncan+1 ({ncan + 1}) exceeds allocated nlevcan ({ml.nlevcan}); "
                    "increase nlevcan."
                )

            ml.ztop[p] = hc
            ml.zref[p] = zref
            ml.nbot[p] = 0
            ml.ntop[p] = ntop
            ml.ncan[p] = ncan

            ml.zw[p, :] = np.nan
            ml.zs[p, :] = np.nan
            ml.dlai[p, :] = 0.0
            ml.dsai[p, :] = 0.0
            ml.dpai[p, :] = 0.0

            # Interfaces: canopy boundaries from ground to ztop.
            for ib in range(ntop_count + 1):
                ml.zw[p, ib] = ib * dz_within
            ml.zw[p, ntop_count] = hc

            # Interfaces: above-canopy boundaries from ztop to zref.
            for k in range(1, nabove + 1):
                ml.zw[p, ntop_count + k] = hc + k * dz_above
            ml.zw[p, ncan + 1] = zref

            # Layer-center scalar heights for canopy and above-canopy layers.
            for ic in range(ncan + 1):
                ml.zs[p, ic] = 0.5 * (ml.zw[p, ic] + ml.zw[p, ic + 1])

            self._distribute_canopy_area(p, ntop, hc)

    def _beta_pdf(self, zrel, pbeta: float, qbeta: float):
        z = np.clip(np.asarray(zrel, dtype=float), 1.0e-9, 1.0 - 1.0e-9)
        log_beta = math.lgamma(pbeta) + math.lgamma(qbeta) - math.lgamma(pbeta + qbeta)
        return np.exp((pbeta - 1.0) * np.log(z) + (qbeta - 1.0) * np.log1p(-z) - log_beta)

    def _integrate_beta_area(self, total_area: float, zl: float, zu: float,
                             ztop: float, pbeta: float, qbeta: float) -> float:
        if total_area <= 0.0 or zu <= zl or ztop <= 0.0:
            return 0.0
        nsub = max(1, int(self.integration_sub_layers))
        dz = (zu - zl) / nsub
        z = zl + (np.arange(nsub, dtype=float) + 0.5) * dz
        lad = (total_area / ztop) * self._beta_pdf(z / ztop, pbeta, qbeta)
        return float(np.sum(lad * dz))

    def _distribute_canopy_area(self, p: int, ntop: int, ztop: float):
        ml = self.mlcan
        pft_type = int(ml.patch_itype[p])
        try:
            pbeta_lai = float(_get_pft_param(pft_type, "pbeta_lai"))
            qbeta_lai = float(_get_pft_param(pft_type, "qbeta_lai"))
            pbeta_sai = float(_get_pft_param(pft_type, "pbeta_sai"))
            qbeta_sai = float(_get_pft_param(pft_type, "qbeta_sai"))
        except Exception:
            pbeta_lai = qbeta_lai = pbeta_sai = qbeta_sai = 1.0

        for ic in range(ntop + 1):
            zl = float(ml.zw[p, ic])
            zu = float(ml.zw[p, ic + 1])
            ml.dlai[p, ic] = self._integrate_beta_area(ml.lai[p], zl, zu, ztop, pbeta_lai, qbeta_lai)
            ml.dsai[p, ic] = self._integrate_beta_area(ml.sai[p], zl, zu, ztop, pbeta_sai, qbeta_sai)
            ml.dpai[p, ic] = ml.dlai[p, ic] + ml.dsai[p, ic]

    def init_stomata_state_if_needed(self):
        if self.gstyp != 2:
            return

        ml = self.mlcan
        head = 1000.0 * 9.80665 * 1e-6  # MPa/m
        for p in range(ml.num_patches):
            ncan = int(ml.ntop[p]) + 1
            if not np.isfinite(ml.psis[p]):
                ml.psis[p] = -0.5
            for ic in range(ncan):
                if not np.isfinite(ml.lsc[p, ic]) or ml.lsc[p, ic] <= 0.0:
                    ml.lsc[p, ic] = 5.0
                if not np.isfinite(ml.lwp[p, ic]):
                    ml.lwp[p, ic] = ml.psis[p] - head * ml.zs[p, ic]

    # ----------------------------
    # Forcing update and steps
    # ----------------------------
    def update_forcing_state(self, t: int):
        ds = self.ds_forcing
        ml = self.mlcan

        tbot = float(ds["TBOT"].isel(time=t).values.item())
        rh = float(ds["RH"].isel(time=t).values.item())
        psrf = float(ds["PSRF"].isel(time=t).values.item())

        wind = float(ds["WIND"].values[t, 0, 0]) if "WIND" in ds else 1.0
        flds = float(ds["FLDS"].values[t, 0, 0]) if "FLDS" in ds else 400.0
        fsds = float(ds["FSDS"].values[t, 0, 0]) if "FSDS" in ds else 0.0
        prect = float(ds["PRECTmms"].isel(time=t).values.item()) if "PRECTmms" in ds else 0.0

        ml.tref[:] = tbot
        ml.rhref[:] = rh
        ml.pref[:] = psrf
        ml.uref[:] = wind
        ml.irsky[:] = flds
#---------------------------------------------------------------------------------------------------
        ml.thref[:] = tbot
        ml.thvref[:] = tbot

        if "ZBOT" in ds:
            try:
                ml.zref[:] = float(ds["ZBOT"].isel(time=t).values.item())
            except Exception:
                ml.zref[:] = float(np.asarray(ds["ZBOT"]).squeeze())

        rh_frac = rh / 100.0 if rh > 1.0 else rh
        rh_frac = np.clip(rh_frac, 0.05, 1.0)

        ml.eref[:] = rh_frac * 2000.0
        eps = 18.01528 / 28.966
        ml.qref[:] = eps * ml.eref / (ml.pref - (1.0 - eps) * ml.eref)
        ml.qaf[:] = ml.qref
        ml.taf[:] = ml.thref
        ml.eaf[:] = ml.eref
#-----------------------------------------------------------------------------------------------------

        if tbot <= 273.15:
            ml.qflx_snow[:] = prect
            ml.qflx_rain[:] = 0.0
        else:
            ml.qflx_rain[:] = prect
            ml.qflx_snow[:] = 0.0

        # Simple split to direct/diffuse and VIS/NIR.
        coszen = 0.7
        if coszen <= 0.0:
            ml.swskyb[:, :] = 0.0
            ml.swskyd[:, :] = 0.0
            ml.solar_zen[:] = np.pi / 2
        else:
            ml.solar_zen[:] = np.arccos(coszen)
            ml.swskyb[:, 0] = fsds * 0.5 * 0.7
            ml.swskyd[:, 0] = fsds * 0.5 * 0.3
            ml.swskyb[:, 1] = fsds * 0.5 * 0.7
            ml.swskyd[:, 1] = fsds * 0.5 * 0.3

        # Apply fin2/history-like inputs (if provided)
        self._apply_history_inputs(t)

    def init_substep_sums(self):
        ml = self.mlcan
        ncan = int(ml.ntop[0]) + 1

        self._sub_sums = {
            "qflx_prec_intr": np.zeros_like(ml.qflx_prec_intr),
            "ircan": np.zeros_like(ml.ircan),
            "irsoi": np.zeros_like(ml.irsoi),
            "rnleaf": np.zeros_like(ml.rnleaf[:, :ncan, :]),
            "stleaf": np.zeros_like(ml.stleaf[:, :ncan, :]),
            "shleaf": np.zeros_like(ml.shleaf[:, :ncan, :]),
            "lhleaf": np.zeros_like(ml.lhleaf[:, :ncan, :]),
            "trleaf": np.zeros_like(ml.trleaf[:, :ncan, :]),
            "evleaf": np.zeros_like(ml.evleaf[:, :ncan, :]),
            "an": np.zeros_like(ml.an[:, :ncan, :]),
            "ag": np.zeros_like(ml.ag[:, :ncan, :]),
            "gs": np.zeros_like(ml.gs[:, :ncan, :]),
            "ci": np.zeros_like(ml.ci[:, :ncan, :]),
            "vpd": np.zeros_like(ml.vpd[:, :ncan, :]),
            "tleaf": np.zeros_like(ml.tleaf[:, :ncan, :]),
        }

    def solar_radiation_step(self):

        print("\n" + "=" * 50)
        print("1、太阳辐射计算")
        print("=" * 50)
        # with self._maybe_silence_stdout():
        self.solar_mod.solar_radiation(
                self.bounds,
                self.mlcan.num_patches,
                list(range(self.mlcan.num_patches)),
                self.surfalb,
                self.mlcan,
            )

    def plant_hydraulics_step(self, soil_moisture=None):
        print("\n" + "=" * 50)
        print("2、植物水力学计算")
        print("=" * 50)

        ml = self.mlcan
        if soil_moisture is None:
            if self._soil_moisture_profile is not None:
                soil_moisture = np.asarray(self._soil_moisture_profile, dtype=float)
            else:
                soil_moisture = np.ones(ml.nlevgrnd) * 0.25

        waterstate = WaterStateType(ml.num_patches, ml.nlevgrnd)
        soilstate = SoilStateType(ml.num_patches, ml.nlevgrnd)
        for j in range(ml.nlevgrnd):
            soilstate.watsat_col[0, j] = 0.4
            soilstate.hksat_col[0, j] = 0.01
            soilstate.bsw_col[0, j] = 4.0
            soilstate.smp_l_col[0, j] = -1000.0
            soilstate.rootfr_patch[0, j] = 1.0 / ml.nlevgrnd
            waterstate.h2osoi_vol_col[0, j] = float(soil_moisture[j])
            waterstate.h2osoi_ice_col[0, j] = 0.0

        patch = {"column": {i: i for i in range(ml.num_patches)}}
        # with self._maybe_silence_stdout():
        psis, rsoil, soil_et_loss = self.plant_hydr_mod.soil_resistance(
                num_exposedvegp=ml.num_patches,
                filter_exposedvegp=list(range(ml.num_patches)),
                soilstate_inst=soilstate,
                waterstate_inst=waterstate,
                mlcanopy=ml,
                patch=patch,
                col=self.col,
            )
        ml.psis = psis
        ml.rsoil = rsoil
        ml.soil_et_loss = soil_et_loss

        pftcon = {
            1: {
                "minlwp": -2.5,
                "root_radius": 0.0005,
                "root_density": 200000.0,
                "root_resist": 0.01,
                "gplant": 0.5,
            }
        }
        # with self._maybe_silence_stdout():
        lsc = self.plant_hydr_mod.plant_resistance(
                num_exposedvegp=ml.num_patches,
                filter_exposedvegp=list(range(ml.num_patches)),
                mlcanopy=ml,
                pftcon=pftcon,
            )
        ml.lsc = lsc

        self.init_stomata_state_if_needed()

    def canopy_nitrogen_step(self):

        print("\n" + "=" * 50)
        print("3、氮素廓线")
        print("=" * 50)
        # with self._maybe_silence_stdout():
        self.nitr_mod.canopy_nitrogen_profile(
                self.mlcan.num_patches,
                list(range(self.mlcan.num_patches)),
                self.mlcan,
            )

    def canopy_water_step(self):
        print("\n" + "=" * 50)
        print("4、冠层水分")
        print("=" * 50)
        # with self._maybe_silence_stdout():
        self.water_mod.canopy_interception(
                num_exposedvegp=self.mlcan.num_patches,
                filter_exposedvegp=list(range(self.mlcan.num_patches)),
                mlcanopy=self.mlcan,
            )

    def longwave_radiation_step(self):

        print("\n" + "=" * 50)
        print("5、长波辐射")
        print("=" * 50)
        # with self._maybe_silence_stdout():
        self.lw_mod.lw_radiation_driver(
                bounds=self.bounds,
                num_exposedvegp=self.mlcan.num_patches,
                filter_exposedvegp=list(range(self.mlcan.num_patches)),
                mlcan=self.mlcan,
            )

    def leaf_boundary_layer_step(self):
        print("\n" + "=" * 50)
        print("6、叶片边界层模块验证")
        print("=" * 50)

        ml = self.mlcan
        ncan = int(ml.ntop[0]) + 1
        p = 0
        # with self._maybe_silence_stdout():
        for ic in range(ncan):
                for il in range(ml.nleaf):
                    self.leaf_bl_mod.leaf_boundary_layer(p, ic, il, ml)

    def leaf_fluxes_step(self):
        print("\n" + "=" * 50)
        print("7、叶片气象通量模块")
        print("=" * 50)

        ml = self.mlcan
        ncan = int(ml.ntop[0]) + 1

        if not np.all(np.isfinite(ml.tleaf[:, :ncan, :])):
            for p in range(ml.num_patches):
                ml.tleaf[p, :ncan, 0] = ml.tref[p] + 1.0
                ml.tleaf[p, :ncan, 1] = ml.tref[p]
        ml.tleaf_old[:, :ncan, :] = ml.tleaf[:, :ncan, :]

        for p in range(ml.num_patches):
            ml.cair[p, :ncan] = ml.co2ref[p]

        if not np.all(np.isfinite(ml.apar[:, :ncan, :])):
            ml.apar[:, :ncan, :] = ml.swleaf[:, :ncan, :, 0] * 4.6

        for p in range(ml.num_patches):
            if not np.all(np.isfinite(ml.eair[p, :ncan])):
                rh = ml.rhref[p]
                if rh > 1.0:
                    rh = rh / 100.0
                rh = np.clip(rh, 0.05, 1.0)
                ml.eair[p, :ncan] = rh * 2000.0

        ml.cpair[:] = 29.3

        for p in range(ml.num_patches):
            for ic in range(ncan):
                self.leaf_temp_mod.leaf_heat_capacity(p, ic, ml)

        for p in range(ml.num_patches):
            for ic in range(ncan):
                for il in range(ml.nleaf):
                    sw = float(np.nansum(ml.swleaf[p, ic, il, :]))
                    ir = float(ml.irleaf[p, ic]) if np.isfinite(ml.irleaf[p, ic]) else 0.0
                    ml.rnleaf[p, ic, il] = sw + ir

        # with self._maybe_silence_stdout():
        for p in range(ml.num_patches):
                for ic in range(ncan):
                    for il in range(ml.nleaf):
                        self.leaf_fluxes_mod.leaf_fluxes(p, ic, il, ml)
        print("[LeafFluxes 输出检查]")
        print("An mean =", np.nanmean(ml.an[:, :ncan, :]))
        print("vpd=", ml.vpd[:, ncan - 1, :])
        print("gs mean =", np.nanmean(ml.gs[:, :ncan, :]))
        print("Tleaf mean =", np.nanmean(ml.tleaf[:, :ncan, :]))
        print("H mean =", np.nanmean(ml.shleaf[:, :ncan, :]))
        print("LE mean =", np.nanmean(ml.lhleaf[:, :ncan, :]))
        print("APAR mean =", np.nanmean(ml.apar[:, :ncan, :]))
        print("rnleaf mean =", np.nanmean(ml.rnleaf[:, :ncan, :]))
        print("swleaf mean =", np.nanmean(ml.swleaf[:, :ncan, :, :]))
        print("irleaf mean =", np.nanmean(ml.irleaf[:, :ncan]))
        print("stleaf mean =", np.nanmean(ml.stleaf[:, :ncan, :]))
        print("energy err mean =", np.nanmean(
            ml.rnleaf[:, :ncan, :]
            - ml.shleaf[:, :ncan, :]
            - ml.lhleaf[:, :ncan, :]
            - ml.stleaf[:, :ncan, :]
        ))


        print("\n" + "=" * 50)
        print("LeafFluxes 每层输出")
        print("=" * 50)

        for p in range(ml.num_patches):
            print(f"\npatch {p}")

            for ic in range(ncan):
                for il in range(ml.nleaf):
                    leaf = "sun" if il == 0 else "shade"

                    energy_err = (
                            ml.rnleaf[p, ic, il]
                            - ml.shleaf[p, ic, il]
                            - ml.lhleaf[p, ic, il]
                            - ml.stleaf[p, ic, il]
                    )

                    print(
                        f"layer={ic + 1}, {leaf}: "
                        f"Tleaf={ml.tleaf[p, ic, il]:.2f}, "
                        f"An={ml.an[p, ic, il]:.3f}, "
                        f"Ag={ml.ag[p, ic, il]:.3f}, "
                        f"ci={ml.ci[p, ic, il]:.2f}, "
                        f"cs={ml.cs[p, ic, il]:.2f}, "
                        f"gs={ml.gs[p, ic, il]:.3f}, "
                        f"VPD={ml.vpd[p, ic, il]:.2f}, "
                        f"H={ml.shleaf[p, ic, il]:.3f}, "
                        f"LE={ml.lhleaf[p, ic, il]:.3f}, "
                        f"ST={ml.stleaf[p, ic, il]:.3f}, "
                        f"psil={ml.psil[p, ic, il]:.6f}, "
                        f"trleaf={ml.trleaf[p, ic, il]:.6f}, "
                        f"APAR={ml.apar[p, ic, il]:.6f},"
                        f"energy_err={energy_err:.3e}"
                    )

        # 每层叶温简表
        print("[每层叶温检查 (K)]")
        for ic in range(ncan):
            t_sun = ml.tleaf[0, ic, 0]
            t_sha = ml.tleaf[0, ic, 1]
            print(f"层 {ic + 1}: 阳叶={t_sun:.2f}, 阴叶={t_sha:.2f}")

    def canopy_turbulence_step(self, niter: int):
        """Run CanopyTurbulence0512 for wind / ga_prof before leaf and soil fluxes."""
        if not self.use_turbulence:
            return

        print("\n" + "=" * 50)
        print("9、冠层湍流 CanopyTurbulence")
        print("=" * 50)

        ml = self.mlcan
        for p in range(ml.num_patches):
            ncan = int(ml.ncan[p])

            if niter == 1 or not np.all(np.isfinite(ml.tair[p, :ncan + 1])):
                ml.tair[p, :ncan + 1] = ml.tref[p]

            if niter == 1 or not np.all(np.isfinite(ml.eair[p, :ncan + 1])):
                ml.eair[p, :ncan + 1] = ml.eref[p]
            ml.thref[p] = ml.tref[p]
            ml.thvref[p] = ml.tref[p]
            # ml.eair[p, :ncan + 1] = ml.eref[p]
            ml.cair[p, :ncan + 1] = ml.co2ref[p]
            ml.rhomol[p] = ml.pref[p] / (8.314 * ml.tref[p])
            ml.cpair[p] = 29.3
            self.temperature_scalar.t_soisno_col[p, :] = ml.tg[p]
            CanopyTurbulence(
                p=p,
                niter=niter,
                soilstate_inst=self.soilstate_scalar,
                temperature_inst=self.temperature_scalar,
                energyflux_inst=None,
                waterflux_inst=None,
                mlcanopy_inst=ml,
                turb_type=self.turb_type,
                use_scalars=self.use_scalar_profile,
                dtime_sub=self.dtime_sub,
                leaf_temp_iter=self.leaf_temp_iter,
            )

            # 适配当前 Python 叶片模块：
            # CanopyTurbulence0512 空气层是 1..ncan；
            # LeafBoundaryLayer / LeafFluxes 使用 0..ncan-1。
            print("[Before mapping]")
            print("  tair raw =", ml.tair[p, :ncan + 1])
            print("  eair raw =", ml.eair[p, :ncan + 1])

            if not self.use_scalar_profile:
                ml.wind[p, :ncan] = ml.wind[p, 1:ncan + 1]
                ml.tair[p, :ncan] = ml.tair[p, 1:ncan + 1]
                ml.eair[p, :ncan] = ml.eair[p, 1:ncan + 1]
                ml.cair[p, :ncan] = ml.cair[p, 1:ncan + 1]

            print(
                f"Turbulence: p={p}, ustar={ml.ustar[p]:.4f}, "
                f"obu={ml.obu[p]:.3f}, gah={ml.gah[p]:.3f}, "
                f"wind_mean={np.nanmean(ml.wind[p, :ncan]):.3f}, "
                f"ga0={ml.ga_prof[p, 0]:.3f}，"
                f"  turb_type={self.turb_type} , ncan={ncan},use_scalars={self.use_scalar_profile},"
                f"  ustar={ml.ustar[p]:.6g} m/s,"
                f"  obu={ml.obu[p]:.6g} m,"
                f"  zdisp={ml.zdisp[p]:.6g} m,"
                f"  gah={ml.gah[p]:.6g},"
                f"  wind = {ml.wind[p, :]},"
                )
            ncan = int(ml.ncan[p])

            print("\n" + "=" * 50)
            print("CanopyTurbulence 输出检查")
            print("=" * 50)

            print(
                f"  turb_type={self.turb_type}, "
                f"ncan={ncan}, "
                f"ntop={int(ml.ntop[p])}, "
                f"use_scalars={self.use_scalar_profile}"
            )

            print(f"  ustar={ml.ustar[p]:.6g} m/s")
            print(f"  obu={ml.obu[p]:.6g} m")
            print(f"  zdisp={ml.zdisp[p]:.6g} m")
            print(f"  gah={ml.gah[p]:.6g}")

            print("  wind =", ml.wind[p, :ncan + 1])
            print("  ga_prof =", ml.ga_prof[p, :ncan + 1])
            print("  tair =", ml.tair[p, :ncan + 1])
            print("  eair =", ml.eair[p, :ncan + 1])
            print("  cair =", ml.cair[p, :ncan + 1])

            print("  all finite wind =", np.all(np.isfinite(ml.wind[p, :ncan + 1])))
            print("  all finite ga_prof =", np.all(np.isfinite(ml.ga_prof[p, :ncan + 1])))
            print("  all ga_prof > 0 =", np.all(ml.ga_prof[p, :ncan + 1] > 0.0))
            #print(f"  RSL psi sample: psim={psim:.6g}, psic={psic:.6g}")

    def prepare_leaf_environment(self):
        ml = self.mlcan
        ncan = int(ml.ncan[0])
        nleaf = int(ml.ntop[0]) + 1

        # LeafTemperature / Longwave / BoundaryLayer 都需要初始叶温
        if not np.all(np.isfinite(ml.tleaf[:, :nleaf, :])):
            for p in range(ml.num_patches):
                nleaf_p = int(ml.ntop[p]) + 1
                ml.tleaf[p, :nleaf_p, 0] = ml.tref[p] + 1.0
                ml.tleaf[p, :nleaf_p, 1] = ml.tref[p]

        ml.tleaf_old[:, :nleaf, :] = ml.tleaf[:, :nleaf, :]

        # 冠层空气温度
        ml.tair[:, :ncan + 1] = ml.tref[:, None]

        # 风速
        ml.wind[:, :ncan + 1] = np.maximum(ml.uref[:, None], 0.1)

        # 摩尔密度
        ml.rhomol[:] = ml.pref / (8.314 * ml.tref)

        # 空气热容
        ml.cpair[:] = 29.3

        # CO2
        for p in range(ml.num_patches):
            ncan_p = int(ml.ncan[p])
            ml.cair[p, :ncan_p + 1] = ml.co2ref[p]

        # 水汽压
        for p in range(ml.num_patches):
            rh = ml.rhref[p]
            if rh > 1.0:
                rh = rh / 100.0
            rh = np.clip(rh, 0.05, 1.0)
            # 这里先沿用你原来的简化写法
            ncan_p = int(ml.ncan[p])
            ml.eair[p, :ncan_p + 1] = rh * 2000.0

        # 先清空边界层导度，避免上一时间步残留
        ml.gbh[:, :nleaf, :] = 0.0
        ml.gbv[:, :nleaf, :] = 0.0
        ml.gbc[:, :nleaf, :] = 0.0

        self.temperature_scalar.t_soisno_col[:, :] = self.mlcan.tg[:, None]

    # ----------------------------
    # Public APIs
    # ----------------------------
    def _merge_sunshade_state(self):
        """
        CLM logic: because sun/shade fractions change, merge sun/shade state for
        temperatures (and layer-mean lwp) after sub-stepping.
        """
        ml = self.mlcan
        for p in range(ml.num_patches):
            ncan = int(ml.ntop[p]) + 1
            for ic in range(ncan):
                if ml.dpai[p, ic] <= 0.0:
                    continue
                fsun = ml.fracsun[p, ic]
                fsha = ml.fracsha[p, ic]
                if not np.isfinite(fsun) or not np.isfinite(fsha):
                    continue

                t_sun = ml.tleaf[p, ic, 0]
                t_sha = ml.tleaf[p, ic, 1]
                if np.isfinite(t_sun) and np.isfinite(t_sha):
                    t_mix = t_sun * fsun + t_sha * fsha
                    ml.tleaf[p, ic, 0] = t_mix
                    ml.tleaf[p, ic, 1] = t_mix

                if hasattr(ml, "lwp") and ml.lwp is not None:
                    ps_sun = ml.psil[p, ic, 0]
                    ps_sha = ml.psil[p, ic, 1]
                    if np.isfinite(ps_sun) and np.isfinite(ps_sha):
                        ml.lwp[p, ic] = ps_sun * fsun + ps_sha * fsha
    def canopy_fluxes_sum(self):
        """
        汇总多层冠层通量。

        当前主模型约定：
        - 叶片层: ic = 0..ncan-1
        - 叶型: il = 0 sun, il = 1 shade
        - fracsun / fracsha 是每层阳叶/阴叶比例
        - dpai 是每层总 plant area index
        - dlai 是每层 leaf area index

        输出写入 self._flux_sum，同时也写回 mlcanopy 的一些便于输出的字段。
        """
        ml = self.mlcan
        p = 0
        ncan = int(ml.ntop[p]) + 1

        # ---------- 基础权重 ----------
        fracsun = np.asarray(ml.fracsun[p, :ncan], dtype=float)
        fracsha = np.asarray(ml.fracsha[p, :ncan], dtype=float)

        dpai = np.asarray(ml.dpai[p, :ncan], dtype=float)
        dlai = np.asarray(ml.dlai[p, :ncan], dtype=float)

        # 如果 dlai 不可靠，用 dpai 兜底
        if (not np.any(np.isfinite(dlai))) or np.nansum(dlai) <= 0.0:
            dlai = dpai.copy()

        fsun2 = fracsun[:, None]
        fsha2 = fracsha[:, None]

        # 叶型权重：每层 sun/shade 权重
        leaf_frac = np.zeros((ncan, 2), dtype=float)
        leaf_frac[:, 0] = fracsun
        leaf_frac[:, 1] = fracsha

        # 面积权重
        # 对通量 W/m2 leaf 或 umol/m2 leaf/s，需要乘以每层面积
        area_w_dpai = dpai[:, None] * leaf_frac
        area_w_dlai = dlai[:, None] * leaf_frac

        # ---------- 安全读取 ----------
        def arr3(name):
            if hasattr(ml, name):
                return np.asarray(getattr(ml, name)[p, :ncan, :], dtype=float)
            return np.zeros((ncan, 2), dtype=float)

        def arr2(name):
            if hasattr(ml, name):
                return np.asarray(getattr(ml, name)[p, :ncan], dtype=float)
            return np.zeros(ncan, dtype=float)

        rnleaf = arr3("rnleaf")
        shleaf = arr3("shleaf")
        lhleaf = arr3("lhleaf")
        stleaf = arr3("stleaf")
        trleaf = arr3("trleaf")
        evleaf = arr3("evleaf")
        an = arr3("an")
        ag = arr3("ag")
        tleaf = arr3("tleaf")

        # Rd 字段不同代码可能叫 rdleaf / rd / rdark，这里做兼容
        if hasattr(ml, "rdleaf"):
            rd = np.asarray(ml.rdleaf[p, :ncan, :], dtype=float)
        elif hasattr(ml, "rd"):
            rd = np.asarray(ml.rd[p, :ncan, :], dtype=float)
        elif hasattr(ml, "rdark"):
            rd = np.asarray(ml.rdark[p, :ncan, :], dtype=float)
        else:
            # 如果没有 Rd，先用 Ag - An 估算；注意这只是兜底
            rd = ag - an

        # ---------- 叶片层 sun/shade 加权汇总 ----------
        # 能量通量：W/m2 ground
        H_canopy = float(np.nansum(shleaf * area_w_dpai))
        LE_canopy = float(np.nansum(lhleaf * area_w_dpai))
        ST_canopy = float(np.nansum(stleaf * area_w_dpai))
        Rn_canopy = float(np.nansum(rnleaf * area_w_dpai))

        # 碳通量：通常 An/Ag/Rd 是 umol CO2 m-2 leaf s-1
        # 汇总后是 umol CO2 m-2 ground s-1
        An_total = float(np.nansum(an * area_w_dlai))
        GPP_total = float(np.nansum(ag * area_w_dlai))
        Rd_total = float(np.nansum(rd * area_w_dlai))

        # 水汽通量：trleaf/evleaf 通常是 mol H2O m-2 leaf s-1
        # 汇总后是 mol H2O m-2 ground s-1
        Transp_canopy = float(np.nansum(trleaf * area_w_dlai))
        Evap_leaf_canopy = float(np.nansum(evleaf * area_w_dlai))
        ET_canopy_mol = Transp_canopy + Evap_leaf_canopy

        # ---------- 土壤通量 ----------
        H_soil = float(ml.shsoi[p]) if hasattr(ml, "shsoi") else 0.0
        LE_soil = float(ml.lhsoi[p]) if hasattr(ml, "lhsoi") else 0.0
        G_soil = float(ml.gsoi[p]) if hasattr(ml, "gsoi") else 0.0
        Rn_soil = float(ml.rnsoi[p]) if hasattr(ml, "rnsoi") else 0.0

        etsoi = float(ml.etsoi[p]) if hasattr(ml, "etsoi") else 0.0

        # ---------- 总通量 ----------
        H_total = H_canopy + H_soil
        LE_total = LE_canopy + LE_soil
        Rn_total = Rn_canopy + Rn_soil

        # ET: 叶片蒸腾 + 叶面蒸发 + 土壤蒸发
        # 单位保持 mol H2O m-2 ground s-1
        ET_total_mol = ET_canopy_mol + etsoi

        # 也给一个 kg H2O m-2 s-1，方便和水文通量比较
        # 1 mol H2O = 0.01801528 kg
        ET_total_kg = ET_total_mol * 0.01801528

        # 也给一个 mm/s，因为 1 kg/m2 = 1 mm water
        ET_total_mm_s = ET_total_kg

        # ---------- 温度加权 ----------
        lai_total = float(np.nansum(area_w_dlai))
        if lai_total > 0.0:
            Tveg_mean = float(np.nansum(tleaf * area_w_dlai) / lai_total)
        else:
            Tveg_mean = np.nan

        # ---------- 能量闭合诊断 ----------
        # 注意：这里的闭合只是当前 Python 版本的总量诊断
        energy_balance_total = Rn_total - H_total - LE_total - G_soil - ST_canopy

        # ---------- 写入字典 ----------
        self._flux_sum = {
            # canopy
            "H_canopy": H_canopy,
            "LE_canopy": LE_canopy,
            "ST_canopy": ST_canopy,
            "Rn_canopy": Rn_canopy,

            # soil
            "H_soil": H_soil,
            "LE_soil": LE_soil,
            "G_soil": G_soil,
            "Rn_soil": Rn_soil,

            # total energy
            "H_total": H_total,
            "LE_total": LE_total,
            "Rn_total": Rn_total,
            "energy_balance_total": float(energy_balance_total),

            # carbon
            "GPP_total": GPP_total,
            "An_total": An_total,
            "Rd_total": Rd_total,

            # water
            "Transp_canopy_mol": Transp_canopy,
            "Evap_leaf_canopy_mol": Evap_leaf_canopy,
            "ET_canopy_mol": ET_canopy_mol,
            "ET_soil_mol": etsoi,
            "ET_total_mol": ET_total_mol,
            "ET_total_kg": ET_total_kg,
            "ET_total_mm_s": ET_total_mm_s,

            # temperature
            "Tveg_mean": Tveg_mean,
        }

        # ---------- 同时写回 ml，方便其他模块使用 ----------
        ml.H_canopy = H_canopy
        ml.LE_canopy = LE_canopy
        ml.ST_canopy = ST_canopy
        ml.Rn_canopy = Rn_canopy

        ml.H_soil = H_soil
        ml.LE_soil = LE_soil
        ml.G_soil = G_soil
        ml.Rn_soil = Rn_soil

        ml.H_total = H_total
        ml.LE_total = LE_total
        ml.Rn_total = Rn_total
        ml.energy_balance_total = float(energy_balance_total)

        ml.GPP_total = GPP_total
        ml.An_total = An_total
        ml.Rd_total = Rd_total

        ml.Transp_canopy_mol = Transp_canopy
        ml.Evap_leaf_canopy_mol = Evap_leaf_canopy
        ml.ET_canopy_mol = ET_canopy_mol
        ml.ET_soil_mol = etsoi
        ml.ET_total_mol = ET_total_mol
        ml.ET_total_kg = ET_total_kg
        ml.ET_total_mm_s = ET_total_mm_s

        ml.Tveg_mean = Tveg_mean

        if self.debug:
            print("\n" + "=" * 50)
            print("10、CanopyFluxesSum 总通量汇总")
            print("=" * 50)
            print(f"H_canopy  = {H_canopy:.6f} W/m2")
            print(f"LE_canopy = {LE_canopy:.6f} W/m2")
            print(f"H_soil    = {H_soil:.6f} W/m2")
            print(f"LE_soil   = {LE_soil:.6f} W/m2")
            print(f"G_soil    = {G_soil:.6f} W/m2")
            print(f"H_total   = {H_total:.6f} W/m2")
            print(f"LE_total  = {LE_total:.6f} W/m2")
            print(f"Rn_total  = {Rn_total:.6f} W/m2")
            print(f"Energy residual = {energy_balance_total:.6e} W/m2")
            print(f"GPP_total = {GPP_total:.6f} umol CO2/m2/s")
            print(f"An_total  = {An_total:.6f} umol CO2/m2/s")
            print(f"Rd_total  = {Rd_total:.6f} umol CO2/m2/s")
            print(f"ET_total  = {ET_total_mol:.6e} mol H2O/m2/s")
            print(f"ET_total  = {ET_total_mm_s:.6e} mm/s")
            print(f"Tveg_mean = {Tveg_mean:.6f} K")

    def step(self, t: int) -> dict:
        if t < 0 or t >= self.ntim:
            raise IndexError(f"t out of range: {t} (0..{self.ntim-1})")

        ml = self.mlcan

        self.update_forcing_state(t)
        self.prepare_leaf_environment()

        # Outside sub-stepping (radiation / hydraulics / nitrogen)
        self.solar_radiation_step()
        self.plant_hydraulics_step()
        self.canopy_nitrogen_step()

        # Sub-stepping loop (Fortran: CanopyInterception -> Longwave -> Leaf loops -> CanopyEvaporation)
        num_sub_steps = int(self.num_sub_steps)
        patches = list(range(ml.num_patches))

        def _accum_inplace(sum_arr, cur_arr):
            """
            Accumulate cur_arr into sum_arr using the overlapping leading extents.
            Some legacy modules reshape arrays (e.g., ncan vs nlevcan+1); this
            keeps the substep loop robust.
            """
            a = np.asarray(sum_arr)
            b = np.asarray(cur_arr)
            nd = min(a.ndim, b.ndim)
            if nd == 0:
                return a + np.nan_to_num(b)
            slices = tuple(slice(0, min(a.shape[i], b.shape[i])) for i in range(nd))
            a[slices] += np.nan_to_num(b[slices])
            return a

        qflx_prec_intr_sum = np.zeros_like(ml.qflx_prec_intr, dtype=float)
        ircan_sum = np.zeros_like(ml.ircan, dtype=float)
        irsoi_sum = np.zeros_like(ml.irsoi, dtype=float)
        irleaf_sum = np.zeros_like(ml.irleaf, dtype=float)

        rnleaf_sum = np.zeros_like(ml.rnleaf, dtype=float)
        stleaf_sum = np.zeros_like(ml.stleaf, dtype=float)
        shleaf_sum = np.zeros_like(ml.shleaf, dtype=float)
        lhleaf_sum = np.zeros_like(ml.lhleaf, dtype=float)
        trleaf_sum = np.zeros_like(ml.trleaf, dtype=float)
        evleaf_sum = np.zeros_like(ml.evleaf, dtype=float)
        an_sum = np.zeros_like(ml.an, dtype=float)
        ag_sum = np.zeros_like(ml.ag, dtype=float)
        gs_sum = np.zeros_like(ml.gs, dtype=float)

        ci_sum = np.zeros_like(ml.ci, dtype=float)
        vpd_sum = np.zeros_like(ml.vpd, dtype=float)
        tleaf_sum = np.zeros_like(ml.tleaf, dtype=float)

        #--------------substep循环--------------
        for niter in range(1, num_sub_steps + 1):
            ncan0 = int(ml.ncan[0])
            nleaf0 = int(ml.ntop[0]) + 1

            # Save values for previous substep (CLM saves old air/veg too)
            ml.tleaf_old[:, :nleaf0, :] = ml.tleaf[:, :nleaf0, :]
            # ScalarProfile 用的是 tveg_old，不是 tleaf_old
            if hasattr(ml, "tveg_old"):
                ml.tveg_old[:, :nleaf0, :] = ml.tleaf[:, :nleaf0, :]

            if hasattr(ml, "tveg"):
                ml.tveg[:, :nleaf0, :] = ml.tleaf[:, :nleaf0, :]
            # 每个子步更新冠层空气环境，保持和当前 forcing 一致
            # ml.tair[:, :ncan0+1] = ml.tref[:, None]
            # ml.wind[:, :ncan0+1] = np.maximum(ml.uref[:, None], 0.1)
            # ml.rhomol[:] = ml.pref / (8.314 * ml.tref)
            # ml.cpair[:] = 29.3
            #
            # for pp in range(ml.num_patches):
            #     ml.cair[pp, :int(ml.ncan[pp])+1] = ml.co2ref[pp]
            #
            #     rh = ml.rhref[pp]
            #     if rh > 1.0:
            #         rh = rh / 100.0
            #     rh = np.clip(rh, 0.05, 1.0)
            #     ml.eair[pp, :int(ml.ncan[pp])+1] = rh * 2000.0

            ml.rhomol[:] = ml.pref / (8.314 * ml.tref)
            ml.cpair[:] = 29.3

            if niter == 1:
                ml.tair[:, :ncan0 + 1] = ml.tref[:, None]
                ml.wind[:, :ncan0 + 1] = np.maximum(ml.uref[:, None], 0.1)

                for pp in range(ml.num_patches):
                    ncan_pp = int(ml.ncan[pp])
                    ml.cair[pp, :ncan_pp + 1] = ml.co2ref[pp]

                    rh = ml.rhref[pp]
                    if rh > 1.0:
                        rh = rh / 100.0
                    rh = np.clip(rh, 0.05, 1.0)
                    ml.eair[pp, :ncan_pp + 1] = rh * 2000.0
            else:
                # 后续子步只做保险修复，不覆盖上一子步的 ScalarProfile 结果
                for pp in range(ml.num_patches):
                    ncan_pp = int(ml.ncan[pp])

                    bad_t = ~np.isfinite(ml.tair[pp, :ncan_pp + 1])
                    ml.tair[pp, :ncan_pp + 1][bad_t] = ml.tref[pp]

                    bad_e = ~np.isfinite(ml.eair[pp, :ncan_pp + 1])
                    ml.eair[pp, :ncan_pp + 1][bad_e] = ml.eref[pp]

                    bad_w = ~np.isfinite(ml.wind[pp, :ncan_pp + 1])
                    ml.wind[pp, :ncan_pp + 1][bad_w] = max(ml.uref[pp], 0.1)

                    ml.cair[pp, :ncan_pp + 1] = ml.co2ref[pp]

            if hasattr(ml, "tair_old"):
                ml.tair_old[:, :ncan0+1] = ml.tair[:, :ncan0+1]
            if hasattr(ml, "eair_old"):
                ml.eair_old[:, :ncan0+1] = ml.eair[:, :ncan0+1]
            if hasattr(ml, "cair_old"):
                ml.cair_old[:, :ncan0+1] = ml.cair[:, :ncan0+1]

            print(f"\n========== SUBSTEP {niter} ==========")


            # Canopy interception (updates canopy water each substep)
            self.canopy_water_step()

            # Longwave radiation transfer through canopy
            self.longwave_radiation_step()


            # Leaf fluxes for each canopy layer
            for p in patches:
                    # Photosynthesis parameters (Fortran calls PhotosynthesisParam once per patch)
                try:
                    self.leaf_photo_mod.photosynthesis_param(p, ml)
                except Exception as e:
                    print(f"[WARN] photosynthesis_param failed: p={p}, err={e}")

                nbot = int(ml.nbot[p])
                ntop = int(ml.ntop[p])
                print("\n" + "=" *50)
                print("6-7、叶片边界层 + 叶片气象通量模块")
                print("=" * 50)
                ml.air_index_offset = 1 if self.use_scalar_profile else 0
                for ic in range(nbot, ntop + 1):
                        # Leaf heat capacity
                        self.leaf_temp_mod.leaf_heat_capacity(p, ic, ml)

                        # Sunlit + shaded leaves
                        for il in range(ml.nleaf):
                            leaf = "sun" if il == 0 else "shade"
                            ml.rnleaf[p, ic, il] = (
                                ml.swleaf[p, ic, il, 0]
                                + ml.swleaf[p, ic, il, 1]
                                + ml.irleaf[p, ic]
                            )
                            self.leaf_bl_mod.leaf_boundary_layer(p, ic, il, ml)
                            self.leaf_fluxes_mod.leaf_fluxes(p, ic, il, ml)

                            energy_err = (
                                    ml.rnleaf[p, ic, il]
                                    - ml.shleaf[p, ic, il]
                                    - ml.lhleaf[p, ic, il]
                                    - ml.stleaf[p, ic, il]
                            )

                            print(
                                f"sub={niter}, layer={ic + 1}, {leaf}: "
                                f"APAR={ml.apar[p, ic, il]:.3f}, "
                                f"SWVIS={ml.swleaf[p, ic, il, 0]:.3f}, "
                                f"SWNIR={ml.swleaf[p, ic, il, 1]:.3f}, "
                                f"gbh={ml.gbh[p, ic, il]:.3f}, "
                                f"gbv={ml.gbv[p, ic, il]:.3f}, "
                                f"gbc={ml.gbc[p, ic, il]:.3f}, "
                                f"An={ml.an[p, ic, il]:.3f}, "
                                f"gs={ml.gs[p, ic, il]:.3f}, "
                                f"ci={ml.ci[p, ic, il]:.2f}, "
                                f"Tleaf={ml.tleaf[p, ic, il]:.2f}, "
                                f"VPD={ml.vpd[p, ic, il]:.1f}, "
                                f"H={ml.shleaf[p, ic, il]:.2f}, "
                                f"LE={ml.lhleaf[p, ic, il]:.2f}, "
                                f"energy={energy_err:.2e}"
                            )

                print("\n" + "=" * 50)
                print("8、SoilFluxesMultilayer 模块测试")
                print("=" * 50)
                ml.swsoi[p, :] = np.where(np.isfinite(ml.swsoi[p, :]), ml.swsoi[p, :], 0.0)

                if not np.isfinite(ml.irsoi[p]):
                    ml.irsoi[p] = 0.0

                if not np.isfinite(ml.tg[p]):
                    ml.tg[p] = ml.tref[p]

                if not np.isfinite(ml.tair[p, 0]):
                    ml.tair[p, 0] = ml.tref[p]

                if not np.isfinite(ml.eair[p, 0]):
                    ml.eair[p, 0] = 2000.0

                if not np.isfinite(ml.rhomol[p]):
                    ml.rhomol[p] = ml.pref[p] / (8.314 * ml.tref[p])

                if not hasattr(ml, "ga_prof"):
                    ml.ga_prof = np.ones((ml.num_patches, ml.nlevcan + 1)) * 0.1

                if not np.isfinite(ml.ga_prof[p, 0]):
                    ml.ga_prof[p, 0] = 0.1

                soil_out = self.soil_fluxes_mod.soil_fluxes_multilayer(
                    p=p,
                    soilstate_inst=None,
                    temperature_inst=None,
                    energyflux_inst=None,
                    waterflux_inst=None,
                    mlcanopy_inst=ml,
                    col=self.col,
                )

                print(
                    f"SoilFluxes: tg={soil_out['tg']:.2f}, "
                    f"rnsoi={soil_out['rnsoi']:.2f}, "
                    f"Hsoil={soil_out['shsoi']:.2f}, "
                    f"LEsoil={soil_out['lhsoi']:.2f}, "
                    f"Gsoil={soil_out['gsoi']:.2f}, "
                    f"err={soil_out['energy_err']:.2e}"
                )
                # Update canopy intercepted water for evaporation and dew

                self.canopy_turbulence_step(niter)

                if hasattr(self.water_mod, "canopy_evaporation"):
                    try:
                        self.water_mod.canopy_evaporation(p=p, mlcanopy=ml)
                    except Exception:
                        pass
            # 加在这里：本子步 LeafFluxes 全部算完之后
            ncan_debug = int(ml.ntop[0]) + 1
            print(
                f"[SUBSTEP {niter:02d}] "
                f"An={np.nanmean(ml.an[:, :ncan_debug, :]):6.3f}  "
                f"gs={np.nanmean(ml.gs[:, :ncan_debug, :]):6.3f}  "
                f"ci={np.nanmean(ml.ci[:, :ncan_debug, :]):7.2f}  "
                f"Tleaf={np.nanmean(ml.tleaf[:, :ncan_debug, :]):6.2f}"
                )

            # Accumulate variables over all substeps (Fortran accumulates many)
            qflx_prec_intr_sum = _accum_inplace(qflx_prec_intr_sum, ml.qflx_prec_intr)
            ircan_sum = _accum_inplace(ircan_sum, ml.ircan)
            irsoi_sum = _accum_inplace(irsoi_sum, ml.irsoi)
            irleaf_sum = _accum_inplace(irleaf_sum, ml.irleaf)

            rnleaf_sum = _accum_inplace(rnleaf_sum, ml.rnleaf)
            stleaf_sum = _accum_inplace(stleaf_sum, ml.stleaf)
            shleaf_sum = _accum_inplace(shleaf_sum, ml.shleaf)
            lhleaf_sum = _accum_inplace(lhleaf_sum, ml.lhleaf)
            trleaf_sum = _accum_inplace(trleaf_sum, ml.trleaf)
            evleaf_sum = _accum_inplace(evleaf_sum, ml.evleaf)
            an_sum = _accum_inplace(an_sum, ml.an)
            ag_sum = _accum_inplace(ag_sum, ml.ag)
            gs_sum = _accum_inplace(gs_sum, ml.gs)
            ci_sum = _accum_inplace(ci_sum, ml.ci)
            vpd_sum = _accum_inplace(vpd_sum, ml.vpd)
            tleaf_sum = _accum_inplace(tleaf_sum, ml.tleaf)

        inv = 1.0 / float(num_sub_steps)
        # Assign back using overlapping extents (see _accum_inplace rationale)
        n0 = min(ml.qflx_prec_intr.shape[0], qflx_prec_intr_sum.shape[0])
        ml.qflx_prec_intr[:n0] = qflx_prec_intr_sum[:n0] * inv
        n0 = min(ml.ircan.shape[0], ircan_sum.shape[0])
        ml.ircan[:n0] = ircan_sum[:n0] * inv
        n0 = min(ml.irsoi.shape[0], irsoi_sum.shape[0])
        ml.irsoi[:n0] = irsoi_sum[:n0] * inv

        # For multi-d arrays, assign overlap via slicing
        def _assign_overlap(dst, src):
            a = np.asarray(dst)
            b = np.asarray(src)
            nd = min(a.ndim, b.ndim)
            if nd == 0:
                return
            slices = tuple(slice(0, min(a.shape[i], b.shape[i])) for i in range(nd))
            a[slices] = b[slices] * inv

        _assign_overlap(ml.irleaf, irleaf_sum)
        _assign_overlap(ml.rnleaf, rnleaf_sum)
        _assign_overlap(ml.stleaf, stleaf_sum)
        _assign_overlap(ml.shleaf, shleaf_sum)
        _assign_overlap(ml.lhleaf, lhleaf_sum)
        _assign_overlap(ml.trleaf, trleaf_sum)
        _assign_overlap(ml.evleaf, evleaf_sum)
        _assign_overlap(ml.an, an_sum)
        _assign_overlap(ml.ag, ag_sum)
        _assign_overlap(ml.gs, gs_sum)
        _assign_overlap(ml.ci, ci_sum)
        _assign_overlap(ml.vpd, vpd_sum)
        _assign_overlap(ml.tleaf, tleaf_sum)


        self._merge_sunshade_state()
        # 汇总冠层、土壤和总通量
        self.canopy_fluxes_sum()
        return self.collect_output(t)

    def collect_output(self, t: int) -> dict:
        ml = self.mlcan
        ncan = int(ml.ntop[0]) + 1
        time_value = self.ds_forcing["time"].values[t]

        def safe_nanmean(arr):
            arr = np.asarray(arr)
            if arr.size == 0:
                return np.nan
            if not np.any(np.isfinite(arr)):
                return np.nan
            return float(np.nanmean(arr))

        out = {
            "timestamp": str(time_value),
            "time_step": int(t),
            "sw_in_vis": float(ml.swskyb[0, 0] + ml.swskyd[0, 0]),
            "sw_in_nir": float(ml.swskyb[0, 1] + ml.swskyd[0, 1]),
            "irsky": float(ml.irsky[0]),
            "lai": float(ml.lai[0]),
            "sai": float(ml.sai[0]),
            "psis": float(ml.psis[0]) if np.isfinite(ml.psis[0]) else np.nan,
            "rsoil": float(ml.rsoil[0]) if np.isfinite(ml.rsoil[0]) else np.nan,
            "lsc_total": float(np.nansum(ml.lsc[0, :ncan])),
            "an_mean": safe_nanmean(ml.an[0, :ncan, :]),
            "ag_mean": safe_nanmean(ml.ag[0, :ncan, :]),
            "gs_mean": safe_nanmean(ml.gs[0, :ncan, :]),
            "ci_mean": safe_nanmean(ml.ci[0, :ncan, :]),
            "vpd_mean": safe_nanmean(ml.vpd[0, :ncan, :]),
            "tleaf_mean": safe_nanmean(ml.tleaf[0, :ncan, :]),
        }
        fs = getattr(self, "_flux_sum", {})

        out.update({
            "H_canopy": float(fs.get("H_canopy", np.nan)),
            "LE_canopy": float(fs.get("LE_canopy", np.nan)),
            "ST_canopy": float(fs.get("ST_canopy", np.nan)),
            "Rn_canopy": float(fs.get("Rn_canopy", np.nan)),

            "H_soil": float(fs.get("H_soil", np.nan)),
            "LE_soil": float(fs.get("LE_soil", np.nan)),
            "G_soil": float(fs.get("G_soil", np.nan)),
            "Rn_soil": float(fs.get("Rn_soil", np.nan)),

            "H_total": float(fs.get("H_total", np.nan)),
            "LE_total": float(fs.get("LE_total", np.nan)),
            "Rn_total": float(fs.get("Rn_total", np.nan)),
            "energy_balance_total": float(fs.get("energy_balance_total", np.nan)),

            "GPP_total": float(fs.get("GPP_total", np.nan)),
            "An_total": float(fs.get("An_total", np.nan)),
            "Rd_total": float(fs.get("Rd_total", np.nan)),

            "Transp_canopy_mol": float(fs.get("Transp_canopy_mol", np.nan)),
            "Evap_leaf_canopy_mol": float(fs.get("Evap_leaf_canopy_mol", np.nan)),
            "ET_canopy_mol": float(fs.get("ET_canopy_mol", np.nan)),
            "ET_soil_mol": float(fs.get("ET_soil_mol", np.nan)),
            "ET_total_mol": float(fs.get("ET_total_mol", np.nan)),
            "ET_total_kg": float(fs.get("ET_total_kg", np.nan)),
            "ET_total_mm_s": float(fs.get("ET_total_mm_s", np.nan)),

            "Tveg_mean": float(fs.get("Tveg_mean", np.nan)),
        })
        for ic in range(ncan):
            out[f"ci_L{ic + 1}_sun"] = float(ml.ci[0, ic, 0])
            out[f"ci_L{ic + 1}_sha"] = float(ml.ci[0, ic, 1])

            out[f"An_L{ic + 1}_sun"] = float(ml.an[0, ic, 0])
            out[f"An_L{ic + 1}_sha"] = float(ml.an[0, ic, 1])

            out[f"gs_L{ic + 1}_sun"] = float(ml.gs[0, ic, 0])
            out[f"gs_L{ic + 1}_sha"] = float(ml.gs[0, ic, 1])

            out[f"APAR_L{ic + 1}_sun"] = float(ml.apar[0, ic, 0])
            out[f"APAR_L{ic + 1}_sha"] = float(ml.apar[0, ic, 1])
            out[f"SWVIS_L{ic + 1}_sun"] = float(
                ml.swleaf[0, ic, 0, 0]
            )

            out[f"SWVIS_L{ic + 1}_sha"] = float(
                ml.swleaf[0, ic, 1, 0]
            )

            out[f"SWNIR_L{ic + 1}_sun"] = float(
                ml.swleaf[0, ic, 0, 1]
            )

            out[f"SWNIR_L{ic + 1}_sha"] = float(
                ml.swleaf[0, ic, 1, 1]
            )
            out[f"VPD_L{ic + 1}_sun"]= float(
                ml.vpd[0, ic, 0])
            out[f"VPD_L{ic + 1}_sha"] = float(
                ml.vpd[0, ic, 1])
            out[f"Tleaf_L{ic + 1}_sun"] = float(
                ml.tleaf[0, ic, 0])
            out[f"Tleaf_L{ic + 1}_sha"] = float(
                ml.tleaf[0, ic, 1])

            out[f"TA_air_L{ic + 1}"] = float(ml.tair[0, ic])


        out["tg"] = float(ml.tg[0])
        out["rnsoi"] = float(ml.rnsoi[0])
        out["shsoi"] = float(ml.shsoi[0])
        out["lhsoi"] = float(ml.lhsoi[0])
        out["gsoi"] = float(ml.gsoi[0])
        out["etsoi"] = float(ml.etsoi[0])
        out["rhg"] = float(ml.rhg[0])
        out["soil_energy_err"] = float(
            ml.rnsoi[0] - ml.shsoi[0] - ml.lhsoi[0] - ml.gsoi[0]
        )

        return out

    @staticmethod
    def _specific_humidity_gkg(eair_pa: float, pref_pa: float) -> float:
        if not (np.isfinite(eair_pa) and np.isfinite(pref_pa)) or pref_pa <= 0.0:
            return np.nan
        eps = 18.01528 / 28.966
        eair_pa = min(max(float(eair_pa), 0.0), 0.99 * float(pref_pa))
        q_kgkg = eps * eair_pa / (pref_pa - (1.0 - eps) * eair_pa)
        return 1000.0 * q_kgkg

    def _curr_calday(self, t: int) -> float:
        time_value = pd.Timestamp(self.ds_forcing["time"].values[t])
        seconds = (
            time_value.hour * 3600.0
            + time_value.minute * 60.0
            + time_value.second
            + time_value.microsecond * 1.0e-6
        )
        return float(time_value.dayofyear + seconds / 86400.0)

    @staticmethod
    def _safe_value(arr, *idx, default: float = 0.0) -> float:
        try:
            val = float(arr[idx])
        except Exception:
            return default
        return val if np.isfinite(val) else default

    def collect_v1_profile_rows(self, t: int, p: int = 0) -> list[list[float]]:
        """
        Return v1-compatible *_profile.out rows.

        Rows are ordered from top to bottom: all above-canopy air layers first,
        then canopy layers from highest to lowest. Each row has exactly 27
        numeric columns; append_v1_profile_out writes a header on first use.
        """
        ml = self.mlcan
        ncan = int(ml.ncan[p])
        ntop = int(ml.ntop[p])
        nbot = int(ml.nbot[p])
        curr_calday = self._curr_calday(t)
        pref = float(ml.pref[p]) if np.isfinite(ml.pref[p]) else 101325.0

        def air_values(idx: int) -> tuple[float, float, float]:
            wind = self._safe_value(ml.wind, p, idx, default=float(ml.uref[p]))
            tair = self._safe_value(ml.tair, p, idx, default=float(ml.tref[p]))
            eair = self._safe_value(ml.eair, p, idx, default=float(ml.eref[p]))
            return wind, tair, self._specific_humidity_gkg(eair, pref)

        rows: list[list[float]] = []

        for iair in range(ncan, ntop, -1):
            wind, tair, qair = air_values(iair)
            rows.append([
                curr_calday,
                self._safe_value(ml.zs, p, iair, default=float(ml.zref[p])),
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                wind, tair, qair,
            ])

        for ic in range(ntop, nbot - 1, -1):
            dz = self._safe_value(ml.zw, p, ic + 1, default=np.nan) - self._safe_value(ml.zw, p, ic, default=np.nan)
            lad = float(ml.dpai[p, ic] / dz) if np.isfinite(dz) and dz > 0.0 else 0.0
            fracsun = self._safe_value(ml.fracsun, p, ic)
            fracsha = self._safe_value(ml.fracsha, p, ic, default=max(0.0, 1.0 - fracsun))
            wind, tair, qair = air_values(ic)
            vcmax25 = self._safe_value(ml.vcmax25, p, ic)

            rows.append([
                curr_calday,
                self._safe_value(ml.zs, p, ic),
                fracsun,
                lad,
                fracsun * lad,
                fracsha * lad,
                self._safe_value(ml.rnleaf, p, ic, 0),
                self._safe_value(ml.rnleaf, p, ic, 1),
                self._safe_value(ml.shleaf, p, ic, 0),
                self._safe_value(ml.shleaf, p, ic, 1),
                self._safe_value(ml.lhleaf, p, ic, 0),
                self._safe_value(ml.lhleaf, p, ic, 1),
                self._safe_value(ml.an, p, ic, 0),
                self._safe_value(ml.an, p, ic, 1),
                self._safe_value(ml.apar, p, ic, 0),
                self._safe_value(ml.apar, p, ic, 1),
                self._safe_value(ml.gs, p, ic, 0),
                self._safe_value(ml.gs, p, ic, 1),
                self._safe_value(ml.psil, p, ic, 0, default=self._safe_value(ml.lwp, p, ic)),
                self._safe_value(ml.psil, p, ic, 1, default=self._safe_value(ml.lwp, p, ic)),
                self._safe_value(ml.tleaf, p, ic, 0),
                self._safe_value(ml.tleaf, p, ic, 1),
                vcmax25,
                vcmax25,
                wind,
                tair,
                qair,
            ])

        return rows

    def append_v1_profile_out(self, path: str, t: int, p: int = 0) -> None:
        rows = self.collect_v1_profile_rows(t, p=p)
        header = [
            "curr_calday",
            "zs_profile",
            "fracsun_profile",
            "lad",
            "lad_sun",
            "lad_sha",
            "rnleaf_leaf_sun",
            "rnleaf_leaf_sha",
            "shleaf_leaf_sun",
            "shleaf_leaf_sha",
            "lhleaf_leaf_sun",
            "lhleaf_leaf_sha",
            "anet_leaf_sun",
            "anet_leaf_sha",
            "apar_leaf_sun",
            "apar_leaf_sha",
            "gs_leaf_sun",
            "gs_leaf_sha",
            "lwp_hist_leaf_sun",
            "lwp_hist_leaf_sha",
            "tleaf_hist_leaf_sun",
            "tleaf_hist_leaf_sha",
            "vcmax25_leaf_sun",
            "vcmax25_leaf_sha",
            "wind_profile",
            "tair_profile",
            "qair",
        ]
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("\t".join(header) + "\n")
            for row in rows:
                f.write("\t".join(f"{value:.10g}" for value in row) + "\n")

    def run(self, t_start: int = 0, t_end: int | None = None) -> pd.DataFrame:
        if t_end is None:
            t_end = self.ntim
        rows = []
        for t in range(t_start, t_end):
            rows.append(self.step(t))
        return pd.DataFrame(rows)
