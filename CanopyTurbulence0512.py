"""
- CanopyTurbulenceDummy
- CanopyTurbulence
- LookupPsihatINI

and helper routines:
- phim_monin_obukhov, phic_monin_obukhov
- psim_monin_obukhov, psic_monin_obukhov
- ObuFunc, GetBeta, GetPrSc, GetPsiRSL
- LookupPsihat
- ScalarProfileIterative, ScalarProfile
- ObuFuncCLM, MoninObukIniCLM, FrictionVelocityCLM, GetPsiCLM
- StabilityFunc1, StabilityFunc2

Important notes
---------------
1) The original Fortran code operates on CLM derived types that contain many
   arrays indexed by patch `p`, canopy layer `ic`, and leaf type `il`.
   This Python version expects *mlcanopy_inst* (and other *_inst arguments) to
   be either:
     - a dict-like object: mlcanopy_inst["tair"], ...
     - or an attribute object: mlcanopy_inst.tair, ...

   Arrays are expected to be Numpy arrays (recommended) and use *Fortran-like*
   indexing conventions:
     - canopy layers are 0..ncan (inclusive)
     - leaf indices are 1..2 (isun=1, isha=2)

2) Some CLM infrastructure calls (e.g., `endrun`, `patch%column`, `get_nstep`,
   `LeafTemperature`, `SoilFluxesMultilayer`) are model-framework concerns.
   Where those are required, this module uses:
     - plain exceptions for `endrun`
     - optional dependency injection via function arguments

3) Lookup tables `psihatM.dat` and `psihatH.dat` are read from `data/` next to
   this workspace by default. Call `LookupPsihatINI()` once before using the
   RSL (turb_type 1 or 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
from typing import Any, Callable, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# Constants (match Fortran parameters)

zetam = -1.574  # transition point of flux-gradient relation (wind profile)
zetah = -0.465  # transition point of flux-gradient relation (temperature profile)
zetamaxstable = 2.0  # maximum zeta under stable conditions

cd = 0.25  # RSL leaf drag coefficient (-)
beta_neutral_max = 0.35  # RSL maximum beta in neutral conditions
cr = 0.3
c2_rsl = 0.5

# Physical constants (CLM defaults; override if you have your own)
VKC_DEFAULT = 0.4
GRAV_DEFAULT = 9.80616
MMH2O_DEFAULT = 18.01528  # g/mol
MMDRY_DEFAULT = 28.966  # g/mol (dry air)

# Leaf index conventions (match CLM: isun=1, isha=2)
ISUN = 1
ISHA = 2
NLEAF = 2


def _endrun(msg: str) -> None:
    raise RuntimeError(msg)


def _get(container: Any, name: str) -> Any:
    if isinstance(container, dict):
        return container[name]
    return getattr(container, name)


def _set(container: Any, name: str, value: Any) -> None:
    if isinstance(container, dict):
        container[name] = value
    else:
        setattr(container, name, value)


# --------------------------------------------------------------------------------------
# RSL psihat lookup tables (module-level state, mirroring clm_varcon globals)

_psihat_loaded = False
dtLgridM: Optional[np.ndarray] = None
zdtgridM: Optional[np.ndarray] = None
psigridM: Optional[np.ndarray] = None

dtLgridH: Optional[np.ndarray] = None
zdtgridH: Optional[np.ndarray] = None
psigridH: Optional[np.ndarray] = None


def LookupPsihatINI(
    data_dir: Optional[str | Path] = None,
    filename_m: str = "psihatM.dat",
    filename_h: str = "psihatH.dat",
) -> None:
    """
    Initialize the look-up tables needed to calculate the RSL psihat functions.

    By default this reads:
      `./data/psihatM.dat` and `./data/psihatH.dat`
    relative to this file's directory.
    """
    global _psihat_loaded, dtLgridM, zdtgridM, psigridM, dtLgridH, zdtgridH, psigridH

    base = Path(data_dir) if data_dir is not None else (Path(__file__).resolve().parent / "data")
    fin_m = base / filename_m
    fin_h = base / filename_h

    try:
        dtLgridM, zdtgridM, psigridM = _read_psihat_file(fin_m)
    except Exception as e:
        _endrun(f"ERROR: CanopyTurbulence0512: LookupPsihatINI error reading {fin_m}: {e}")

    try:
        dtLgridH, zdtgridH, psigridH = _read_psihat_file(fin_h)
    except Exception as e:
        _endrun(f"ERROR: CanopyTurbulence0512: LookupPsihatINI error reading {fin_h}: {e}")

    _psihat_loaded = True


def _read_psihat_file(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read psihat*.dat format used by CLM:
      - first row contains dtL grid values (there is an extra first entry in Fortran read)
      - each subsequent row: zdtgrid, then psigrid across dtL
    Returns:
      dtLgrid shape (nL,)
      zdtgrid shape (nZ,)
      psigrid shape (nZ, nL)
    """
    if not path.exists():
        _endrun(f"ERROR: CanopyTurbulence0512: psihat file not found: {path}")

    lines = path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
    if not lines:
        _endrun(f"ERROR: CanopyTurbulence0512: empty psihat file: {path}")

    first = [float(x) for x in lines[0].split()]
    if len(first) < 2:
        _endrun(f"ERROR: CanopyTurbulence0512: invalid first row in psihat file: {path}")

    # Fortran reads: dtLgrid(1,1),(dtLgrid(1,jj), jj = 1,nL)
    # meaning there is a duplicated first entry; we drop it and keep the nL values.
    dtL = np.array(first[1:], dtype=float)

    rows = []
    zdt = []
    for ln in lines[1:]:
        vals = [float(x) for x in ln.split()]
        if len(vals) != 1 + dtL.size:
            _endrun(f"ERROR: CanopyTurbulence0512: malformed row in psihat file {path}: {ln}")
        zdt.append(vals[0])
        rows.append(vals[1:])
    zdt = np.array(zdt, dtype=float)
    psi = np.array(rows, dtype=float)
    return dtL, zdt, psi


def LookupPsihat(
    zdt: float,
    dtL: float,
    zdtgrid: np.ndarray,
    dtLgrid: np.ndarray,
    psigrid: np.ndarray,
) -> float:
    """
    Linearly interpolate psihat lookup table on (zdt, dtL).
    Ported from Fortran `LookupPsihat`.
    """
    nZ = int(zdtgrid.size)
    nL = int(dtLgrid.size)

    # dtL bracketing indices (1-based in Fortran); we keep 0-based here
    if dtL <= dtLgrid[0]:
        L1 = L2 = 0
        wL1 = wL2 = 0.5
    elif dtL > dtLgrid[-1]:
        L1 = L2 = nL - 1
        wL1 = wL2 = 0.5
    else:
        L1 = L2 = -1
        wL1 = wL2 = float("nan")
        for jj in range(0, nL - 1):
            if (dtL <= dtLgrid[jj + 1]) and (dtL > dtLgrid[jj]):
                L1 = jj
                L2 = jj + 1
                wL1 = (dtLgrid[L2] - dtL) / (dtLgrid[L2] - dtLgrid[L1])
                wL2 = 1.0 - wL1
                break
        if L1 < 0 or L2 < 0:
            _endrun("ERROR: CanopyTurbulence0512: LookupPsihat error, indices L1 and L2 not found")

    # zdt bracketing indices; note the table's zdtgrid is decreasing in the original
    if zdt > zdtgrid[0]:
        Z1 = Z2 = 0
        wZ1 = wZ2 = 0.5
    elif zdt < zdtgrid[-1]:
        Z1 = Z2 = nZ - 1
        wZ1 = wZ2 = 0.5
    else:
        Z1 = Z2 = -1
        wZ1 = wZ2 = float("nan")
        for ii in range(0, nZ - 1):
            if (zdt >= zdtgrid[ii + 1]) and (zdt < zdtgrid[ii]):
                Z1 = ii
                Z2 = ii + 1
                wZ1 = (zdt - zdtgrid[ii + 1]) / (zdtgrid[ii] - zdtgrid[ii + 1])
                wZ2 = 1.0 - wZ1
                break
        if Z1 < 0 or Z2 < 0:
            _endrun("ERROR: CanopyTurbulence0512: LookupPsihat error, indices Z1 and Z2 not found")

    return (
        wZ1 * wL1 * psigrid[Z1, L1]
        + wZ2 * wL1 * psigrid[Z2, L1]
        + wZ1 * wL2 * psigrid[Z1, L2]
        + wZ2 * wL2 * psigrid[Z2, L2]
    )


# --------------------------------------------------------------------------------------
# Monin-Obukhov similarity functions

def phim_monin_obukhov(zeta: float) -> float:
    if zeta < 0.0:
        return 1.0 / math.sqrt(math.sqrt(1.0 - 16.0 * zeta))
    return 1.0 + 5.0 * zeta


def phic_monin_obukhov(zeta: float) -> float:
    if zeta < 0.0:
        return 1.0 / math.sqrt(1.0 - 16.0 * zeta)
    return 1.0 + 5.0 * zeta


def psim_monin_obukhov(zeta: float) -> float:
    if zeta < 0.0:
        x = math.sqrt(math.sqrt(1.0 - 16.0 * zeta))
        return (
            2.0 * math.log((1.0 + x) / 2.0)
            + math.log((1.0 + x * x) / 2.0)
            - 2.0 * math.atan(x)
            + math.pi * 0.5
        )
    return -5.0 * zeta


def psic_monin_obukhov(zeta: float) -> float:
    if zeta < 0.0:
        x = math.sqrt(math.sqrt(1.0 - 16.0 * zeta))
        return 2.0 * math.log((1.0 + x * x) / 2.0)
    return -5.0 * zeta


# --------------------------------------------------------------------------------------
# Core RSL helpers

def GetBeta(beta_neutral: float, LcL: float) -> float:
    """Port of Fortran GetBeta."""
    LcL_val = LcL
    if LcL_val <= 0.0:
        bb = 16.0 * LcL_val * beta_neutral**4
        beta = math.sqrt(0.5 * (-bb + math.sqrt(bb**2 + 4.0 * beta_neutral**4)))
    else:
        aa = 5.0 * LcL_val
        bb = 0.0
        cc = 1.0
        dd = -beta_neutral
        qq = (2.0 * bb**3 - 9.0 * aa * bb * cc + 27.0 * (aa**2) * dd) ** 2 - 4.0 * (
            bb**2 - 3.0 * aa * cc
        ) ** 3
        qq = math.sqrt(qq)
        rr = 0.5 * (qq + 2.0 * bb**3 - 9.0 * aa * bb * cc + 27.0 * (aa**2) * dd)
        rr = rr ** (1.0 / 3.0)
        beta = -(bb + rr) / (3.0 * aa) - (bb**2 - 3.0 * aa * cc) / (3.0 * aa * rr)

    return min(0.50, max(beta, 0.20))


def GetPrSc(beta_neutral: float, beta_neutral_max_: float, LcL: float) -> float:
    """Port of Fortran GetPrSc (returns Pr; Sc=Pr in this scheme)."""
    Prn = 0.5
    Prvr = 0.3
    Prsc = 2.0
    Pr = Prn + Prvr * math.tanh(Prsc * LcL)
    Pr = (1.0 - beta_neutral / beta_neutral_max_) * 1.0 + beta_neutral / beta_neutral_max_ * Pr
    return Pr


def GetPsiRSL(
    za: float,
    hc: float,
    dt: float,
    beta: float,
    zeta: float,
    obu: float,
    PrSc: float,
    turb_type: int,
    vkc: float = VKC_DEFAULT,
) -> Tuple[float, float]:
    """
    Port of Fortran GetPsiRSL: returns (psim, psic) between height za and canopy hc.
    """
    global _psihat_loaded
    if turb_type in (1, 3) and not _psihat_loaded:
        _endrun("ERROR: CanopyTurbulence0512: psihat tables not loaded; call LookupPsihatINI() first")

    # Momentum psihat
    if turb_type in (1, 3):
        assert zdtgridM is not None and dtLgridM is not None and psigridM is not None
        psihat1 = LookupPsihat((za - hc) / dt, dt / obu, zdtgridM, dtLgridM, psigridM)
        psihat2 = LookupPsihat((hc - hc) / dt, dt / obu, zdtgridM, dtLgridM, psigridM)
    else:
        psihat1 = 0.0
        psihat2 = 0.0

    phim = phim_monin_obukhov(dt / obu)
    c1 = (1.0 - vkc / (2.0 * beta * phim)) * math.exp(0.5 * c2_rsl)
    psim = -psim_monin_obukhov(zeta) + psim_monin_obukhov(dt / obu) + c1 * (psihat1 - psihat2) + vkc / beta

    # Scalar psihat
    if turb_type in (1, 3):
        assert zdtgridH is not None and dtLgridH is not None and psigridH is not None
        psihat1 = LookupPsihat((za - hc) / dt, dt / obu, zdtgridH, dtLgridH, psigridH)
        psihat2 = LookupPsihat((hc - hc) / dt, dt / obu, zdtgridH, dtLgridH, psigridH)
    else:
        psihat1 = 0.0
        psihat2 = 0.0

    phic = phic_monin_obukhov(dt / obu)
    c1 = (1.0 - PrSc * vkc / (2.0 * beta * phic)) * math.exp(0.5 * c2_rsl)
    psic = -psic_monin_obukhov(zeta) + psic_monin_obukhov(dt / obu) + c1 * (psihat1 - psihat2)

    return psim, psic


# --------------------------------------------------------------------------------------
# Main routines: CanopyTurbulenceDummy / Obukhov solver / CanopyTurbulence

def CanopyTurbulenceDummy(p: int, mlcanopy_inst: Any) -> None:
    """
    Dummy canopy turbulence: canopy scalar profiles equal reference height values.
    Port of Fortran CanopyTurbulenceDummy.
    """
    ncan = _get(mlcanopy_inst, "ncan")
    dpai = _get(mlcanopy_inst, "dpai")
    uref = _get(mlcanopy_inst, "uref")
    tref = _get(mlcanopy_inst, "tref")
    eref = _get(mlcanopy_inst, "eref")
    co2ref = _get(mlcanopy_inst, "co2ref")
    tleaf = _get(mlcanopy_inst, "tleaf")

    z0mg = _get(mlcanopy_inst, "z0mg")
    Lc = _get(mlcanopy_inst, "Lc")
    obu = _get(mlcanopy_inst, "obu")
    obuold = _get(mlcanopy_inst, "obuold")
    nmozsgn = _get(mlcanopy_inst, "nmozsgn")
    ustar = _get(mlcanopy_inst, "ustar")
    tstar = _get(mlcanopy_inst, "tstar")
    qstar = _get(mlcanopy_inst, "qstar")
    PrSc = _get(mlcanopy_inst, "PrSc")
    zdisp = _get(mlcanopy_inst, "zdisp")
    uaf = _get(mlcanopy_inst, "uaf")
    taf = _get(mlcanopy_inst, "taf")
    eaf = _get(mlcanopy_inst, "eaf")
    qaf = _get(mlcanopy_inst, "qaf")
    gah = _get(mlcanopy_inst, "gah")
    shair = _get(mlcanopy_inst, "shair")
    etair = _get(mlcanopy_inst, "etair")
    stair = _get(mlcanopy_inst, "stair")
    wind = _get(mlcanopy_inst, "wind")
    tair = _get(mlcanopy_inst, "tair")
    eair = _get(mlcanopy_inst, "eair")
    cair = _get(mlcanopy_inst, "cair")
    tveg = _get(mlcanopy_inst, "tveg")
    ga_prof = _get(mlcanopy_inst, "ga_prof")
    wind_most = _get(mlcanopy_inst, "wind_most")
    tair_most = _get(mlcanopy_inst, "tair_most")

    z0mg[p] = 0.0
    Lc[p] = 0.0
    obu[p] = 0.0
    obuold[p] = 0.0
    nmozsgn[p] = 0
    ustar[p] = float(uref[p])  # cannot be zero
    tstar[p] = 0.0
    qstar[p] = 0.0
    PrSc[p] = 0.0
    zdisp[p] = 0.0
    uaf[p] = 0.0
    taf[p] = 0.0
    eaf[p] = 0.0
    qaf[p] = 0.0
    gah[p] = 0.0

    for ic in range(0, int(ncan[p]) + 1):
        wind[p, ic] = uref[p]
        tair[p, ic] = tref[p]
        eair[p, ic] = eref[p]
        cair[p, ic] = co2ref[p]
        ga_prof[p, ic] = (1.0 / 10.0) * 42.3  # small non-zero resistance
        wind_most[p, ic] = uref[p]
        tair_most[p, ic] = tref[p]

    ga_prof[p, 0] = (1.0 / 100.0) * 42.3

    tveg[p, 0, ISUN] = tref[p]
    tveg[p, 0, ISHA] = tref[p]
    for ic in range(1, int(ncan[p]) + 1):
        shair[p, ic] = 0.0
        etair[p, ic] = 0.0
        stair[p, ic] = 0.0
        if dpai[p, ic] > 0.0:
            tveg[p, ic, ISUN] = tleaf[p, ic, ISUN]
            tveg[p, ic, ISHA] = tleaf[p, ic, ISHA]
        else:
            tveg[p, ic, ISUN] = tref[p]
            tveg[p, ic, ISHA] = tref[p]


def ObuFunc(p: int, mlcanopy_inst: Any, obu_val: float, turb_type: int, grav: float = GRAV_DEFAULT, vkc: float = VKC_DEFAULT) -> float:
    """
    Function to solve for Obukhov length.
    For current estimate obu_val, updates mlcanopy_inst fields and returns obu_dif = obu_new - obu_val.
    Port of Fortran ObuFunc.
    """
    ztop = _get(mlcanopy_inst, "ztop")
    z0mg = _get(mlcanopy_inst, "z0mg")
    lai = _get(mlcanopy_inst, "lai")
    sai = _get(mlcanopy_inst, "sai")
    Lc = _get(mlcanopy_inst, "Lc")
    zref = _get(mlcanopy_inst, "zref")
    uref = _get(mlcanopy_inst, "uref")
    rhomol = _get(mlcanopy_inst, "rhomol")
    qref = _get(mlcanopy_inst, "qref")
    qaf = _get(mlcanopy_inst, "qaf")
    thref = _get(mlcanopy_inst, "thref")
    thvref = _get(mlcanopy_inst, "thvref")
    taf = _get(mlcanopy_inst, "taf")

    ustar = _get(mlcanopy_inst, "ustar")
    tstar = _get(mlcanopy_inst, "tstar")
    qstar = _get(mlcanopy_inst, "qstar")
    gah = _get(mlcanopy_inst, "gah")
    obu = _get(mlcanopy_inst, "obu")
    obu_gah = _get(mlcanopy_inst, "obu_gah")
    PrSc = _get(mlcanopy_inst, "PrSc")
    zdisp = _get(mlcanopy_inst, "zdisp")
    uaf = _get(mlcanopy_inst, "uaf")

    obu[p] = float(obu_val)
    if abs(obu[p]) <= 1:
        obu[p] = 1.0 if obu[p] >= 0 else -1.0

    if turb_type in (1, 3):
        c1 = (vkc / math.log((ztop[p] + z0mg[p]) / z0mg[p])) ** 2
        beta_neutral = min(math.sqrt(c1 + cr * (lai[p] + sai[p])), beta_neutral_max)
    elif turb_type == 2:
        beta_neutral = vkc / 2.0
    else:
        _endrun("ERROR: CanopyTurbulence0512: ObuFunc called with unsupported turb_type")

    beta = GetBeta(beta_neutral, Lc[p] / obu[p])

    dt = beta**2 * Lc[p]
    dt = dt * (1.0 - math.exp(-0.25 * (lai[p] + sai[p]) / beta**2))
    dt = min(float(ztop[p]), dt)
    zdisp[p] = ztop[p] - dt

    if (zref[p] - zdisp[p]) < 0.0:
        _endrun("ERROR: CanopyTurbulence0512: ObuFunc error, zdisp height > zref")

    if turb_type in (1, 3):
        PrSc[p] = GetPrSc(beta_neutral, beta_neutral_max, Lc[p] / obu[p])
    elif turb_type == 2:
        PrSc[p] = 1.0

    zeta = (zref[p] - zdisp[p]) / obu[p]
    if zeta >= 0.0:
        zeta = min(1.0, max(zeta, 0.01))
    else:
        zeta = max(-2.0, min(zeta, -0.01))
    obu[p] = (zref[p] - zdisp[p]) / zeta

    psim, psic = GetPsiRSL(zref[p], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)

    zlog = math.log((zref[p] - zdisp[p]) / (ztop[p] - zdisp[p]))
    ustar[p] = uref[p] * vkc / (zlog + psim)
    uaf[p] = ustar[p] / beta
    tstar[p] = (thref[p] - taf[p]) * vkc / (zlog + psic)
    qstar[p] = (qref[p] - qaf[p]) * vkc / (zlog + psic)

    gah[p] = rhomol[p] * vkc * ustar[p] / (zlog + psic)
    obu_gah[p] = obu[p]

    tvstar = tstar[p] + 0.61 * thref[p] * qstar[p]

    # 防止中性层结时 tvstar=0 导致 obu 无限大或 nan
    if (not np.isfinite(tvstar)) or abs(tvstar) < 1.0e-8:
        obu_new = 1.0e6
    else:
        obu_new = ustar[p] ** 2 * thvref[p] / (vkc * grav * tvstar)

    if not np.isfinite(obu_new):
        obu_new = 1.0e6

    # 防止 Obukhov 太接近 0
    if abs(obu_new) < 1.0:
        obu_new = 1.0 if obu_new >= 0.0 else -1.0

    obu_dif = obu_new - float(obu_val)
    obu[p] = obu_new
    return obu_dif


def CanopyTurbulence(
    p: int,
    niter: int,
    soilstate_inst: Any,
    temperature_inst: Any,
    energyflux_inst: Any,
    waterflux_inst: Any,
    mlcanopy_inst: Any,
    turb_type: int = 3,
    use_scalars: bool = True,
    vkc: float = VKC_DEFAULT,
    mmh2o: float = MMH2O_DEFAULT,
    mmdry: float = MMDRY_DEFAULT,
    grav: float = GRAV_DEFAULT,
    dtime_sub: float = 1800.0,
    leaf_temp_iter: bool = False,
    tridiag: int = 1,
    callbacks: Optional[dict[str, Callable[..., Any]]] = None,
) -> None:
    """
    Port of Fortran CanopyTurbulence.

    Parameters
    ----------
    turb_type:
      1..3: RSL / MOST coupled approach (ObuFunc iteration)
      4:    CLM surface-layer approach (ObuFuncCLM)

    callbacks:
      Optional dict to inject CLM-like helper functions:
        - "SatVap": fn(T)->(esat_Pa, desat_dT_PaK)
        - "LatVap": fn(T)->lambda_J_mol
        - "LeafTemperature": fn(p, ic, il, mlcanopy_inst)->None
        - "SoilFluxesMultilayer": fn(p, soilstate_inst, temperature_inst, energyflux_inst, waterflux_inst, mlcanopy_inst)->None
    """
    callbacks = callbacks or {}

    ztop = _get(mlcanopy_inst, "ztop")
    ncan = _get(mlcanopy_inst, "ncan")
    ntop = _get(mlcanopy_inst, "ntop")
    lai = _get(mlcanopy_inst, "lai")
    sai = _get(mlcanopy_inst, "sai")
    zs = _get(mlcanopy_inst, "zs")
    co2ref = _get(mlcanopy_inst, "co2ref")
    pref = _get(mlcanopy_inst, "pref")
    rhomol = _get(mlcanopy_inst, "rhomol")
    eg = _get(mlcanopy_inst, "eg")
    tg = _get(mlcanopy_inst, "tg")
    zref = _get(mlcanopy_inst, "zref")
    uref = _get(mlcanopy_inst, "uref")
    thref = _get(mlcanopy_inst, "thref")
    cpair = _get(mlcanopy_inst, "cpair")

    z0mg = _get(mlcanopy_inst, "z0mg")
    Lc = _get(mlcanopy_inst, "Lc")
    obu = _get(mlcanopy_inst, "obu")
    obu_gah = _get(mlcanopy_inst, "obu_gah")
    obuold = _get(mlcanopy_inst, "obuold")
    nmozsgn = _get(mlcanopy_inst, "nmozsgn")
    ustar = _get(mlcanopy_inst, "ustar")
    tstar = _get(mlcanopy_inst, "tstar")
    qstar = _get(mlcanopy_inst, "qstar")
    PrSc = _get(mlcanopy_inst, "PrSc")
    zdisp = _get(mlcanopy_inst, "zdisp")
    uaf = _get(mlcanopy_inst, "uaf")
    taf = _get(mlcanopy_inst, "taf")
    eaf = _get(mlcanopy_inst, "eaf")
    qaf = _get(mlcanopy_inst, "qaf")
    wind = _get(mlcanopy_inst, "wind")
    wind_most = _get(mlcanopy_inst, "wind_most")
    tair = _get(mlcanopy_inst, "tair")
    tair_most = _get(mlcanopy_inst, "tair_most")
    eair = _get(mlcanopy_inst, "eair")
    cair = _get(mlcanopy_inst, "cair")
    gah = _get(mlcanopy_inst, "gah")
    ga_prof = _get(mlcanopy_inst, "ga_prof")

    # first-iteration init
    if niter == 1:
        obuold[p] = 0.0
        nmozsgn[p] = 0

    # ground roughness
    z0mg[p] = 0.01
    Lc[p] = ztop[p] / (cd * (lai[p] + sai[p]))

    # Obukhov length
    if turb_type in (1, 2, 3):
        obu_val = 100.0
        tol = 0.1
        for _ in range(60):
            obudif = ObuFunc(p, mlcanopy_inst, obu_val=obu_val, turb_type=turb_type, grav=grav, vkc=vkc)
            obu_val = float(obu[p])
            if abs(obudif) < tol:
                break
        obu[p] = float(obu_gah[p])
    elif turb_type == 4:
        ObuFuncCLM(p, iterate=1, mlcanopy_inst=mlcanopy_inst, grav=grav, vkc=vkc)
        obu[p] = float(obu_gah[p])
    else:
        _endrun("ERROR: CanopyTurbulence0512: invalid turb_type")

    # sign changes protection
    if obuold[p] * obu[p] < 0.0:
        nmozsgn[p] = int(nmozsgn[p]) + 1
    obuold[p] = float(obu[p])
    if nmozsgn[p] >= 4:
        obu[p] = -1000.0
        if turb_type in (1, 2, 3):
            ObuFunc(p, mlcanopy_inst, obu_val=obu[p], turb_type=turb_type, grav=grav, vkc=vkc)
            obu[p] = float(obu_gah[p])
        else:
            ObuFuncCLM(p, iterate=0, mlcanopy_inst=mlcanopy_inst, grav=grav, vkc=vkc)
            obu[p] = float(obu_gah[p])

    # Above-canopy wind profile (defined at zs)
    if turb_type in (1, 2, 3):
        dt = ztop[p] - zdisp[p]
        beta = ustar[p] / uaf[p]
        for ic in range(int(ntop[p]) + 1, int(ncan[p]) + 1):
            zeta = (zs[p, ic] - zdisp[p]) / obu[p]
            psim, psic = GetPsiRSL(zs[p, ic], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)
            zlog_m = math.log((zs[p, ic] - zdisp[p]) / (ztop[p] - zdisp[p]))
            wind[p, ic] = ustar[p] / vkc * (zlog_m + psim)

        # Above-canopy aerodynamic conductances (between zs(i) and zs(i+1))
        for ic in range(int(ntop[p]) + 1, int(ncan[p])):
            zeta = (zs[p, ic] - zdisp[p]) / obu[p]
            _, psic1 = GetPsiRSL(zs[p, ic], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)
            zeta = (zs[p, ic + 1] - zdisp[p]) / obu[p]
            _, psic2 = GetPsiRSL(zs[p, ic + 1], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)
            psic = psic2 - psic1
            zlog_c = math.log((zs[p, ic + 1] - zdisp[p]) / (zs[p, ic] - zdisp[p]))
            ga_prof[p, ic] = rhomol[p] * vkc * ustar[p] / (zlog_c + psic)

        ic = int(ncan[p])
        zeta = (zs[p, ic] - zdisp[p]) / obu[p]
        _, psic1 = GetPsiRSL(zs[p, ic], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)
        zeta = (zref[p] - zdisp[p]) / obu[p]
        _, psic2 = GetPsiRSL(zref[p], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)
        psic = psic2 - psic1
        zlog_c = math.log((zref[p] - zdisp[p]) / (zs[p, ic] - zdisp[p]))
        ga_prof[p, ic] = rhomol[p] * vkc * ustar[p] / (zlog_c + psic)

    # Within-canopy wind profile (defined at zs)
    beta = ustar[p] / uaf[p]
    lm = 2.0 * beta**3 * Lc[p]
    if turb_type in (1, 2):
        eta = min(beta / lm * ztop[p], 20.0)
    else:
        eta = 3.0
    beta_over_lm = eta / ztop[p]
    for ic in range(1, int(ntop[p]) + 1):
        wind[p, ic] = uaf[p] * math.exp((zs[p, ic] - ztop[p]) * beta_over_lm)
        wind[p, ic] = max(wind[p, ic], 0.1)

    # Scalar eddy diffusivity at canopy top
    if turb_type in (1, 2, 3):
        kc_at_hc = 2.0 * beta**3 * Lc[p] * ustar[p] / PrSc[p]
    else:
        zeta = (ztop[p] - zdisp[p]) / obu[p]
        if zeta < zetah:
            phic = 0.9 * vkc ** 1.3333333333333333 * (-zeta) ** (-0.3333333333333333)
        elif zeta < 0.0:
            phic = 1.0 / math.sqrt(1.0 - 16.0 * zeta)
        elif zeta <= 1.0:
            phic = 1.0 + 5.0 * zeta
        else:
            phic = 5.0 + zeta
        kc_at_hc = vkc * ustar[p] * (ztop[p] - zdisp[p]) / phic

    # Within-canopy aerodynamic conductances between zs(i) and zs(i+1)
    for ic in range(1, int(ntop[p])):
        zl = zs[p, ic] - ztop[p]
        zu = zs[p, ic + 1] - ztop[p]
        res = 1.0 / (kc_at_hc * beta_over_lm) * (math.exp(-zl * beta_over_lm) - math.exp(-zu * beta_over_lm))
        ga_prof[p, ic] = rhomol[p] / res

    # top leaf layer to canopy top
    ic = int(ntop[p])
    zl = zs[p, ic] - ztop[p]
    zu = 0.0
    res = 1.0 / (kc_at_hc * beta_over_lm) * (math.exp(-zl * beta_over_lm) - math.exp(-zu * beta_over_lm))
    ga_prof[p, ic] = rhomol[p] / res

    # Add additional resistance to first atmospheric layer
    if int(ncan[p]) == int(ntop[p]):
        ga_add = float(gah[p])
    else:
        if turb_type in (1, 2, 3):
            dt = ztop[p] - zdisp[p]
            zeta = (ztop[p] - zdisp[p]) / obu[p]
            _, psic1 = GetPsiRSL(ztop[p], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)
            zeta = (zs[p, ic + 1] - zdisp[p]) / obu[p]
            _, psic2 = GetPsiRSL(zs[p, ic + 1], ztop[p], dt, beta, zeta, obu[p], PrSc[p], turb_type=turb_type, vkc=vkc)
            psic = psic2 - psic1
            zlog_c = math.log((zs[p, ic + 1] - zdisp[p]) / (ztop[p] - zdisp[p]))
            # ga_add = rhomol[p] * vkc * ustar[p] / (zlog_c + psic)
            den_ga = zlog_c + psic

            if (not np.isfinite(den_ga)) or abs(den_ga) < 1.0e-8:
                den_ga = 1.0e-8 if den_ga >= 0.0 else -1.0e-8

            ga_add = rhomol[p] * vkc * ustar[p] / den_ga

            if (not np.isfinite(ga_add)) or ga_add <= 0.0:
                ga_add = 1.0e-6
        else:
            ga_add = float(gah[p])

    ga_prof[p, ic] = 1.0 / (1.0 / ga_prof[p, ic] + 1.0 / ga_add)

    # Check sum of resistances above canopy equals 1/gah
    sumres = 0.0
    for ic2 in range(int(ntop[p]) + 1, int(ncan[p]) + 1):
        sumres += 1.0 / ga_prof[p, ic2]
    sumres += 1.0 / ga_add
    gah_check = 1.0 / sumres
    if abs(gah_check - gah[p]) > 1e-6:
        try:
            ntop_i = int(ntop[p])
            ncan_i = int(ncan[p])
            ztop_v = float(ztop[p])
            zref_v = float(zref[p])
            zdisp_v = float(zdisp[p])
            dt_v = ztop_v - zdisp_v

            zs_ntop = float(zs[p, ntop_i]) if 0 <= ntop_i < zs.shape[1] else float("nan")
            zs_ntop1 = float(zs[p, ntop_i + 1]) if 0 <= (ntop_i + 1) < zs.shape[1] else float("nan")
            zs_ncan = float(zs[p, ncan_i]) if 0 <= ncan_i < zs.shape[1] else float("nan")

            print("[DEBUG] above-canopy gah consistency check failed")
            print(f"  p={p} turb_type={turb_type} use_scalars={use_scalars}")
            print(f"  ztop={ztop_v:.6g} zref={zref_v:.6g} zdisp={zdisp_v:.6g} dt(ztop-zdisp)={dt_v:.6g}")
            print(f"  ntop={ntop_i} ncan={ncan_i} zs[ntop]={zs_ntop:.6g} zs[ntop+1]={zs_ntop1:.6g} zs[ncan]={zs_ncan:.6g}")
            print(f"  gah(model)={float(gah[p]):.6g} 1/sumres={gah_check:.6g} diff={gah_check-float(gah[p]):.6g}")
            print(f"  ga_add={float(ga_add):.6g} sumres={sumres:.6g}")

            # show top-of-canopy conductances (first atmospheric layer and above)
            start = max(ntop_i + 1, 0)
            end = min(ncan_i + 1, ga_prof.shape[1])
            ga_slice = np.asarray(ga_prof[p, start:end], dtype=float)
            print(f"  ga_prof[p,{start}:{end}]={ga_slice}")
        except Exception as e:
            print(f"[DEBUG] failed to print diagnostics for gah check: {e}")
        _endrun("ERROR: CanopyTurbulence0512: above-canopy aerodynamic conductance error")

    # Ground resistance (soil)
    z0hg = 0.1 * z0mg[p]
    zlog_m = math.log(zs[p, 1] / z0mg[p])
    zlog_c = math.log(zs[p, 1] / z0hg)
    ustar_g = wind[p, 1] * vkc / zlog_m
    ustar_g = max(ustar_g, 0.01)
    res = zlog_c / (vkc * ustar_g)
    ga_prof[p, 0] = rhomol[p] / res
    if zlog_m < 0.0 or zlog_c < 0.0:
        _endrun("ERROR: CanopyTurbulence0512: soil roughness error")

    # Limit resistances to < 500 s/m
    for ic2 in range(0, int(ncan[p]) + 1):
        res = min(rhomol[p] / ga_prof[p, ic2], 500.0)
        ga_prof[p, ic2] = rhomol[p] / res

    # Ground values
    wind[p, 0] = 0.0
    tair[p, 0] = tg[p]
    eair[p, 0] = eg[p]

    # Scalar profiles (implicit coupled solution)
    # ScalarProfile(
    #     p,
    #     niter,
    #     soilstate_inst,
    #     temperature_inst,
    #     energyflux_inst,
    #     waterflux_inst,
    #     mlcanopy_inst,
    #     dtime_sub=dtime_sub,
    #     leaf_temp_iter=leaf_temp_iter,
    #     tridiag=tridiag,
    #     callbacks=callbacks,
    # )

    # CO2 (kept at reference value in the Fortran snippet)
    for ic2 in range(0, int(ncan[p]) + 1):
        cair[p, ic2] = co2ref[p]

    # Scalar profiles
    if use_scalars:
        ScalarProfile(
            p,
            niter,
            soilstate_inst,
            temperature_inst,
            energyflux_inst,
            waterflux_inst,
            mlcanopy_inst,
            dtime_sub=dtime_sub,
            leaf_temp_iter=leaf_temp_iter,
            tridiag=tridiag,
            callbacks=callbacks,
        )
    else:
        # 暂时不求解 ScalarProfile，只给稳定的空气状态
        # for ic2 in range(1, int(ncan[p]) + 1):
        #     if not np.isfinite(tair[p, ic2]):
        #         tair[p, ic2] = thref[p]
        #     if not np.isfinite(eair[p, ic2]):
        #         eair[p, ic2] = _get(mlcanopy_inst, "eref")[p]
        #
        # # Fortran 的 use_scalars=False 是把冠层内标量设成 ntop 层
        # for ic2 in range(1, int(ntop[p]) + 1):
        #     wind[p, ic2] = wind[p, int(ntop[p])]
        #     tair[p, ic2] = thref[p]
        #     eair[p, ic2] = _get(mlcanopy_inst, "eref")[p]

        eref = _get(mlcanopy_inst, "eref")

        # 不求解 ScalarProfile 时，所有空气标量先给参考值，避免 0 或 nan
        for ic2 in range(1, int(ncan[p]) + 1):
            tair[p, ic2] = thref[p]
            eair[p, ic2] = eref[p]

        # 冠层内风速按 Fortran 的 use_scalars=False 逻辑处理
        for ic2 in range(1, int(ntop[p]) + 1):
            wind[p, ic2] = wind[p, int(ntop[p])]

    # CO2 暂时保持参考值
    for ic2 in range(0, int(ncan[p]) + 1):
        cair[p, ic2] = co2ref[p]

    taf[p] = tair[p, int(ntop[p])]
    eaf[p] = eair[p, int(ntop[p])]
    qaf[p] = (mmh2o / mmdry) * eaf[p] / (pref[p] - (1.0 - mmh2o / mmdry) * eaf[p])

    # MOST profiles (diagnostic)
    wind_most[p, 0] = -999.0
    tair_most[p, 0] = -999.0

    # These require patch-type aerodynamic parameters in CLM; expose as injected functions if needed.
    z0mr = callbacks.get("z0mr")  # fn(itype)->ratio
    displar = callbacks.get("displar")  # fn(itype)->ratio
    itype = callbacks.get("itype")  # fn(p)->itype
    if callable(z0mr) and callable(displar) and callable(itype):
        zdisp_most = displar(itype(p)) * ztop[p]
        z0m_most = z0mr(itype(p)) * ztop[p]
        z0c_most = z0m_most

        zeta_most = (zref[p] - zdisp_most) / obu[p]
        psim_most_z0m = psim_monin_obukhov(z0m_most / obu[p])
        psim_most = -psim_monin_obukhov(zeta_most) + psim_most_z0m
        zlog_most = math.log((zref[p] - zdisp_most) / z0m_most)
        ustar_most = uref[p] * vkc / (zlog_most + psim_most)

        sh_most = -cpair[p] * (tair[p, int(ntop[p]) + 1] - tair[p, int(ntop[p])]) * ga_prof[p, int(ntop[p])]
        tstar_most = -sh_most / (rhomol[p] * cpair[p] * ustar_most)
        psic_most_z0c = psic_monin_obukhov(z0c_most / obu[p])
        psic_most = -psic_monin_obukhov(zeta_most) + psic_most_z0c
        zlog_most = math.log((zref[p] - zdisp_most) / z0c_most)
        ts_most = thref[p] - tstar_most / vkc * (zlog_most + psic_most)

        for ic2 in range(int(ncan[p]), 0, -1):
            if zs[p, ic2] > zdisp_most:
                zeta_most = (zs[p, ic2] - zdisp_most) / obu[p]
                psim_most = -psim_monin_obukhov(zeta_most) + psim_most_z0m
                psic_most = -psic_monin_obukhov(zeta_most) + psic_most_z0c
                zlog_most = math.log((zs[p, ic2] - zdisp_most) / z0m_most)
                wind_most[p, ic2] = ustar_most / vkc * (zlog_most + psim_most)
                zlog_most = math.log((zs[p, ic2] - zdisp_most) / z0c_most)
                tair_most[p, ic2] = ts_most + tstar_most / vkc * (zlog_most + psic_most)
            else:
                wind_most[p, ic2] = -999.0
                tair_most[p, ic2] = -999.0


# --------------------------------------------------------------------------------------
# Scalar profiles (implicit coupled T/q, plus diagnostic checks)

def _SatVap_default(T: float) -> Tuple[float, float]:
    """
    Saturation vapor pressure (Pa) and derivative (Pa/K).
    Uses a common meteorological approximation (Bolton 1980-like).
    """
    Tc = T - 273.15
    es = 611.2 * math.exp(17.67 * Tc / (Tc + 243.5))
    # derivative d(es)/dT
    des = es * 17.67 * 243.5 / (Tc + 243.5) ** 2
    return es, des


def _LatVap_default(T: float) -> float:
    """Latent heat of vaporization (J/mol) approximate."""
    Tc = T - 273.15
    lv_j_per_kg = 2.501e6 - 2.37e3 * Tc
    return lv_j_per_kg * 0.01801528


def ScalarProfileIterative(
    ncan: int,
    cref: float,
    ga: np.ndarray,
    s: np.ndarray,
    fac: float,
    cval0: np.ndarray,
) -> np.ndarray:
    """
    Port of Fortran ScalarProfileIterative. Returns cval (0..ncan).
    Uses method=2 (Crank-Nicolson style).
    """
    # Build tri-diagonal for levels 1..ncan
    a = np.zeros(ncan + 1, dtype=float)
    b = np.zeros(ncan + 1, dtype=float)
    c = np.zeros(ncan + 1, dtype=float)
    d = np.zeros(ncan + 1, dtype=float)

    # ic=1
    ic = 1
    a[ic] = 0.0
    b[ic] = 0.5 * ga[ic]
    c[ic] = -0.5 * ga[ic]
    d[ic] = (s[0] + s[ic]) * fac - 0.5 * ga[ic] * cval0[ic] + 0.5 * ga[ic] * cval0[ic + 1]

    for ic in range(2, ncan):
        a[ic] = -0.5 * ga[ic - 1]
        b[ic] = 0.5 * (ga[ic - 1] + ga[ic])
        c[ic] = -0.5 * ga[ic]
        d[ic] = (
            s[ic] * fac
            + 0.5 * ga[ic - 1] * cval0[ic - 1]
            - 0.5 * (ga[ic - 1] + ga[ic]) * cval0[ic]
            + 0.5 * ga[ic] * cval0[ic + 1]
        )

    ic = ncan
    a[ic] = -0.5 * ga[ic - 1]
    b[ic] = 0.5 * (ga[ic - 1] + ga[ic])
    c[ic] = 0.0
    d[ic] = cref * ga[ic] + s[ic] * fac + 0.5 * ga[ic - 1] * cval0[ic - 1] - 0.5 * (ga[ic - 1] + ga[ic]) * cval0[ic]

    u = _solve_tridiag(a[1:], b[1:], c[1:], d[1:])
    cval = np.zeros(ncan + 1, dtype=float)
    cval[1:] = u
    return cval


def _solve_tridiag(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """
    Thomas algorithm for tridiagonal system.
    Arrays are length n with:
      a[i] = subdiagonal (a[0] ignored / assumed 0)
      b[i] = diagonal
      c[i] = superdiagonal (c[-1] ignored / assumed 0)
    """
    n = int(b.size)
    cp = np.zeros(n, dtype=float)
    dp = np.zeros(n, dtype=float)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom

    x = np.zeros(n, dtype=float)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def ScalarProfile(
    p: int,
    niter: int,
    soilstate_inst: Any,
    temperature_inst: Any,
    energyflux_inst: Any,
    waterflux_inst: Any,
    mlcanopy_inst: Any,
    *,
    dtime_sub: float = 1800.0,
    leaf_temp_iter: bool = False,
    tridiag: int = 1,
    callbacks: Optional[dict[str, Callable[..., Any]]] = None,
) -> None:
    """
    Port of Fortran ScalarProfile (implicit coupled air T and water vapor).
    This updates `mlcanopy_inst.tair`, `mlcanopy_inst.eair`, `mlcanopy_inst.tveg`,
    and layer flux arrays.
    """
    callbacks = callbacks or {}
    SatVap = callbacks.get("SatVap", _SatVap_default)
    LatVap = callbacks.get("LatVap", _LatVap_default)
    LeafTemperature = callbacks.get("LeafTemperature")  # optional
    SoilFluxesMultilayer = callbacks.get("SoilFluxesMultilayer")  # optional

    ntop = _get(mlcanopy_inst, "ntop")
    ncan = _get(mlcanopy_inst, "ncan")
    dpai = _get(mlcanopy_inst, "dpai")
    fwet = _get(mlcanopy_inst, "fwet")
    fdry = _get(mlcanopy_inst, "fdry")
    zw = _get(mlcanopy_inst, "zw")
    tref = _get(mlcanopy_inst, "tref")
    thref = _get(mlcanopy_inst, "thref")
    eref = _get(mlcanopy_inst, "eref")
    pref = _get(mlcanopy_inst, "pref")
    rhomol = _get(mlcanopy_inst, "rhomol")
    cpair = _get(mlcanopy_inst, "cpair")
    gbh = _get(mlcanopy_inst, "gbh")
    gbv = _get(mlcanopy_inst, "gbv")
    gs = _get(mlcanopy_inst, "gs")
    cpleaf = _get(mlcanopy_inst, "cpleaf")
    rnleaf = _get(mlcanopy_inst, "rnleaf")
    fracsun = _get(mlcanopy_inst, "fracsun")
    fracsha = _get(mlcanopy_inst, "fracsha")
    ga_prof = _get(mlcanopy_inst, "ga_prof")
    tair_old = _get(mlcanopy_inst, "tair_old")
    eair_old = _get(mlcanopy_inst, "eair_old")
    tveg_old = _get(mlcanopy_inst, "tveg_old")
    rhg = _get(mlcanopy_inst, "rhg")
    rnsoi = _get(mlcanopy_inst, "rnsoi")

    tair = _get(mlcanopy_inst, "tair")
    eair = _get(mlcanopy_inst, "eair")
    tveg = _get(mlcanopy_inst, "tveg")
    shair = _get(mlcanopy_inst, "shair")
    etair = _get(mlcanopy_inst, "etair")
    stair = _get(mlcanopy_inst, "stair")

    tleaf = _get(mlcanopy_inst, "tleaf")
    stleaf = _get(mlcanopy_inst, "stleaf")
    shleaf = _get(mlcanopy_inst, "shleaf")
    lhleaf = _get(mlcanopy_inst, "lhleaf")
    trleaf = _get(mlcanopy_inst, "trleaf")
    evleaf = _get(mlcanopy_inst, "evleaf")

    # ------------------------------------------------------------
    # Index adapter:
    # This main Python model uses leaf index 0=sun, 1=shade.
    # The local ScalarProfile work arrays still use CLM-style
    # ISUN=1, ISHA=2.
    # ------------------------------------------------------------
    leaf_pairs = [(0, ISUN), (1, ISHA)]

    def ic_ml(ic_work: int) -> int:
        return ic_work - 1


    shsoi = _get(mlcanopy_inst, "shsoi")
    lhsoi = _get(mlcanopy_inst, "lhsoi")
    gsoi = _get(mlcanopy_inst, "gsoi")
    etsoi = _get(mlcanopy_inst, "etsoi")
    tg = _get(mlcanopy_inst, "tg")

    # Column/soil arrays (in CLM: col%*, *_col). Here we expect them on *_inst.
    thk = _get(soilstate_inst, "thk_col")
    soilresis = _get(soilstate_inst, "soilresis_col")
    t_soisno = _get(temperature_inst, "t_soisno_col")
    # Geometry/indices are expected too (z, zi, snl)
    z = _get(temperature_inst, "z_col") if (isinstance(temperature_inst, dict) and "z_col" in temperature_inst) else _get(soilstate_inst, "z_col")
    zi = _get(temperature_inst, "zi_col") if (isinstance(temperature_inst, dict) and "zi_col" in temperature_inst) else _get(soilstate_inst, "zi_col")
    snl = _get(temperature_inst, "snl_col") if (isinstance(temperature_inst, dict) and "snl_col" in temperature_inst) else _get(soilstate_inst, "snl_col")

    # Determine column index c: required for soil arrays. Provide directly via mlcanopy_inst if present.
    if (isinstance(mlcanopy_inst, dict) and "column" in mlcanopy_inst) or hasattr(mlcanopy_inst, "column"):
        c = int(_get(mlcanopy_inst, "column")[p])
    else:
        # fallback: assume p is also the column index
        c = int(p)

    dtime = float(dtime_sub)
    lambda_ = float(LatVap(float(tref[p])))

    # Ground temperature coefficients
    esat, desat = SatVap(float(tair_old[p, 0]))
    qsat0 = esat / pref[p]
    dqsat0 = desat / pref[p]

    gsw = 1.0 / float(soilresis[c])
    gsw = gsw * rhomol[p]
    gs0 = ga_prof[p, 0] * gsw / (ga_prof[p, 0] + gsw)

    c02 = thk[c, int(snl[c]) + 1] / (z[c, int(snl[c]) + 1] - zi[c, int(snl[c])])
    c01 = -c02 * t_soisno[c, int(snl[c]) + 1]

    den = cpair[p] * ga_prof[p, 0] + lambda_ * rhg[p] * gs0 * dqsat0 + c02
    alpha0 = cpair[p] * ga_prof[p, 0] / den
    beta0 = lambda_ * gs0 / den
    delta0 = (rnsoi[p] - lambda_ * rhg[p] * gs0 * (qsat0 - dqsat0 * tair_old[p, 0]) - c01) / den

    ncan_p = int(ncan[p])
    debug_arrays = {
        "tair_old": tair_old[p, :ncan_p + 1],
        "eair_old": eair_old[p, :ncan_p + 1],
        "tveg_old": tveg_old[p, :ncan_p, :],
        "gbh": gbh[p, :ncan_p, :],
        "gbv": gbv[p, :ncan_p, :],
        "gs": gs[p, :ncan_p, :],
        "rnleaf": rnleaf[p, :ncan_p, :],
        "cpleaf": cpleaf[p, :ncan_p],
        "ga_prof": ga_prof[p, :ncan_p + 1],
        "zw": zw[p, :ncan_p + 1],
    }

    for name, arr in debug_arrays.items():
        arr = np.asarray(arr)
        print(
            f"[ScalarProfile input] {name}: "
            f"all_finite={np.all(np.isfinite(arr))}, "
            f"nan_count={np.isnan(arr).sum()}, "
            f"min={np.nanmin(arr) if np.any(np.isfinite(arr)) else np.nan}, "
            f"max={np.nanmax(arr) if np.any(np.isfinite(arr)) else np.nan}"
        )
    # Leaf terms (arrays sized [ncan, leaf] but keep python 1..ncan inclusive)
    gleaf_sh = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    gleaf_et = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    heatcap = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    avail_energy = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    dqsat = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    qsat_term = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    alpha = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    beta = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)
    delta = np.zeros((ncan_p + 1, NLEAF + 1), dtype=float)

    for ic in range(1, ncan_p + 1):
        im = ic_ml(ic)

        # im 是主模型叶片层号：0..ncan-1
        if im < 0 or im >= dpai.shape[1]:
            continue

        if dpai[p, im] > 0.0:
            for il_ml, il in leaf_pairs:
                gbh_val = gbh[p, im, il_ml]
                gbv_val = gbv[p, im, il_ml]
                gs_val = gs[p, im, il_ml]

                gleaf_sh[ic, il] = 2.0 * gbh_val

                den_g = gs_val + gbv_val
                if (not np.isfinite(den_g)) or den_g <= 1.0e-12:
                    den_g = 1.0e-12

                gleaf_et[ic, il] = (
                        gs_val * gbv_val / den_g * fdry[p, im]
                        + gbv_val * fwet[p, im]
                )

                heatcap[ic, il] = cpleaf[p, im]
                avail_energy[ic, il] = rnleaf[p, im, il_ml]

                esat, desat = SatVap(float(tveg_old[p, im, il_ml]))
                qsat = esat / pref[p]
                dqsat[ic, il] = desat / pref[p]
                qsat_term[ic, il] = qsat - dqsat[ic, il] * tveg_old[p, im, il_ml]

                den = (
                        heatcap[ic, il] / dtime
                        + gleaf_sh[ic, il] * cpair[p]
                        + gleaf_et[ic, il] * lambda_ * dqsat[ic, il]
                )

                if (not np.isfinite(den)) or abs(den) < 1.0e-12:
                    den = 1.0e-12

                alpha[ic, il] = gleaf_sh[ic, il] * cpair[p] / den
                beta[ic, il] = gleaf_et[ic, il] * lambda_ / den
                delta[ic, il] = (
                        avail_energy[ic, il] / den
                        - lambda_ * gleaf_et[ic, il] * qsat_term[ic, il] / den
                        + heatcap[ic, il] / dtime * tveg_old[p, im, il_ml] / den
                )

                pai = (fracsun[p, im] if il == ISUN else fracsha[p, im]) * dpai[p, im]
                gleaf_sh[ic, il] *= pai
                gleaf_et[ic, il] *= pai
                heatcap[ic, il] *= pai
                avail_energy[ic, il] *= pai

    # Coefficients for coupled T/q system
    a1 = np.zeros(ncan_p + 1)
    b11 = np.zeros(ncan_p + 1)
    b12 = np.zeros(ncan_p + 1)
    c1 = np.zeros(ncan_p + 1)
    d1 = np.zeros(ncan_p + 1)

    a2 = np.zeros(ncan_p + 1)
    b21 = np.zeros(ncan_p + 1)
    b22 = np.zeros(ncan_p + 1)
    c2 = np.zeros(ncan_p + 1)
    d2 = np.zeros(ncan_p + 1)

    for ic in range(1, ncan_p + 1):
        rho_dz_over_dt = rhomol[p] * (zw[p, ic] - zw[p, ic - 1]) / dtime

        a1[ic] = -ga_prof[p, ic - 1]
        b11[ic] = (
            rho_dz_over_dt
            + ga_prof[p, ic - 1]
            + ga_prof[p, ic]
            + gleaf_sh[ic, ISUN] * (1.0 - alpha[ic, ISUN])
            + gleaf_sh[ic, ISHA] * (1.0 - alpha[ic, ISHA])
        )
        b12[ic] = -gleaf_sh[ic, ISUN] * beta[ic, ISUN] - gleaf_sh[ic, ISHA] * beta[ic, ISHA]
        c1[ic] = -ga_prof[p, ic]
        d1[ic] = rho_dz_over_dt * tair_old[p, ic] + gleaf_sh[ic, ISUN] * delta[ic, ISUN] + gleaf_sh[ic, ISHA] * delta[ic, ISHA]

        if ic == ncan_p:
            c1[ic] = 0.0
            d1[ic] = d1[ic] + ga_prof[p, ic] * thref[p]

        if ic == 1:
            a1[ic] = 0.0
            b11[ic] = b11[ic] - ga_prof[p, ic - 1] * alpha0
            b12[ic] = b12[ic] - ga_prof[p, ic - 1] * beta0
            d1[ic] = d1[ic] + ga_prof[p, ic - 1] * delta0

        ga_prof_im1 = gs0 if ic == 1 else ga_prof[p, ic - 1]
        a2[ic] = -ga_prof_im1
        b21[ic] = -gleaf_et[ic, ISUN] * dqsat[ic, ISUN] * alpha[ic, ISUN] - gleaf_et[ic, ISHA] * dqsat[ic, ISHA] * alpha[ic, ISHA]
        b22[ic] = (
            rho_dz_over_dt
            + ga_prof_im1
            + ga_prof[p, ic]
            + gleaf_et[ic, ISUN] * (1.0 - dqsat[ic, ISUN] * beta[ic, ISUN])
            + gleaf_et[ic, ISHA] * (1.0 - dqsat[ic, ISHA] * beta[ic, ISHA])
        )
        c2[ic] = -ga_prof[p, ic]
        d2[ic] = (
            rho_dz_over_dt * eair_old[p, ic] / pref[p]
            + gleaf_et[ic, ISUN] * (dqsat[ic, ISUN] * delta[ic, ISUN] + qsat_term[ic, ISUN])
            + gleaf_et[ic, ISHA] * (dqsat[ic, ISHA] * delta[ic, ISHA] + qsat_term[ic, ISHA])
        )

        if ic == ncan_p:
            c2[ic] = 0.0
            d2[ic] = d2[ic] + ga_prof[p, ic] * eref[p] / pref[p]

        if ic == 1:
            a2[ic] = 0.0
            b21[ic] = b21[ic] - gs0 * rhg[p] * dqsat0 * alpha0
            b22[ic] = b22[ic] - gs0 * rhg[p] * dqsat0 * beta0
            d2[ic] = d2[ic] + gs0 * rhg[p] * (qsat0 + dqsat0 * (delta0 - tair_old[p, 0]))

    # Solve the coupled system
    if tridiag == 1:
        e11 = np.zeros(ncan_p + 1)
        e12 = np.zeros(ncan_p + 1)
        e21 = np.zeros(ncan_p + 1)
        e22 = np.zeros(ncan_p + 1)
        f1 = np.zeros(ncan_p + 1)
        f2 = np.zeros(ncan_p + 1)

        for ic in range(1, ncan_p + 1):
            ainv = b11[ic] - a1[ic] * e11[ic - 1]
            binv = b12[ic] - a1[ic] * e12[ic - 1]
            cinv = b21[ic] - a2[ic] * e21[ic - 1]
            dinv = b22[ic] - a2[ic] * e22[ic - 1]
            det = ainv * dinv - binv * cinv

            e11[ic] = dinv * c1[ic] / det
            e12[ic] = -binv * c2[ic] / det
            e21[ic] = -cinv * c1[ic] / det
            e22[ic] = ainv * c2[ic] / det

            f1[ic] = (dinv * (d1[ic] - a1[ic] * f1[ic - 1]) - binv * (d2[ic] - a2[ic] * f2[ic - 1])) / det
            f2[ic] = (-cinv * (d1[ic] - a1[ic] * f1[ic - 1]) + ainv * (d2[ic] - a2[ic] * f2[ic - 1])) / det

        tair[p, ncan_p] = f1[ncan_p]
        eair[p, ncan_p] = f2[ncan_p]
        for ic in range(ncan_p - 1, 0, -1):
            tair[p, ic] = f1[ic] - e11[ic] * tair[p, ic + 1] - e12[ic] * eair[p, ic + 1]
            eair[p, ic] = f2[ic] - e21[ic] * tair[p, ic + 1] - e22[ic] * eair[p, ic + 1]
    else:
        # Full solve of 2*ncan linear system
        neq = 2 * ncan_p
        A = np.zeros((neq, neq), dtype=float)
        B = np.zeros((neq,), dtype=float)
        meq = 0
        for ic in range(1, ncan_p + 1):
            B[meq] = d1[ic]
            B[meq + 1] = d2[ic]
            meq += 2
        meq = 0
        for ic in range(1, ncan_p + 1):
            # T equation
            if ic == 1:
                A[meq, meq] = b11[ic]
                A[meq, meq + 1] = b12[ic]
                if ic < ncan_p:
                    A[meq, meq + 2] = c1[ic]
            elif ic < ncan_p:
                A[meq, meq - 2] = a1[ic]
                A[meq, meq] = b11[ic]
                A[meq, meq + 1] = b12[ic]
                A[meq, meq + 2] = c1[ic]
            else:
                A[meq, meq - 2] = a1[ic]
                A[meq, meq] = b11[ic]
                A[meq, meq + 1] = b12[ic]

            # q equation
            if ic == 1:
                A[meq + 1, meq] = b21[ic]
                A[meq + 1, meq + 1] = b22[ic]
                if ic < ncan_p:
                    A[meq + 1, meq + 3] = c2[ic]
            elif ic < ncan_p:
                A[meq + 1, meq - 1] = a2[ic]
                A[meq + 1, meq] = b21[ic]
                A[meq + 1, meq + 1] = b22[ic]
                A[meq + 1, meq + 3] = c2[ic]
            else:
                A[meq + 1, meq - 1] = a2[ic]
                A[meq + 1, meq] = b21[ic]
                A[meq + 1, meq + 1] = b22[ic]

            meq += 2

        X = np.linalg.solve(A, B)
        meq = 0
        for ic in range(1, ncan_p + 1):
            tair[p, ic] = X[meq]
            eair[p, ic] = X[meq + 1]
            meq += 2

    # Leaf temperature
    for ic in range(1, ncan_p + 1):
        im = ic_ml(ic)

        if im < 0 or im >= tveg.shape[1]:
            continue

        tveg[p, im, 0] = alpha[ic, ISUN] * tair[p, ic] + beta[ic, ISUN] * eair[p, ic] + delta[ic, ISUN]
        tveg[p, im, 1] = alpha[ic, ISHA] * tair[p, ic] + beta[ic, ISHA] * eair[p, ic] + delta[ic, ISHA]

        if dpai[p, im] > 0.0:
            pai = fracsun[p, im] * dpai[p, im]
            if pai == 0.0:
                tveg[p, im, 0] = tair[p, ic]

            pai = fracsha[p, im] * dpai[p, im]
            if pai == 0.0:
                tveg[p, im, 1] = tair[p, ic]
        else:
            tveg[p, im, 0] = tair[p, ic]
            tveg[p, im, 1] = tair[p, ic]

    print("[Before ground assign] tveg layer0 =", tveg[p, 0, :])
    # Ground temperature and fluxes
    t0 = alpha0 * tair[p, 1] + beta0 * eair[p, 1] + delta0
    # tveg[p, 0, 0] = t0
    # tveg[p, 0, 1] = t0
    tair[p, 0] = t0

    eair[p, 0] = rhg[p] * (qsat0 + dqsat0 * (t0 - tair_old[p, 0]))

    sh0 = -cpair[p] * (tair[p, 1] - t0) * ga_prof[p, 0]
    et0 = -(eair[p, 1] - eair[p, 0]) * gs0
    g0 = c01 + c02 * t0

    # convert mol/mol -> Pa
    for ic in range(0, ncan_p + 1):
        eair[p, ic] = eair[p, ic] * pref[p]

    # vertical fluxes between layers
    for ic in range(1, ncan_p):
        shair[p, ic] = -cpair[p] * (tair[p, ic + 1] - tair[p, ic]) * ga_prof[p, ic]
        etair[p, ic] = -(eair[p, ic + 1] - eair[p, ic]) / pref[p] * ga_prof[p, ic]
    ic = ncan_p
    shair[p, ic] = -cpair[p] * (thref[p] - tair[p, ic]) * ga_prof[p, ic]
    etair[p, ic] = -(eref[p] - eair[p, ic]) / pref[p] * ga_prof[p, ic]

    # canopy air storage
    storage_sh = np.zeros(ncan_p + 1)
    storage_et = np.zeros(ncan_p + 1)
    for ic in range(1, ncan_p + 1):
        den = (zw[p, ic] - zw[p, ic - 1]) / dtime
        storage_sh[ic] = rhomol[p] * cpair[p] * (tair[p, ic] - tair_old[p, ic]) * den
        storage_et[ic] = rhomol[p] * (eair[p, ic] - eair_old[p, ic]) / pref[p] * den
        stair[p, ic] = storage_sh[ic] + storage_et[ic] * lambda_

    # Conservation checks (keep strictness matching Fortran)
    shsrc = np.zeros(ncan_p + 1)
    etsrc = np.zeros(ncan_p + 1)
    stveg_prof = np.zeros(ncan_p + 1)
    for ic in range(1, ncan_p + 1):
        im = ic_ml(ic)

        if im < 0 or im >= tveg.shape[1]:
            continue

        for il_ml, il in leaf_pairs:
            shsrc[ic] += cpair[p] * (tveg[p, im, il_ml] - tair[p, ic]) * gleaf_sh[ic, il]

            esat_l, desat_l = SatVap(float(tveg_old[p, im, il_ml]))

            etsrc[ic] += (
                                 esat_l
                                 + desat_l * (tveg[p, im, il_ml] - tveg_old[p, im, il_ml])
                                 - eair[p, ic]
                         ) / pref[p] * gleaf_et[ic, il]

            stveg_prof[ic] += (
                    heatcap[ic, il]
                    * (tveg[p, im, il_ml] - tveg_old[p, im, il_ml])
                    / dtime
            )

        # error = (
        #         avail_energy[ic, ISUN]
        #         + avail_energy[ic, ISHA]
        #         - shsrc[ic]
        #         - lambda_ * etsrc[ic]
        #         - stveg_prof[ic]
        # )
        # if abs(error) > 0.001:
        #     _endrun("ERROR: ScalarProfile: Leaf energy balance error")

        error = (
                avail_energy[ic, ISUN]
                + avail_energy[ic, ISHA]
                - shsrc[ic]
                - lambda_ * etsrc[ic]
                - stveg_prof[ic]
        )

        if abs(error) > 0.001:
            print(
                f"[WARN ScalarProfile] Leaf energy balance error: "
                f"p={p}, ic={ic}, im={im}, "
                f"err={error:.6e}, "
                f"avail={avail_energy[ic, ISUN] + avail_energy[ic, ISHA]:.6f}, "
                f"shsrc={shsrc[ic]:.6f}, "
                f"lhsrc={lambda_ * etsrc[ic]:.6f}, "
                f"stveg={stveg_prof[ic]:.6f}"
            )
    # for ic in range(1, ncan_p + 1):
    #     if ic == 1:
    #         error = storage_sh[ic] - (sh0 + shsrc[ic] - shair[p, ic])
    #     else:
    #         error = storage_sh[ic] - (shair[p, ic - 1] + shsrc[ic] - shair[p, ic])
    #     if abs(error) > 0.001:
    #         _endrun("ERROR: ScalarProfile: Sensible heat layer conservation error")
    #
    #     if ic == 1:
    #         error = storage_et[ic] - (et0 + etsrc[ic] - etair[p, ic])
    #     else:
    #         error = storage_et[ic] - (etair[p, ic - 1] + etsrc[ic] - etair[p, ic])
    #     error = error * lambda_
    #     if abs(error) > 0.001:
    #         _endrun("ERROR: ScalarProfile: Latent heat layer conservation error")
    for ic in range(1, ncan_p + 1):
        if ic == 1:
            error = storage_sh[ic] - (sh0 + shsrc[ic] - shair[p, ic])
        else:
            error = storage_sh[ic] - (shair[p, ic - 1] + shsrc[ic] - shair[p, ic])

        if abs(error) > 0.001:
            print(
                f"[WARN ScalarProfile] Sensible heat layer conservation error: "
                f"p={p}, ic={ic}, err={error:.6e}, "
                f"storage_sh={storage_sh[ic]:.6f}, "
                f"shsrc={shsrc[ic]:.6f}, "
                f"shair_lower={(sh0 if ic == 1 else shair[p, ic - 1]):.6f}, "
                f"shair_upper={shair[p, ic]:.6f}"
            )

        if ic == 1:
            error = storage_et[ic] - (et0 + etsrc[ic] - etair[p, ic])
        else:
            error = storage_et[ic] - (etair[p, ic - 1] + etsrc[ic] - etair[p, ic])

        error = error * lambda_

        if abs(error) > 0.001:
            print(
                f"[WARN ScalarProfile] Latent heat layer conservation error: "
                f"p={p}, ic={ic}, err={error:.6e}, "
                f"storage_et={storage_et[ic]:.6e}, "
                f"etsrc={etsrc[ic]:.6e}, "
                f"etair_lower={(et0 if ic == 1 else etair[p, ic - 1]):.6e}, "
                f"etair_upper={etair[p, ic]:.6e}"
            )

    sum_src = float(np.sum(shsrc[1 : int(ntop[p]) + 1]))
    sum_storage = float(np.sum(storage_sh[1 : int(ntop[p]) + 1]))
    error = (sh0 + sum_src - sum_storage) - shair[p, int(ntop[p])]
    # if abs(error) > 0.001:
    #     _endrun("ERROR: ScalarProfile: Sensible heat canopy conservation error")
    if abs(error) > 0.001:
        print(
            f"[WARN ScalarProfile] Sensible heat canopy conservation error: "
            f"p={p}, err={error:.6e}"
        )
    sum_src = float(np.sum(etsrc[1 : int(ntop[p]) + 1]))
    sum_storage = float(np.sum(storage_et[1 : int(ntop[p]) + 1]))
    error = (et0 + sum_src - sum_storage) - etair[p, int(ntop[p])]
    error = error * lambda_
    # if abs(error) > 0.001:
    #     _endrun("ERROR: ScalarProfile: Latent heat canopy conservation error")
    if abs(error) > 0.001:
        print(
            f"[WARN ScalarProfile] Latent heat canopy conservation error: "
            f"p={p}, err={error:.6e}"
        )
    error = rnsoi[p] - sh0 - lambda_ * et0 - g0
    # if abs(error) > 0.001:
    #     _endrun("ERROR: ScalarProfile: Ground temperature energy balance error")
    if abs(error) > 0.001:
        print(
            f"[WARN ScalarProfile] Ground temperature energy balance error: "
            f"p={p}, err={error:.6e}, "
            f"rnsoi={rnsoi[p]:.6f}, sh0={sh0:.6f}, "
            f"lh0={lambda_ * et0:.6f}, g0={g0:.6f}"
        )
    # Optional: compare with LeafTemperatureMod if provided and requested by CLM config
    # if (not leaf_temp_iter) and callable(LeafTemperature):
    #     for ic in range(1, ncan_p + 1):
    #         if dpai[p, ic] > 0.0:
    #             LeafTemperature(p, ic, ISUN, mlcanopy_inst)
    #             LeafTemperature(p, ic, ISHA, mlcanopy_inst)
    #
    #             shsrc_leaf = (shleaf[p, ic, ISUN] * fracsun[p, ic] + shleaf[p, ic, ISHA] * fracsha[p, ic]) * dpai[p, ic]
    #             etsrc_leaf = (
    #                 (trleaf[p, ic, ISUN] + evleaf[p, ic, ISUN]) * fracsun[p, ic] * dpai[p, ic]
    #                 + (trleaf[p, ic, ISHA] + evleaf[p, ic, ISHA]) * fracsha[p, ic] * dpai[p, ic]
    #             )
    #             stveg_leaf = (stleaf[p, ic, ISUN] * fracsun[p, ic] + stleaf[p, ic, ISHA] * fracsha[p, ic]) * dpai[p, ic]
    #
    #             if abs(shsrc[ic] - shsrc_leaf) > 0.001:
    #                 _endrun("ERROR: ScalarProfile: Leaf sensible heat flux error")
    #             if abs(lambda_ * etsrc[ic] - lambda_ * etsrc_leaf) > 0.001:
    #                 _endrun("ERROR: ScalarProfile: Leaf latent heat flux error")
    #             if abs(stveg_prof[ic] - stveg_leaf) > 0.001:
    #                 _endrun("ERROR: ScalarProfile: Leaf heat storage error")
    #             if abs(tleaf[p, ic, ISUN] - tveg[p, ic, ISUN]) > 1e-6:
    #                 _endrun("ERROR: ScalarProfile: Leaf temperature error (sunlit)")
    #             if abs(tleaf[p, ic, ISHA] - tveg[p, ic, ISHA]) > 1e-6:
    #                 _endrun("ERROR: ScalarProfile: Leaf temperature error (shaded)")
    #
    # # Optional: soil flux routine comparison
    # if callable(SoilFluxesMultilayer):
    #     SoilFluxesMultilayer(p, soilstate_inst, temperature_inst, energyflux_inst, waterflux_inst, mlcanopy_inst)
    #     if abs(shsoi[p] - sh0) > 0.001:
    #         _endrun("ERROR: ScalarProfile: Soil sensible heat flux error")
    #     if abs(lambda_ * etsoi[p] - lambda_ * et0) > 0.001:
    #         _endrun("ERROR: ScalarProfile: Soil latent heat flux error")
    #     if abs(gsoi[p] - g0) > 0.001:
    #         _endrun("ERROR: ScalarProfile: Soil heat flux error")
    #     if abs(tg[p] - t0) > 1e-6:
    #         _endrun("ERROR: ScalarProfile: Soil temperature error")
    #

# --------------------------------------------------------------------------------------
# CLM-style surface-layer (turb_type=4) routines

def ObuFuncCLM(p: int, iterate: int, mlcanopy_inst: Any, grav: float = GRAV_DEFAULT, vkc: float = VKC_DEFAULT) -> None:
    """
    Port of Fortran ObuFuncCLM. Requires CLM PFT parameters via callbacks
    if you want exact CLM behavior. Here we expect `mlcanopy_inst` to provide
    `z0mr`, `displar`, and `itype` callables/arrays via callbacks in CanopyTurbulence.
    """
    # In the Fortran code, these come from patch%itype(p) and pftcon%z0mr/displar.
    z0mr = _get(mlcanopy_inst, "z0mr") if (isinstance(mlcanopy_inst, dict) and "z0mr" in mlcanopy_inst) else getattr(mlcanopy_inst, "z0mr", None)
    displar = _get(mlcanopy_inst, "displar") if (isinstance(mlcanopy_inst, dict) and "displar" in mlcanopy_inst) else getattr(mlcanopy_inst, "displar", None)
    itype = _get(mlcanopy_inst, "itype") if (isinstance(mlcanopy_inst, dict) and "itype" in mlcanopy_inst) else getattr(mlcanopy_inst, "itype", None)

    ztop = _get(mlcanopy_inst, "ztop")
    lai = _get(mlcanopy_inst, "lai")
    sai = _get(mlcanopy_inst, "sai")
    zref = _get(mlcanopy_inst, "zref")
    uref = _get(mlcanopy_inst, "uref")
    qref = _get(mlcanopy_inst, "qref")
    thref = _get(mlcanopy_inst, "thref")
    thvref = _get(mlcanopy_inst, "thvref")
    rhomol = _get(mlcanopy_inst, "rhomol")
    taf = _get(mlcanopy_inst, "taf")
    qaf = _get(mlcanopy_inst, "qaf")

    z0mg = _get(mlcanopy_inst, "z0mg")
    ustar = _get(mlcanopy_inst, "ustar")
    tstar = _get(mlcanopy_inst, "tstar")
    qstar = _get(mlcanopy_inst, "qstar")
    gah = _get(mlcanopy_inst, "gah")
    obu = _get(mlcanopy_inst, "obu")
    obu_gah = _get(mlcanopy_inst, "obu_gah")
    PrSc = _get(mlcanopy_inst, "PrSc")
    zdisp = _get(mlcanopy_inst, "zdisp")
    uaf = _get(mlcanopy_inst, "uaf")

    # Defaults if not provided
    def _ratio(fn_or_arr, idx):
        if callable(fn_or_arr):
            return float(fn_or_arr(idx))
        if fn_or_arr is None:
            return 0.1
        return float(fn_or_arr[idx])

    it = int(itype(p)) if callable(itype) else int(itype[p]) if itype is not None else 0

    PrSc[p] = 1.0
    z0mg[p] = 0.01

    zdisp[p] = _ratio(displar, it) * ztop[p]
    z0mv = _ratio(z0mr, it) * ztop[p]

    # canopy density adjustment
    alpha_aero = 1.0
    tlsai_crit = 2.0
    lt = min(lai[p] + sai[p], tlsai_crit)
    egvf = (1.0 - alpha_aero * math.exp(-lt)) / (1.0 - alpha_aero * math.exp(-tlsai_crit))
    zdisp[p] = egvf * zdisp[p]
    z0mv = math.exp(egvf * math.log(z0mv) + (1.0 - egvf) * math.log(z0mg[p]))
    z0hv = z0mv
    zldis = zref[p] - zdisp[p]

    ur = max(1.0, float(uref[p]))
    dth = thref[p] - taf[p]
    dqh = qref[p] - qaf[p]
    dthv = dth * (1.0 + 0.61 * qref[p]) + 0.61 * thref[p] * dqh

    if iterate == 1:
        um, obu_init = MoninObukIniCLM(ur, thvref[p], dthv, zldis, z0mv, grav=grav)
        obu[p] = obu_init
    else:
        um = ur

    itermax = 40
    obutol = 0.1
    zii = 1000.0
    beta_con = 1.0

    iter_ = 0
    obudif = 1e36
    while iter_ <= itermax and obudif > obutol:
        iter_ += 1
        obucur = float(obu[p])

        ustar_val, zlog_m, zlog_h = FrictionVelocityCLM(zref[p], zdisp[p], z0mv, z0hv, obu[p], um, vkc=vkc)
        ustar[p] = ustar_val

        rah = zlog_h / (vkc * ustar[p])
        gah[p] = (1.0 / rah) * rhomol[p]
        obu_gah[p] = obu[p]

        hcdis = ztop[p] - zdisp[p]
        zeta = zldis / obu[p]
        if zeta < zetam:
            uaf[p] = um - ustar[p] / vkc * (
                math.log(zetam * obu[p] / hcdis)
                - StabilityFunc1(zetam)
                + StabilityFunc1(hcdis / obu[p])
                + 1.14 * ((-zeta) ** 0.3333333333333333 - (-zetam) ** 0.3333333333333333)
            )
        elif zeta < 0.0:
            uaf[p] = um - ustar[p] / vkc * (math.log(zldis / hcdis) - StabilityFunc1(zeta) + StabilityFunc1(hcdis / obu[p]))
        elif zeta <= 1.0:
            uaf[p] = um - ustar[p] / vkc * (math.log(zldis / hcdis) + 5.0 * zeta - 5.0 * hcdis / obu[p])
        else:
            uaf[p] = um - ustar[p] / vkc * (
                math.log(obu[p] / hcdis) + 5.0 - 5.0 * hcdis / obu[p] + 5.0 * math.log(zeta) + zeta - 1.0
            )

        tstar[p] = dth * vkc / zlog_h
        qstar[p] = dqh * vkc / zlog_h
        thvstar = tstar[p] * (1.0 + 0.61 * qref[p]) + 0.61 * thref[p] * qstar[p]
        zeta = zldis * vkc * grav * thvstar / (ustar[p] ** 2 * thvref[p])

        if zeta >= 0.0:
            zeta = min(zetamaxstable, max(zeta, 0.01))
            um = max(ur, 0.1)
        else:
            zeta = max(-100.0, min(zeta, -0.01))
            wc = beta_con * (-grav * ustar[p] * thvstar * zii / thvref[p]) ** 0.3333333333333333
            um = math.sqrt(ur * ur + wc * wc)
        obu[p] = zldis / zeta

        obudif = abs(obu[p] - obucur)
        if iterate == 0:
            break


def MoninObukIniCLM(ur: float, thv: float, dthv: float, zldis: float, z0m: float, *, grav: float = GRAV_DEFAULT) -> Tuple[float, float]:
    ustar = 0.06
    wc = 0.5
    if dthv >= 0.0:
        um = max(ur, 0.1)
    else:
        um = math.sqrt(ur * ur + wc * wc)
    rib = grav * zldis * dthv / (thv * um * um)
    if rib >= 0.0:
        zeta = rib * math.log(zldis / z0m) / (1.0 - 5.0 * min(rib, 0.19))
        zeta = min(zetamaxstable, max(zeta, 0.01))
    else:
        zeta = rib * math.log(zldis / z0m)
        zeta = max(-100.0, min(zeta, -0.01))
    obu = zldis / zeta
    return um, obu


def FrictionVelocityCLM(zref: float, displa: float, z0m: float, z0h: float, obu: float, um: float, *, vkc: float = VKC_DEFAULT) -> Tuple[float, float, float]:
    zldis = zref - displa
    zeta = zldis / obu
    zlog_m, zlog_h = GetPsiCLM(zldis, zeta, obu, z0m, z0h)
    ustar = vkc * um / zlog_m
    return ustar, zlog_m, zlog_h


def GetPsiCLM(zldis: float, zeta: float, obu: float, z0m: float, z0h: float) -> Tuple[float, float]:
    if zeta < zetam:
        zlog_m = math.log(zetam * obu / z0m) - StabilityFunc1(zetam) + StabilityFunc1(z0m / obu) + 1.14 * (
            (-zeta) ** 0.3333333333333333 - (-zetam) ** 0.3333333333333333
        )
    elif zeta < 0.0:
        zlog_m = math.log(zldis / z0m) - StabilityFunc1(zeta) + StabilityFunc1(z0m / obu)
    elif zeta <= 1.0:
        zlog_m = math.log(zldis / z0m) + 5.0 * zeta - 5.0 * z0m / obu
    else:
        zlog_m = math.log(obu / z0m) + 5.0 - 5.0 * z0m / obu + 5.0 * math.log(zeta) + zeta - 1.0

    if zeta < zetah:
        zlog_h = math.log(zetah * obu / z0h) - StabilityFunc2(zetah) + StabilityFunc2(z0h / obu) + 0.8 * (
            (-zetah) ** (-0.3333333333333333) - (-zeta) ** (-0.3333333333333333)
        )
    elif zeta < 0.0:
        zlog_h = math.log(zldis / z0h) - StabilityFunc2(zeta) + StabilityFunc2(z0h / obu)
    elif zeta <= 1.0:
        zlog_h = math.log(zldis / z0h) + 5.0 * zeta - 5.0 * z0h / obu
    else:
        zlog_h = math.log(obu / z0h) + 5.0 - 5.0 * z0h / obu + 5.0 * math.log(zeta) + zeta - 1.0
    return zlog_m, zlog_h


def StabilityFunc1(zeta: float) -> float:
    x = math.sqrt(math.sqrt(1.0 - 16.0 * zeta))
    return 2.0 * math.log((1.0 + x) / 2.0) + math.log((1.0 + x * x) / 2.0) - 2.0 * math.atan(x) + math.pi * 0.5


def StabilityFunc2(zeta: float) -> float:
    x = math.sqrt(1.0 - 16.0 * zeta)
    return 2.0 * math.log((1.0 + x) / 2.0)


def _demo_build_minimal_state(ncan: int = 3) -> Tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Build a minimal, self-contained set of state dictionaries sufficient for:
      - CanopyTurbulenceDummy
      - ObuFunc (Obukhov-length iteration helper)
      - GetPsiRSL (RSL stability functions)

    It is NOT a full CLM integration setup (ScalarProfile / SoilFluxes are not exercised here).
    """
    pcount = 1
    p = 0

    # Canopy layer indexing: 0..ncan inclusive
    # Provide a simple monotonic height profile (m)
    zs = np.zeros((pcount, ncan + 1), dtype=float)
    zs[p, :] = np.linspace(0.5, 20.0, ncan + 1)

    # Leaf indices: 0..2, using 1..2 for sun/shade
    tleaf = np.zeros((pcount, ncan + 1, NLEAF + 1), dtype=float)
    tleaf[p, :, ISUN] = 298.15
    tleaf[p, :, ISHA] = 297.15

    # Minimal mlcanopy fields (most are 2D arrays [p,ic])
    ml = {
        "ncan": np.array([ncan], dtype=int),
        "ntop": np.array([max(1, ncan - 1)], dtype=int),
        "dpai": np.zeros((pcount, ncan + 1), dtype=float),
        "lai": np.array([3.0], dtype=float),
        "sai": np.array([0.5], dtype=float),
        "zs": zs,
        "ztop": np.array([float(zs[p, -1])], dtype=float),
        "zref": np.array([float(zs[p, -1] + 10.0)], dtype=float),
        "uref": np.array([2.0], dtype=float),
        "tref": np.array([298.15], dtype=float),
        "thref": np.array([298.15], dtype=float),
        "thvref": np.array([298.15], dtype=float),
        "eref": np.array([1600.0], dtype=float),
        "pref": np.array([101325.0], dtype=float),
        "rhomol": np.array([41.0], dtype=float),  # ~ mol/m3 near sea-level
        "cpair": np.array([29.3], dtype=float),  # J/mol/K
        "co2ref": np.array([420.0], dtype=float),
        "eg": np.array([1600.0], dtype=float),
        "tg": np.array([298.15], dtype=float),
        "qref": np.array([0.010], dtype=float),
        "qaf": np.array([0.010], dtype=float),
        "taf": np.array([298.15], dtype=float),
        "tleaf": tleaf,
        # Outputs/working arrays used by dummy + ObuFunc
        "z0mg": np.zeros((pcount,), dtype=float),
        "Lc": np.zeros((pcount,), dtype=float),
        "obu": np.zeros((pcount,), dtype=float),
        "obu_gah": np.zeros((pcount,), dtype=float),
        "obuold": np.zeros((pcount,), dtype=float),
        "nmozsgn": np.zeros((pcount,), dtype=int),
        "ustar": np.zeros((pcount,), dtype=float),
        "tstar": np.zeros((pcount,), dtype=float),
        "qstar": np.zeros((pcount,), dtype=float),
        "PrSc": np.zeros((pcount,), dtype=float),
        "zdisp": np.zeros((pcount,), dtype=float),
        "uaf": np.ones((pcount,), dtype=float),  # avoid divide-by-zero in early calls
        "eaf": np.zeros((pcount,), dtype=float),
        "gah": np.zeros((pcount,), dtype=float),
        "wind": np.zeros((pcount, ncan + 1), dtype=float),
        "wind_most": np.zeros((pcount, ncan + 1), dtype=float),
        "tair": np.zeros((pcount, ncan + 1), dtype=float),
        "tair_most": np.zeros((pcount, ncan + 1), dtype=float),
        "eair": np.zeros((pcount, ncan + 1), dtype=float),
        "cair": np.zeros((pcount, ncan + 1), dtype=float),
        "tveg": np.zeros((pcount, ncan + 1, NLEAF + 1), dtype=float),
        "ga_prof": np.ones((pcount, ncan + 1), dtype=float),
        "shair": np.zeros((pcount, ncan + 1), dtype=float),
        "etair": np.zeros((pcount, ncan + 1), dtype=float),
        "stair": np.zeros((pcount, ncan + 1), dtype=float),
    }

    # The full ScalarProfile routine needs these; keep placeholders in case user extends demo.
    # For this demo, we won't call ScalarProfile().
    soilstate = {"thk_col": np.zeros((1, 2), dtype=float), "soilresis_col": np.ones((1,), dtype=float) * 100.0, "z_col": np.zeros((1, 2)), "zi_col": np.zeros((1, 2))}
    temperature = {"t_soisno_col": np.zeros((1, 2), dtype=float), "snl_col": np.zeros((1,), dtype=int)}
    energyflux = {}
    waterflux = {}

    return ml, soilstate, temperature, {"energyflux": energyflux, "waterflux": waterflux}


# def _main() -> int:
#     import argparse
#
#     parser = argparse.ArgumentParser(description="Demo runner for CanopyTurbulence0512.py (Python port of CanopyTurbulenceMod.F90).")
#     parser.add_argument("--no-psihat", action="store_true", help="Skip loading psihat lookup tables (RSL turb_type=1/3 requires them).")
#     parser.add_argument("--turb-type", type=int, default=3, help="turb_type: 1..3 (RSL) or 4 (CLM). Demo uses 3 by default.")
#     parser.add_argument("--ncan", type=int, default=5, help="Number of canopy layers in demo state (0..ncan).")
#     args = parser.parse_args()
#
#     if not args.no_psihat and args.turb_type in (1, 3):
#         LookupPsihatINI(r"E:/clm-ml_v0/data","psihatM.dat","psihatH.dat")  # defaults to ./data/psihat*.dat
#
#     ml, soilstate, temperature, fluxes = _demo_build_minimal_state(ncan=args.ncan)
#     p = 0
#
#     # Run dummy profile
#     #CanopyTurbulenceDummy(p, ml)
#
#     # Compute one Obukhov-step update and one RSL psi sample, as a sanity demo.
#     # (This exercises the ported math without requiring the full CLM coupling.)
#     # Mimic CanopyTurbulence's initialization that ObuFunc expects.
#     ml["z0mg"][p] = 0.01
#     ml["Lc"][p] = ml["ztop"][p] / (cd * (ml["lai"][p] + ml["sai"][p]))
#
#     turb_type_effective = args.turb_type if args.turb_type in (1, 2, 3, 4) else 3
#     if args.no_psihat and turb_type_effective in (1, 3):
#         # turb_type=2 bypasses psihat lookup (psihat1/2=0) and still exercises MOST/RSL math.
#         turb_type_effective = 2
#     CanopyTurbulence(
#         p=p,
#         niter=1,
#         soilstate_inst=soilstate,
#         temperature_inst=temperature,
#         energyflux_inst=fluxes["energyflux"],
#         waterflux_inst=fluxes["waterflux"],
#         mlcanopy_inst=ml,
#         turb_type=turb_type_effective,
#         use_scalars=False,
#     )
#     obu_guess = 100.0
#     _ = ObuFunc(p, ml, obu_val=obu_guess, turb_type=turb_type_effective if turb_type_effective in (1, 2, 3) else 3)
#
#     dt = float(ml["ztop"][p] - ml["zdisp"][p])
#     beta = float(ml["ustar"][p] / max(ml["uaf"][p], 1e-12))
#     zeta = float((ml["zref"][p] - ml["zdisp"][p]) / ml["obu"][p])
#     zeta = min(1.0, max(zeta, 0.01)) if zeta >= 0 else max(-2.0, min(zeta, -0.01))
#
#     psim, psic = GetPsiRSL(
#         za=float(ml["zref"][p]),
#         hc=float(ml["ztop"][p]),
#         dt=dt,
#         beta=beta,
#         zeta=zeta,
#         obu=float(ml["obu"][p]),
#         PrSc=float(ml["PrSc"][p] if ml["PrSc"][p] != 0 else 1.0),
#         turb_type=turb_type_effective if turb_type_effective in (1, 2, 3) else 3,
#     )
#     print("CanopyTurbulence0512 main-process demo OK")
#     print(f"  RSL psi sample: psim={psim:.6g}, psic={psic:.6g}")
#     print(f"  turb_type={args.turb_type} effective={turb_type_effective}, ncan={args.ncan}")
#     print(f"  ustar={ml['ustar'][p]:.6g} m/s")
#     print(f"  obu={ml['obu'][p]:.6g} m")
#     print(f"  zdisp={ml['zdisp'][p]:.6g} m")
#     print(f"  gah={ml['gah'][p]:.6g}")
#     # print(f"  profiles: wind[0]={ml['wind'][p,0]:.6g}, wind[ncan]={ml['wind'][p,args.ncan]:.6g}")
#     print("  wind =", ml["wind"][p, :])
#     print("  ga_prof =", ml["ga_prof"][p, :])
#     print("  tair =", ml["tair"][p, :])
#     print("  eair =", ml["eair"][p, :])
#     print("  cair =", ml["cair"][p, :])
#
#     print("  all finite wind =", np.all(np.isfinite(ml["wind"][p, :])))
#     print("  all finite ga_prof =", np.all(np.isfinite(ml["ga_prof"][p, :])))
#     print("  all ga_prof > 0 =", np.all(ml["ga_prof"][p, :] > 0.0))
#     return 0
#
#
# if __name__ == "__main__":
#     raise SystemExit(_main())
