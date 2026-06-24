"""
WaterVapor module (Python version of WaterVaporMod.F90)

Functions:
    sat_vap(t)  -> saturation vapor pressure and derivative
    lat_vap(t)  -> molar latent heat of vaporization

Based on:
Flatau et al. 1992, J. Appl. Meteorology
"""

import numpy as np


# -----------------------------------------------------------------------------
# Constants (from clm_varcon)
# -----------------------------------------------------------------------------

TFRZ = 273.15          # freezing temperature (K)
MMH2O = 18.01528e-3    # molar mass of water (kg/mol)
HFUS = 3.337e5         # latent heat of fusion (J/kg)
HVAP = 2.501e6         # latent heat of vaporization (J/kg)


# -----------------------------------------------------------------------------
# Saturation vapor pressure
# -----------------------------------------------------------------------------

def sat_vap(t):
    """
    Saturation vapor pressure and derivative

    Parameters
    ----------
    t : float or ndarray
        Temperature (K)

    Returns
    -------
    es : float or ndarray
        Saturation vapor pressure (Pa)

    desdt : float or ndarray
        d(es)/dT (Pa/K)
    """

    tc = np.asarray(t) - TFRZ
    tc = np.clip(tc, -75.0, 100.0)

    # ---- water coefficients ----
    a = np.array([
        6.11213476,
        0.444007856,
        0.143064234e-01,
        0.264461437e-03,
        0.305903558e-05,
        0.196237241e-07,
        0.892344772e-10,
        -0.373208410e-12,
        0.209339997e-15,
    ])

    b = np.array([
        0.444017302,
        0.286064092e-01,
        0.794683137e-03,
        0.121211669e-04,
        0.103354611e-06,
        0.404125005e-09,
        -0.788037859e-12,
        -0.114596802e-13,
        0.381294516e-16,
    ])

    # ---- ice coefficients ----
    c = np.array([
        6.11123516,
        0.503109514,
        0.188369801e-01,
        0.420547422e-03,
        0.614396778e-05,
        0.602780717e-07,
        0.387940929e-09,
        0.149436277e-11,
        0.262655803e-14,
    ])

    d = np.array([
        0.503277922,
        0.377289173e-01,
        0.126801703e-02,
        0.249468427e-04,
        0.313703411e-06,
        0.257180651e-08,
        0.133268878e-10,
        0.394116744e-13,
        0.498070196e-16,
    ])

    def poly(x, coef):
        """Horner polynomial"""
        y = coef[-1]
        for k in coef[-2::-1]:
            y = k + x * y
        return y

    es = np.zeros_like(tc, dtype=float)
    desdt = np.zeros_like(tc, dtype=float)

    mask_water = tc >= 0.0
    mask_ice = ~mask_water

    es[mask_water] = poly(tc[mask_water], a)
    desdt[mask_water] = poly(tc[mask_water], b)

    es[mask_ice] = poly(tc[mask_ice], c)
    desdt[mask_ice] = poly(tc[mask_ice], d)

    # convert mb → Pa
    es *= 100.0
    desdt *= 100.0

    if np.isscalar(t):
        return float(es), float(desdt)

    return es, desdt


# -----------------------------------------------------------------------------
# Latent heat of vaporization
# -----------------------------------------------------------------------------

def lat_vap(t):
    """
    Molar latent heat of vaporization

    Parameters
    ----------
    t : float or ndarray
        Temperature (K)

    Returns
    -------
    lambda_mol : float or ndarray
        Latent heat (J/mol)
    """

    t = np.asarray(t)

    lam = HVAP * np.ones_like(t)

    # add latent heat of fusion below freezing
    lam = np.where(t <= TFRZ, lam + HFUS, lam)

    # convert J/kg → J/mol
    lam = lam * MMH2O

    if np.isscalar(t):
        return float(lam)

    return lam