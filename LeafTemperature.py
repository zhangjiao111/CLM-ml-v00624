import numpy as np
from WaterVapor import sat_vap, lat_vap
from get_PFT import _load_pft_params, _get_pft_param
from CanopyFluxesMultilayerType import MLCanopyType


class LeafTemperatureMod:
    """
    Python version of CLM LeafTemperatureMod.F90
    功能：
    - LeafTemperature: 计算叶温、显热、潜热、储热、蒸腾、蒸发
    - LeafHeatCapacity: 计算叶片热容量
    """
    def __init__(self, pft_param_file=None, dtime_sub=300.0, no_storage=False):
        self.dtime_sub = dtime_sub
        self.no_storage = no_storage

        self.cpliq = 4188.0   # J/kg H2O/K
        self.cpbio = 2500.0   # J/kg dry biomass/K

        self.fcarbon = 0.5
        self.fwater = 0.7

        if pft_param_file is not None:
            self.pft_params = _load_pft_params(pft_param_file)
        else:
            self.pft_params = None

    def leaf_temperature(self, p, ic, il, mlcanopy):
        """
        对应 Fortran:
        subroutine LeafTemperature(p, ic, il, mlcanopy_inst)

        p  : patch index
        ic : canopy layer index, Python 0-based
        il : leaf type index, 0=sunlit, 1=shaded
        """

        dtime = self.dtime_sub

        if mlcanopy.dpai[p, ic] > 0.0:
            offset = int(getattr(mlcanopy, "air_index_offset", 0))
            ia = min(ic + offset, int(mlcanopy.ncan[p]))


            tleaf_old = mlcanopy.tleaf_old[p, ic, il]
            if not np.isfinite(tleaf_old):
                tleaf_old = mlcanopy.tleaf[p, ic, il]
                mlcanopy.tleaf_old[p, ic, il] = tleaf_old

            # Saturation vapor pressure at old leaf temperature
            esat, desat = sat_vap(tleaf_old)

            pref = max(mlcanopy.pref[p], 1.0)
            qsat = esat / pref
            dqsat = desat / pref

            # Latent heat of vaporization, J/mol
            lambda_v = lat_vap(mlcanopy.tref[p])

            # Air heat capacity, J/mol/K
            cpair = mlcanopy.cpair[p]
            if not np.isfinite(cpair) or cpair <= 0.0:
                cpair = 29.3
                mlcanopy.cpair[p] = cpair

            gbh = max(mlcanopy.gbh[p, ic, il], 0.0)
            gbv = max(mlcanopy.gbv[p, ic, il], 0.0)
            gs = max(mlcanopy.gs[p, ic, il], 0.0)

            # Leaf conductance for transpiration
            if gs + gbv > 0.0:
                gleaf = gs * gbv / (gs + gbv)
            else:
                gleaf = 0.0

            fwet = max(mlcanopy.fwet[p, ic], 0.0)
            fdry = max(mlcanopy.fdry[p, ic], 0.0)

            # Total water conductance
            gw = gleaf * fdry + gbv * fwet

            cpleaf = mlcanopy.cpleaf[p, ic]
            if not np.isfinite(cpleaf) or cpleaf <= 0.0:
                cpleaf = 1.0 if self.no_storage else 500.0
                mlcanopy.cpleaf[p, ic] = cpleaf

            tair = mlcanopy.tair[p, ia]
            eair = mlcanopy.eair[p, ia]
            rnleaf = mlcanopy.rnleaf[p, ic, il]

            if not np.isfinite(eair):
                eair = 0.7 * esat
                mlcanopy.eair[p, ia] = eair

            # Linearized energy balance
            num1 = 2.0 * cpair * gbh
            num2 = lambda_v * gw
            num3 = (
                rnleaf
                - lambda_v * gw * (qsat - dqsat * tleaf_old)
                + cpleaf / dtime * tleaf_old
            )

            den = cpleaf / dtime + num1 + num2 * dqsat
            if abs(den) < 1e-20:
                raise RuntimeError("LeafTemperatureMod: denominator is zero")

            tleaf_new = (
                num1 * tair
                + num2 * eair / pref
                + num3
            ) / den

            mlcanopy.tleaf[p, ic, il] = tleaf_new

            # Storage heat flux
            mlcanopy.stleaf[p, ic, il] = (
                tleaf_new - tleaf_old
            ) * cpleaf / dtime

            # Sensible heat flux
            mlcanopy.shleaf[p, ic, il] = (
                2.0 * cpair * (tleaf_new - tair) * gbh
            )

            # Transpiration and evaporation
            vapor_gradient = (
                qsat
                + dqsat * (tleaf_new - tleaf_old)
                - eair / pref
            )

            mlcanopy.trleaf[p, ic, il] = gleaf * fdry * vapor_gradient
            mlcanopy.evleaf[p, ic, il] = gbv * fwet * vapor_gradient

            # Latent heat flux
            mlcanopy.lhleaf[p, ic, il] = (
                mlcanopy.trleaf[p, ic, il]
                + mlcanopy.evleaf[p, ic, il]
            ) * lambda_v

            # Energy balance check
            err = (
                rnleaf
                - mlcanopy.shleaf[p, ic, il]
                - mlcanopy.lhleaf[p, ic, il]
                - mlcanopy.stleaf[p, ic, il]
            )

            if abs(err) > 1e-3:
                print("LeafTemperatureMod energy balance warning:")
                print("rnleaf =", rnleaf)
                print("shleaf =", mlcanopy.shleaf[p, ic, il])
                print("lhleaf =", mlcanopy.lhleaf[p, ic, il])
                print("stleaf =", mlcanopy.stleaf[p, ic, il])
                print("err =", err)
                raise RuntimeError("LeafTemperatureMod: energy balance error")

        else:
            offset = int(getattr(mlcanopy, "air_index_offset", 0))
            ia = min(ic + offset, int(mlcanopy.ncan[p]))
            mlcanopy.tleaf[p, ic, il] = mlcanopy.tair[p, ia]
            mlcanopy.stleaf[p, ic, il] = 0.0
            mlcanopy.shleaf[p, ic, il] = 0.0
            mlcanopy.lhleaf[p, ic, il] = 0.0
            mlcanopy.evleaf[p, ic, il] = 0.0
            mlcanopy.trleaf[p, ic, il] = 0.0

    def leaf_heat_capacity(self, p, ic, mlcanopy):
        """
        对应 Fortran:
        subroutine LeafHeatCapacity(p, ic, mlcanopy_inst)
        """

        if mlcanopy.dpai[p, ic] > 0.0:
            pft_type = int(mlcanopy.patch_itype[p])

            try:
                slatop = _get_pft_param(pft_type, "slatop")
            except Exception:
                slatop = 0.02

            if slatop is None or not np.isfinite(slatop) or slatop <= 0.0:
                slatop = 0.02

            # Fortran:
            # lma = 1 / slatop * 0.001
            # slatop: m2/gC -> lma: kgC/m2 leaf
            lma = 1.0 / slatop * 0.001

            dry_weight = lma / self.fcarbon
            fresh_weight = dry_weight / (1.0 - self.fwater)
            leaf_water = self.fwater * fresh_weight

            mlcanopy.cpleaf[p, ic] = (
                self.cpbio * dry_weight
                + self.cpliq * leaf_water
            )
        else:
            mlcanopy.cpleaf[p, ic] = 0.0

        if self.no_storage:
            mlcanopy.cpleaf[p, ic] = 1.0