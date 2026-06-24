"""
PlantHydraulicsMod.py
植物水力学模块 - 计算土壤阻力和植物水力传导
"""
import numpy as np
from typing import List
from CanopyFluxesMultilayerType import MLCanopyType
from get_PFT import _load_pft_params,_get_pft_param

# ============================================================================
#结构
# ============================================================================
class SoilStateType:
    """土壤状态类型 - 模拟 CLM 的 soilstate_type"""
    def __init__(self, ncol, nlevsoi):
        self.nlevsoi = nlevsoi
        self.watsat_col = np.zeros((ncol, nlevsoi))  # 饱和含水量
        self.hksat_col = np.zeros((ncol, nlevsoi))  # 饱和导水率
        self.bsw_col = np.zeros((ncol, nlevsoi))  # b参数
        self.smp_l_col = np.zeros((ncol, nlevsoi))  # 基质势
        self.rootfr_patch = np.zeros((ncol, nlevsoi))  # 根系分布

class WaterStateType:
    """水分状态类型 - 模拟 CLM 的 waterstate_type"""

    def __init__(self, ncol, nlevsoi):
        self.h2osoi_vol_col = np.zeros((ncol, nlevsoi))  # 体积含水量
        self.h2osoi_ice_col = np.zeros((ncol, nlevsoi))  # 冰含量

class PlantHydraulicsMod:
    """
    植物水力学模块
    计算土壤阻力、植物阻力以及叶片比导度
    """
    def __init__(self,pft_param_file):
        # 物理常数
        self.pi = np.pi
        self.denh2o = 1000.0  # 水的密度 (kg/m3)
        self.grav = 9.80665  # 重力加速度 (m/s2)
        self.mmh2o = 18.01528  # 水的摩尔质量 (g/mol)
        # 水头压力转换系数 (MPa/m)
        self.head = self.denh2o * self.grav * 1.0e-06  # MPa/m
        self.pft_params = _load_pft_params(pft_param_file)

    def plant_resistance(self, num_exposedvegp: int, 
                         filter_exposedvegp: List[int],
                         mlcanopy: 'MLCanopyType',
                         pftcon):
        """
        计算整株植物叶比导度 (土壤-叶片)
        参数:
        - num_exposedvegp: 暴露的植被斑块数量
        - filter_exposedvegp: 暴露的植被斑块索引列表
        - mlcanopy_inst: 冠层实例
        - pftcon: PFT参数字典
        返回:lsc: 各层叶片比导度 (mmol H2O/m2 leaf/s/MPa)
        """
        print("\n[步骤 2] 计算植物阻力...")
        # 初始化输出数组
        lsc = np.zeros((mlcanopy.num_patches, mlcanopy.nlevcan + 1))
        # 循环每个暴露的植被斑块
        
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            # 获取 PFT 参数
            # 调试代码：查看字典里到底有什么键，以及传入的类型是什么
            pft_type =int( mlcanopy.patch_itype[p].item())
            gplant = _get_pft_param(pft_type,'gplant_SPA')  # 茎水力导度 (mmol H2O/m2 leaf/s/MPa)
            # 核心修改：无论它是什么类型，统一转为 str 索引，如果找不到再尝试 int 索引
            # 获取土壤阻力
            rsoil = mlcanopy.rsoil[p]
            # 循环冠层各层
            print(mlcanopy.ncan[p])
            for ic in range(mlcanopy.ncan[p]):
                if mlcanopy.dpai[p, ic] > 0:  # 叶片层
                    # 地上植物茎阻力 (MPa.s.m2/mmol H2O)
                    # 注意: gplant 是导度，阻力 = 1/导度
                    rplant = 1.0 / gplant
                    # 叶片比导度 (土壤-叶片)
                    lsc[p, ic] = 1.0 / (rsoil + rplant)
                else:  # 非叶片层
                    lsc[p, ic] = 0.0
        print(f"  叶片比导度 (lsc) 前5层: {lsc[0, :min(5, mlcanopy.nlevcan)]}")
        print("\n[诊断] 植物水力学状态")
        print(f"  根生物量: {mlcanopy.root_biomass[0]} g biomass/m2")
        print(f"  冠层总 LAI: {mlcanopy.lai[0]}")
        print(f"  冠层有效层数: {mlcanopy.ncan[0]}")
        # 计算各层的水力贡献
        total_lsc = np.sum(lsc[0, :mlcanopy.ncan[0]])
        print(f"  总叶片比导度: {total_lsc:.6f} mmol H2O/m2 leaf/s/MPa")


        return lsc

    def soil_resistance(self, num_exposedvegp: int, 
                        filter_exposedvegp: List[int],
                        soilstate_inst: 'SoilStateType', 
                        waterstate_inst: 'WaterStateType', 
                        mlcanopy: 'MLCanopyType',
                        patch,
                        col:np.ndarray):
        """
        计算土壤水力阻力和各层土壤水分吸收
        参数:
        - num_exposedvegp: 暴露的植被斑块数量
        - filter_exposedvegp: 暴露的植被斑块索引列表
        - soilstate_inst: 土壤状态实例
        - waterstate_inst: 水分状态实例
        - mlcanopy_inst: 冠层实例
        返回:
        - psis: 加权土壤水势 (MPa)
        - rsoil: 土壤水力阻力 (MPa.s.m2/mmol H2O)
        - soil_et_loss: 各层蒸腾占比
        """
        # 获取参数
        nlevsoi = soilstate_inst.nlevsoi  # 土壤层数
        # 初始化输出数组
        psis = np.zeros(mlcanopy.num_patches)
        rsoil = np.zeros(mlcanopy.num_patches)
        soil_et_loss = np.zeros((mlcanopy.num_patches, nlevsoi))
        # 循环每个暴露的植被斑块
        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]
            c = patch['column'][p]  # 获取斑块对应的列索引

            # 获取 PFT 参数
            pft_type = int(mlcanopy.patch_itype[p])
            minlwp =_get_pft_param( pft_type,'minlwp',f)  # 最小叶片水势 (MPa)
            root_radius = _get_pft_param( pft_type,'root_radius_SPA')  # 细根半径 (m)
            root_density = _get_pft_param( pft_type,'root_density_SPA')  # 细根密度 (g biomass/m3 root)
            root_resist = _get_pft_param( pft_type,'root_resist_SPA')  # 根系水力阻率 (MPa.s.g/mmol H2O)

            # 计算根系横截面积
            root_cross_sec_area = self.pi * root_radius ** 2
            # 初始化
            rsoil[p] = 0.0
            evap = np.zeros(nlevsoi)
            smp_mpa = np.zeros(nlevsoi)
            # 循环每个土壤层
            for j in range(nlevsoi):
                # 获取土壤参数
                dz = col.dz[c, j]  # 土壤层厚度 (m)
                watsat = soilstate_inst.watsat_col[c, j]  # 饱和含水量
                hksat = soilstate_inst.hksat_col[c, j]  # 饱和导水率 (mm H2O/s)
                bsw = soilstate_inst.bsw_col[c, j]  # Clapp-Hornberger b参数
                smp_l = soilstate_inst.smp_l_col[c, j]  # 土壤基质势 (mm)
                rootfr = soilstate_inst.rootfr_patch[p, j]  # 该层根系占比
                h2osoi_vol = waterstate_inst.h2osoi_vol_col[c, j]  # 体积含水量
                h2osoi_ice = waterstate_inst.h2osoi_ice_col[c, j]  # 冰含量
                # 计算相对饱和度
                s = h2osoi_vol / watsat
                s = max(min(s, 1.0), 0.01)  # 限制范围 [0.01, 1.0]

                # 水力传导率计算
                # hk = hksat * s^(2b+3)  (mm/s)
                hk = hksat * s ** (2.0 * bsw + 3.0)

                # 单位转换: mm/s -> m/s -> m2/s/MPa
                hk = hk * 1.0e-03 / self.head
                # 单位转换: m2/s/MPa -> mmol/m/s/MPa  1 m3水 = 1000 kg = 1000 * 1000 g = 1e6 g
                # 1 mol H2O = 18.01528 g  1 m3水 = 1e6 / 18.01528 = 55508.5 mmol
                hk = hk * self.denh2o / self.mmh2o * 1000.0

                # 土壤基质势转换: mm -> MPa
                # 1 mm H2O = 9.80665e-6 MPa
                psi_mm = smp_l * (s ** (-bsw))
                smp_mpa[j] = psi_mm * 1.0e-03 * self.head
                #smp_mpa[j] = smp_l * 1.0e-03 * self.head
                # 根系生物量密度: g biomass/m3 soil
                root_biomass = mlcanopy.root_biomass[p]
                root_biomass_density = root_biomass * rootfr / dz
                root_biomass_density = max(root_biomass_density, 1.0e-10)

                # 根系长度密度: m root/m3 soil
                root_length_density = root_biomass_density / (root_density * root_cross_sec_area)
                # 根系平均间距: m
                root_dist = np.sqrt(1.0 / (root_length_density * self.pi))

                # 土壤-根阻力 (MPa.s.m2/mmol H2O)
                soilr1 = np.log(root_dist / root_radius) / \
                         (2.0 * self.pi * root_length_density * dz * hk)
                # 根-茎阻力 (MPa.s.m2/mmol H2O)
                soilr2 = root_resist / (root_biomass_density * dz)
                # 地下总阻力
                soilr = soilr1 + soilr2
                # 累加导度 (1/阻力)
                if soilr > 0:
                    rsoil[p] += 1.0 / soilr
                # 最大蒸腾量 (mmol H2O/m2/s)
                evap[j] = (smp_mpa[j] - minlwp) / soilr
                evap[j] = max(evap[j], 0.0)
                # 冻土时无蒸腾
                if h2osoi_ice > 0:
                    evap[j] = 0.0
            # 地下阻力 = 1 / 总导度
            if rsoil[p] > 0:
                rsoil[p] = mlcanopy.lai[p] / rsoil[p]
            else:
                rsoil[p] = 1.0e10  # 大值表示极高阻力
            # 加权土壤水势和分层蒸腾占比
            totevap = np.sum(evap)
            psis[p] = 0.0
            for j in range(nlevsoi):
                psis[p] += smp_mpa[j] * evap[j]
                if totevap > 0:
                    soil_et_loss[p, j] = evap[j] / totevap
                else:
                    soil_et_loss[p, j] = 1.0 / nlevsoi
            if totevap > 0:
                psis[p] = psis[p] / totevap
            else:
                psis[p] = minlwp
        print("\n[步骤 1] 计算土壤阻力...")
        print(f"  土壤水势 (psis): {psis[0]:.6f} MPa")
        print(f"  土壤阻力 (rsoil): {rsoil[0]:.6f} MPa.s.m2/mmol H2O")
        print(f"  分层蒸腾占比: {soil_et_loss[0]}")

        return psis, rsoil, soil_et_loss
