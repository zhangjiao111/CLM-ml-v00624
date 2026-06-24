import numpy as np

class MLCanopyType:
    """
    多层冠层模型数据结构（对应 Fortran mlcanopy_type）
    所有数组采用 1-based 索引，即长度为 n+1，有效索引 1..n
    """

    def __init__(self, num_patches, nlevcan, nleaf, numrad, nlevgrnd):
        """
        参数:
            num_patches : int   - 斑块数量
            nlevcan     : int   - 冠层最大层数
            nleaf       : int   - 叶片类型数（通常为 2：阳生/阴生）
            numrad      : int   - 波段数（通常为 2：可见光/近红外）
            nlevgrnd    : int   - 土壤层数
        """
        self.num_patches = num_patches
        self.nlevcan = nlevcan
        self.nleaf = nleaf
        self.numrad = numrad
        self.nlevgrnd = nlevgrnd
        self.patch_itype = np.zeros(num_patches, dtype=int)
        # ---------- 植被输入变量 ----------
        self.ztop = np.full(num_patches, np.nan)                # 冠层高度 (m)
        self.lai = np.full(num_patches, np.nan)                # 叶面积指数 (m2/m2)
        self.sai = np.full(num_patches, np.nan)                # 茎面积指数 (m2/m2)
        self.root_biomass = np.full(num_patches, np.nan)                # 细根生物量 (g biomass/m2)
        self.ncan = np.full(num_patches, -999, dtype=int)       # 实际冠层总层数
        self.nbot = np.full(num_patches, -999, dtype=int)       # 最底层叶层索引
        self.ntop = np.full(num_patches, -999, dtype=int)       # 最顶层叶层索引
        self.dlai = np.full((num_patches, nlevcan+1), np.nan)   # 层叶面积指数 (m2/m2)
        self.dsai = np.full((num_patches, nlevcan+1), np.nan)   # 层茎面积指数 (m2/m2)
        self.dpai = np.full((num_patches, nlevcan+1), np.nan)   # 层植物面积指数 (m2/m2)
        self.sumpai = np.full((num_patches, nlevcan+1), np.nan)   # 累积植物面积指数 (m2/m2)
        self.zs = np.full((num_patches, nlevcan+1), np.nan)   # 标量浓度/源的高度 (m) (0..nlevcan)
        self.zw = np.full((num_patches, nlevcan+1), np.nan)   # 层界面高度 (m) (0..nlevcan)

        # ---------- 大气输入变量 ----------
        self.zref = np.full(num_patches, np.nan)                # 参考高度 (m)
        self.zref_old = np.full(num_patches, np.nan)                # 上一时刻参考高度 (m)
        self.tref = np.full(num_patches, np.nan)                # 参考高度气温 (K)
        self.uref = np.full(num_patches, np.nan)                # 参考高度风速 (m/s)
        self.rhref = np.full(num_patches, np.nan)                # 参考高度相对湿度 (%)
        self.pref = np.full(num_patches, np.nan)                # 参考高度气压 (Pa)
        self.co2ref = np.full(num_patches, np.nan)                # 参考高度 CO2 浓度 (umol/mol)
        self.o2ref = np.full(num_patches, np.nan)                # 参考高度 O2 浓度 (mmol/mol)
        self.solar_zen = np.full(num_patches, np.nan)                # 太阳天顶角 (rad)
        self.swskyb = np.full((num_patches, numrad), np.nan)      # 直射太阳辐射 (W/m2)
        self.swskyd = np.full((num_patches, numrad), np.nan)      # 散射太阳辐射 (W/m2)
        self.irsky = np.full(num_patches, np.nan)                # 大气长波辐射 (W/m2)
        self.qflx_rain = np.full(num_patches, np.nan)                # 降雨通量 (kg H2O/m2/s)
        self.qflx_snow = np.full(num_patches, np.nan)                # 降雪通量 (kg H2O/m2/s)
        self.tacclim = np.full(num_patches, np.nan)                # 驯化平均气温 (K)

        # ---------- 派生的输入变量 ----------
        self.eref = np.full(num_patches, np.nan)                # 参考高度水汽压 (Pa)
        self.qref = np.full(num_patches, np.nan)                # 参考高度比湿 (kg/kg)
        self.rhoair = np.full(num_patches, np.nan)                # 参考高度空气密度 (kg/m3)
        self.rhomol = np.full(num_patches, np.nan)                # 参考高度摩尔密度 (mol/m3)
        self.mmair = np.full(num_patches, np.nan)                # 空气摩尔质量 (kg/mol)
        self.cpair = np.full(num_patches, np.nan)                # 空气定压比热 (J/mol/K)

        # ---------- 冠层层变量 (nlevcan) ----------
        self.vcmax25 = np.full((num_patches, nlevcan+1), np.nan)   # 25°C 最大羧化速率 (umol/m2/s)
        self.vcmax25top = np.zeros(num_patches)
        self.jmax25 = np.full((num_patches, nlevcan+1), np.nan)   # 25°C 最大电子传输速率 (umol/m2/s)
        self.kp25 = np.full((num_patches, nlevcan+1), np.nan)   # C4 初始斜率 (mol/m2/s)
        self.rd25 = np.full((num_patches, nlevcan+1), np.nan)   # 25°C 呼吸速率 (umol CO2/m2/s)
        self.wind = np.full((num_patches, nlevcan+1), np.nan)   # 风速廓线 (m/s) (0..nlevcan)
        self.wind_most = np.full((num_patches, nlevcan+1), np.nan)   # MOST 风速廓线 (m/s) (0..nlevcan)
        self.tair = np.full((num_patches, nlevcan+1), np.nan)   # 气温廓线 (K) (0..nlevcan)
        self.tair_most = np.full((num_patches, nlevcan+1), np.nan)   # MOST 气温廓线 (K) (0..nlevcan)
        self.eair = np.full((num_patches, nlevcan+1), np.nan)   # 水汽压廓线 (Pa) (0..nlevcan)
        self.cair = np.full((num_patches, nlevcan+1), np.nan)   # CO2 浓度廓线 (umol/mol) (0..nlevcan)
        self.tveg = np.full((num_patches, nlevcan+1, nleaf), np.nan)  # 植被温度 (K) (0..nlevcan, nleaf)
        self.tair_old = np.full((num_patches, nlevcan+1), np.nan)   # 上一时刻气温 (K) (0..nlevcan)
        self.eair_old = np.full((num_patches, nlevcan+1), np.nan)   # 上一时刻水汽压 (Pa) (0..nlevcan)
        self.cair_old = np.full((num_patches, nlevcan+1), np.nan)   # 上一时刻 CO2 (umol/mol) (0..nlevcan)
        self.tveg_old = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 上一时刻植被温度 (K)
        self.fracsun = np.full((num_patches, nlevcan+1), np.nan)   # 阳生叶比例
        self.fracsha = np.full((num_patches, nlevcan+1), np.nan)   # 阴生叶比例
        self.irleaf = np.full((num_patches, nlevcan+1), np.nan)   # 叶片吸收长波辐射 (W/m2 leaf)
        self.lwp = np.full((num_patches, nlevcan+1), np.nan)   # 层叶片水势 (MPa)
        self.lsc = np.full((num_patches, nlevcan+1), np.nan)   # 叶比导度 (mmol H2O/m2/s/MPa)
        self.h2ocan = np.full((num_patches, nlevcan+1), np.nan)   # 层拦截水量 (kg H2O/m2)
        self.fwet = np.full((num_patches, nlevcan+1), np.nan)   # 湿叶比例
        self.fdry = np.full((num_patches, nlevcan+1), np.nan)   # 干叶比例
        self.shair = np.full((num_patches, nlevcan+1), np.nan)   # 冠层空气感热通量 (W/m2)
        self.etair = np.full((num_patches, nlevcan+1), np.nan)   # 冠层空气水汽通量 (mol H2O/m2/s)
        self.stair = np.full((num_patches, nlevcan+1), np.nan)   # 冠层空气储热通量 (W/m2)
        self.sw_prof = np.full((num_patches, nlevcan+1, numrad), np.nan) # 层吸收太阳辐射 (W/m2)
        self.ir_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层吸收长波辐射 (W/m2)
        self.rn_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层净辐射 (W/m2)
        self.st_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层储热通量 (W/m2)
        self.sh_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层感热通量 (W/m2)
        self.lh_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层潜热通量 (W/m2)
        self.et_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层水汽通量 (mol H2O/m2/s)
        self.fc_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层 CO2 通量 (umol CO2/m2/s)
        self.ga_prof = np.full((num_patches, nlevcan+1), np.nan)   # 层气动导度 (mol/m2/s)

        # ---------- 叶片变量 (nlevcan, nleaf) ----------
        self.tleaf = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶温 (K)
        self.tleaf_old = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 上一时刻叶温 (K)
        self.rnleaf = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶片净辐射 (W/m2 leaf)
        self.stleaf = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶片储热通量 (W/m2 leaf)
        self.shleaf = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶片感热通量 (W/m2 leaf)
        self.lhleaf = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶片潜热通量 (W/m2 leaf)
        self.swleaf = np.full((num_patches, nlevcan+1, nleaf, numrad), np.nan) # 叶片吸收太阳辐射 (W/m2 leaf)
        self.trleaf = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 蒸腾通量 (mol H2O/m2 leaf/s)
        self.evleaf = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 蒸发通量 (mol H2O/m2 leaf/s)
        self.psil = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶片水势 (MPa)
        self.gbh = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 热量边界层导度 (mol/m2 leaf/s)
        self.gbv = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 水汽边界层导度 (mol H2O/m2 leaf/s)
        self.gbc = np.full((num_patches, nlevcan+1, nleaf), np.nan) # CO2 边界层导度 (mol CO2/m2 leaf/s)

        self.apar = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 吸收 PAR (umol photon/m2 leaf/s)
        self.ac = np.full((num_patches, nlevcan+1, nleaf), np.nan) # Rubisco 限制光合 (umol CO2/m2/s)
        self.aj = np.full((num_patches, nlevcan+1, nleaf), np.nan) # RuBP 限制光合 (umol CO2/m2/s)
        self.ap = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 产物限制光合 (umol CO2/m2/s)
        self.ag = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 总光合 (umol CO2/m2/s)
        self.an = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 净光合 (umol CO2/m2/s)
        self.rd = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 呼吸速率 (umol CO2/m2/s)
        self.ci = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 胞间 CO2 (umol/mol)
        self.cs = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶面 CO2 (umol/mol)
        self.hs = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶面相对湿度
        self.vpd = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 叶面水汽压差 (Pa)
        self.gs = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 气孔导度 (mol H2O/m2 leaf/s)
        self.alphapsn = np.full((num_patches, nlevcan+1, nleaf), np.nan) # 13C 分馏因子
        self.cpleaf = np.full((num_patches, nlevcan+1), np.nan)        # 叶片热容量 (J/m2 leaf/K)

        # ---------- 冠层整体变量 ----------
        self.swveg = np.full((num_patches, numrad), np.nan)      # 植被吸收太阳辐射 (W/m2)
        self.swvegsun = np.full((num_patches, numrad), np.nan)      # 阳生植被吸收太阳辐射 (W/m2)
        self.swvegsha = np.full((num_patches, numrad), np.nan)      # 阴生植被吸收太阳辐射 (W/m2)
        self.irveg = np.full(num_patches, np.nan)                # 植被吸收长波辐射 (W/m2)
        self.irvegsun = np.full(num_patches, np.nan)                # 阳生植被吸收长波 (W/m2)
        self.irvegsha = np.full(num_patches, np.nan)                # 阴生植被吸收长波 (W/m2)
        self.shveg = np.full(num_patches, np.nan)                # 植被感热通量 (W/m2)
        self.shvegsun = np.full(num_patches, np.nan)                # 阳生植被感热 (W/m2)
        self.shvegsha = np.full(num_patches, np.nan)                # 阴生植被感热 (W/m2)
        self.lhveg = np.full(num_patches, np.nan)                # 植被潜热通量 (W/m2)
        self.lhvegsun = np.full(num_patches, np.nan)                # 阳生植被潜热 (W/m2)
        self.lhvegsha = np.full(num_patches, np.nan)                # 阴生植被潜热 (W/m2)
        self.etveg = np.full(num_patches, np.nan)                # 植被水汽通量 (mol H2O/m2/s)
        self.etvegsun = np.full(num_patches, np.nan)                # 阳生植被水汽通量
        self.etvegsha = np.full(num_patches, np.nan)                # 阴生植被水汽通量
        self.gppveg = np.full(num_patches, np.nan)                # 总初级生产力 (umol CO2/m2/s)
        self.gppvegsun = np.full(num_patches, np.nan)                # 阳生 GPP
        self.gppvegsha = np.full(num_patches, np.nan)                # 阴生 GPP
        self.albcan = np.full((num_patches, numrad), np.nan)      # 冠层反照率
        self.ircan = np.full(num_patches, np.nan)                # 冠层向上长波辐射 (W/m2)
        self.rnet = np.full(num_patches, np.nan)                # 冠层净辐射 (W/m2)
        self.stflx = np.full(num_patches, np.nan)                # 冠层储热通量 (W/m2)
        self.shflx = np.full(num_patches, np.nan)                # 冠层感热通量 (W/m2)
        self.lhflx = np.full(num_patches, np.nan)                # 冠层潜热通量 (W/m2)
        self.etflx = np.full(num_patches, np.nan)                # 冠层水汽通量 (mol H2O/m2/s)
        self.fracminlwp = np.full(num_patches, np.nan)                # 水势低于最小值的冠层比例

        # ---------- 湍流相关变量 ----------
        self.ustar = np.full(num_patches, np.nan)                # 摩擦速度 (m/s)
        self.uforc = np.full(num_patches, np.nan)                # 考虑稳定度的参考风速 (m/s)
        self.uaf = np.full(num_patches, np.nan)                # 冠层顶风速 (m/s)
        self.taf = np.full(num_patches, np.nan)                # 冠层顶气温 (K)
        self.qaf = np.full(num_patches, np.nan)                # 冠层顶比湿 (kg/kg)
        self.eaf = np.full(num_patches, np.nan)                # 冠层顶水汽压 (Pa)
        self.obu = np.full(num_patches, np.nan)                # Obukhov 长度 (m)
        self.obu_gah = np.full(num_patches, np.nan)                # 用于 gah 的 Obukhov 长度 (m)
        self.obuold = np.full(num_patches, np.nan)                # 上一迭代 Obukhov 长度
        self.nmozsgn = np.full(num_patches, -999, dtype=int)       # 稳定性符号变化次数
        self.z0mg = np.full(num_patches, np.nan)                # 地面粗糙度长度 (m)
        self.thref = np.full(num_patches, np.nan)                # 参考位温 (K)
        self.thvref = np.full(num_patches, np.nan)                # 参考虚位温 (K)
        self.gah = np.full(num_patches, np.nan)                # 冠层顶气动导度 (mol/m2/s)
        self.PrSc = np.full(num_patches, np.nan)                # 普朗特/施密特数
        self.Lc = np.full(num_patches, np.nan)                # 冠层密度长度尺度 (m)
        self.zdisp = np.full(num_patches, np.nan)                # 位移高度 (m)
        self.tstar = np.full(num_patches, np.nan)                # 温度尺度 (K)
        self.qstar = np.full(num_patches, np.nan)                # 水汽尺度 (kg/kg)
        self.td = np.full((num_patches, nlevcan+1), np.nan)   # 漫射透过率
        self.tb = np.full((num_patches, nlevcan+1), np.nan)
        self.tbj = np.zeros((num_patches, nlevcan + 1))
        # ---------- 土壤能量平衡 ----------
        self.rnsoi = np.full(num_patches, np.nan)                # 地面净辐射 (W/m2)
        self.shsoi = np.full(num_patches, np.nan)                # 地面感热通量 (W/m2)
        self.lhsoi = np.full(num_patches, np.nan)                # 地面潜热通量 (W/m2)
        self.gsoi = np.full(num_patches, np.nan)                # 土壤热通量 (W/m2)
        self.swsoi = np.full((num_patches, numrad), np.nan)      # 地面吸收太阳辐射 (W/m2)
        self.irsoi = np.full(num_patches, np.nan)                # 地面吸收长波辐射 (W/m2)
        self.etsoi = np.full(num_patches, np.nan)                # 地面水汽通量 (mol H2O/m2/s)
        self.tg = np.full(num_patches, np.nan)                # 地表温度 (K)

        # ---------- 土壤水分变量 ----------
        self.btran = np.full(num_patches, np.nan)                # 土壤水分胁迫因子
        self.psis = np.full(num_patches, np.nan)                # 加权土壤水势 (MPa)
        self.rsoil = np.full(num_patches, np.nan)                # 土壤水力阻力 (MPa.s.m2/mmol H2O)
        self.soil_et_loss = np.full((num_patches, nlevgrnd+1), np.nan)  # 各层蒸腾贡献比例
        self.eg = np.full(num_patches, np.nan)                # 地表水汽压 (Pa)
        self.rhg = np.full(num_patches, np.nan)                # 地表空气相对湿度

        # ---------- 水通量 ----------
        self.qflx_prec_intr = np.full(num_patches, np.nan)               # 截留降水通量 (kg H2O/m2/s)
        #----------- 冠层水
        self.qflx_prec_intr = np.zeros(num_patches)  # 冠层截留降水
        self.qflx_prec_grnd_rain = np.zeros(num_patches)  # 到达地面的雨
        self.qflx_prec_grnd_snow = np.zeros(num_patches)  # 到达地面的雪

        self.fwet = np.zeros((num_patches, nlevcan))  # 各层湿叶比例
        self.fdry = np.zeros((num_patches, nlevcan))  # 各层干叶比例

    # 可选：添加重置或初始化方法（对应 Fortran 的 InitCold）
    def cold_start_init(self):
        """冷启动初始化：设置 lwp 和 h2ocan 的初始值"""
        self.lwp[:] = -0.1
        self.h2ocan[:] = 0.0
        # 其他变量可根据需要设置