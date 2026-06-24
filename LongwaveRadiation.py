import numpy as np
from types import SimpleNamespace
from MathTools import tridiag
from CanopyFluxesMultilayerType import MLCanopyType
class LongwaveRadiationMod:
    """
    复现自 CLM LongwaveRadiationMod.F90
    功能：使用 Norman (1979) 方案计算冠层多层长波辐射传输。
    """
    def __init__(self):
        # 物理常数
        self.sb = 5.670367e-8  # 斯特潘-玻尔兹曼常数 (W/m2/K4)

    def longwave_radiation(self,bounds, num_exposedvegp, filter_exposedvegp,
                           mlcan: 'MLCanopyType'):

        for f in range(num_exposedvegp):
            p = filter_exposedvegp[f]

            ncan = mlcan.ncan[p]
            nbot = mlcan.nbot[p]
            ntop = mlcan.ntop[p]

            dpai = mlcan.dpai[p]
            irsky = mlcan.irsky[p]
            tg = mlcan.tg[p]

            fracsun = mlcan.fracsun[p]
            fracsha = mlcan.fracsha[p]
            tleaf = mlcan.tleaf[p]
            td = mlcan.td[p]

            # 输出变量
            irleaf = mlcan.irleaf[p]
            irveg = 0.0
            irsoi = 0.0

            # 初始化
            irup = np.zeros(ncan + 1)
            irdn = np.zeros(ncan + 1)

            emleaf = 0.96
            emg = 0.96

            omega = 1.0 - emleaf
            rho = omega
            # 长波(热红外)通常可近似认为叶片不透射(tau≈0)，散射主要体现为反射(rho≈1-emissivity)。
            # 若取 rho=tau，会在 td=0 时出现系数退化（顶层与天空边界解耦），导致 ircan 错误为 0。
            tau = 0.0

            # ===============================
            # 叶片发射源项
            # ===============================
            ir_source = np.zeros(ncan + 1)

            for ic in range(nbot, ntop + 1):#叶片层
                ir_sun = emleaf * self.sb * tleaf[ic, 0] ** 4
                ir_sha = emleaf * self.sb * tleaf[ic, 1] ** 4

                ir_source[ic] = (ir_sun * fracsun[ic]+ ir_sha * fracsha[ic]) * (1.0 - td[ic])

            # ===============================
            # 构建三对角矩阵
            # ===============================
            neq = (ncan + 1) * 2

            a = np.zeros(neq)
            b = np.zeros(neq)
            c = np.zeros(neq)
            d = np.zeros(neq)

            m = 0

            # --- soil upward ---
            a[m] = 0
            b[m] = 1
            c[m] = -(1 - emg)
            d[m] = emg * self.sb * tg ** 4
            m += 1

            # --- soil downward ---
            refld = (1 - td[nbot]) * rho
            trand = (1 - td[nbot]) * tau + td[nbot]

            aic = refld - trand * trand / refld
            bic = trand / refld

            a[m] = -aic
            b[m] = 1
            c[m] = -bic
            d[m] = (1 - bic) * ir_source[nbot]
            m += 1

            # --- canopy layers ---
            for ic in range(nbot, ntop):
                refld = (1 - td[ic]) * rho
                trand = (1 - td[ic]) * tau + td[ic]

                fic = refld - trand * trand / refld
                eic = trand / refld

                a[m] = -eic
                b[m] = 1
                c[m] = -fic
                d[m] = (1 - eic) * ir_source[ic]
                m += 1

                refld = (1 - td[ic + 1]) * rho
                trand = (1 - td[ic + 1]) * tau + td[ic + 1]

                aic = refld - trand * trand / refld
                bic = trand / refld

                a[m] = -aic
                b[m] = 1
                c[m] = -bic
                d[m] = (1 - bic) * ir_source[ic + 1]
                m += 1

            # --- top layer ---
            ic = ntop
            refld = (1 - td[ic]) * rho
            trand = (1 - td[ic]) * tau + td[ic]

            fic = refld - trand * trand / refld
            eic = trand / refld

            a[m] = -eic
            b[m] = 1
            c[m] = -fic
            d[m] = (1 - eic) * ir_source[ic]
            m += 1

            # --- top downward ---
            a[m] = 0
            b[m] = 1
            c[m] = 0
            d[m] = irsky
            m += 1

            # ===============================
            # 解方程
            # ===============================
            # MathTools.tridiag() 的下对角线参数 a 采用 n-1 长度，并且 a[i] 对应方程 i+1 中 x[i] 的系数。
            # 这里组装 a[m] 表示“方程 m 中 x[m-1] 的系数”（按方程序号存储），因此传入时需要右移一位。
            u = tridiag(a[1:m], b[:m], c[: m - 1], d[:m], n=m)

            # ===============================
            # 回填 flux
            # ===============================
            idx = 0

            irup[0] = u[idx];
            idx += 1
            irdn[0] = u[idx];
            idx += 1

            for ic in range(nbot, ntop + 1):
                irup[ic] = u[idx];
                idx += 1
                irdn[ic] = u[idx];
                idx += 1

            # ===============================
            # 计算吸收
            # ===============================
            irsoi = irdn[0] - irup[0]

            for ic in range(nbot, ntop + 1):
                icm1 = 0 if ic == nbot else ic - 1

                irabs = emleaf * (irdn[ic] + irup[icm1]) * (1 - td[ic]) \
                        - 2 * ir_source[ic]


                irleaf[ic] = irabs / dpai[ic]
                irveg += irabs

            ircan = irup[ntop]
            mlcan.irveg[p] = irveg
            mlcan.irsoi[p] = irsoi
            mlcan.ircan[p] = ircan
            # ===============================
            # 守恒检查
            # ===============================
            error = (irsky - ircan) - (irveg + irsoi)
            print("====== 长波辐射守恒检查 ======")
            print(f"入射大气长波 irsky = {irsky:.4f}")
            print(f"出射冠层长波 ircan = {ircan:.4f}")
            print(f"植被吸收 irveg = {irveg:.4f}")
            print(f"地面吸收 irsoi = {irsoi:.4f}")
            print(f"守恒误差 error = {error:.6e}")

            if abs(error) > 1e-3:
                raise RuntimeError("Longwave radiation not conserved")

    def lw_radiation_driver(self, bounds, num_exposedvegp, filter_exposedvegp, mlcan):
        """Run the Fortran-style 1-based solver on active canopy layers only.

        The main Python model stores a full profile: canopy layers followed by
        above-canopy air layers. Longwave transfer must not include those air
        layers, because their zero PAI makes the Norman coefficients singular.
        """
        mlcan.irleaf[:, :] = 0.0

        for p in filter_exposedvegp:
            nbot = int(mlcan.nbot[p])
            ntop = int(mlcan.ntop[p])
            layer_index = np.arange(nbot, ntop + 1, dtype=int)
            layer_index = layer_index[mlcan.dpai[p, layer_index] > 0.0]
            if layer_index.size == 0:
                mlcan.irveg[p] = 0.0
                mlcan.irsoi[p] = 0.0
                mlcan.ircan[p] = float(mlcan.irsky[p])
                continue

            nleaf_layer = int(layer_index.size)
            temp = SimpleNamespace(
                ncan=np.array([nleaf_layer], dtype=int),
                nbot=np.array([1], dtype=int),
                ntop=np.array([nleaf_layer], dtype=int),
                dpai=np.zeros((1, nleaf_layer + 1)),
                fracsun=np.zeros((1, nleaf_layer + 1)),
                fracsha=np.zeros((1, nleaf_layer + 1)),
                td=np.ones((1, nleaf_layer + 1)),
                tleaf=np.zeros((1, nleaf_layer + 1, mlcan.nleaf)),
                irleaf=np.zeros((1, nleaf_layer + 1)),
                irsky=np.array([mlcan.irsky[p]], dtype=float),
                tg=np.array([mlcan.tg[p]], dtype=float),
                irveg=np.zeros(1),
                irsoi=np.zeros(1),
                ircan=np.zeros(1),
            )
            temp.dpai[0, 1:] = mlcan.dpai[p, layer_index]
            temp.fracsun[0, 1:] = mlcan.fracsun[p, layer_index]
            temp.fracsha[0, 1:] = mlcan.fracsha[p, layer_index]
            temp.td[0, 1:] = np.exp(-0.5 * temp.dpai[0, 1:])

            leaf_temperature = mlcan.tleaf[p, layer_index, :]
            if np.all(np.isfinite(leaf_temperature)):
                temp.tleaf[0, 1:, :] = leaf_temperature
            else:
                temp.tleaf[0, 1:, 0] = mlcan.tref[p] + 1.0
                temp.tleaf[0, 1:, 1] = mlcan.tref[p]

            self.longwave_radiation(bounds, 1, [0], temp)
            mlcan.irleaf[p, layer_index] = temp.irleaf[0, 1:]
            mlcan.irveg[p] = temp.irveg[0]
            mlcan.irsoi[p] = temp.irsoi[0]
            mlcan.ircan[p] = temp.ircan[0]

class Bounds:
    def __init__(self):
        self.begp = 0
        self.endp = 0

if __name__ =="__main__":
    num_patches = 1
    nlev = 5
    numrad = 2
    nleaf = 2
    nlevgrnd = 8

    bounds = Bounds()
    ml = MLCanopyType(num_patches, nlev, nleaf, numrad, nlevgrnd)
    # 必须初始化层数信息
    ml.dpai = np.zeros((num_patches, nlev + 1))
    ml.dlai = np.zeros((num_patches, nlev + 1))
    ml.td = np.zeros((num_patches, nlev + 1))
    ml.fracsun = np.zeros((num_patches, nlev + 1))
    ml.fracsha = np.zeros((num_patches, nlev + 1))
    ml.irleaf = np.zeros((num_patches, nlev + 1))
    ml.tleaf = np.zeros((num_patches, nlev + 1, nleaf))

    ml.ncan[:] = nlev
    ml.nbot[:] = 1
    ml.ntop[:] = nlev

    # 冠层结构
    lai = 3.0
    sai = 0.5
    dlai = lai / nlev
    dpai = (lai + sai) / nlev

    for ic in range(1, nlev + 1):
        ml.dlai[0, ic] = dlai
        ml.dpai[0, ic] = dpai
        ml.td[0, ic] = 0.0
        ml.fracsun[0, ic] = 0.4
        ml.fracsha[0, ic] = 0.6
        ml.tleaf[0, ic, 0] = 300.0
        ml.tleaf[0, ic, 1] = 298.0

    # 大气与地表长波输入
    ml.irsky[0] = 400.0  # W/m2
    ml.tg[0] = 298.15  # K

    # 叶温：sunlit/shaded
    ml.tleaf[0, 1 : nlev + 1, 0] = 300.0
    ml.tleaf[0, 1 : nlev + 1, 1] = 298.0

    # 阳叶/阴叶比例
    ml.fracsun[0, 1 : nlev + 1] = 0.4
    ml.fracsha[0, 1 : nlev + 1] = 0.6

    # 长波透过率 td，必须在 0 和 1 之间，不能太接近 1
    # 简化经验值：每层透过率
    ml.td[0, 1 : nlev + 1] = np.exp(-0.5 * ml.dpai[0, 1 : nlev + 1])

    # 输出数组清零
    ml.irleaf[0, 1 : nlev + 1] = 0.0
    ml.irveg[0] = 0.0
    ml.ircan[0] = 0.0
    ml.irsoi[0] = 0.0

    lw_radiation_mod=LongwaveRadiationMod()
    lw_radiation_mod.longwave_radiation(
        bounds,
        num_exposedvegp=num_patches,
        filter_exposedvegp=list(range(num_patches)),
        mlcan=ml,
    )

