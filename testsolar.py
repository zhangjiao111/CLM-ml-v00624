import numpy as np
from SolarRadiation import SolarRadiationMod
from CanopyFluxesMultilayerType import MLCanopyType

# ----------------------------
# 构造 bounds
# ----------------------------
class Bounds:
    def __init__(self):
        self.begp = 0
        self.endp = 0

bounds = Bounds()

# ----------------------------
# 构造 surfalb
# ----------------------------
class SurfAlb:
    def __init__(self, num_patch, numrad):
        self.albgri_col = np.ones((num_patch, numrad)) * 0.15  # 散射反照率
        self.albgrd_col = np.ones((num_patch, numrad)) * 0.15  # 直射反照率
        self.albsoib=np.zeros((num_patch, numrad))
        self.albsoid=np.zeros((num_patch, numrad))
# ----------------------------
# 构造 mlcanopy
# ----------------------------
num_patch = 1
nlev = 5
numrad = 2
nleaf = 2
nlevgrnd = 8

mlcan = MLCanopyType(num_patch, nlev, nleaf, numrad, nlevgrnd)

# 基本参数
mlcan.lai[:] = 3.0
mlcan.sai[:] = 0.5
mlcan.patch_itype[:] = 1
mlcan.solar_zen[:] = np.radians(30.0)  # 30度天顶角

# 冠层结构 - 修正索引（Python从0开始）
mlcan.nbot[:] = 0          # 底层索引（0-based）
mlcan.ntop[:] = nlev - 1   # 顶层索引（4）
mlcan.ncan[:] = nlev

# PAI分布（均匀分布）
total_lai = 3.0
dpai_per_layer = total_lai / nlev
for ic in range(nlev):
    mlcan.dpai[0, ic] = dpai_per_layer

# 累积PAI（从顶层向下）
cum_pai = 0.0
for ic in range(nlev-1, -1, -1):
    cum_pai += mlcan.dpai[0, ic]
    mlcan.sumpai[0, ic] = cum_pai

# 入射辐射（正确设置）
mlcan.swskyb = np.zeros((num_patch, numrad))
mlcan.swskyd = np.zeros((num_patch, numrad))
for ib in range(numrad):
    mlcan.swskyb[0, ib] = 300.0  # 直射辐射
    mlcan.swskyd[0, ib] = 200.0  # 散射辐射

# 初始阳生/阴生比例（临时值，会被重新计算）
mlcan.fracsun = np.ones((num_patch, nlev + 1)) * 0.4
mlcan.fracsha = np.ones((num_patch, nlev + 1)) * 0.6

# 初始化输出数组
mlcan.swleaf = np.zeros((num_patch, nlev + 1, 2, numrad))
mlcan.swveg = np.zeros((num_patch, numrad))
mlcan.swvegsun = np.zeros((num_patch, numrad))
mlcan.swvegsha = np.zeros((num_patch, numrad))
mlcan.swsoi = np.zeros((num_patch, numrad))
mlcan.albcan = np.zeros((num_patch, numrad))
mlcan.apar = np.zeros((num_patch, nlev + 1, 2))

# ----------------------------
# surfalb
# ----------------------------
surfalb = SurfAlb(num_patch, numrad)
# ----------------------------
# exposed patch
# ----------------------------
num_exposedvegp = 1
filter_exposedvegp = [0]

# ----------------------------
# 运行
# ----------------------------
print("="*60)
print("太阳辐射模块测试")
print("="*60)

print("\n1. 初始化...")
solar = SolarRadiationMod("E:/研究工作/CLM/pft_params.json")

print("\n2. 执行计算...")
try:
    solar.solar_radiation(
        bounds,
        num_exposedvegp,
        filter_exposedvegp,
        surfalb,
        mlcan
    )
    print("   ✓ 计算完成")
except Exception as e:
    print(f"   ✗ 计算失败: {e}")
    import traceback
    traceback.print_exc()


print("\n3. 结果:")
print("-"*60)
print(f"swveg (VIS, NIR): {mlcan.swveg[0]}")
print(f"swsoi (VIS, NIR): {mlcan.swsoi[0]}")
print(f"albcan (VIS, NIR): {mlcan.albcan[0]}")
print("swskyb:", mlcan.swskyb)
print("swskyd:", mlcan.swskyd)
print("swveg = ", mlcan.swveg)
print("swleaf = ", mlcan.swleaf)
print("apar = ", mlcan.apar)
print("dpai =", mlcan.dpai)
print("fracsun =", mlcan.fracsun)
print("fracsha =", mlcan.fracsha)


print("\n各层叶片吸收 (VIS):")
for ic in range(nlev):
    sun_abs = mlcan.swleaf[0, ic, 0, 0]
    sha_abs = mlcan.swleaf[0, ic, 1, 0]
    print(f"  层{ic+1}: 阳生={sun_abs:.2f}, 阴生={sha_abs:.2f}")

# 能量平衡检查
print("\n4. 能量平衡检查:")
for ib, band in enumerate(['VIS', 'NIR']):
    incident = mlcan.swskyb[0, ib] + mlcan.swskyd[0, ib]
    absorbed = mlcan.swveg[0, ib] + mlcan.swsoi[0, ib]
    reflected = mlcan.albcan[0, ib] * incident
    error = incident - (absorbed + reflected)
    print(f"\n{band}:")
    print(f"  入射: {incident:.2f}")
    print(f"  吸收: {absorbed:.2f}")
    print(f"  反射: {reflected:.2f}")
    print(f"  误差: {error:.6f}")
    if abs(error) < 1.0:
        print("  ✓ 平衡")
    else:
        print("  ✗ 不平衡")

