import json

# 初始化字典
pft_params = {}
for i in range(1, 17):
    pft_params[str(i)] = {}

# 1. dleaf
for i in range(1, 17):
    pft_params[str(i)]['dleaf'] = 0.04

# 2. c3psn
for i in range(1, 17):
    if 1 <= i <= 13:
        pft_params[str(i)]['c3psn'] = 1.0
    elif i == 14:
        pft_params[str(i)]['c3psn'] = 0.0
    else:
        pft_params[str(i)]['c3psn'] = 1.0

# 3. xl
for i in range(1, 17):
    if 1 <= i <= 3:
        pft_params[str(i)]['xl'] = 0.01
    elif 4 <= i <= 5:
        pft_params[str(i)]['xl'] = 0.10
    elif i == 6:
        pft_params[str(i)]['xl'] = 0.01
    elif 7 <= i <= 8:
        pft_params[str(i)]['xl'] = 0.25
    elif i == 9:
        pft_params[str(i)]['xl'] = 0.01
    elif 10 <= i <= 11:
        pft_params[str(i)]['xl'] = 0.25
    else:
        pft_params[str(i)]['xl'] = -0.30

# 4. rhol (可见光, 近红外)
for i in range(1, 17):
    # 可见光
    if 1 <= i <= 3:
        vis = 0.07
    elif 4 <= i <= 8:
        vis = 0.10
    elif i == 9:
        vis = 0.07
    elif 10 <= i <= 11:
        vis = 0.10
    else:
        vis = 0.11
    # 近红外
    if 1 <= i <= 3:
        nir = 0.35
    elif 4 <= i <= 8:
        nir = 0.45
    elif i == 9:
        nir = 0.35
    elif 10 <= i <= 11:
        nir = 0.45
    else:
        nir = 0.35
    pft_params[str(i)]['rhol'] = [vis, nir]

# 5. rhos
for i in range(1, 17):
    if 1 <= i <= 11:
        vis = 0.16
        nir = 0.39
    else:
        vis = 0.31
        nir = 0.53
    pft_params[str(i)]['rhos'] = [vis, nir]

# 6. taul
for i in range(1, 17):
    vis = 0.05
    if 1 <= i <= 3:
        nir = 0.10
    elif 4 <= i <= 8:
        nir = 0.25
    elif i == 9:
        nir = 0.10
    elif 10 <= i <= 11:
        nir = 0.25
    else:
        nir = 0.34
    pft_params[str(i)]['taul'] = [vis, nir]

# 7. taus
for i in range(1, 17):
    if 1 <= i <= 11:
        vis = 0.001
        nir = 0.001
    else:
        vis = 0.12
        nir = 0.25
    pft_params[str(i)]['taus'] = [vis, nir]

# 8. roota_par
for i in range(1, 17):
    if 1 <= i <= 5:
        val = 7.0
    elif 6 <= i <= 8:
        val = 6.0
    elif 9 <= i <= 11:
        val = 7.0
    elif 12 <= i <= 14:
        val = 11.0
    else:
        val = 6.0
    pft_params[str(i)]['roota_par'] = val

# 9. rootb_par
for i in range(1, 17):
    if 1 <= i <= 3:
        val = 2.0
    elif 4 <= i <= 5:
        val = 1.0
    elif 6 <= i <= 8:
        val = 2.0
    elif 9 <= i <= 11:
        val = 1.5
    elif 12 <= i <= 14:
        val = 2.0
    else:
        val = 3.0
    pft_params[str(i)]['rootb_par'] = val

# 10. rootprof_beta
for i in range(1, 17):
    if i == 1:
        val = 0.976
    elif 2 <= i <= 3:
        val = 0.943
    elif i == 4:
        val = 0.993
    elif i == 5:
        val = 0.966
    elif i == 6:
        val = 0.993
    elif i == 7:
        val = 0.966
    elif i == 8:
        val = 0.943
    elif 9 <= i <= 10:
        val = 0.964
    elif 11 <= i <= 12:
        val = 0.914
    else:
        val = 0.943
    pft_params[str(i)]['rootprof_beta'] = val

# 11. slatop
slatop_vals = {
    1: 0.010, 2: 0.008, 3: 0.024, 4: 0.012, 5: 0.012,
    6: 0.030, 7: 0.030, 8: 0.030, 9: 0.012, 10: 0.030,
    11: 0.030, 12: 0.030, 13: 0.030, 14: 0.030, 15: 0.030, 16: 0.030
}
for i in range(1, 17):
    pft_params[str(i)]['slatop'] = slatop_vals[i]

# 12. vcmaxpft
vcmax_vals = {
    1: 62.5, 2: 62.5, 3: 39.1, 4: 41.0, 5: 61.4,
    6: 41.0, 7: 57.7, 8: 57.7, 9: 61.7, 10: 54.0,
    11: 54.0, 12: 78.2, 13: 78.2, 14: 51.6, 15: 100.7, 16: 100.7
}
for i in range(1, 17):
    pft_params[str(i)]['vcmaxpft'] = vcmax_vals[i]

# 13. gplant_SPA
for i in range(1, 17):
    pft_params[str(i)]['gplant_SPA'] = 4.0

# 14. capac_SPA
for i in range(1, 17):
    pft_params[str(i)]['capac_SPA'] = 2500.0 if i <= 11 else 500.0

# 15. iota_SPA
for i in range(1, 17):
    if i == 1:
        val = 750.0
    elif 2 <= i <= 3:
        val = 1500.0
    elif i == 4:
        val = 500.0
    else:
        val = 750.0
    pft_params[str(i)]['iota_SPA'] = val

# 16. root_radius_SPA
for i in range(1, 17):
    pft_params[str(i)]['root_radius_SPA'] = 0.00029

# 17. root_density_SPA
for i in range(1, 17):
    pft_params[str(i)]['root_density_SPA'] = 310000.0

# 18. root_resist_SPA
for i in range(1, 17):
    pft_params[str(i)]['root_resist_SPA'] = 25.0

# 19. gsmin_SPA
for i in range(1, 17):
    pft_params[str(i)]['gsmin_SPA'] = 0.002

# 20. g0_BB
for i in range(1, 17):
    if 1 <= i <= 13:
        val = 0.01
    elif i == 14:
        val = 0.04
    else:
        val = 0.01
    pft_params[str(i)]['g0_BB'] = val

# 21. g1_BB
for i in range(1, 17):
    if 1 <= i <= 13:
        val = 9.0
    elif i == 14:
        val = 4.0
    else:
        val = 9.0
    pft_params[str(i)]['g1_BB'] = val

# 22. g0_MED
for i in range(1, 17):
    pft_params[str(i)]['g0_MED'] = 0.0001

# 23. g1_MED
g1_med_vals = {
    1: 2.35, 2: 2.35, 3: 2.35, 4: 4.12, 5: 4.12,
    6: 4.45, 7: 4.45, 8: 4.45, 9: 4.70, 10: 4.70,
    11: 4.70, 12: 2.22, 13: 5.25, 14: 1.62, 15: 5.79, 16: 5.79
}
for i in range(1, 17):
    pft_params[str(i)]['g1_MED'] = g1_med_vals[i]

# 24. psi50_gs
for i in range(1, 17):
    pft_params[str(i)]['psi50_gs'] = -2.3

# 25. shape_gs
for i in range(1, 17):
    pft_params[str(i)]['shape_gs'] = 40.0

# 26. emleaf
for i in range(1, 17):
    pft_params[str(i)]['emleaf'] = 0.98

# 27. clump_fac
for i in range(1, 17):
    pft_params[str(i)]['clump_fac'] = 1.0

# 28. pbeta_lai
for i in range(1, 17):
    if i == 1:
        val = 11.5
    elif 2 <= i <= 3:
        val = 3.5
    elif 4 <= i <= 5:
        val = 3.5
    elif 6 <= i <= 8:
        val = 3.5
    elif 9 <= i <= 11:
        val = 3.5
    else:
        val = 2.5
    pft_params[str(i)]['pbeta_lai'] = val

# 29. qbeta_lai
for i in range(1, 17):
    if i == 1:
        val = 3.5
    elif 2 <= i <= 3:
        val = 2.0
    elif 4 <= i <= 5:
        val = 2.0
    elif 6 <= i <= 8:
        val = 2.0
    elif 9 <= i <= 11:
        val = 2.0
    else:
        val = 2.5
    pft_params[str(i)]['qbeta_lai'] = val

# 30. pbeta_sai = pbeta_lai
# 31. qbeta_sai = qbeta_lai
for i in range(1, 17):
    pft_params[str(i)]['pbeta_sai'] = pft_params[str(i)]['pbeta_lai']
    pft_params[str(i)]['qbeta_sai'] = pft_params[str(i)]['qbeta_lai']
#32。minlwp 最小叶片水势
# 简化版本：所有 PFT 使用相同的 minlwp
for i in range(1, 17):
    pft_params[str(i)]['minlwp'] = -2.0
#33. root_radius
pft_params[str(i)]['root_radius'] = 0.29e-3  # 0.00029 m
pft_params[str(i)]['root_density'] = 0.31e6  # 310000 g/m3
pft_params[str(i)]['root_resist'] = 25.0  # MPa.s.g/mmol H2O

# 输出 JSON 文件
with open('data/pft_params.json', 'w') as f:
    json.dump(pft_params, f, indent=2)

print("pft_params.json 生成成功！")