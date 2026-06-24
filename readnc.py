import xarray as xr
import numpy as np
import os

forcing_file =r"E:\研究工作\CLM-ml_v1-main\CLM-ml_v1-main\input_files\tower-forcing\US-UMB\2006-07.nc"# r"E:\clm_data\2006-07.nc"
surface_file = r"E:\研究工作\CLM-ml_v1-main\CLM-ml_v1-main\input_files\clm4_5\US-UMB\lp67wspinPTCLM_US-UMB_I_2000_CLM45.clm2.h1.2006.nc"#r"E:\clm_data\lp67wspinPTCLM_US-UMB_I_2000_CLM45.clm2.h1.2006.nc"

def _open_dataset_robust(path: str) -> xr.Dataset:
    if not os.path.exists(path):
        raise FileNotFoundError(f"NetCDF not found: {path}")
    try:
        return xr.open_dataset(path)
    except (FileNotFoundError, OSError):
        return xr.open_dataset(path, engine="scipy")


def _default_data_path(external_path: str, repo_fallback: str) -> str:
    return external_path if os.path.exists(external_path) else repo_fallback


forcing_file = _default_data_path(
    forcing_file,
    r"data/inputfile/tower-forcing/US-UMB/2006-07.nc",
)
surface_file = _default_data_path(
    surface_file,
    r"data/inputfile/clm4_5/US-UMB/lp67wspinPTCLM_US-UMB_I_2000_CLM45.clm2.h1.2006.nc",
)

ds_forcing = _open_dataset_robust(forcing_file)
ds_surf = _open_dataset_robust(surface_file)

def print_nc_structure(ds, name):
    print(f"\n{'='*60}")
    print(f"{name} 文件结构")
    print(f"{'='*60}")
    
    print(f"\n维度: {list(ds.dims.keys())}")
    print(f"维度大小: {dict(ds.dims)}")
    
    print(f"\n变量列表及前10个值:")
    for var in list(ds.data_vars.keys())[:15]:  # 只显示前15个变量
        data = ds[var]
        print(f"\n  {var}: {data.dims} {data.shape}")
        # 显示前10个数值
        flat = data.values.flatten()
        print(f"    前10个值: {flat[:10]}")
        if len(flat) > 10:
            print(f"    统计: mean={np.nanmean(flat):.4f}, min={np.nanmin(flat):.4f}, max={np.nanmax(flat):.4f}")
    
    print(f"\n坐标:")
    for coord in ds.coords:
        print(f"  {coord}: {ds[coord].values[:10]}")

print_nc_structure(ds_forcing, "Forcing")
print_nc_structure(ds_surf, "Surface")

ds_forcing.close()
ds_surf.close()
