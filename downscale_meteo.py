import os
import xarray as xr
import rioxarray
import pandas as pd
import gc
from rasterio.enums import Resampling

DIR_ERA5 = './data/era5land/'
DIR_CHELSA = './data/chelsa/'
DIR_OUT = './data/era5_downscaled/'
os.makedirs(DIR_OUT, exist_ok=True)

YEAR = 2024

def process_downscaling():
    print(f"{'='*50}\n--- Starting ERA5-Land to CHELSA Downscaling ---\n{'='*50}")
    
    for month in range(1, 13):
        era5_file = os.path.join(DIR_ERA5, f'{YEAR}_{month}.nc')
        if not os.path.exists(era5_file):
            continue
            
        print(f"\nProcessing Month {month:02d}...")
        ds_era5 = xr.open_dataset(era5_file, decode_coords="all")
        
        # Standardize Copernicus dimensions
        if 'valid_time' in ds_era5.dims or 'valid_time' in ds_era5.coords:
            ds_era5 = ds_era5.rename({'valid_time': 'time'})
            
        if 'expver' in ds_era5.dims:
            ds_era5 = ds_era5.mean(dim='expver', skipna=True)
            
        ds_era5 = ds_era5.rio.write_crs("EPSG:4326")
        if 'longitude' in ds_era5.dims:
            ds_era5 = ds_era5.rename({'longitude': 'x', 'latitude': 'y'})
            
        days_in_month = pd.Period(f'{YEAR}-{month}').days_in_month
        monthly_downscaled_data = []
        
        for day in range(1, days_in_month + 1):
            date_str = f"{YEAR}{month:02d}{day:02d}"
            
            chelsa_tas_file = os.path.join(DIR_CHELSA, f"chelsa_tas_cz_{date_str}.nc")
            chelsa_rsds_file = os.path.join(DIR_CHELSA, f"chelsa_rsds_cz_{date_str}.nc")
            
            if not (os.path.exists(chelsa_tas_file) and os.path.exists(chelsa_rsds_file)):
                print(f"  [Warning] Missing CHELSA data for {date_str}, skipping.")
                continue
                
            print(f"  Downscaling {YEAR}-{month:02d}-{day:02d}...", end='\r')
            
            # Isolate the 24-hour block
            ds_era5_day = ds_era5.sel(time=f"{YEAR}-{month:02d}-{day:02d}")
            
            # Load and format CHELSA
            ds_chelsa_tas = xr.open_dataset(chelsa_tas_file, decode_coords="all").squeeze().drop_vars('band', errors='ignore')
            ds_chelsa_tas = ds_chelsa_tas.rio.write_crs("EPSG:4326")
            
            ds_chelsa_rsds = xr.open_dataset(chelsa_rsds_file, decode_coords="all").squeeze().drop_vars('band', errors='ignore')
            ds_chelsa_rsds = ds_chelsa_rsds.rio.write_crs("EPSG:4326")
            
            # Daily Mean of ERA5-Land
            era5_mean = ds_era5_day.mean(dim='time')
            
            # Spatial Interpolation (cubic_spline)
            era5_mean_1km = era5_mean.rio.reproject_match(
                ds_chelsa_tas, resampling=Resampling.cubic_spline
            )
            era5_hourly_1km = ds_era5_day.rio.reproject_match(
                ds_chelsa_tas, resampling=Resampling.cubic_spline
            )
            
            # ==========================================
            # 5a. TEMPERATURE DOWNSCALING (Additive)
            # ==========================================
            # Xarray automatically decodes CF-compliant NetCDF files. 
            # The 'tas' array is already in Kelvin (no scaling needed).
            chelsa_tas_k = ds_chelsa_tas['tas'].squeeze().values
            
            era5_mean_t2m = era5_mean_1km['t2m'].squeeze().values
            era5_hourly_t2m = era5_hourly_1km['t2m'].squeeze().values
            
            # Additive delta applied to the hourly diurnal cycle
            delta_t = chelsa_tas_k - era5_mean_t2m
            t2m_downscaled = era5_hourly_t2m + delta_t
            
            # ==========================================
            # 5b. RADIATION DOWNSCALING (Multiplicative)
            # ==========================================
            # Convert CHELSA W m-2 (J s-1 m-2) to J m-2 h-1 to match ERA5 hourly accumulation
            chelsa_rsds_j = ds_chelsa_rsds['rsds'].squeeze().values * 3600.0
            
            era5_mean_ssrd = era5_mean_1km['ssrd'].squeeze().values
            era5_hourly_ssrd = era5_hourly_1km['ssrd'].squeeze().values
            
            # Calculate dimensionless ratio, using +0.1 to avoid division by zero over dark pixels
            ratio_r = chelsa_rsds_j / (era5_mean_ssrd + 0.1)
            
            # Scale hourly accumulation. Output remains in accumulated J m-2.
            ssrd_downscaled = era5_hourly_ssrd * ratio_r
            ssrd_downscaled = ssrd_downscaled.clip(min=0)
            
            # ==========================================
            # 6. Reconstruct the daily dataset
            # ==========================================
            ds_day_downscaled = xr.Dataset(
                {
                    't2m': (['time', 'y', 'x'], t2m_downscaled.astype('float32')),
                    'ssrd': (['time', 'y', 'x'], ssrd_downscaled.astype('float32'))
                },
                coords={
                    'time': era5_hourly_1km['time'].values,
                    'y': ds_chelsa_tas['y'].values,
                    'x': ds_chelsa_tas['x'].values
                }
            )
            
            monthly_downscaled_data.append(ds_day_downscaled)
            ds_chelsa_tas.close()
            ds_chelsa_rsds.close()
            
        # 7. Concatenate and save
        if monthly_downscaled_data:
            print(f"\n  Concatenating and saving Month {month:02d} to disk...")
            ds_month_out = xr.concat(monthly_downscaled_data, dim='time')
            
            # PyVPRM requires these specific spatial dimension names
            ds_month_out = ds_month_out.rename({'x': 'longitude', 'y': 'latitude'})
            
            out_file = os.path.join(DIR_OUT, f'{YEAR}_{month}.nc')
            ds_month_out.to_netcdf(out_file)
            ds_month_out.close()
            
        ds_era5.close()
        gc.collect()

if __name__ == "__main__":
    process_downscaling()
    print("\nDownscaling complete! Point pyVPRM to the new './data/era5_downscaled/' directory.")
