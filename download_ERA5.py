import cdsapi
import os
import xarray as xr
import zipfile
import glob

def download_and_prep_era5(year, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    c = cdsapi.Client()
    
    # Bounding box pro ČR: [Sever, Západ, Jih, Východ]
    bbox_cz = [51.1, 12.0, 48.5, 18.9]

    for month in range(1, 13):
        # pyVPRM strict naming convention: YYYY_M.nc (No zero-padding on month)
        final_file = os.path.join(output_dir, f'{year}_{month}.nc')
        
        if os.path.exists(final_file):
            print(f"File {final_file} already exists. Skipping download.")
            continue
            
        raw_file = os.path.join(output_dir, f'raw_{year}_{month:02d}.download')
        print(f"\n{'='*40}")
        print(f"--- Fetching ERA5 for {year}-{month:02d} ---")
        
        try:
            c.retrieve(
                'reanalysis-era5-single-levels',
                {
                    'product_type': 'reanalysis',
                    'variable': ['2m_temperature', 'surface_solar_radiation_downwards'],
                    'year': str(year),
                    'month': f'{month:02d}',
                    'day': [f'{i:02d}' for i in range(1, 32)],
                    'time': [f'{i:02d}:00' for i in range(0, 24)],
                    'area': bbox_cz,
                    'format': 'netcdf',
                },
                raw_file
            )
        except Exception as e:
            print(f"Download failed for month {month}: {e}")
            continue

        # ==========================================
        # POST-PROCESSING FOR pyVPRM COMPATIBILITY
        # ==========================================
        print(f"Processing data to match pyVPRM standards...")
        
        temp_extract_dir = os.path.join(output_dir, f'temp_extract_{month}')
        
        # 1. Handle CDS Zip bundling (Instant vs Accum streams)
        if zipfile.is_zipfile(raw_file):
            print("Detected CDS Zip bundling. Extracting and merging streams...")
            os.makedirs(temp_extract_dir, exist_ok=True)
            with zipfile.ZipFile(raw_file, 'r') as zip_ref:
                zip_ref.extractall(temp_extract_dir)
            
            # Merge the extracted files (instant and accum)
            nc_files = glob.glob(os.path.join(temp_extract_dir, '*.nc'))
            ds = xr.open_mfdataset(nc_files, combine='by_coords', engine='netcdf4')
        else:
            ds = xr.open_dataset(raw_file, engine='netcdf4')

        # 2. Rename variables to exactly what pyVPRM expects
        rename_dict = {}
        if '2m_temperature' in ds.variables: 
            rename_dict['2m_temperature'] = 't2m'
        if 'surface_solar_radiation_downwards' in ds.variables: 
            rename_dict['surface_solar_radiation_downwards'] = 'ssrd'
            
        if rename_dict:
            ds = ds.rename(rename_dict)

        # 3. Convert SSRD from Joules/m2 (accumulated) to Watts/m2 (instant flux)
        if 'ssrd' in ds.variables:
            # Divide by 3600 seconds (1 hour) to get W/m2
            ds['ssrd'] = ds['ssrd'] / 3600.0
            ds['ssrd'].attrs['units'] = 'W m**-2'
            ds['ssrd'].attrs['long_name'] = 'Surface solar radiation downwards (Flux)'

        # 4. Save to the final pyVPRM format
        # Saving as float32 to save disk space and RAM during model runs
        encoding = {var: {'dtype': 'float32'} for var in ds.data_vars}
        ds.to_netcdf(final_file, encoding=encoding)
        ds.close()

        # 5. Cleanup raw and temporary files to keep the directory clean
        if os.path.exists(raw_file): 
            os.remove(raw_file)
            
        if os.path.exists(temp_extract_dir):
            for f in glob.glob(os.path.join(temp_extract_dir, '*')): 
                os.remove(f)
            os.rmdir(temp_extract_dir)
            
        print(f"Successfully created pyVPRM-ready file: {final_file}")

if __name__ == "__main__":
    # Ensure you are running this from your native Linux folder
    download_and_prep_era5(2022, './data/era5/')
