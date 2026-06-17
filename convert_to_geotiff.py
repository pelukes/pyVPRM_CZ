#!/usr/bin/env python3
import os
import glob
import re
import numpy as np
import xarray as xr
import rioxarray
import rasterio
from rasterio.merge import merge
from joblib import Parallel, delayed
import gc

# ==========================================
# 1. CONFIGURATION
# ==========================================
DIR_INPUT = './output_downscaled/'
DIR_TEMP_TIFF = './output_temp_tiles/'   # Staging area for individual converted TIFFs
DIR_FINAL = './output_mosaics_downscaled/'          # Final stitched mosaics
os.makedirs(DIR_TEMP_TIFF, exist_ok=True)
os.makedirs(DIR_FINAL, exist_ok=True)

MODIS_CRS = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +a=6371007.181 +b=6371007.181 +units=m +no_defs"
N_CPUS = 20  

# ==========================================
# STAGE 1: NETCDF TO TIFF CONVERTER
# ==========================================
def convert_single_nc_to_tiff(nc_file):
    """Converts a single NetCDF tile to a properly georeferenced GeoTIFF."""
    basename = os.path.basename(nc_file)
    tif_filename = basename.replace('.nc', '.tif')
    out_path = os.path.join(DIR_TEMP_TIFF, tif_filename)
    
    if os.path.exists(out_path):
        return True # Skip if already done
        
    try:
        ds = xr.open_dataset(nc_file)
        var_name = 'gpp' if 'gpp' in basename else 'nee'
        
        if var_name in ds.data_vars:
            da = ds[var_name]
        elif '__xarray_dataarray_variable__' in ds.data_vars:
            da = ds['__xarray_dataarray_variable__']
        else:
            da = ds[list(ds.data_vars)[0]]
            
        da = da.squeeze().drop_vars(['band', 'expver', 'lat', 'lon'], errors='ignore')
        
        if 'latitude' in da.dims:
            da = da.rename({'latitude': 'y', 'longitude': 'x'})
        elif 'lat' in da.dims:
            da = da.rename({'lat': 'y', 'lon': 'x'})
            
        # Grid Snap: Prevent microscopic floating-point gaps
        da['x'] = np.round(da['x'].values, decimals=4)
        da['y'] = np.round(da['y'].values, decimals=4)
            
        da = da.sortby('y', ascending=False)
        da = da.rio.set_spatial_dims(x_dim="x", y_dim="y")
        da = da.rio.write_crs(MODIS_CRS)
        da = da.rio.write_nodata(np.nan, encoded=True)
        
        da.rio.to_raster(out_path, driver="GTiff")
        ds.close()
        return True
    except Exception as e:
        print(f"Error converting {basename}: {e}")
        return False

# ==========================================
# STAGE 2: GEOTIFF MOSAIC MERGER
# ==========================================
def merge_tiff_tiles(var_name, year, doy):
    """Finds the 4 corresponding TIFF tiles and merges them into one mosaic."""
    pattern = os.path.join(DIR_TEMP_TIFF, f"{var_name}_h??v??_{year}_{doy}.tif")
    tile_files = sorted(glob.glob(pattern))

    if not tile_files:
        return f"[{year}-{doy} | {var_name}] No TIFF tiles found to merge."

    out_name = f"{var_name}_cz_mosaic_{year}_{doy}.tif"
    out_path = os.path.join(DIR_FINAL, out_name)
    
    if os.path.exists(out_path):
        return f"[{year}-{doy} | {var_name}] Mosaic already exists."

    src_files_to_mosaic = []
    try:
        # Open all tiles in rasterio
        for fp in tile_files:
            src = rasterio.open(fp)
            src_files_to_mosaic.append(src)
            
        # The merge function handles overlapping grids and empty space perfectly
        mosaic, out_trans = merge(src_files_to_mosaic, nodata=np.nan)
        
        # Copy metadata from the first tile and update width, height, and transform
        out_meta = src_files_to_mosaic[0].meta.copy()
        out_meta.update({
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": out_trans,
            "compress": "lzw"  # Lossless compression to save disk space
        })
        
        # Write the final mosaic
        with rasterio.open(out_path, "w", **out_meta) as dest:
            dest.write(mosaic)
            
        return f"[{year}-{doy} | {var_name}] Successfully merged {len(tile_files)} tiles -> {out_name}"

    except Exception as e:
        return f"[{year}-{doy} | {var_name}] Error merging: {e}"
        
    finally:
        # Close all rasterio file handles safely
        for src in src_files_to_mosaic:
            src.close()
        gc.collect()

# ==========================================
# 3. MAIN PIPELINE EXECUTION
# ==========================================
def main():
    print(f"{'='*60}\n--- Stage 1: Converting NetCDF to GeoTIFF ---\n{'='*60}")
    nc_files = glob.glob(os.path.join(DIR_INPUT, '*.nc'))
    
    if not nc_files:
        print("No NetCDF files found in input directory.")
        return

    # Run conversion in parallel
    Parallel(n_jobs=N_CPUS, backend="loky")(
        delayed(convert_single_nc_to_tiff)(nc) for nc in nc_files
    )

    print(f"\n{'='*60}\n--- Stage 2: Merging GeoTIFF Tiles ---\n{'='*60}")
    tif_files = glob.glob(os.path.join(DIR_TEMP_TIFF, '*.tif'))
    
    # Identify unique Variable, Year, DOY combinations
    tasks = set()
    for f in tif_files:
        basename = os.path.basename(f)
        match = re.search(r'(gpp|nee)_h\d{2}v\d{2}_(\d{4})_(\d{3})\.tif', basename)
        if match:
            tasks.add(match.groups())
            
    tasks = sorted(list(tasks))
    print(f"Detected {len(tasks)} unique mosaic tasks.")
    
    # Run merging in parallel
    results = Parallel(n_jobs=N_CPUS, backend="loky")(
        delayed(merge_tiff_tiles)(var_name, year, doy) for var_name, year, doy in tasks
    )

    print("\n--- PROCESSING SUMMARY ---")
    for res in results:
        print(res)
        
    print(f"\nPipeline complete! Final mosaics are located in '{DIR_FINAL}'")

if __name__ == "__main__":
    main()
