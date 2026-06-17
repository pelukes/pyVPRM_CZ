import os
import pandas as pd
import xarray as xr
import rioxarray
from shapely.geometry import box

def download_chelsa_daily_v2(year, output_dir, variable='tas'):
    """
    Streams and crops CHELSA daily data directly from the active UNIL cloud server.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # rioxarray bounding box format: (West, South, East, North)
    # Matching your ERA5 CZ bbox: [51.1, 12.0, 48.5, 18.9] -> (12.0, 48.5, 18.9, 51.1)
    minx, miny, maxx, maxy = 12.0, 48.5, 18.9, 51.1
    
    # Generate daily dates for the year
    dates = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-31', freq='D')
    
    # The new active server endpoint you discovered
    base_url = "https://os.unil.cloud.switch.ch/chelsa02/chelsa/global/daily"
    
    print(f"\n{'='*50}")
    print(f"--- Streaming CHELSA {variable.upper()} for {year} ---")
    print(f"{'='*50}")

    for date in dates:
        day = f"{date.day:02d}"
        month = f"{date.month:02d}"
        
        # New structure requires the year in the path: /variable/year/filename
        file_name = f"CHELSA_{variable}_{day}_{month}_{year}_V.2.1.tif"
        url = f"{base_url}/{variable}/{year}/{file_name}"
        
        # Tell GDAL to stream only the requested pixels
        vsi_url = f"/vsicurl/{url}"
        
        out_file = os.path.join(output_dir, f"chelsa_{variable}_cz_{year}{month}{day}.nc")
        
        if os.path.exists(out_file):
            print(f"Skipping {date.date()} - already exists.", end="\r")
            continue
            
        print(f"Streaming and cropping {variable} for {date.date()}...", end="\r")
        try:
            # 1. Open the remote GeoTIFF lazily
            ds = rioxarray.open_rasterio(vsi_url, masked=True)
            
            # 2. Crop exactly to the Czech Republic bounding box
            cropped_ds = ds.rio.clip_box(minx, miny, maxx, maxy)
            
            # 3. Rename the default 'band_data' to the actual variable name
            cropped_ds.name = variable
            
            # 4. Save to NetCDF
            cropped_ds.to_netcdf(out_file)
            ds.close()
            
        except Exception as e:
            # Clears the line before printing the error
            print(f"\nFailed to fetch {date.date()}. Error: {e}")

if __name__ == "__main__":
    download_dir = './data/chelsa/'
    
    # Download Mean Temperature
    download_chelsa_daily_v2(2024, download_dir, variable='tas')
    
    # Download Solar Radiation
    download_chelsa_daily_v2(2024, download_dir, variable='rsds')
    
    print("\n\nCHELSA daily spatial basemaps successfully downloaded!")
