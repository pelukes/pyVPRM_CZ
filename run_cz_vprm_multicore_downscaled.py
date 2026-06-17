#!/usr/bin/env python3
import os
import glob
import time
import calendar
import pickle
import numpy as np
import xarray as xr
import pandas as pd
import geopandas as gpd
import gc
import shutil
from shapely.geometry import box
from datetime import datetime, timedelta
from joblib import Parallel, delayed

# pyVPRM imports
import pyVPRM
from pyVPRM.sat_managers.modis import modis
from pyVPRM.sat_managers.copernicus import copernicus_land_cover_map
from pyVPRM.VPRM import vprm_preprocessor 
from pyVPRM.meteorologies import era5_monthly_xr
from pyVPRM.vprm_models import vprm_base_model

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
YEAR = 2024
N_CPUS = 30
N_CPUS_MATH = 6              # BEZPEČNÝ LIMIT pro xESMF regridding! (Zkuste 4 až 8) 

# PRODUCTION: Running all tiles for the Czech Republic
MODIS_TILES = [(18, 3), (18, 4), (19, 3), (19, 4)]

DIR_MODIS = './data/modis/'
DIR_COPERNICUS = './data/copernicus/'
DIR_ERA5 = './data/era5_downscaled/'  
FILE_VPRM_PARAMS = './data/params/modis.pickle' 
DIR_OUTPUT = './output_downscaled/'

if not os.path.exists(DIR_OUTPUT):
    os.makedirs(DIR_OUTPUT)

# ==========================================
# 2. HELPER CLASSES & FUNCTIONS
# ==========================================
class PatchedModis(modis):
    """
    A globally picklable subclass of the pyVPRM MODIS handler.
    Safely encapsulates custom band mapping, timestamping, and masking.
    """
    def __init__(self, sat_image_path, custom_timestamp):
        super().__init__(sat_image_path=sat_image_path)
        self.custom_timestamp = custom_timestamp
        
        self.use_keys = [
            'Nadir_Reflectance_Band1',
            'Nadir_Reflectance_Band2',
            'Nadir_Reflectance_Band3',
            'Nadir_Reflectance_Band6'
        ]

    def adjust_obs_timestamps(self):
        dims = self.sat_img['Nadir_Reflectance_Band1'].dims
        shape = self.sat_img['Nadir_Reflectance_Band1'].shape
        time_array = np.full(shape, self.custom_timestamp)
        self.sat_img['sur_refl_day_of_year'] = (dims, time_array)

    # --- Zneškodnění všech vestavěných maskovacích funkcí pyVPRM ---
    def mask_snow(self, bands_to_mask=None): pass
    def mask_water(self, bands_to_mask=None): pass
    def mask_bad_pixels(self, bands_to_mask=None): pass
    def mask_clouds(self, bands_to_mask=None): pass

    # =========================================================
    # THE ULTIMATE BYPASS
    # Tyto metody pyVPRM skutečně volá na pozadí!
    # =========================================================
    def add_evi(self, nir, red, blue):
        r = self.sat_img[red]
        n = self.sat_img[nir]
        b = self.sat_img[blue]
        # Spočítáme EVI z našich dokonalých 0.0-1.0 dat a uložíme ho rovnou do xarray
        self.sat_img['evi'] = 2.5 * (n - r) / (n + 6.0 * r - 7.5 * b + 1.0)

    def add_lswi(self, nir, swir):
        n = self.sat_img[nir]
        s = self.sat_img[swir]
        # Spočítáme LSWI a uložíme ho
        self.sat_img['lswi'] = (n - s) / (n + s)
        
    def drop_bands(self):
        # pyVPRM volá tuto funkci, aby ušetřil paměť. 
        # Necháme si jen to, co opravdu potřebujeme.
        keep_vars = ['evi', 'lswi', 'sur_refl_day_of_year']
        drop_vars = [v for v in self.sat_img.data_vars if v not in keep_vars]
        self.sat_img = self.sat_img.drop_vars(drop_vars)

def get_hourly_time_range(year, day_of_year):
    start_time = datetime(year, 1, 1) + timedelta(days=int(day_of_year) - 1)
    end_time = start_time + timedelta(hours=1)
    hourly_range = []
    while start_time.timetuple().tm_yday == day_of_year:
        hourly_range.append(start_time)
        start_time = end_time
        end_time = start_time + timedelta(hours=1)
    return hourly_range

# ==========================================
# 3. MAIN PROCESSING PIPELINE
# ==========================================
def process_tile(h, v):
    print(f"\n{'='*50}")
    print(f"--- Starting processing for MODIS tile h{h:02d}v{v:02d} for year {YEAR} ---")
    print(f"{'='*50}")
    
    # Initialize VPRM Preprocessor with the STANDARD built-in Copernicus config
    vprm_config = os.path.join(pyVPRM.__path__[0], 'vprm_configs/copernicus_land_cover.yaml')
    vprm_inst = vprm_preprocessor(vprm_config_path=vprm_config, n_cpus=N_CPUS)

    # Load MODIS optical data
    modis_files = sorted(glob.glob(os.path.join(DIR_MODIS, f'*A{YEAR}*h{h:02d}v{v:02d}*.hdf')))
    if not modis_files:
        raise FileNotFoundError(f"No MODIS data found for tile h{h:02d}v{v:02d} in {DIR_MODIS}")

    print(f"\nLoading and cropping {len(modis_files)} MODIS files using {N_CPUS} parallel workers...")

    def parallel_load_and_crop(f):
        if f.endswith('.xml'): return None
            
        try:
            # 1. Parse date
            doy_str = os.path.basename(f).split('.')[1][1:] 
            timestamp_dt = datetime.strptime(doy_str, '%Y%j')

            # 2. Instantiate and load
            handler = PatchedModis(sat_image_path=f, custom_timestamp=timestamp_dt)
            handler.load()
            
            # --- THE ULTIMATE DIAGNOSTIC PRINT (Commented out for production) ---
            # b1_raw = handler.sat_img['Nadir_Reflectance_Band1'].values.flatten()
            # valid_b1 = b1_raw[~np.isnan(b1_raw)]
            # if len(valid_b1) > 0:
            #     print(f"FILE: {os.path.basename(f)} | RAW MEAN: {np.mean(valid_b1):.2f} | RAW MAX: {np.max(valid_b1):.2f}")
            
            # --- THE FINAL SCALING FIX ---
            for var in handler.sat_img.data_vars:
                if 'Reflectance' in var:
                    v_max = float(handler.sat_img[var].max(skipna=True).compute())
                    if v_max > 1.0:
                        handler.sat_img[var] = handler.sat_img[var] / 10000.0
            
            # 3. Dynamic Crop (Full Czech Republic)
            import geopandas as gpd
            from shapely.geometry import box
            cz_geom = box(12.0, 48.5, 18.9, 51.1) 
            cz_gdf = gpd.GeoDataFrame({"geometry": [cz_geom]}, crs="EPSG:4326")
            
            cz_gdf_modis = cz_gdf.to_crs(handler.sat_img.rio.crs)
            minx, miny, maxx, maxy = cz_gdf_modis.total_bounds
            handler.sat_img = handler.sat_img.rio.clip_box(minx, miny, maxx, maxy)
            
            # 4. Force into RAM
            handler.sat_img.load()
            handler.sat_image_path = None
            
            for var in handler.sat_img.data_vars:
                handler.sat_img[var].attrs['scale_factor'] = 1.0
                handler.sat_img[var].attrs['add_offset'] = 0.0
                
            return handler
            
        except Exception as e:
            # Safely skip tiles that don't overlap the bounding box for this specific day
            if "No data found in bounds" not in str(e):
                print(f"  [Error] {os.path.basename(f)}: {e}")
            return None

    # Execute the parallel ingestion
    pre_cropped_handlers = Parallel(n_jobs=N_CPUS, backend="loky")(
        delayed(parallel_load_and_crop)(f) for f in modis_files
    )

    print("Adding cropped satellite data to the pyVPRM engine...")
    for handler in pre_cropped_handlers:
        if handler is not None:
            vprm_inst.add_sat_img(
                handler, 
                b_red='Nadir_Reflectance_Band1',
                b_nir='Nadir_Reflectance_Band2',
                b_blue='Nadir_Reflectance_Band3', 
                b_swir='Nadir_Reflectance_Band6',
                which_evi='evi', 
                drop_bands=True,
                timestamp_key='sur_refl_day_of_year',
                mask_bad_pixels=False,
                mask_clouds=False        
            )

    print("\nSorting time-series and executing LOWESS smoothing...")
    vprm_inst.sort_and_merge_by_timestamp()
    vprm_inst.lowess(keys=['evi', 'lswi'], times='daily', frac=0.2, it=3)
    
    vprm_inst.clip_values('evi', 0, 1)
    vprm_inst.clip_values('lswi', -1, 1)
    vprm_inst.calc_min_max_evi_lswi()

    print("Exporting smoothed EVI/LSWI biological baseline to QGIS...")
    debug_sat_path = os.path.join(DIR_OUTPUT, f'debug_smoothed_sat_h{h:02d}v{v:02d}.nc')
    sat_debug_ds = vprm_inst.sat_imgs.sat_img.copy()
    if os.path.exists(debug_sat_path): 
        os.remove(debug_sat_path)
    sat_debug_ds.to_netcdf(debug_sat_path)
    sat_debug_ds.close()

    print("Aligning and cropping Copernicus Land Cover...")
    lcm = None
    copernicus_files = glob.glob(os.path.join(DIR_COPERNICUS, '*.tif'))
    modis_bounds = vprm_inst.sat_imgs.sat_img.rio.bounds()
    modis_crs = vprm_inst.sat_imgs.sat_img.rio.crs

    for c_file in copernicus_files:
        thandler = copernicus_land_cover_map(c_file)
        thandler.load() 
        try:
            thandler.sat_img = thandler.sat_img.rio.clip_box(*modis_bounds, crs=modis_crs)
        except Exception:
            continue
            
        if lcm is None:
            lcm = thandler
        else:
            lcm.add_tile(thandler, reproject=False)

    if lcm is not None:
        geom = box(*modis_bounds)
        df = gpd.GeoDataFrame({"id": 1, "geometry": [geom]}, crs=modis_crs)
        lcm.crop_to_polygon(df)
    else:
        raise ValueError("No Land Cover data overlaps with the MODIS test slice.")
        
    geom = box(*vprm_inst.sat_imgs.sat_img.rio.bounds())
    df = gpd.GeoDataFrame({"id": 1, "geometry": [geom]})
    df = df.set_crs(vprm_inst.sat_imgs.sat_img.rio.crs)
    df = df.scale(1.3, 1.3)
    lcm.crop_to_polygon(df)

    print("Regridding land cover fractions to MODIS pixels...")
    regridder_path = os.path.join(DIR_OUTPUT, f'regridder_h{h:02d}v{v:02d}.nc')
    vprm_inst.add_land_cover_map(lcm, regridder_save_path=regridder_path, mpi=False)

    print("Loading ERA5 meteorology...")
    era5_inst = era5_monthly_xr.met_data_handler(
        YEAR, 1, 1, 0, DIR_ERA5, keys=['t2m', 'ssrd']
    )

    print("Loading empirical VPRM parameters...")
    with open(FILE_VPRM_PARAMS, 'rb') as ifile:
        res_dict = pickle.load(ifile)

    for lc_class, p_dict in res_dict.items():
        if 'lambda' in p_dict and 'lamb' not in p_dict: p_dict['lamb'] = p_dict['lambda']
        elif 'Lambda' in p_dict and 'lamb' not in p_dict: p_dict['lamb'] = p_dict['Lambda']
        for par_key in ['PAR0', 'PAR_0', 'par_0', 'Par0']:
            if par_key in p_dict and 'par0' not in p_dict: p_dict['par0'] = p_dict[par_key]
        for alpha_key in ['Alpha', 'ALPHA']:
            if alpha_key in p_dict and 'alpha' not in p_dict: p_dict['alpha'] = p_dict[alpha_key]
        for beta_key in ['Beta', 'BETA']:
            if beta_key in p_dict and 'beta' not in p_dict: p_dict['beta'] = p_dict[beta_key]

    vprm_model = vprm_base_model.vprm_base_model(
        vprm_pre=vprm_inst, met=era5_inst, fit_params_dict=res_dict
    )
    
    print(f"Pre-generating ESMF regridder weights for tile h{h:02d}v{v:02d}...")
    met_weights_path = os.path.join(DIR_OUTPUT, f'met_regridder_weights_h{h:02d}v{v:02d}.nc')
    dummy_time = get_hourly_time_range(YEAR, 180)[0]
    _ = vprm_model.make_vprm_predictions(dummy_time, met_regridder_weights=met_weights_path)

    # ==========================================================
    # DEBUG SUMMARY
    # ==========================================================
    print("\n--- PYVPRM INPUT DEBUG SUMMARY ---")
    evi_min = float(vprm_inst.sat_imgs.sat_img['evi'].min(skipna=True).compute())
    evi_max = float(vprm_inst.sat_imgs.sat_img['evi'].max(skipna=True).compute())
    print(f"Smoothed EVI Range: {evi_min:.4f} to {evi_max:.4f}")
    
    debug_era5_path = os.path.join(DIR_ERA5, f'{YEAR}_7.nc')
    if os.path.exists(debug_era5_path):
        with xr.open_dataset(debug_era5_path) as debug_met:
            t2m_min = float(debug_met['t2m'].min().compute())
            t2m_max = float(debug_met['t2m'].max().compute())
            ssrd_max = float(debug_met['ssrd'].max().compute())
            
            print(f"Meteorology (July {YEAR}):")
            print(f"  T2M Range:  {t2m_min:.2f} K to {t2m_max:.2f} K")
            print(f"  SSRD Max:   {ssrd_max:.2f} J m**-2 (approx {ssrd_max/3600:.1f} W/m2)")
    else:
        print(f"  Warning: Debug file {debug_era5_path} not found.")
    print("----------------------------------\n")

    print(f"Calculating hourly GPP and NEE for entire year utilizing {N_CPUS} parallel workers...")

    # Získáme originální projekci z MODIS dat
    master_crs = vprm_inst.sat_imgs.sat_img.rio.crs

    def compute_daily_flux(day_idx):
        worker_weights = met_weights_path.replace('.nc', f'_worker_{day_idx}.nc')
        shutil.copy(met_weights_path, worker_weights)

        time_range = get_hourly_time_range(YEAR, day_idx)
        preds_gpp, preds_nee, ts = [], [], []
        
        for t in time_range:
            pred = vprm_model.make_vprm_predictions(t, met_regridder_weights=worker_weights)
            if pred is None: continue
            
            # --- ZMĚNA ZDE: NEPOUŽÍVAT .values! ---
            # Ponecháme celé xarray objekty tak, jak je pyVPRM vrátil, 
            # protože obsahují 2D mřížky 'lat' a 'lon'.
            preds_gpp.append(pred['gpp'])
            preds_nee.append(pred['nee'])
            ts.append(t)

        if os.path.exists(worker_weights):
            os.remove(worker_weights)

        if not ts: return

       # =======================================================
        # SAVE GPP
        # =======================================================
        gpp_xr = xr.concat(preds_gpp, 'time')
        gpp_xr.name = 'gpp' 
        gpp_xr = gpp_xr.assign_coords({'time': ts})
        
        # --- THE CF-CONVENTION LINK ---
        # Explicitly instruct GIS software to map the 'x' and 'y' grid 
        # using the 2D 'lon' and 'lat' arrays stored in the file.
        gpp_xr.attrs['coordinates'] = 'lon lat'
        
        if master_crs is not None:
            gpp_xr = gpp_xr.rio.write_crs(master_crs)
            gpp_xr = gpp_xr.rio.set_spatial_dims(x_dim="x", y_dim="y")
            
        gpp_out = os.path.join(DIR_OUTPUT, f'gpp_h{h:02d}v{v:02d}_{YEAR}_{day_idx:03d}.nc')
        if os.path.exists(gpp_out): os.remove(gpp_out)
        gpp_xr.to_netcdf(gpp_out)
        gpp_xr.close()

        # =======================================================
        # SAVE NEE
        # =======================================================
        nee_xr = xr.concat(preds_nee, 'time')
        nee_xr.name = 'nee' 
        nee_xr = nee_xr.assign_coords({'time': ts})
        
        # --- THE CF-CONVENTION LINK ---
        nee_xr.attrs['coordinates'] = 'lon lat'
        
        if master_crs is not None:
            nee_xr = nee_xr.rio.write_crs(master_crs)
            nee_xr = nee_xr.rio.set_spatial_dims(x_dim="x", y_dim="y")
            
        nee_out = os.path.join(DIR_OUTPUT, f'nee_h{h:02d}v{v:02d}_{YEAR}_{day_idx:03d}.nc')
        if os.path.exists(nee_out): os.remove(nee_out)
        nee_xr.to_netcdf(nee_out)
        nee_xr.close()
        
        if day_idx % 10 == 0:
            print(f"Processed day {day_idx:03d}/365")

    # PRODUCTION: Fire parallel engine for the full year
    # Zde musíme drasticky omezit počet jader, aby xESMF nevyčerpal RAM
    print(f"\n[RAM Protection] Spouštím těžkou matematiku pouze na {N_CPUS_MATH} vláknech...")
    Parallel(n_jobs=N_CPUS_MATH, backend="loky", max_nbytes=None)(
        delayed(compute_daily_flux)(day_idx) for day_idx in range(1, 366)
    )
            
    print(f"--- Tile h{h:02d}v{v:02d} complete. ---")

if __name__ == "__main__":
    for h, v in MODIS_TILES:
        print(f"\n{'='*50}")
        print(f"--- Starting processing for MODIS tile h{h}v{v} for year {YEAR} ---")
        print(f"{'='*50}")
        
        process_tile(h, v)
        gc.collect()
