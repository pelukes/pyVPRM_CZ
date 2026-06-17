#!/usr/bin/env python3
import os
import time
import pickle
import numpy as np
import xarray as xr
import geopandas as gpd
from shapely.geometry import box
import pystac_client
import planetary_computer
import stackstac
from dask.distributed import Client, LocalCluster
import dask

# pyVPRM imports
import pyVPRM
from pyVPRM.sat_managers.base_manager import satellite_data_manager
from pyVPRM.sat_managers.copernicus import copernicus_land_cover_map
from pyVPRM.VPRM import vprm_preprocessor 
from pyVPRM.meteorologies import era5_monthly_xr
from pyVPRM.vprm_models import vprm_base_model

# ==========================================
# 1. CONFIGURATION
# ==========================================
YEAR = 2022
RESOLUTION = 20  # 20m je ideální kompromis. 10m vyžaduje 4x více RAM.
CHUNK_SIZE = 2048 # Velikost dlaždice pro Dask (2048x2048 pixelů)

DIR_ERA5 = './data/era5_downscaled/'  
DIR_COPERNICUS = './data/copernicus/'
FILE_VPRM_PARAMS = './data/params/modis.pickle' 
DIR_OUTPUT = './output_s2_vprm/'
os.makedirs(DIR_OUTPUT, exist_ok=True)

# Testovací AOI (Okolí Brna pro test, celá ČR by pro první běh trvala dny)
# Pro celou ČR změňte na: 12.0, 48.5, 18.9, 51.1
BBOX = [16.4, 49.1, 16.8, 49.3] 

# ==========================================
# 2. DASK CLUSTER SETUP
# ==========================================
# Striktní omezení RAM pro workery, aby nedošlo k OOM (Out of Memory)
cluster = LocalCluster(n_workers=6, threads_per_worker=2, memory_limit='8GB')
client = Client(cluster)
print(f"Dask Dashboard: {client.dashboard_link}")

# ==========================================
# 3. LAZY S2 DATA MANAGER
# ==========================================
class LazySentinel2Manager(satellite_data_manager):
    """
    Vlastní třída, která pyVPRM podvrhne plně připravený Dask Xarray Dataset,
    čímž přeskočíme rizikové kroky načítání a vyhlazování v pyVPRM.
    """
    def __init__(self, lazy_ds):
        super().__init__()
        self.sat_img = lazy_ds

def create_lazy_s2_cube(bbox, year):
    print("Searching Microsoft Planetary Computer STAC...")
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace
    )

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{year}-01-01/{year}-12-31",
        query={"eo:cloud_cover": {"lt": 50}} # Filtrujeme scény nad 50% oblačnosti
    )
    items = search.item_collection()
    print(f"Found {len(items)} S2 scenes.")

    # Vytvoření Dask-backed xarray (nestahuje data!)
    cube = stackstac.stack(
        items,
        assets=["B02", "B04", "B08", "B11", "SCL"],
        bounds=bbox,
        epsg=32633,  # WGS 84 / UTM zone 33N
        resolution=RESOLUTION,
        chunksize=(1, 1, CHUNK_SIZE, CHUNK_SIZE)
    )

    # Převod na xarray Dataset
    ds = cube.to_dataset(dim="band")

    # Aplikace SCL Masky (4=Veg, 5=Soil, 6=Water, 7=Unclassified)
    valid_mask = ds['SCL'].isin([4, 5, 6, 7])
    
    for b in ["B02", "B04", "B08", "B11"]:
        ds[b] = ds[b].where(valid_mask) / 10000.0

    # Výpočet indexů
    ds['evi'] = 2.5 * (ds['B08'] - ds['B04']) / (ds['B08'] + 6.0 * ds['B04'] - 7.5 * ds['B02'] + 1.0)
    ds['lswi'] = (ds['B08'] - ds['B11']) / (ds['B08'] + ds['B11'])

    # Odstraníme zbytečné pásy pro úsporu RAM
    ds = ds.drop_vars(["B02", "B04", "B08", "B11", "SCL"])

    # --- DASK-NATIVE ČASOVÉ VYHLAZENÍ ---
    # Sloučení přeletů ze stejného dne (Sentinel překryvy)
    ds = ds.groupby('time.dayofyear').mean(dim='time', skipna=True)
    ds = ds.rename({'dayofyear': 'time'})
    
    # Re-index na celých 365 dní a lineární interpolace přes mraky (Dask kompatibilní)
    full_year_days = np.arange(1, 366)
    ds = ds.reindex(time=full_year_days)
    
    print("Applying Dask-native time interpolation...")
    # Chunking v čase pro interpolaci musí být souvislý
    ds = ds.chunk({'time': -1, 'y': 256, 'x': 256}) 
    ds['evi'] = ds['evi'].interpolate_na(dim='time', method='linear', limit=30)
    ds['lswi'] = ds['lswi'].interpolate_na(dim='time', method='linear', limit=30)
    
    # Zjemnění křivky (ekvivalent jednoduchého LOWESS)
    ds['evi'] = ds['evi'].rolling(time=15, center=True, min_periods=1).mean()
    ds['lswi'] = ds['lswi'].rolling(time=15, center=True, min_periods=1).mean()

    # Ořez anomálií
    ds['evi'] = ds['evi'].clip(0, 1)
    ds['lswi'] = ds['lswi'].clip(-1, 1)

    return ds

# ==========================================
# 4. MAIN PIPELINE
# ==========================================
def main():
    print(f"\n{'='*50}\n--- HIGH-RES SENTINEL-2 VPRM PIPELINE ---\n{'='*50}")

    # 1. Připrav líný satelitní datakubus
    lazy_ds = create_lazy_s2_cube(BBOX, YEAR)
    s2_handler = LazySentinel2Manager(lazy_ds)

    # 2. Inicializace VPRM 
    vprm_config = os.path.join(pyVPRM.__path__[0], 'vprm_configs/copernicus_land_cover.yaml')
    vprm_inst = vprm_preprocessor(vprm_config_path=vprm_config, n_cpus=1) # Záměrně 1, paralelizaci řeší Dask!
    vprm_inst.sat_imgs = s2_handler
    vprm_inst.time_key = 'time'
    
    # Rychlá kalkulace minim/maxim (Dask to spočítá distribuovaně)
    print("Triggering min/max EVI/LSWI computation...")
    vprm_inst.calc_min_max_evi_lswi()

    # 3. Land Cover
    print("Loading Copernicus Land Cover...")
    lcm = None
    for c_file in glob.glob(os.path.join(DIR_COPERNICUS, '*.tif')):
        thandler = copernicus_land_cover_map(c_file)
        thandler.load() 
        try:
            thandler.sat_img = thandler.sat_img.rio.clip_box(*BBOX, crs="EPSG:4326")
            if lcm is None: lcm = thandler
            else: lcm.add_tile(thandler, reproject=False)
        except Exception:
            pass

    print("Regridding land cover fractions to S2 pixels...")
    regridder_path = os.path.join(DIR_OUTPUT, f'regridder_s2_{YEAR}.nc')
    # mpi=False je kritické, nesmíme míchat lokální MPI s běžícím Dask clusterem
    vprm_inst.add_land_cover_map(lcm, regridder_save_path=regridder_path, mpi=False)

    # 4. Meteorologie a parametry
    print("Loading downscaled ERA5 meteorology...")
    era5_inst = era5_monthly_xr.met_data_handler(YEAR, 1, 1, 0, DIR_ERA5, keys=['t2m', 'ssrd'])

    with open(FILE_VPRM_PARAMS, 'rb') as ifile:
        res_dict = pickle.load(ifile)

    vprm_model = vprm_base_model.vprm_base_model(vprm_pre=vprm_inst, met=era5_inst, fit_params_dict=res_dict)

    met_weights_path = os.path.join(DIR_OUTPUT, f'met_regridder_weights_s2_{YEAR}.nc')
    dummy_time = datetime(YEAR, 7, 1)
    _ = vprm_model.make_vprm_predictions(dummy_time, met_regridder_weights=met_weights_path)

    # ==========================================
    # 5. DISTRIBUOVANÝ VÝPOČET TOKŮ
    # ==========================================
    print("\nExecuting VPRM fluxes (Writing to disk block-by-block)...")
    
    # Namísto paralelního loopování přes DNY, loopujeme dny sekvenčně, 
    # ale uvnitř každého dne Dask zpracovává pixely paralelně (díky chunkům).
    for doy in range(150, 155):  # Zkušebně jen 5 dní v červnu
        t = datetime(YEAR, 1, 1) + timedelta(days=doy - 1, hours=12) # Poledne
        
        print(f"  Calculating {t}...")
        pred = vprm_model.make_vprm_predictions(t, met_regridder_weights=met_weights_path)
        
        if pred is not None:
            # V tuto chvíli je GPP stále líný Dask array.
            # Příkaz to_netcdf spustí distribuovaný výpočet!
            gpp_out = os.path.join(DIR_OUTPUT, f'gpp_s2_{YEAR}_{doy:03d}_12h.nc')
            
            # Bezpečný zápis na disk
            pred['gpp'].to_dataset(name='gpp').to_netcdf(gpp_out, compute=True)

    print("Pipeline finished successfully.")
    client.close()
    cluster.close()

if __name__ == "__main__":
    main()
