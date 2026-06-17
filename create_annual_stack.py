import os
import glob
import re
import numpy as np
import rasterio
import calendar
from joblib import Parallel, delayed

# ==========================================
# 1. CONFIGURATION
# ==========================================
DIR_INPUT = './output_mosaics_downscaled/'      # Kde leží vaše 24-pásmové denní GeoTIFFy
DIR_OUTPUT = './output_annual_downscaled/'      # Kam se uloží finální 365-pásmové roční GeoTIFFy
os.makedirs(DIR_OUTPUT, exist_ok=True)

N_CPUS = 4  # Pro zápis na disk nepotřebujeme tolik jader, I/O by se mohlo zahltit

# Scientific conversion factor for VPRM hourly fluxes:
# Conversion from umol CO2 m-2 s-1 (hourly rate) to g C m-2 hour-1
# (1e-6 * 12.011 * 3600 = 0.0432396)
CONVERSION_FACTOR = 0.0432396

# ==========================================
# 2. WORKER FUNCTION
# ==========================================
def process_annual_stack(var_name, year):
    """
    Načte 24-hodinové dlaždice pro daný rok, provede denní sumu (GPP/NEE)
    a uloží je jako jednotlivé vrstvy do jednoho obřího ročního GeoTIFFu.
    """
    days_in_year = 366 if calendar.isleap(year) else 365
    out_name = f"{var_name}_cz_annual_sum_{year}.tif"
    out_path = os.path.join(DIR_OUTPUT, out_name)

    if os.path.exists(out_path):
        return f"[{year} | {var_name.upper()}] Output already exists. Skipping."

    # Najdeme alespoň jeden soubor, abychom z něj zkopírovali prostorová metadata (rozměry, CRS)
    pattern = os.path.join(DIR_INPUT, f"{var_name}_cz_mosaic_{year}_*.tif")
    available_files = glob.glob(pattern)
    
    if not available_files:
        return f"[{year} | {var_name.upper()}] No source files found."

    # Zkopírování hlavičky (profilu) z prvního dostupného dne
    with rasterio.open(available_files[0]) as src:
        profile = src.profile.copy()

    # --- OPRAVA CHYBY S BLOKY ---
    # Bezpečně odstraníme staré rozměry bloků, které se zdědily z předchozího exportu
    profile.pop('blockxsize', None)
    profile.pop('blockysize', None)
    profile.pop('tiled', None)

    # Úprava profilu pro roční datovou sadu
    profile.update(
        count=days_in_year,         # 365 nebo 366 vrstev (bandů)
        dtype=rasterio.float32,     # Zajištění plovoucí čárky pro sumy
        compress='lzw',             # Bezztrátová komprese
        tiled=True,                 # Zapnutí vnitřního dlaždicování
        blockxsize=256,             # Standardní velikost bloku (násobek 16)
        blockysize=256,             # Standardní velikost bloku (násobek 16)
        nodata=np.nan               # Standardizované chybějící hodnoty
    )

    try:
        # Vytvoření prázdného souboru, do kterého budeme postupně zapisovat
        with rasterio.open(out_path, 'w', **profile) as dest:
            
            for doy in range(1, days_in_year + 1):
                day_file = os.path.join(DIR_INPUT, f"{var_name}_cz_mosaic_{year}_{doy:03d}.tif")

                if os.path.exists(day_file):
                    with rasterio.open(day_file) as src:
                        # Načteme celých 24 hodin (tvar: 24, height, width)
                        data = src.read()
                        
                        # Sečteme všech 24 hodin do jedné denní vrstvy (osa 0)
                        # a aplikujeme konverzní faktor na g C m-2 day-1
                        daily_sum = np.sum(data, axis=0, dtype=np.float32) * CONVERSION_FACTOR
                else:
                    # Pokud pro daný den soubor vůbec neexistuje, vyplníme celou vrstvu pomocí NaN
                    daily_sum = np.full((profile['height'], profile['width']), np.nan, dtype=np.float32)

                # Zápis denní sumy do odpovídajícího "bandu" (rasterio indexuje od 1)
                dest.write(daily_sum, doy)

        return f"[{year} | {var_name.upper()}] Successfully packed {days_in_year} days -> {out_name}"
        
    except Exception as e:
        # V případě chyby smažeme poškozený soubor
        if os.path.exists(out_path):
            os.remove(out_path)
        return f"[{year} | {var_name.upper()}] Error: {e}"


# ==========================================
# 3. MAIN PIPELINE EXECUTION
# ==========================================
def main():
    print(f"{'='*60}\n--- Starting Annual Summation & Stacking ---\n{'='*60}")
    
    tif_files = glob.glob(os.path.join(DIR_INPUT, '*_cz_mosaic_*.tif'))
    if not tif_files:
        print(f"No mosaic files found in {DIR_INPUT}")
        return

    # Detekce všech dostupných kombinací (Proměnná, Rok) z názvů souborů
    tasks = set()
    for f in tif_files:
        basename = os.path.basename(f)
        match = re.search(r'(gpp|nee)_cz_mosaic_(\d{4})_\d{3}\.tif', basename)
        if match:
            var_name, year = match.groups()
            tasks.add((var_name, int(year)))
            
    tasks = sorted(list(tasks))
    print(f"Detected {len(tasks)} annual stacks to generate.")
    print("Processing...\n")

    # Paralelní spuštění (každý rok/proměnná se zpracovává na jednom vlákně)
    results = Parallel(n_jobs=N_CPUS, backend="loky")(
        delayed(process_annual_stack)(var_name, year) for var_name, year in tasks
    )

    print("\n--- PROCESSING SUMMARY ---")
    for res in results:
        print(res)
        
    print(f"\nAll done! Annual 365-band rasters are located in '{DIR_OUTPUT}'")

if __name__ == "__main__":
    main()
