import earthaccess
import os

def download_modis_mcd43a4(year, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Interaktivní přihlášení (uloží si credentials do .netrc)
    earthaccess.login(persist=True)
    
    # Vyhledání dat MCD43A4 (Nadir BRDF-Adjusted Reflectance) pro ČR
    # Bounding box: (min_lon, min_lat, max_lon, max_lat)
    results = earthaccess.search_data(
        short_name="MCD43A4",
        version="061",
        cloud_hosted=True,
        bounding_box=(12.0, 48.5, 18.9, 51.1),
        temporal=(f"{year}-01-01", f"{year}-12-31")
    )
    
    print(f"Nalezeno {len(results)} MODIS granulí. Zahajuji stahování...")
    
    # Paralelní stahování přímo do složky
    earthaccess.download(results, local_path=output_dir)

download_modis_mcd43a4(2024, './data/modis/')
