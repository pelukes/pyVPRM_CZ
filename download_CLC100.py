import os
import requests

def download_cgls_zenodo(output_dir):
    # Vytvoření složky, pokud neexistuje
    os.makedirs(output_dir, exist_ok=True)
    
    # URL originálního souboru z CGLS archivu (Collection 3, rok 2019)
    url = "https://zenodo.org/records/3939050/files/PROBAV_LC100_global_v3.0.1_2019-nrt_Discrete-Classification-map_EPSG-4326.tif"
    output_file = os.path.join(output_dir, "cgls_lc100_2019_E000N60.tif")
    
    print(f"Stahuji originální CGLS dlaždici pro Evropu ze Zenodo repozitáře...")
    print(f"URL: {url}")
    
    # Stahování s iterací pro velký soubor (cca 50 MB)
    response = requests.get(url, stream=True)
    
    if response.status_code == 200:
        with open(output_file, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024*1024): # Zápis po 1 MB
                f.write(chunk)
        print(f"\nÚspěšně staženo do: {output_file}")
        print("Tento GeoTIFF nyní stačí ponechat ve složce. Skript pyVPRM si jej sám načte a prostorově ořízne.")
    else:
        print(f"Chyba při stahování: HTTP {response.status_code}")

if __name__ == "__main__":
    download_cgls_zenodo('./data/copernicus/')
