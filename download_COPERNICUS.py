import os
import openeo

def download_cgls_openeo(output_dir, year="2019"):
    """
    Retrieves CGLS LC100 via openEO from the Copernicus Data Space Ecosystem.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'cgls_lc100_{year}_cz.tif')

    print("1. Connecting to Copernicus Data Space Ecosystem openEO backend...")
    # Initialize connection to the official European openEO endpoint
    connection = openeo.connect("https://openeo.vito.be")

    print("2. Authenticating...")
    # This will prompt a device code login via your web browser for CDSE
    connection.authenticate_oidc()

    # Define the bounding box for the Czech Republic (WGS84)
    bbox_cz = {
        "west": 12.0,
        "south": 48.5,
        "east": 18.9,
        "north": 51.1
    }

    print("3. Building the datacube process graph...")
    # Note: Collection IDs can be verified using connection.list_collections()
    # "CGLS_LC100_V3_GLOBAL" is the standard nomenclature for this product.
    datacube = connection.load_collection(
        "CGLS_LC100_V3_GLOBAL",
        spatial_extent=bbox_cz,
        temporal_extent=[f"{year}-01-01", f"{year}-12-31"],
        bands=["discrete_classification"]
    )

    # Optional: If you need to align the CRS precisely before downloading
    # datacube = datacube.resample_spatial(resolution=100, projection=3035)

    print(f"4. Executing processing job and streaming GeoTIFF to {output_file}...")
    # Execute the graph server-side and download the resulting array
    datacube.download(output_file, format="GTiff")
    
    print("Download complete. File is ready for pyVPRM ingestion.")

if __name__ == "__main__":
    download_cgls_openeo('./data/copernicus/', year="2019")
