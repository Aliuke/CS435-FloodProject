import rasterio
import geopandas as gpd
import numpy as np
from pathlib import Path
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.io import MemoryFile
import csv

files = sorted(Path("data/raw/dem").glob("n*.tif"))
sources = [rasterio.open(path) for path in files]

mosaic, transform = merge(sources)

print("Mosaic shape:", mosaic.shape)

profile = sources[0].profile.copy()

profile.update(
    height=mosaic.shape[1],
    width=mosaic.shape[2],
    transform=transform,
    compress="lzw"
)

with MemoryFile() as memfile:
    with memfile.open(**profile) as dst:
        dst.write(mosaic)
        counties = gpd.read_file("data/processed/houston_counties.gpkg").to_crs(dst.crs)

        results = []
        
        for _, county in counties.iterrows():
            data, _ = mask(
                dst,
                [county.geometry],
                crop=True,
                filled=False
            )

            #print(county["county_name"], data.count(), data.mean())
            pixels = data.compressed()

            results.append({
                "county_fips": county["county_fips"],
                "elevation_mean_m": float(pixels.mean()),
                "elevation_std_m": float(pixels.std()),
                "elevation_min_m": float(pixels.min()),
                "elevation_max_m": float(pixels.max())
            })

for src in sources:
    src.close()

#print(results[0])
#print(f"Total records: {len(results)}")

with open("data/processed/dem_elevation.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)