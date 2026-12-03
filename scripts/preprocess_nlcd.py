import rasterio
import geopandas as gpd
import numpy as np
from rasterio.mask import mask
import csv

counties = gpd.read_file("data/processed/houston_counties.gpkg")

BASE_URL = (
    "https://s3.us-west-2.amazonaws.com/"
    "us-west-2.opendata.source.coop/"
    "kylebarron/usgs-landcover/annual-nlcd/c1/v1/cu/mosaic/"
)

LAND_CLASSES = {
    "developed": [21, 22, 23, 24],
    "forest": [41, 42, 43],
    "wetland": [90, 95],
    "agriculture": [81, 82],
    "water": [11]
}


def process_landcover(year):
    results = []

    url = BASE_URL + f"Annual_NLCD_LndCov_{year}_CU_C1V1.tif"

    with rasterio.open(url) as src:
        projected_counties = counties.to_crs(src.crs)

        for _, county in projected_counties.iterrows():
            data, _ = mask(
                src,
                [county.geometry],
                crop=True,
                filled=False
            )

            pixels = data.compressed()

            record = {
                "county_fips": county["county_fips"],
                "year": year
            }

            for name, classes in LAND_CLASSES.items():
                record[f"{name}_pct"] = (
                    float(np.isin(pixels, classes).mean() * 100)
                    if pixels.size else None
                )

            results.append(record)

    return results


results = process_landcover(1999)

#print(results[0])
#print(f"Total records: {len(results)}")

def process_impervious(year):
    results = {}

    url = BASE_URL + f"Annual_NLCD_FctImp_{year}_CU_C1V1.tif"

    with rasterio.open(url) as src:
        projected_counties = counties.to_crs(src.crs)

        for _, county in projected_counties.iterrows():
            data, _ = mask(
                src,
                [county.geometry],
                crop=True,
                filled=False
            )

            pixels = data.compressed()
            pixels = pixels[(pixels >= 0) & (pixels <= 100)]

            results[county["county_fips"]] = (
                float(pixels.mean()) if pixels.size else None
            )

    return results

#print(process_impervious(1999))

def process_year(year):
    records = process_landcover(year)
    impervious = process_impervious(year)

    for record in records:
        record["impervious_pct"] = impervious[record["county_fips"]]

    return records


#print(process_year(1999)[0])

with open("data/processed/nlcd_landcover.csv", "w", newline="") as f:
    writer = None

    for year in range(1999, 2024):
        records = process_year(year)

        if writer is None:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()

        writer.writerows(records)
        f.flush()

        print(f"Processed {year}", flush=True)