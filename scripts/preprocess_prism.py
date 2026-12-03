import rasterio
from rasterio.mask import mask
import geopandas as gpd
from rasterio.io import MemoryFile
from zipfile import ZipFile
import csv
from datetime import date, timedelta

'''with rasterio.open("data/raw/prism/prism_ppt_us_25m_20000101.tif") as src:
    print(src.shape)
    print(src.crs)
    print(src.bounds)
    print(src.nodata)
    print(src.res)'''

counties = gpd.read_file("data/processed/houston_counties.gpkg")

#print(counties.crs)
#print(counties.geometry.is_valid.all())

def aggregate_raster(filepath):
    results = []

    with ZipFile(filepath) as archive:
        tif = next(name for name in archive.namelist()
                   if name.endswith(".tif"))

        with MemoryFile(archive.read(tif)) as memfile:
            with memfile.open() as src:
                for _, county in counties.iterrows():
                    out_image, _ = mask(
                        src,
                        [county["geometry"]],
                        crop=True,
                        filled=False
                    )

                    results.append({
                        "county_fips": county["county_fips"],
                        "mean": float(out_image.mean()) if out_image.count() else None
                    })

    return results

print(aggregate_raster("data/raw/prism/ppt_20000402.zip"))

#print(aggregate_raster("data/raw/prism/tmean_20000402.tif"))
def process_day(date):
    ppt = aggregate_raster(f"data/raw/prism/ppt_{date}.zip")
    tmean = aggregate_raster(f"data/raw/prism/tmean_{date}.zip")

    temperatures = {
        row["county_fips"]: row["mean"] for row in tmean
    }

    return [
        {
        "county_fips": row["county_fips"],
        "date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
        "precipitation_mm": row["mean"],
        "mean_temperature_c": temperatures[row["county_fips"]]
        }
        for row in ppt
    ]

current = date(2000, 1, 1)
end = date(2024, 12, 31)

with open("data/processed/prism_weather.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "county_fips",
        "date",
        "precipitation_mm",
        "mean_temperature_c"
    ])

    writer.writeheader()

    while current <= end:
        records = process_day(current.strftime("%Y%m%d"))
        writer.writerows(records)

        print(f"Processed {current}", flush=True)
        current += timedelta(days=1)