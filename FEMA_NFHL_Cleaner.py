"""Convert raw FEMA NFHL shapefiles/DBFs into Parquet for Spark.

    pip install geopandas pyarrow
    python FEMA_NFHL_Cleaner.py

Writes to data/FEMA_NFHL_CLEAN/:
  tables/<layer>.parquet   one cleaned table per raw layer (geometry stored as WKB)
  flood_grid.parquet       combined table, one row per grid cell in the county
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "FEMA_NFHL_RAW"
CLEAN = ROOT / "data" / "FEMA_NFHL_CLEAN"

CELL_SIZE_M = 100
GEO_CRS = "EPSG:4269"   # NAD83 lon/lat, as delivered by FEMA
UTM_CRS = "EPSG:26915"  # NAD83 / UTM zone 15N, metres

# FEMA's stand-ins for missing values
NULL_NUMBERS = [-9999, -8888]
NULL_STRINGS = ["", "NP"]
NULL_YEARS = ("8888", "9999")


def read_layer(path):
    """Read one .shp or .dbf and replace FEMA's placeholders with real nulls."""
    info = pyogrio.read_info(path, encoding="utf-8")
    df = pyogrio.read_dataframe(path, encoding="utf-8", datetime_as_string=True)

    for col, dtype in zip(info["fields"], info["dtypes"]):
        s = df[col]
        if dtype.startswith("datetime"):
            s = s.astype("object").where(~s.astype(str).str.startswith(NULL_YEARS))
            df[col] = pd.to_datetime(s.astype("string").str[:10].str.replace("/", "-")).dt.date
        elif dtype.startswith(("int", "float")):
            df[col] = s.mask(s.isin(NULL_NUMBERS))
        else:
            s = s.astype("string").str.strip()
            s = s.mask(s.isin(NULL_STRINGS) | s.str.endswith("_-8888"))
            if col == "WTR_NM":  # same stream appears in mixed case
                s = s.str.upper()
            values = set(s.dropna())
            if values and values <= {"T", "F", "U"}:  # true/false/unknown flag
                s = s.map({"T": True, "F": False}).astype("boolean")
            df[col] = s

    if isinstance(df, gpd.GeoDataFrame):
        df = df.to_crs(GEO_CRS)
        df.geometry = df.geometry.map(fix_geometry)
        utm = df.to_crs(UTM_CRS)
        kind = set(df.geom_type)
        if kind <= {"Polygon", "MultiPolygon"}:
            df["AREA_M2"] = utm.area
        elif kind <= {"LineString", "MultiLineString"}:
            df["LENGTH_M"] = utm.length
        else:
            df["LON"], df["LAT"] = df.geometry.x, df.geometry.y

    df = df.dropna(axis="columns", how="all")
    return df.rename(columns=str.lower)


def fix_geometry(geom):
    """Repair invalid polygons, keeping only the polygon parts."""
    if geom.is_valid:
        return geom
    parts = shapely.get_parts(shapely.make_valid(geom))
    return shapely.union_all([p for p in parts if "Polygon" in p.geom_type])


def build_grid(tables):
    """Label each grid cell centre with its flood zone and nearby features."""
    utm = {n: t.to_crs(UTM_CRS) for n, t in tables.items() if isinstance(t, gpd.GeoDataFrame)}

    zones = utm["s_fld_haz_ar"]
    minx, miny, maxx, maxy = zones.total_bounds
    half = CELL_SIZE_M / 2
    xs = np.arange(np.floor(minx / CELL_SIZE_M) * CELL_SIZE_M + half, maxx, CELL_SIZE_M)
    ys = np.arange(np.floor(miny / CELL_SIZE_M) * CELL_SIZE_M + half, maxy, CELL_SIZE_M)
    x, y = (a.ravel() for a in np.meshgrid(xs, ys))
    grid = gpd.GeoDataFrame({"x_m": x, "y_m": y}, geometry=gpd.points_from_xy(x, y), crs=UTM_CRS)

    # Polygon layers: which polygon contains the cell centre?
    grid = attach(grid, zones, ["fld_ar_id", "fld_zone", "zone_subty", "sfha_tf"], how="inner")
    grid = attach(grid, utm["s_pol_ar"], ["cid", "pol_name1"])
    grid = attach(grid, utm["s_firm_pan"], ["firm_pan"])

    # Line layers: how far is the nearest feature, and what is its elevation?
    grid["dist_water_m"], _ = nearest(grid, utm["s_wtr_ln"])
    grid["dist_levee_m"], _ = nearest(grid, utm["s_levee"])
    grid["dist_structure_m"], _ = nearest(grid, utm["s_gen_struct"])
    xs_known = utm["s_xs"].dropna(subset="wsel_reg")
    grid["dist_xs_m"], hit = nearest(grid, xs_known)
    grid["nearest_xs_wsel_ft"] = xs_known["wsel_reg"].to_numpy()[hit]
    bfe = utm["s_bfe"].dropna(subset="elev")
    grid["dist_bfe_m"], hit = nearest(grid, bfe)
    grid["nearest_bfe_ft"] = bfe["elev"].to_numpy()[hit]

    # Labels. "AREA NOT INCLUDED" was never mapped, so it has no label.
    mapped = grid["fld_zone"] != "AREA NOT INCLUDED"
    moderate = grid["zone_subty"].str.contains("0.2 PCT|LEVEE", na=False)
    risk = pd.Series(0, index=grid.index, dtype="Int32")  # 0 = minimal
    risk[moderate] = 1                                    # 1 = moderate
    risk[grid["sfha_tf"].fillna(False).astype(bool)] = 2  # 2 = high (SFHA)
    grid["risk_class"] = risk.where(mapped)
    grid["sfha"] = grid.pop("sfha_tf").where(mapped)

    lonlat = grid.geometry.to_crs(GEO_CRS)
    grid["lon"], grid["lat"] = lonlat.x, lonlat.y
    cell_id = grid["x_m"].astype(int).astype(str) + "_" + grid["y_m"].astype(int).astype(str)
    grid.insert(0, "cell_id", cell_id)
    return pd.DataFrame(grid.drop(columns="geometry"))


def attach(grid, polygons, columns, how="left"):
    # Query points with polygons (not the reverse): shapely then prepares each
    # large polygon once, which is far faster than testing every point afresh.
    tree = shapely.STRtree(grid.geometry.to_numpy())
    poly, point = tree.query(polygons.geometry.to_numpy(), predicate="intersects")
    match = pd.DataFrame(polygons[columns]).iloc[poly].set_index(grid.index[point])
    # A centre exactly on a shared border matches twice; keep one.
    match = match[~match.index.duplicated()]
    return grid.join(match, how=how).sort_index()


def nearest(grid, features):
    """Distance to, and position of, the nearest feature for each cell."""
    tree = shapely.STRtree(features.geometry.to_numpy())
    (_, hit), dist = tree.query_nearest(
        grid.geometry.to_numpy(), return_distance=True, all_matches=False
    )
    return dist, hit


def main():
    out = CLEAN / "tables"
    out.mkdir(parents=True, exist_ok=True)

    tables = {}
    for dbf in sorted(RAW.glob("*.dbf")):
        shp = dbf.with_suffix(".shp")
        name = dbf.stem.lower()
        tables[name] = read_layer(shp if shp.exists() else dbf)
        tables[name].to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name:24}{len(tables[name]):>9,} rows")

    grid = build_grid(tables)
    grid.to_parquet(CLEAN / "flood_grid.parquet", index=False)
    print(f"{'flood_grid':24}{len(grid):>9,} rows")


if __name__ == "__main__":
    main()
