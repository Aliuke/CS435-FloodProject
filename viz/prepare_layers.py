"""Build the local map layers the app needs.

    python viz/prepare_layers.py

Writes:
  viz/data/counties.geojson      the nine study counties, simplified, lon/lat
  viz/static/harris_risk_grid.png  FEMA 100 m risk_class grid for Harris, as an
  viz/data/harris_risk_grid.json   image in Web Mercator plus its lat/lon bounds
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer

from common import (COUNTIES_GEOJSON, COUNTIES_GPKG, DATA, FLOOD_GRID, GRID_CELL_M,
                    GRID_COLORS, GRID_META, GRID_PNG, STATIC, UTM_15N, WEB_MERCATOR,
                    WGS84)

OUT_PIXEL_M = 50  # Web Mercator metres per output pixel (~43 m on the ground here)


def build_counties():
    counties = gpd.read_file(COUNTIES_GPKG).to_crs(WGS84)
    counties["county_fips"] = counties["county_fips"].astype(int)
    counties["geometry"] = counties.geometry.simplify(0.0005, preserve_topology=True)
    counties[["county_fips", "county_name", "geometry"]].to_file(COUNTIES_GEOJSON, driver="GeoJSON")
    print(f"wrote {COUNTIES_GEOJSON} ({len(counties)} counties)")


def build_grid_image():
    """Resample the UTM 100 m grid onto a Web Mercator image.

    Leaflet stretches an image overlay linearly in Web Mercator, so the image has to
    be in that projection or it drifts by up to ~1 km at the county edges. Each output
    pixel looks up the grid cell that contains it (nearest neighbour, no holes).
    """
    grid = pd.read_parquet(FLOOD_GRID, columns=["x_m", "y_m", "risk_class", "lon", "lat"])
    x0, y0 = grid.x_m.min(), grid.y_m.min()
    cols = ((grid.x_m - x0) / GRID_CELL_M).round().astype(int).to_numpy()
    rows = ((grid.y_m - y0) / GRID_CELL_M).round().astype(int).to_numpy()
    cells = np.full((rows.max() + 1, cols.max() + 1), -1, dtype=np.int8)  # -1: outside county
    cells[rows, cols] = grid.risk_class.fillna(3).astype(np.int8).to_numpy()

    to_merc = Transformer.from_crs(WGS84, WEB_MERCATOR, always_xy=True)
    pad = 0.002
    mx0, my0 = to_merc.transform(grid.lon.min() - pad, grid.lat.min() - pad)
    mx1, my1 = to_merc.transform(grid.lon.max() + pad, grid.lat.max() + pad)
    width = int(np.ceil((mx1 - mx0) / OUT_PIXEL_M))
    height = int(np.ceil((my1 - my0) / OUT_PIXEL_M))
    mx1, my1 = mx0 + width * OUT_PIXEL_M, my0 + height * OUT_PIXEL_M

    # Centre of every output pixel, top row first, mapped back into UTM.
    px = mx0 + (np.arange(width) + 0.5) * OUT_PIXEL_M
    py = my1 - (np.arange(height) + 0.5) * OUT_PIXEL_M
    pxx, pyy = np.meshgrid(px, py)
    ux, uy = Transformer.from_crs(WEB_MERCATOR, UTM_15N, always_xy=True).transform(pxx, pyy)
    c = np.round((ux - x0) / GRID_CELL_M).astype(int)
    r = np.round((uy - y0) / GRID_CELL_M).astype(int)
    inside = (c >= 0) & (c < cells.shape[1]) & (r >= 0) & (r < cells.shape[0])
    values = np.full(pxx.shape, -1, dtype=np.int8)
    values[inside] = cells[r[inside], c[inside]]

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for value, color in GRID_COLORS.items():
        rgba[values == value] = color
    Image.fromarray(rgba, "RGBA").save(GRID_PNG, optimize=True)

    to_geo = Transformer.from_crs(WEB_MERCATOR, WGS84, always_xy=True)
    west, south = to_geo.transform(mx0, my0)
    east, north = to_geo.transform(mx1, my1)
    GRID_META.write_text(json.dumps({"bounds": [[south, west], [north, east]],
                                     "pixel_m": OUT_PIXEL_M, "size": [width, height]}))
    print(f"wrote {GRID_PNG} ({width}x{height})")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    STATIC.mkdir(exist_ok=True)
    build_counties()
    build_grid_image()
