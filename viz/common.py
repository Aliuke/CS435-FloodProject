"""Paths and constants shared by the visualizer scripts and the app."""
from pathlib import Path

VIZ = Path(__file__).resolve().parent
ROOT = VIZ.parent

# Inputs (produced by the data pipeline)
COUNTIES_GPKG = ROOT / "data" / "processed" / "houston_counties.gpkg"
TRAINING_DATA = ROOT / "data" / "processed" / "training_data"
FLOOD_GRID = ROOT / "data" / "FEMA_NFHL_CLEAN" / "flood_grid.parquet"
RF_PREDICTIONS_CSV = ROOT / "data" / "processed" / "rf_predictions.csv"

# Outputs (produced by the scripts in viz/, read by app.py)
DATA = VIZ / "data"            # small files the app reads in Python
STATIC = VIZ / "static"        # images the browser loads via /app/static/...
COUNTIES_GEOJSON = DATA / "counties.geojson"
PREDICTIONS = DATA / "predictions.parquet"
GRID_PNG = STATIC / "harris_risk_grid.png"
GRID_META = DATA / "harris_risk_grid.json"
MOSAIC_PNG = STATIC / "fema_mosaic.png"
MOSAIC_META = DATA / "fema_mosaic.json"
MOSAIC_CACHE = DATA / "mosaic_cache"
FEMA_LEGEND = DATA / "fema_legend.json"

# FEMA National Flood Hazard Layer, ArcGIS REST map service (dynamic, not tiled)
NFHL_URL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer"
NFHL_ZONES_LAYER = 28          # "Flood Hazard Zones" (S_FLD_HAZ_AR)
# The server only draws layer 28 at scales below 1:36,111. In Web Mercator that is
# about 9.55 projected metres per pixel at 96 dpi; Leaflet reaches it at zoom 14.
NFHL_MIN_ZOOM = 14

WGS84 = "EPSG:4326"
WEB_MERCATOR = "EPSG:3857"
UTM_15N = "EPSG:26915"         # the CRS the FEMA 100 m grid was built in
GRID_CELL_M = 100

# Grid colors (risk_class -> RGBA). Minimal risk is left transparent.
GRID_COLORS = {
    1: (246, 164, 92, 200),    # moderate
    2: (196, 72, 22, 210),     # high
    3: (150, 150, 150, 170),   # never mapped by FEMA (null risk_class)
}
