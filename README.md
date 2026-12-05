# CS435-FloodProject
Final Project for CS435 - Predicting flood risk in the Houston/Galveston area.

The model is a random forest (`scripts/train_random_forest.py`) trained on the integrated training dataset below. Its test-period predictions are in `data/processed/rf_predictions.csv` and can be explored in the map visualizer. The FEMA flood hazard data is used only by the visualizer, as map context; it is not a model input.

## Integrated Training Dataset

**Location:** `data/processed/training_data/`

**Format:** Apache Parquet (Snappy compressed)

- **Observations:** 81,801
- **Columns:** 20
- **Geographic coverage:** Nine Houston-area counties
- **Date range:** January 30, 2000 – December 17, 2024
- **Granularity:** One observation per county per day
- **Positive labels:** 4,589 (5.61%)
- **Negative labels:** 77,212 (94.39%)

The dataset was constructed using Apache Spark by integrating historical flood events, daily weather observations, annual land-cover classifications, impervious surface measurements, and elevation statistics.

### Data Dictionary

| Column | Type | Description |
|---|---|---|
| county_fips | Integer | Five-digit county identifier |
| date | Date | Observation date |
| precipitation_mm | Double | Average daily county precipitation (mm) |
| mean_temperature_c | Double | Average daily county temperature (°C) |
| flood_today | Integer | Whether flooding was reported on the observation date |
| developed_pct | Double | Percentage of developed land |
| forest_pct | Double | Percentage of forest coverage |
| wetland_pct | Double | Percentage of wetland coverage |
| agriculture_pct | Double | Percentage of agricultural land |
| water_pct | Double | Percentage of water coverage |
| impervious_pct | Double | Mean impervious surface percentage |
| elevation_mean_m | Double | Mean elevation (m) |
| elevation_std_m | Double | Standard deviation of elevation |
| elevation_min_m | Double | Minimum elevation (m) |
| elevation_max_m | Double | Maximum elevation (m) |
| precip_3d | Double | Cumulative precipitation over 3 days |
| precip_7d | Double | Cumulative precipitation over 7 days |
| precip_14d | Double | Cumulative precipitation over 14 days |
| precip_30d | Double | Cumulative precipitation over 30 days |
| label | Integer | Whether flooding is reported within the following 14 days |

### Modeling Considerations

- The target variable is `label`, not `flood_today`.
- Rolling precipitation features include the current observation date.
- Land-cover and impervious surface features are derived from the previous calendar year.
- Elevation features are static for each county.
- Incomplete historical and future observation windows have been removed.
- Chronological training, validation, and testing splits should be used instead of random splitting, with a 14-day separation at split boundaries to prevent target-window leakage.
- Class imbalance should be addressed during model training.
- Negative labels represent the absence of a reported flood event, not necessarily the absence of flooding.
- DEM coverage requires final spatial validation.

### Loading the Dataset in PySpark

```python
df = spark.read.parquet("data/processed/training_data")
df.printSchema()
df.show(5)
```

The processed dataset is ready for model development without downloading or preprocessing the original raw datasets.

---

## Map Visualizer

**Location:** `viz/` (Streamlit + folium)

An interactive map of the nine study counties, with:

- **Counties colored by the random forest's predictions** for any date in its test period (Jan 1, 2021 to Dec 17, 2024). Three modes: the model's flood score, its flood/no-flood call, or the actual training label (which covers 2000 to 2024).
- **FEMA flood zones for all nine counties.** When zoomed out, the map shows a saved image built from FEMA's map service. From zoom 14 it switches to FEMA's live service, which only draws flood zones that close in.
- **The Harris 100 m `risk_class` grid** from `flood_grid.parquet`, as an optional layer.
- **Click anywhere** to see the live FEMA zone at that point and, inside Harris, the grid cell's values. Below the map are a 120-day chart for the clicked county and a table of all counties on the chosen date.

### Run

The map layers and predictions are committed, so after cloning you only need the Python packages:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r viz\requirements.txt
.venv\Scripts\python -m streamlit run viz\app.py
```

Run it from the repo root, so Streamlit picks up `.streamlit/config.toml`. That file turns on static file serving, which the FEMA images need.

### Rebuilding the Layers (optional)

The built files live in `viz/data/` and `viz/static/`. Rebuild one only when its input changes, then commit the result:

| Script | Rebuild when | Writes |
|---|---|---|
| `viz\load_predictions.py` | `data/processed/rf_predictions.csv` changes (e.g. after retraining) | `viz/data/predictions.parquet` (~2 s) |
| `viz\prepare_layers.py` | The county boundaries or `flood_grid.parquet` change | `viz/data/counties.geojson`, `viz/static/harris_risk_grid.png` (~5 s) |
| `viz\build_mosaic.py` | You want FEMA's latest flood zones | `viz/static/fema_mosaic.png`, `viz/data/fema_legend.json` (~200 requests to FEMA, ~2 min; a rerun resumes) |

Run each as `.venv\Scripts\python viz\<script>.py`.

### Model Predictions

`viz/load_predictions.py` converts `data/processed/rf_predictions.csv` (written by `scripts/train_random_forest.py`) into `viz/data/predictions.parquet`, which is the only predictions file the app reads. It has one row per county per day:

| Column | Type | Description |
|---|---|---|
| county_fips | int | Five-digit FIPS, e.g. 48201 |
| date | date | Observation date |
| flood_score | float | The model's score for a reported flood in the next 14 days (0–1) |
| prediction | int | The model's call: 1 when `flood_score` is at or above `threshold` |
| threshold | float | The cut-off the model used, tuned for F1 on the validation set (currently 0.61) |
| model | string | Shown in the app as the prediction source |

The training script doesn't save its threshold, so the converter works it out from the predictions and checks that one cut-off explains every call.

`flood_score` is the random forest's class-1 probability, but the model was trained with class weights, so scores run far above the real flood rate (median 0.26 against about 4% of days flooding). The app calls it a score, not a chance: use it to rank days, not as a probability.

After retraining, rerun `load_predictions.py` and commit the new parquet. A different model can write the same parquet columns directly.

---

## FEMA Flood Hazard Data (visualizer only)

**Source:** [FEMA National Flood Hazard Layer (NFHL)](https://www.fema.gov/flood-maps/national-flood-hazard-layer), Harris County

**Location:** `data/FEMA_NFHL_CLEAN/` (committed, ready to use)

**Format:** Apache Parquet

FEMA's mapped flood zones for Harris County, cleaned into Parquet. The data was prepared early on as a possible source of labels and features, but the final model doesn't use it. Its only use now is the visualizer's **Harris 100 m grid** layer and the grid values shown when you click inside Harris.

The visualizer's FEMA flood zone layers don't come from these files: they come from FEMA's map service, which covers all nine counties.

### Files

| Path | In repo | Used by the visualizer | Contents |
|---|---|---|---|
| `flood_grid.parquet` | Yes | Yes | 464,574 rows, one per 100 m cell across the county |
| `tables/<layer>.parquet` | 29 of 31 | No | One cleaned table for each raw FEMA layer. Geometry is stored as WKB binary, with area, length or lon/lat added as plain columns |
| `tables/s_fld_haz_ar.parquet` | No (72 MB) | No | Flood zone polygons |
| `tables/s_fld_haz_ln.parquet` | No (37 MB) | No | Flood zone boundary lines |

### Grid Columns (`flood_grid.parquet`)

| Group | Columns | Description |
|---|---|---|
| Risk | `risk_class` | FEMA mapped risk: 0 minimal, 1 moderate, 2 high |
| | `sfha` | Whether the cell is in FEMA's high-risk zone (Special Flood Hazard Area) |
| Location | `cell_id`, `x_m`, `y_m`, `lon`, `lat` | Cell centre: UTM 15N metres (EPSG:26915) and NAD83 lon/lat |
| | `fld_zone`, `zone_subty`, `fld_ar_id` | FEMA flood zone, its subtype, and the zone polygon's ID |
| | `cid`, `pol_name1`, `firm_pan` | Community ID, community name, and FIRM map panel |
| Distances | `dist_water_m`, `dist_levee_m`, `dist_structure_m`, `dist_xs_m`, `dist_bfe_m` | Distance to the nearest water line, levee, structure, cross-section and base flood elevation (BFE) line |
| | `nearest_xs_wsel_ft`, `nearest_bfe_ft` | Water elevation from the nearest cross-section and BFE line |

### Notes

- `risk_class` is FEMA's mapped risk, not observed flooding.
- 1,274 cells have no `risk_class` because FEMA never mapped them; the visualizer draws them gray. 3,857 cells have no community because of gaps in FEMA's boundary layer.
- Roads and water areas are left out of the grid, because they cover only part of the county and distances to them would mislead. Both are still in `tables/`.
- Anyone revisiting this data for modeling: `risk_class` and `sfha` are derived from `fld_zone`, `zone_subty` and `fld_ar_id`, so those columns would leak the label. Neighbouring cells are near-duplicates, so split train and test by area.

### Rebuilding (optional)

Only needed for the two large tables, or if the cleaner changes:

1. Extract `data/FEMA_NFHL.zip` into `data/FEMA_NFHL_RAW/`.
2. Run the cleaner, which converts FEMA's shapefiles and DBF tables to Parquet:

```powershell
pip install geopandas pyarrow
python FEMA_NFHL_Cleaner.py
```

`FEMA_NFHL_Cleaner.py` was generated by Claude Opus 5.5.
