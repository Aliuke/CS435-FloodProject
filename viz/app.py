"""Flood risk visualizer for the Houston study area.

    streamlit run viz/app.py

Run viz/prepare_layers.py, viz/load_predictions.py and viz/build_mosaic.py first.
"""
import datetime as dt
import json

import altair as alt
import folium
import geopandas as gpd
import pandas as pd
import requests
import streamlit as st
from branca.element import Element, MacroElement, Template
from pyproj import Transformer
from shapely.geometry import Point
from streamlit_folium import st_folium

from common import (COUNTIES_GEOJSON, FEMA_LEGEND, FLOOD_GRID, GRID_CELL_M, GRID_COLORS,
                    GRID_META, MOSAIC_META, MOSAIC_PNG, GRID_PNG, NFHL_MIN_ZOOM, NFHL_URL,
                    NFHL_ZONES_LAYER, PREDICTIONS, TRAINING_DATA, UTM_15N, WGS84)

st.set_page_config(page_title="Houston flood risk", layout="wide")

# Sequential purple ramp (ColorBrewer Purples) for flood_score, light (low) to dark
# (high). Purple because FEMA's own map uses aqua, orange, gray and brown, and a blue
# ramp blended into its aqua. Fixed bins so a color means the same on every date; the
# model's threshold is a bin edge, so the two darkest colors are the flood calls.
SCORE_COLORS = ["#f2f0f7", "#dadaeb", "#bcbddc", "#9e9ac8", "#807dba", "#6a51a3", "#4a1486"]
FLOOD_COLORS = {0: "#efefef", 1: "#6a51a3"}  # model call and actual label alike
NO_DATA = "#ffffff"
MODES = ["Flood score", "Model call", "Actual"]
DEFAULT_DAY = dt.date(2024, 4, 20)  # late-April 2024 floods, in the test period


def score_edges(threshold):
    """Lower edge of each color bin."""
    return [0.0, 0.2, 0.3, 0.4, 0.5, threshold, 0.75]


# --------------------------------------------------------------------------- data

@st.cache_data
def load_counties():
    return gpd.read_file(COUNTIES_GEOJSON)


@st.cache_data
def load_daily():
    """Actual labels and rainfall for every day, joined with predictions where they exist."""
    actual = pd.read_parquet(TRAINING_DATA, columns=["county_fips", "date", "label", "precip_7d"])
    actual["county_fips"] = actual["county_fips"].astype(int)
    actual["date"] = pd.to_datetime(actual["date"]).dt.date
    cols = ["flood_score", "prediction", "threshold", "model"]
    if not PREDICTIONS.exists():
        return actual.assign(**{c: None for c in cols})
    pred = pd.read_parquet(PREDICTIONS)
    pred["county_fips"] = pred["county_fips"].astype(int)
    pred["date"] = pd.to_datetime(pred["date"]).dt.date
    return actual.merge(pred[["county_fips", "date", *cols]],
                        on=["county_fips", "date"], how="outer")


@st.cache_data
def load_grid():
    cols = ["cell_id", "fld_zone", "zone_subty", "risk_class", "sfha", "pol_name1",
            "dist_water_m", "dist_levee_m", "nearest_bfe_ft"]
    return pd.read_parquet(FLOOD_GRID, columns=cols).set_index("cell_id")


def load_json(path):  # not cached: files appear when the build scripts finish
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data(ttl=3600, show_spinner=False)
def fema_zone_at(lon, lat):
    """Ask FEMA's live service which flood zone contains a point."""
    params = {
        "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects", "returnGeometry": "false",
        "outFields": "FLD_ZONE,ZONE_SUBTY,SFHA_TF,STATIC_BFE,DFIRM_ID", "f": "json",
    }
    r = requests.get(f"{NFHL_URL}/{NFHL_ZONES_LAYER}/query", params=params, timeout=15)
    r.raise_for_status()
    body = r.json()
    if "error" in body:
        raise RuntimeError(body["error"].get("message", body["error"]))
    return [f["attributes"] for f in body.get("features", [])]


TO_UTM = Transformer.from_crs(WGS84, UTM_15N, always_xy=True)


def grid_cell_at(lon, lat):
    x, y = TO_UTM.transform(lon, lat)
    cx = int(x // GRID_CELL_M * GRID_CELL_M + GRID_CELL_M // 2)
    cy = int(y // GRID_CELL_M * GRID_CELL_M + GRID_CELL_M // 2)
    grid = load_grid()
    key = f"{cx}_{cy}"
    return grid.loc[key] if key in grid.index else None


# --------------------------------------------------------------------- map layers

class EsriDynamicLayer(folium.map.Layer):
    """FEMA's live map service via esri-leaflet: re-requests an image on every pan/zoom.

    streamlit-folium can run this script before esri-leaflet has loaded, so the layer
    is a plain group that the control can toggle right away, and the esri layer is
    added to it once the library is there (loading it if nothing else has).
    """
    _template = Template("""
        {% macro script(this, kwargs) %}
        var {{ this.get_name() }} = L.layerGroup();
        (function addEsri() {
          if (window.L && L.esri) {
            {{ this.get_name() }}.addLayer(L.esri.dynamicMapLayer({{ this.options_json }}));
            return;
          }
          if (!document.querySelector('script[src="{{ this.js_url }}"]')) {
            var s = document.createElement('script');
            s.src = "{{ this.js_url }}";
            document.head.appendChild(s);
          }
          setTimeout(addEsri, 100);
        })();
        {% endmacro %}""")
    js_url = "https://unpkg.com/esri-leaflet@3.0.12/dist/esri-leaflet.js"

    def __init__(self, url, layers, name, opacity=0.7, pane=None, show=True):
        super().__init__(name=name, overlay=True, control=True, show=show)
        self._name = "EsriDynamicLayer"
        # f=image returns the PNG directly; useCors=false stops the <img> asking for
        # CORS headers, which FEMA's server doesn't always send.
        opts = {"url": url, "layers": layers, "opacity": opacity, "format": "png32",
                "transparent": True, "f": "image", "useCors": False,
                "attribution": "FEMA NFHL"}
        if pane:
            opts["pane"] = pane
        self.options_json = json.dumps(opts)


class ZoomBehavior(MacroElement):
    """Adjust layers as the user zooms.

    - Hide the saved mosaic once the live layer can draw (zoom >= NFHL_MIN_ZOOM).
    - Fade the county fills when zoomed in, so they stop tinting FEMA's colors.
    """
    _template = Template("""
        {% macro script(this, kwargs) %}
        (function() {
          var map = {{ this._parent.get_name() }};
          var live = {{ this.live.get_name() }};
          var saved = {{ this.saved.get_name() if this.saved else "null" }};
          function sync() {
            var z = map.getZoom();
            if (saved) {
              var liveOn = map.hasLayer(live) && z >= {{ this.zoom }};
              saved.setOpacity(liveOn ? 0 : {{ this.opacity }});
            }
            map.getPane('overlayPane').style.opacity = z >= {{ this.fade_zoom }} ? 0.3 : 1;
          }
          map.on('zoomend overlayadd overlayremove', sync);
          sync();
        })();
        {% endmacro %}""")

    def __init__(self, saved, live, zoom, opacity, fade_zoom=12):
        super().__init__()
        self.saved, self.live, self.zoom, self.opacity = saved, live, zoom, opacity
        self.fade_zoom = fade_zoom


def score_color(score, edges):
    if score is None or pd.isna(score):
        return NO_DATA
    for edge, color in zip(reversed(edges), reversed(SCORE_COLORS)):
        if score >= edge:
            return color
    return SCORE_COLORS[0]


def flag_color(value):
    return NO_DATA if value is None or pd.isna(value) else FLOOD_COLORS[int(value)]


def static_overlay(png, bounds, **kwargs):
    """ImageOverlay pointing at Streamlit's static route instead of embedding the PNG.

    folium would base64 the file into the page, which is resent on every rerun; a URL
    lets the browser fetch and cache it once. folium treats any non-http string as a
    local file, so the URL is set after construction.
    """
    layer = folium.raster_layers.ImageOverlay(image=[[0]], bounds=bounds, **kwargs)
    layer.url = f"/app/static/{png.name}"
    return layer


def base_map():
    m = folium.Map(location=[29.8, -95.4], zoom_start=9, tiles="Esri.WorldGrayCanvas",
                   control_scale=True)
    # FEMA images sit above the county fills; pointer events pass through to the map.
    folium.map.CustomPane("fema", z_index=450).add_to(m)

    mosaic_meta = load_json(MOSAIC_META)
    saved = None
    if mosaic_meta and MOSAIC_PNG.exists():
        saved = static_overlay(
            MOSAIC_PNG, mosaic_meta["bounds"],
            name=f"FEMA flood zones, saved ({mosaic_meta['built']})", opacity=0.7,
            pane="fema", interactive=False, pixelated=False)
        saved.add_to(m)

    live = EsriDynamicLayer(NFHL_URL, [NFHL_ZONES_LAYER], pane="fema",
                            name=f"FEMA flood zones, live (zoom {NFHL_MIN_ZOOM}+)")
    live.add_to(m)
    ZoomBehavior(saved, live, NFHL_MIN_ZOOM, 0.7).add_to(m)

    grid_meta = load_json(GRID_META)
    if grid_meta and GRID_PNG.exists():
        static_overlay(
            GRID_PNG, grid_meta["bounds"],
            name="Harris 100 m risk_class grid (local)", opacity=0.8, show=False,
            pane="fema", interactive=False).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def county_layer(day_rows, mode, edges):
    counties = load_counties().merge(day_rows, on="county_fips", how="left")
    counties["score_text"] = counties["flood_score"].map(
        lambda p: "no prediction" if pd.isna(p) else f"{p:.2f}")
    counties["call_text"] = counties["prediction"].map(
        lambda v: "no prediction" if pd.isna(v) else ("flood" if v == 1 else "no flood"))
    counties["label_text"] = counties["label"].map(
        lambda v: "no data" if pd.isna(v) else ("yes" if v == 1 else "no"))
    counties["rain_text"] = counties["precip_7d"].map(
        lambda v: "no data" if pd.isna(v) else f"{v:.0f} mm")

    def style(feature):
        p = feature["properties"]
        if mode == "Flood score":
            fill = score_color(p.get("flood_score"), edges)
        elif mode == "Model call":
            fill = flag_color(p.get("prediction"))
        else:
            fill = flag_color(p.get("label"))
        return {"fillColor": fill, "fillOpacity": 0.6, "color": "#4d4d4d", "weight": 1.5}

    fg = folium.FeatureGroup(name="Counties")
    folium.GeoJson(
        counties[["county_fips", "county_name", "flood_score", "prediction", "label",
                  "score_text", "call_text", "label_text", "rain_text", "geometry"]].to_json(),
        style_function=style,
        highlight_function=lambda f: {"weight": 3, "color": "#191919"},
        tooltip=folium.GeoJsonTooltip(
            fields=["county_name", "score_text", "call_text", "label_text", "rain_text"],
            aliases=["County", "Flood score", "Model call (next 14 days)",
                     "Flood reported (next 14 days)", "7-day rainfall"]),
    ).add_to(fg)
    return fg


# ---------------------------------------------------------------------- legend UI

def swatch(color, label, border="#b3b3b3"):
    return (f'<div style="display:flex;align-items:center;gap:8px;margin:2px 0">'
            f'<span style="width:16px;height:16px;background:{color};border:1px solid {border};'
            f'border-radius:3px;display:inline-block"></span><span>{label}</span></div>')


def legend_html(mode, edges, threshold):
    if mode == "Flood score":
        bounds = edges + [1.0]
        rows = [swatch(c, f"{bounds[i]:.2f} to {bounds[i + 1]:.2f}"
                       + (" (flood call)" if bounds[i] >= threshold else ""))
                for i, c in enumerate(SCORE_COLORS)]
        title = "Model's flood score for the next 14 days"
    elif mode == "Model call":
        rows = [swatch(FLOOD_COLORS[1], f"Flood (score {threshold:.2f} or higher)"),
                swatch(FLOOD_COLORS[0], "No flood")]
        title = "Model's call for the next 14 days"
    else:
        rows = [swatch(FLOOD_COLORS[1], "Flood reported in the next 14 days"),
                swatch(FLOOD_COLORS[0], "No flood reported")]
        title = "Actual label"
    return f"<b>{title}</b>" + "".join(rows) + swatch(NO_DATA, "No data")


def rgba_css(c):
    return f"rgba({c[0]},{c[1]},{c[2]},{c[3] / 255:.2f})"


# --------------------------------------------------------------------------- page

missing = [p for p in (COUNTIES_GEOJSON,) if not p.exists()]
if missing:
    st.error("Run `python viz/prepare_layers.py` first (missing "
             + ", ".join(p.name for p in missing) + ").")
    st.stop()

daily = load_daily()
dates = sorted(daily["date"].dropna().unique())
first, last = dates[0], dates[-1]
predicted = daily.dropna(subset=["flood_score"])
if len(predicted):
    pred_first, pred_last = predicted["date"].min(), predicted["date"].max()
    threshold = float(predicted["threshold"].iloc[0])
else:
    pred_first = pred_last = None
    threshold = 0.5
edges = score_edges(threshold)

with st.sidebar:
    st.header("Houston flood risk")
    if pred_first and pred_first <= DEFAULT_DAY <= pred_last:
        default = DEFAULT_DAY
    else:
        default = pred_last or last
    day = st.date_input("Date", value=default, min_value=first, max_value=last)
    mode = st.radio("Color counties by", MODES,
                    help="Flood score: the model's raw score. Model call: flood when the "
                         f"score is {threshold:.2f} or higher. Actual: the training label, "
                         "whether a flood was reported within the following 14 days.")
    if pred_first:
        st.caption(f"Predictions: {', '.join(predicted['model'].unique())}, "
                   f"{pred_first:%b %d, %Y} to {pred_last:%b %d, %Y}. "
                   "Scores rank days by risk; they are not calibrated chances.")
    else:
        st.warning("No predictions found. Run `python viz/load_predictions.py`.")
    st.markdown(legend_html(mode, edges, threshold), unsafe_allow_html=True)

    st.markdown("<br><b>Harris 100 m grid</b>", unsafe_allow_html=True)
    st.markdown(swatch(rgba_css(GRID_COLORS[2]), "High (1% annual chance, SFHA)")
                + swatch(rgba_css(GRID_COLORS[1]), "Moderate (0.2% annual chance)")
                + swatch(rgba_css(GRID_COLORS[3]), "Never mapped by FEMA")
                + swatch("transparent", "Minimal (not drawn)"), unsafe_allow_html=True)

    legend = load_json(FEMA_LEGEND)
    if legend:
        with st.expander("FEMA flood zone legend"):
            st.markdown("".join(
                f'<div style="display:flex;align-items:center;gap:8px;margin:2px 0">'
                f'<img src="data:image/png;base64,{i["image"]}" width="16" height="16">'
                f'<span>{i["label"] or "(other)"}</span></div>' for i in legend),
                unsafe_allow_html=True)
    if not MOSAIC_PNG.exists():
        st.info("Zoomed-out FEMA zones need `python viz/build_mosaic.py`. "
                f"The live layer still works from zoom {NFHL_MIN_ZOOM}.")

day_rows = daily[daily["date"] == day]

st.subheader(day.strftime("%B %d, %Y"))
if pred_first and not pred_first <= day <= pred_last and mode != "Actual":
    st.info(f"The model only has predictions from {pred_first:%b %d, %Y} to "
            f"{pred_last:%b %d, %Y} (its test period). Switch to Actual to see labels "
            "for this date.")
result = st_folium(base_map(), feature_group_to_add=county_layer(day_rows, mode, edges),
                   key="map", height=620, use_container_width=True,
                   returned_objects=["last_clicked"])

# ----------------------------------------------------------------- click details

click = (result or {}).get("last_clicked")
counties = load_counties()
if click:
    lon, lat = click["lng"], click["lat"]
    hit = counties[counties.contains(Point(lon, lat))]
    county_name = hit.iloc[0]["county_name"] if len(hit) else None
    fips = int(hit.iloc[0]["county_fips"]) if len(hit) else None
else:
    lon = lat = county_name = None
    fips = 48201  # Harris until the user clicks somewhere

left, right = st.columns([3, 2])

with left:
    name = county_name or counties.loc[counties.county_fips == fips, "county_name"].iloc[0]
    st.markdown(f"**{name} County**: flood score vs. actual label, 60 days either side")
    window = daily[(daily.county_fips == fips)
                   & (daily.date >= day - dt.timedelta(days=60))
                   & (daily.date <= day + dt.timedelta(days=60))].copy()
    window["date"] = pd.to_datetime(window["date"])
    if window.empty:
        st.info("No data for this county around this date.")
    else:
        base = alt.Chart(window).encode(x=alt.X("date:T", title=None))
        flooded = base.transform_filter("datum.label == 1").mark_bar(
            color="#dadaeb", width=4).encode(
            y=alt.Y("one:Q", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("label:Q", title="Actual label")]
        ).transform_calculate(one="1")
        line = base.mark_line(color="#6a51a3", strokeWidth=2).encode(
            y=alt.Y("flood_score:Q", title="Flood score", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("date:T"),
                     alt.Tooltip("flood_score:Q", format=".2f", title="Flood score"),
                     alt.Tooltip("prediction:Q", format="d", title="Model call"),
                     alt.Tooltip("precip_7d:Q", format=".0f", title="7-day rain (mm)")])
        cutoff = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(
            color="#807dba", strokeDash=[2, 2]).encode(y="y:Q")
        rule = alt.Chart(pd.DataFrame({"date": [pd.Timestamp(day)]})).mark_rule(
            color="#4d4d4d", strokeDash=[4, 3]).encode(x="date:T")
        st.altair_chart((flooded + cutoff + line + rule).properties(height=220),
                        use_container_width=True)
        st.caption(f"Line: flood score. Dotted line: the model's threshold ({threshold:.2f}); "
                   "above it the model calls a flood. Light bars: days whose actual label is 1 "
                   "(flood reported within 14 days). Dashed line: selected date. "
                   "No line outside the model's test period.")

with right:
    if not click:
        st.markdown("Click the map to see the FEMA zone and grid cell at that point.")
    else:
        st.markdown(f"**Clicked point** {lat:.5f}, {lon:.5f}"
                    + (f" ({county_name} County)" if county_name else " (outside study area)"))
        try:
            zones = fema_zone_at(round(lon, 6), round(lat, 6))
            if zones:
                z = zones[0]
                sub = f", {z['ZONE_SUBTY']}" if z.get("ZONE_SUBTY") else ""
                st.markdown(f"FEMA zone (live): **{z.get('FLD_ZONE')}{sub}**, "
                            f"special flood hazard area: {z.get('SFHA_TF')}")
            else:
                st.markdown("FEMA zone (live): none mapped here")
        except Exception as e:  # FEMA's server is sometimes slow or down
            st.warning(f"FEMA lookup failed: {e}")
        cell = grid_cell_at(lon, lat)
        if cell is not None:
            st.markdown("Harris grid cell (local data)")
            st.dataframe(cell.rename("value").astype(str).to_frame(), use_container_width=True)

st.markdown("**All counties on this date**")
table = counties[["county_fips", "county_name"]].merge(day_rows, on="county_fips", how="left")
st.dataframe(
    table[["county_name", "flood_score", "prediction", "label", "precip_7d"]].sort_values(
        "flood_score", ascending=False),
    hide_index=True, use_container_width=True,
    column_config={
        "county_name": "County",
        "flood_score": st.column_config.NumberColumn("Flood score", format="%.2f"),
        "prediction": st.column_config.NumberColumn("Model call", format="%d"),
        "label": st.column_config.NumberColumn("Actual label", format="%d"),
        "precip_7d": st.column_config.NumberColumn("7-day rain (mm)", format="%.0f"),
    })
