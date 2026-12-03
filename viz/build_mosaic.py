"""Save FEMA's flood hazard zones for all nine counties as one image.

    python viz/build_mosaic.py [--workers 4] [--refresh]

FEMA's map service only draws "Flood Hazard Zones" (layer 28) when zoomed in past
1:36,111, so a single county-wide request comes back blank. This script asks for
small tiles at a scale the server will draw, shrinks each one, stitches them, and
masks everything outside the study counties.

Writes:
  viz/static/fema_mosaic.png   the stitched image, Web Mercator
  viz/data/fema_mosaic.json    its lat/lon bounds
  viz/data/fema_legend.json    FEMA's legend for layer 28 (labels + icons)
  viz/data/mosaic_cache/       downloaded tiles, so a rerun only fetches what's missing
"""
import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import geopandas as gpd
import numpy as np
import requests
from PIL import Image, ImageDraw
from pyproj import Transformer

from common import (COUNTIES_GPKG, DATA, FEMA_LEGEND, MOSAIC_CACHE, MOSAIC_META,
                    MOSAIC_PNG, NFHL_URL, NFHL_ZONES_LAYER, STATIC, WEB_MERCATOR, WGS84)

FETCH_PIXEL_M = 9.0   # Web Mercator m/px at 96 dpi = scale ~1:34,000, under the limit
TILE_PX = 2048        # pixels per side requested from FEMA (server max is 4096)
SHRINK = 8            # each tile is shrunk 8x -> 72 m/px in the final image
OUT_TILE_PX = TILE_PX // SHRINK
PAD_M = 2000

session = requests.Session()
session.headers["User-Agent"] = "CS435-FloodProject visualizer"


def fetch_tile(x0, y0, path, retries=4):
    """Download one tile (bbox in Web Mercator) and save it shrunk to `path`."""
    span = TILE_PX * FETCH_PIXEL_M
    params = {
        "bbox": f"{x0},{y0},{x0 + span},{y0 + span}",
        "bboxSR": 3857, "imageSR": 3857,
        "size": f"{TILE_PX},{TILE_PX}", "dpi": 96,
        "layers": f"show:{NFHL_ZONES_LAYER}",
        "format": "png32", "transparent": "true", "f": "image",
    }
    for attempt in range(retries):
        try:
            r = session.get(f"{NFHL_URL}/export", params=params, timeout=60)
            if r.ok and r.headers.get("content-type", "").startswith("image/"):
                img = Image.open(io.BytesIO(r.content)).convert("RGBa")  # premultiplied
                small = img.resize((OUT_TILE_PX, OUT_TILE_PX), Image.BOX).convert("RGBA")
                small.save(path)
                return
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:
            err = str(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"tile {path.name} failed after {retries} tries: {err}")


def save_legend():
    r = session.get(f"{NFHL_URL}/legend", params={"f": "json"}, timeout=60)
    r.raise_for_status()
    layer = next(l for l in r.json()["layers"] if l["layerId"] == NFHL_ZONES_LAYER)
    items = [{"label": i["label"], "image": i["imageData"]} for i in layer["legend"]]
    FEMA_LEGEND.write_text(json.dumps(items))
    print(f"wrote {FEMA_LEGEND} ({len(items)} entries)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4, help="parallel requests to FEMA")
    ap.add_argument("--refresh", action="store_true", help="re-download cached tiles")
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    STATIC.mkdir(exist_ok=True)
    MOSAIC_CACHE.mkdir(exist_ok=True)

    counties = gpd.read_file(COUNTIES_GPKG).to_crs(WEB_MERCATOR)
    minx, miny, maxx, maxy = counties.total_bounds
    minx, miny, maxx, maxy = minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M
    span = TILE_PX * FETCH_PIXEL_M
    ncols = int(np.ceil((maxx - minx) / span))
    nrows = int(np.ceil((maxy - miny) / span))
    maxx, maxy = minx + ncols * span, miny + nrows * span

    jobs = {}
    for row in range(nrows):          # row 0 is the top (north) edge
        for col in range(ncols):
            path = MOSAIC_CACHE / f"r{row:02d}_c{col:02d}.png"
            if args.refresh or not path.exists():
                jobs[(row, col)] = (minx + col * span, maxy - (row + 1) * span, path)
    print(f"{nrows}x{ncols} tiles, {len(jobs)} to download")

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch_tile, *job): key for key, job in jobs.items()}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except RuntimeError as e:
                failed.append(str(e))
            if i % 20 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)}")
    if failed:
        raise SystemExit("Some tiles failed; rerun to retry just those:\n" + "\n".join(failed))

    mosaic = Image.new("RGBA", (ncols * OUT_TILE_PX, nrows * OUT_TILE_PX))
    for row in range(nrows):
        for col in range(ncols):
            tile = Image.open(MOSAIC_CACHE / f"r{row:02d}_c{col:02d}.png")
            mosaic.paste(tile, (col * OUT_TILE_PX, row * OUT_TILE_PX))

    # Keep only the study counties.
    out_px = FETCH_PIXEL_M * SHRINK
    mask = Image.new("L", mosaic.size, 0)
    draw = ImageDraw.Draw(mask)
    for geom in counties.geometry:
        for poly in getattr(geom, "geoms", [geom]):
            ring = [((x - minx) / out_px, (maxy - y) / out_px) for x, y in poly.exterior.coords]
            draw.polygon(ring, fill=255)
            for hole in poly.interiors:
                draw.polygon([((x - minx) / out_px, (maxy - y) / out_px) for x, y in hole.coords], fill=0)
    alpha = np.minimum(np.array(mosaic.getchannel("A")), np.array(mask))
    mosaic.putalpha(Image.fromarray(alpha))
    mosaic.save(MOSAIC_PNG, optimize=True)

    to_geo = Transformer.from_crs(WEB_MERCATOR, WGS84, always_xy=True)
    west, south = to_geo.transform(minx, miny)
    east, north = to_geo.transform(maxx, maxy)
    MOSAIC_META.write_text(json.dumps({
        "bounds": [[south, west], [north, east]], "pixel_m": out_px,
        "size": list(mosaic.size), "built": time.strftime("%Y-%m-%d"),
    }))
    print(f"wrote {MOSAIC_PNG} ({mosaic.size[0]}x{mosaic.size[1]})")
    save_legend()


if __name__ == "__main__":
    main()
