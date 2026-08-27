# -*- coding: utf-8 -*-
"""
Orthomosaic Fault Overlay — projects field_map.py's deduplicated fault
list (faults.csv) onto a georeferenced orthomosaic (GeoTIFF).

Result: a single marked-up PNG showing the whole site and all faults
(+ an optional georeferenced GeoTIFF copy).

Usage:
  python ortho_overlay.py --ortho odm_orthophoto.tif --faults faults.csv \
      --out field_overlay.png [--max-size 8000]
"""
import argparse
import csv
import os

import rasterio
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

PALETTE = [
    (230, 40, 40), (255, 140, 0), (150, 60, 200), (30, 100, 230),
    (160, 30, 30), (0, 150, 160), (30, 160, 60), (230, 90, 160), (120, 120, 120),
]


def main():
    ap = argparse.ArgumentParser(description="Overlay faults.csv onto an orthomosaic")
    ap.add_argument("--ortho", required=True, help="Georeferenced orthomosaic GeoTIFF")
    ap.add_argument("--faults", required=True, help="faults.csv produced by field_map.py")
    ap.add_argument("--out", default="field_overlay.png", help="Output PNG")
    ap.add_argument("--max-size", type=int, default=8000,
                    help="Downscale output if its longest side exceeds this many pixels")
    ap.add_argument("--radius", type=int, default=14, help="Marker radius (pixels)")
    args = ap.parse_args()

    with rasterio.open(args.ortho) as src:
        transform = src.transform
        crs = src.crs
        img = Image.fromarray(src.read().transpose(1, 2, 0)[:, :, :3])
        # the orthomosaic CRS is usually UTM; lat/lon must be reprojected
        from rasterio.warp import transform as warp_transform

        faults = []
        with open(args.faults, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                faults.append(row)
        if not faults:
            raise SystemExit("faults.csv is empty")

        lats = [float(r["lat"]) for r in faults]
        lons = [float(r["lon"]) for r in faults]
        xs, ys = warp_transform("EPSG:4326", crs, lons, lats)

    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()

    class_color = {}
    inside = 0
    for row, x, y in zip(faults, xs, ys):
        col, rowpx = ~transform * (x, y)
        px, py = int(col), int(rowpx)
        if not (0 <= px < img.width and 0 <= py < img.height):
            continue  # faults outside the orthomosaic extent
        inside += 1
        color = class_color.setdefault(row["class"], PALETTE[len(class_color) % len(PALETTE)])
        r = args.radius
        draw.ellipse([px - r, py - r, px + r, py + r], outline=color, width=4)
        draw.text((px + r + 3, py - r), f'#{row["fault_id"]}', fill=color, font=font)

    # legend, top left
    ly = 10
    for cls, color in class_color.items():
        draw.rectangle([10, ly, 34, ly + 24], fill=color)
        draw.text((40, ly), cls, fill=(255, 255, 0), font=font)
        ly += 30

    if max(img.size) > args.max_size:
        img.thumbnail((args.max_size, args.max_size))
    img.save(args.out)
    print(f"{inside} of {len(faults)} faults fell within the orthomosaic extent and were marked")
    print(f"Output: {os.path.abspath(args.out)} ({img.width}x{img.height})")


if __name__ == "__main__":
    main()
