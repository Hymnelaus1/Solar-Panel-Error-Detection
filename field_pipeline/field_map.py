# -*- coding: utf-8 -*-
"""
Field Map — geographically deduplicates repeated fault detections across
overlapping drone frames and produces a single site-wide fault map.

Problem: The same panel fault gets photographed in several overlapping
consecutive drone frames, so it gets counted multiple times in reports.

Solution:
 1. Each detection box's center is projected to a real-world ground
    coordinate (lat/lon) using the frame's GPS/altitude/yaw metadata.
 2. Same-class detections within --eps meters of each other are
    clustered (union-find) -> each cluster = one physical fault.
 3. Outputs: faults.csv, faults.kml, field_map.html (folium).

Metadata sources (in priority order):
 - DJI XMP tags embedded in the image file (GpsLatitude, GpsLongitude,
   RelativeAltitude, GimbalYawDegree) -- present in raw DJI frames.
 - A CSV supplied via --meta-csv (columns: filename, latitude, longitude,
   altitude_m[, yaw_deg]) -- for frames with EXIF stripped/processed.

Usage:
  python field_map.py --images FOLDER --model pv_anomaly_yolo11s.pt --out output_folder
  python field_map.py --images FOLDER --model pv_anomaly_yolo11s.pt --meta-csv dji_metadata.csv \
      --hfov 61 --agl 25 --eps 2.0
"""
import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict

import cv2

R_EARTH = 6378137.0  # m


def to_white_hot_bgr(img_bgr):
    """Converts any BGR/colored-thermal-palette image to white-hot 3-channel uint8 for YOLO.
    The model is trained on white-hot imagery; running it on a colored palette (Ironbow,
    Rainbow, etc.) directly gives poor detections. This never touches the file on disk --
    only the in-memory array handed to the model -- so GPS/XMP metadata on the original
    frame is unaffected."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

XMP_TAGS = {
    "lat": r"GpsLatitude[=>\"']+([-+0-9.]+)",
    "lon": r"GpsLongitude[=>\"']+([-+0-9.]+)",
    "rel_alt": r"RelativeAltitude[=>\"']+([-+0-9.]+)",
    "yaw": r"GimbalYawDegree[=>\"']+([-+0-9.]+)",
}


def read_dji_xmp(path):
    """Reads position/altitude/yaw from the XMP block of raw DJI JPGs."""
    try:
        with open(path, "rb") as f:
            data = f.read(1024 * 1024)  # XMP sits near the start of the file
    except OSError:
        return None
    if b"drone-dji" not in data:
        return None
    txt = data.decode("utf-8", errors="replace")
    out = {}
    for key, pat in XMP_TAGS.items():
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    if "lat" in out and "lon" in out:
        return out
    return None


def read_meta_csv(csv_path):
    """filename -> metadata dict. Filenames are reduced to their extensionless stem."""
    table = {}
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            stem = os.path.splitext(row["filename"])[0]
            table[stem] = {
                "lat": float(row["latitude"]),
                "lon": float(row["longitude"]),
                "abs_alt": float(row.get("altitude_m", 0) or 0),
                "yaw": float(row.get("yaw_deg", 0) or 0),
            }
    return table


def match_csv_meta(img_name, table):
    """Matches processed filenames (…_gray.png etc.) to CSV records."""
    stem = os.path.splitext(os.path.basename(img_name))[0]
    if stem in table:
        return table[stem]
    for suffix in ("_gray", "_white_hot", "_labeled"):
        stem = stem.replace(suffix, "")
    if stem in table:
        return table[stem]
    # the CSV key may be a prefix of the processed filename (DJI_..._0001_T*)
    for key in table:
        if stem.startswith(key) or key.startswith(stem):
            return table[key]
    return None


def pixel_to_latlon(cx, cy, img_w, img_h, lat, lon, agl_m, yaw_deg, hfov_deg):
    """Converts a pixel center to a ground coordinate, assuming a nadir (straight-down) view."""
    ground_w = 2.0 * agl_m * math.tan(math.radians(hfov_deg) / 2.0)
    m_per_px = ground_w / img_w
    # offset in meters relative to the image center (x right, y down)
    dx = (cx - img_w / 2.0) * m_per_px
    dy = (cy - img_h / 2.0) * m_per_px
    # yaw: 0 = north, clockwise. Image "up" is assumed to be the flight direction.
    a = math.radians(yaw_deg)
    east = dx * math.cos(a) + dy * math.sin(a)
    north = dx * math.sin(a) - dy * math.cos(a)
    dlat = north / R_EARTH
    dlon = east / (R_EARTH * math.cos(math.radians(lat)))
    return lat + math.degrees(dlat), lon + math.degrees(dlon)


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(h))


def cluster_detections(dets, eps_m):
    """Merges same-class detections within eps meters of each other using union-find."""
    parent = list(range(len(dets)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    by_class = defaultdict(list)
    for idx, d in enumerate(dets):
        by_class[d["cls"]].append(idx)
    for idxs in by_class.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i, j = idxs[a], idxs[b]
                if haversine_m(dets[i]["lat"], dets[i]["lon"],
                               dets[j]["lat"], dets[j]["lon"]) <= eps_m:
                    union(i, j)

    clusters = defaultdict(list)
    for idx in range(len(dets)):
        clusters[find(idx)].append(dets[idx])
    return list(clusters.values())


def main():
    ap = argparse.ArgumentParser(description="Geographically deduplicate repeated fault detections")
    ap.add_argument("--images", required=True, help="Thermal image folder")
    ap.add_argument("--model", required=True, help="YOLO weights file (pv_anomaly_yolo11s.pt)")
    ap.add_argument("--out", default="field_output", help="Output folder")
    ap.add_argument("--meta-csv", default=None, help="Metadata CSV for EXIF-less frames")
    ap.add_argument("--hfov", type=float, default=61.0, help="Camera horizontal field of view (degrees)")
    ap.add_argument("--agl", type=float, default=None,
                    help="Altitude above ground level (m). Required if no XMP RelativeAltitude")
    ap.add_argument("--eps", type=float, default=2.0, help="Clustering radius (m)")
    ap.add_argument("--conf", type=float, default=0.30, help="Detection confidence threshold")
    args = ap.parse_args()

    from ultralytics import YOLO  # lazy import so --help stays fast

    os.makedirs(args.out, exist_ok=True)
    csv_meta = read_meta_csv(args.meta_csv) if args.meta_csv else {}

    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    images = sorted(
        os.path.join(args.images, f) for f in os.listdir(args.images)
        if f.lower().endswith(exts)
    )
    if not images:
        sys.exit(f"ERROR: no images in {args.images}")

    model = YOLO(args.model)
    names = model.names
    dets, skipped = [], 0

    for img_path in images:
        meta = read_dji_xmp(img_path) or match_csv_meta(img_path, csv_meta)
        if not meta:
            skipped += 1
            continue
        agl = meta.get("rel_alt") or args.agl
        if not agl:
            skipped += 1
            continue
        yaw = meta.get("yaw", 0.0)

        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue
        src = to_white_hot_bgr(img)

        for r in model.predict(src, conf=args.conf, verbose=False):
            h, w = r.orig_shape
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                lat, lon = pixel_to_latlon(
                    cx, cy, w, h, meta["lat"], meta["lon"], agl, yaw, args.hfov)
                dets.append({
                    "cls": names[int(box.cls)],
                    "conf": float(box.conf),
                    "lat": lat, "lon": lon,
                    "frame": os.path.basename(img_path),
                    "img_path": img_path,
                    "box": (x1, y1, x2, y2),
                })

    print(f"{len(images)} frames processed, {skipped} frames skipped (no metadata)")
    print(f"Total raw detections: {len(dets)}")

    clusters = cluster_detections(dets, args.eps)
    print(f"Deduplicated fault count: {len(clusters)} "
          f"(duplication ratio {len(dets) / max(len(clusters), 1):.1f}x)")

    # --- annotated snapshot per fault (best-confidence frame, box drawn on the original image) ---
    snaps_dir = os.path.join(args.out, "annotated_faults")
    os.makedirs(snaps_dir, exist_ok=True)

    def save_annotated_snapshot(fault_id, cls_name, det):
        img = cv2.imread(det["img_path"])
        if img is None:
            return None
        x1, y1, x2, y2 = (int(v) for v in det["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        label = f'{cls_name} {det["conf"]:.2f}'
        cv2.putText(img, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        fname = f'{fault_id:03d}_{cls_name}.jpg'
        cv2.imwrite(os.path.join(snaps_dir, fname), img)
        return f'annotated_faults/{fname}'

    # --- faults.csv ---
    faults = []
    for i, c in enumerate(sorted(clusters, key=len, reverse=True), 1):
        best = max(c, key=lambda d: d["conf"])
        image_rel = save_annotated_snapshot(i, best["cls"], best)
        faults.append({
            "fault_id": i,
            "class": best["cls"],
            "lat": sum(d["lat"] for d in c) / len(c),
            "lon": sum(d["lon"] for d in c) / len(c),
            "n_frames": len(c),
            "best_conf": round(best["conf"], 3),
            "best_frame": best["frame"],
            "image": image_rel or "",
        })
    csv_path = os.path.join(args.out, "faults.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(faults[0].keys()) if faults else
                              ["fault_id", "class", "lat", "lon", "n_frames", "best_conf", "best_frame", "image"])
        wcsv.writeheader()
        wcsv.writerows(faults)

    # --- faults.kml ---
    try:
        import simplekml
        kml = simplekml.Kml()
        for ft in faults:
            p = kml.newpoint(name=f'#{ft["fault_id"]} {ft["class"]}',
                             coords=[(ft["lon"], ft["lat"])])
            img_html = f'<img src="{ft["image"]}" width="400"><br>' if ft["image"] else ""
            p.description = (f'<![CDATA[{img_html}'
                             f'Frame count: {ft["n_frames"]}, '
                             f'confidence: {ft["best_conf"]}, source: {ft["best_frame"]}]]>')
        kml.save(os.path.join(args.out, "faults.kml"))
    except ImportError:
        print("simplekml not installed, skipping KML (pip install simplekml)")

    # --- field_map.html ---
    try:
        import folium
        if faults:
            fmap = folium.Map(location=[faults[0]["lat"], faults[0]["lon"]],
                              zoom_start=19, max_zoom=22,
                              tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
                              attr="Google Satellite")
            palette = ["red", "orange", "purple", "blue", "darkred",
                       "cadetblue", "green", "pink", "gray"]
            class_color = {}
            for ft in faults:
                color = class_color.setdefault(
                    ft["class"], palette[len(class_color) % len(palette)])
                img_html = f'<img src="{ft["image"]}" width="350"><br>' if ft["image"] else ""
                popup_html = (f'{img_html}<b>#{ft["fault_id"]} {ft["class"]}</b><br>'
                             f'{ft["n_frames"]} frames, confidence {ft["best_conf"]}<br>'
                             f'source: {ft["best_frame"]}')
                folium.CircleMarker(
                    location=[ft["lat"], ft["lon"]], radius=7,
                    color=color, fill=True, fill_opacity=0.9,
                    tooltip=f'#{ft["fault_id"]} {ft["class"]} '
                            f'({ft["n_frames"]} frames, confidence {ft["best_conf"]})',
                    popup=folium.Popup(popup_html, max_width=400),
                ).add_to(fmap)
            fmap.save(os.path.join(args.out, "field_map.html"))
    except ImportError:
        print("folium not installed, skipping HTML map (pip install folium)")

    print(f"Outputs: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
