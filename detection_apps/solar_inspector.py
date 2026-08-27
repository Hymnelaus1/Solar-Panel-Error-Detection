# =============================================================================
#  SOLAR INSPECTOR — Single unified file
#  Modes (selectable in GUI):
#    1. JPG Folder   — drone photos with GPS EXIF
#    2. GeoTIFF      — orthomosaic / single thermal map
#    3. Auto-Label   — build YOLO training dataset from unlabeled images
#    4. Train Model  — fine-tune YOLO
#
#  Outputs: labeled images, CSV, KML, Folium HTML map, PDF report, ZIP
#
#  Install:
#    pip install ultralytics opencv-python rasterio simplekml exifread
#                pandas folium pillow reportlab ttkbootstrap torchvision
# =============================================================================

from tkinter import ttk
import os, sys, zipfile, tempfile, shutil, base64, threading, random
from io import BytesIO
from datetime import datetime

import cv2
import numpy as np
import exifread
import pandas as pd
import simplekml
import folium
import webbrowser
from PIL import Image

import tkinter as tk
from tkinter import filedialog, messagebox
import ttkbootstrap as tb
from ttkbootstrap.constants import *

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle,
    Paragraph, Spacer, Image as RLImage,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from ultralytics import YOLO
import torch
import torchvision.ops as ops

# ─────────────────────────────────────────────────────────────────────────────
#  GLOBAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

CONF_THRESHOLD = 0.38      # unified confidence threshold
TILE_SIZE      = 640       # tile dimension for large-image tiling
TILE_THRESHOLD = 2000      # images wider/taller than this get tiled
NMS_IOU        = 0.50      # cross-tile NMS IoU threshold

# All 9 classes from data.yaml  ← StringReversedPolarity now included
LABEL_GROUPS = {
    "MultiHotSpot":           "HotSpot",
    "SingleHotSpot":          "HotSpot",
    "MultiByPassed":          "ByPassed",
    "SingleByPassed":         "ByPassed",
    "SingleDiode":            "Diode",
    "MultiDiode":             "Diode",
    "Shadow":                 "Shadow",
    "StringOpenCircuit":      "StringOpenCircuit",
    "StringReversedPolarity": "StringReversedPolarity",
}

GROUP_COLORS = {                          # BGR for OpenCV drawing
    "HotSpot":                (0, 255, 255),   # cyan
    "ByPassed":               (0, 255,   0),   # green
    "Diode":                  (255,  0, 255),  # magenta
    "Shadow":                 (255, 255,  0),  # yellow
    "StringOpenCircuit":      (255, 165,  0),  # orange
    "StringReversedPolarity": (0,  128, 255),  # blue-orange
}

ALL_LABELS = list(LABEL_GROUPS.keys())

# ─────────────────────────────────────────────────────────────────────────────
#  UTILITY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def resource_path(rel):
    base = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base, rel)


def dms_to_dd(dms_tag, ref):
    d = dms_tag.values
    dd = (float(d[0].num)/float(d[0].den) +
          float(d[1].num)/float(d[1].den)/60.0 +
          float(d[2].num)/float(d[2].den)/3600.0)
    return -dd if ref in ("S", "W") else dd


def read_exif_gps(path):
    """Returns (lat, lon, altitude_m, capture_time). Any field can be None/''."""
    try:
        with open(path, "rb") as fh:
            tags = exifread.process_file(fh, details=False)
    except Exception:
        return None, None, None, ""
    try:
        lat = dms_to_dd(tags["GPS GPSLatitude"],  tags["GPS GPSLatitudeRef"].printable)
        lon = dms_to_dd(tags["GPS GPSLongitude"], tags["GPS GPSLongitudeRef"].printable)
    except KeyError:
        lat, lon = None, None
    alt = None
    if "GPS GPSAltitude" in tags:
        try:
            v = tags["GPS GPSAltitude"].values[0]
            alt = float(v.num) / float(v.den)
        except Exception:
            pass
    capture_time = str(tags.get("EXIF DateTimeOriginal", ""))
    return lat, lon, alt, capture_time


def unzip_to_temp(zip_path):
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(tmp)
    return tmp


def to_8bit(gray_array):
    """Normalize any bit-depth grayscale array to uint8 with histogram equalization."""
    norm = cv2.normalize(gray_array.astype(np.float32), None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.equalizeHist(norm)   # better contrast for thermal imagery


def to_white_hot_bgr(img_bgr):
    """Convert any BGR/gray image to white-hot 3-channel uint8 for YOLO."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return cv2.cvtColor(to_8bit(gray), cv2.COLOR_GRAY2BGR)

# ─────────────────────────────────────────────────────────────────────────────
#  TILING
# ─────────────────────────────────────────────────────────────────────────────

def calculate_overlap(w, h, tile=TILE_SIZE, max_ov=300):
    ratio = max(w, h) / tile
    return min(int(tile * 0.25 * min(ratio / 5.0, 1.0)), max_ov)


def split_image(image, tile_size=TILE_SIZE, overlap=0):
    h, w = image.shape[:2]
    stride = max(tile_size - overlap, 1)
    tiles, positions = [], []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            tile = image[y:min(y+tile_size,h), x:min(x+tile_size,w)].copy()
            tiles.append(tile)
            positions.append((x, y))
    return tiles, positions

# ─────────────────────────────────────────────────────────────────────────────
#  CORE DETECTION  (used by all modes)
# ─────────────────────────────────────────────────────────────────────────────

def detect_on_image(model, img_bgr):
    """
    Run YOLO on a single image (handles tiling automatically for large images).
    Returns list of (x1, y1, x2, y2, label) in original-image coordinates,
    after cross-tile NMS to remove duplicate detections.
    """
    h, w = img_bgr.shape[:2]
    use_tiling = max(h, w) > TILE_THRESHOLD

    raw_boxes  = []   # [x1,y1,x2,y2]  floats
    raw_labels = []

    if use_tiling:
        overlap = calculate_overlap(w, h)
        tiles, positions = split_image(img_bgr, tile_size=TILE_SIZE, overlap=overlap)
        for tile, (x_off, y_off) in zip(tiles, positions):
            src = to_white_hot_bgr(tile)
            results = model.predict(source=src, conf=CONF_THRESHOLD,
                                    save=False, verbose=False)
            if not results:
                continue
            for box in results[0].boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                raw_boxes.append([x1+x_off, y1+y_off, x2+x_off, y2+y_off])
                raw_labels.append(results[0].names[int(box.cls[0])])
    else:
        src = to_white_hot_bgr(img_bgr)
        results = model.predict(source=src, conf=CONF_THRESHOLD,
                                save=False, verbose=False)
        if results:
            for box in results[0].boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                raw_boxes.append([x1,y1,x2,y2])
                raw_labels.append(results[0].names[int(box.cls[0])])

    if not raw_boxes:
        return []

    # ── Cross-tile NMS ──────────────────────────────────────────────────────
    t_boxes  = torch.tensor(raw_boxes, dtype=torch.float32)
    t_scores = torch.ones(len(raw_boxes))
    keep     = ops.nms(t_boxes, t_scores, NMS_IOU)

    return [(int(raw_boxes[i][0]), int(raw_boxes[i][1]),
             int(raw_boxes[i][2]), int(raw_boxes[i][3]),
             raw_labels[i]) for i in keep.tolist()]


def draw_boxes(img, detections):
    """Draw bounding boxes on img (in-place). Returns img."""
    for (x1, y1, x2, y2, label) in detections:
        group = LABEL_GROUPS.get(label, None)
        color = GROUP_COLORS.get(group, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, max(y1-10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return img

# ─────────────────────────────────────────────────────────────────────────────
#  MODE 1 — JPG FOLDER (drone images with GPS EXIF)
# ─────────────────────────────────────────────────────────────────────────────

def run_jpg_inspection(photo_folder, model_path, output_folder, progress_cb=None):
    """
    Scan a folder of JPG/PNG drone images.
    Returns (csv_path, kml_path, labeled_dir, dataframe).
    """
    os.makedirs(output_folder, exist_ok=True)
    labeled_dir = os.path.join(output_folder, "labeled_anomalies")
    os.makedirs(labeled_dir, exist_ok=True)

    model = YOLO(model_path)
    kml   = simplekml.Kml()
    rows  = []

    images = [f for f in os.listdir(photo_folder)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    total  = len(images)
    if total == 0:
        raise RuntimeError("No JPG/PNG images found in the selected folder.")

    for idx, fname in enumerate(images, 1):
        if progress_cb:
            progress_cb(idx, total, fname)

        img_path = os.path.join(photo_folder, fname)
        lat, lon, alt, cap_time = read_exif_gps(img_path)

        img = cv2.imread(img_path)
        if img is None:
            continue

        detections = detect_on_image(model, img)
        if not detections:
            continue

        draw_boxes(img, detections)
        out_path = os.path.join(labeled_dir, fname)
        cv2.imwrite(out_path, img)

        # count by label
        counts = {}
        for *_, label in detections:
            counts[label] = counts.get(label, 0) + 1
        pin_title = " | ".join(f"{k}:{v}" for k, v in counts.items())

        rows.append({
            "filename":    fname,
            "latitude":    lat,
            "longitude":   lon,
            "altitude_m":  alt,
            "capture_time":cap_time,
            "pin_title":   pin_title,
        })

        # KML — reference image by relative path (works in Google Earth)
        if lat is not None and lon is not None:
            rel_img = os.path.join("labeled_anomalies", fname)
            desc = (f"<![CDATA["
                    f"<img src='{rel_img}' width='400'><br>"
                    f"<b>{pin_title}</b><br>"
                    f"<b>Altitude:</b> {alt} m<br>"
                    f"<b>Time:</b> {cap_time}"
                    f"]]>")
            kml.newpoint(name=pin_title, coords=[(lon, lat)], description=desc)

    df       = pd.DataFrame(rows)
    csv_path = os.path.join(output_folder, "anomaly_metadata.csv")
    kml_path = os.path.join(output_folder, "anomaly_photos.kml")
    df.to_csv(csv_path, index=False)
    kml.save(kml_path)
    return csv_path, kml_path, labeled_dir, df

# ─────────────────────────────────────────────────────────────────────────────
#  MODE 2 — GeoTIFF (single orthomosaic)
# ─────────────────────────────────────────────────────────────────────────────

def run_geotiff_inspection(tif_path, model_path, output_folder, progress_cb=None):
    """
    Detect anomalies in a GeoTIFF thermal orthomosaic.
    Returns (labeled_img_path, kml_path).
    """
    try:
        import rasterio
        from rasterio.plot import reshape_as_image
    except ImportError:
        raise RuntimeError("rasterio is required for GeoTIFF mode.\n"
                           "Install: pip install rasterio")

    os.makedirs(output_folder, exist_ok=True)
    if progress_cb:
        progress_cb(1, 3, "Reading GeoTIFF…")

    model = YOLO(model_path)

    with rasterio.open(tif_path) as src:
        raw = reshape_as_image(src.read())   # shape (H, W, bands)
        bounds = src.bounds

    # Take first band regardless of bit-depth, normalize to uint8
    band0 = raw[:, :, 0] if raw.ndim == 3 else raw
    img_bgr = cv2.cvtColor(to_8bit(band0.astype(np.float32)),
                            cv2.COLOR_GRAY2BGR)

    if progress_cb:
        progress_cb(2, 3, "Running detection…")

    detections = detect_on_image(model, img_bgr)
    draw_boxes(img_bgr, detections)

    labeled_img = os.path.join(output_folder, "labeled_field.png")
    cv2.imwrite(labeled_img, img_bgr)

    # KML ground overlay — reference by relative path
    kml    = simplekml.Kml()
    ground = kml.newgroundoverlay(name="Thermal Field — Anomalies")
    ground.icon.href         = "labeled_field.png"
    ground.latlonbox.north   = bounds.top
    ground.latlonbox.south   = bounds.bottom
    ground.latlonbox.east    = bounds.right
    ground.latlonbox.west    = bounds.left
    kml_path = os.path.join(output_folder, "thermal_overlay.kml")
    kml.save(kml_path)

    if progress_cb:
        progress_cb(3, 3, "Done")
    return labeled_img, kml_path

# ─────────────────────────────────────────────────────────────────────────────
#  MODE 3 — AUTO-LABEL (build YOLO training dataset)
# ─────────────────────────────────────────────────────────────────────────────

def run_autolabel(input_folder, model_path, output_dataset,
                  train_ratio=0.7, val_ratio=0.2, progress_cb=None):
    """
    Use an existing model to auto-label raw images and split into
    train / val / test folders in YOLO format.
    """
    model  = YOLO(model_path)
    images = [f for f in os.listdir(input_folder)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(images)
    n = len(images)
    if n == 0:
        raise RuntimeError("No images found in input folder.")

    t1 = int(train_ratio * n)
    t2 = int((train_ratio + val_ratio) * n)
    splits = {"train": images[:t1], "val": images[t1:t2], "test": images[t2:]}

    def yolo_bbox(x1, y1, x2, y2, iw, ih):
        xc = (x1+x2)/2/iw;  yc = (y1+y2)/2/ih
        bw = (x2-x1)/iw;    bh = (y2-y1)/ih
        return xc, yc, bw, bh

    total = n
    done  = 0
    for split, flist in splits.items():
        img_out = os.path.join(output_dataset, "images", split)
        lbl_out = os.path.join(output_dataset, "labels", split)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for fname in flist:
            done += 1
            if progress_cb:
                progress_cb(done, total, fname)
            src = os.path.join(input_folder, fname)
            img = cv2.imread(src)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            detections = detect_on_image(model, img)
            lines = []
            for (x1,y1,x2,y2,label) in detections:
                cls_id = ALL_LABELS.index(label) if label in ALL_LABELS else 0
                xc,yc,bw,bh = yolo_bbox(x1,y1,x2,y2,iw,ih)
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            shutil.copy(src, os.path.join(img_out, fname))
            txt = os.path.splitext(fname)[0] + ".txt"
            with open(os.path.join(lbl_out, txt), "w") as fh:
                fh.write("\n".join(lines))

    # write data.yaml
    yaml_path = os.path.join(output_dataset, "data.yaml")
    with open(yaml_path, "w") as fh:
        fh.write(f"train: {os.path.join(output_dataset,'images','train')}\n")
        fh.write(f"val:   {os.path.join(output_dataset,'images','val')}\n")
        fh.write(f"test:  {os.path.join(output_dataset,'images','test')}\n\n")
        fh.write(f"nc: {len(ALL_LABELS)}\n")
        fh.write(f"names: {ALL_LABELS}\n")
    return yaml_path

# ─────────────────────────────────────────────────────────────────────────────
#  MODE 4 — TRAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────

def run_training(base_model_path, data_yaml_path, epochs, imgsz, batch,
                 output_dir, progress_cb=None):
    """
    Fine-tune a YOLO model.  Runs in the calling thread (wrap in threading.Thread).
    """
    if progress_cb:
        progress_cb(0, 1, "Loading model…")
    model = YOLO(base_model_path)
    model.train(
        data          = data_yaml_path,
        epochs        = epochs,
        imgsz         = imgsz,
        batch         = batch,
        device        = 0 if torch.cuda.is_available() else "cpu",
        optimizer     = "SGD",
        multi_scale   = True,
        patience      = 20,
        lr0           = 0.0025,
        lrf           = 0.01,
        momentum      = 0.937,
        weight_decay  = 0.0005,
        warmup_epochs = 3.0,
        warmup_momentum = 0.8,
        warmup_bias_lr  = 0.1,
        save          = True,
        save_period   = 5,
        plots         = True,
        project       = output_dir,
        name          = "solar_train",
    )
    if progress_cb:
        progress_cb(1, 1, "Training complete")

# ─────────────────────────────────────────────────────────────────────────────
#  PDF REPORT
# ─────────────────────────────────────────────────────────────────────────────

def generate_pdf_report(csv_path, labeled_dir, pdf_path,
                        logo_path=None, contact_info=None):
    df = pd.read_csv(csv_path)
    doc = SimpleDocTemplate(pdf_path, pagesize=A4,
                            rightMargin=36, leftMargin=36,
                            topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    sn = ParagraphStyle("N", parent=styles["BodyText"], fontSize=9,
                        textColor=colors.black)
    ss = ParagraphStyle("S", parent=styles["BodyText"], fontSize=8,
                        textColor=colors.darkgrey)

    elems = []

    # ── Header ────────────────────────────────────────────────────────────
    logo_rl = None
    if logo_path and os.path.exists(logo_path):
        try:
            pil = Image.open(logo_path); pil.thumbnail((120, 50))
            bio = BytesIO(); pil.save(bio, "PNG"); bio.seek(0)
            logo_rl = RLImage(logo_path, width=120, height=50)
        except Exception:
            pass

    left_cell  = [logo_rl or Paragraph("<b>Solar Inspector</b>", styles["Heading2"])]
    right_cell = Paragraph(
        f"<b>Solar Inspection Report</b><br/>"
        f"{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        styles["Heading3"])
    hdr = Table([[left_cell, right_cell]], colWidths=[200, 320])
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#2B2B2B")),
        ("TEXTCOLOR",  (0,0), (-1,-1), colors.white),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
    ]))
    elems += [hdr, Spacer(1, 12)]

    # ── Summary ───────────────────────────────────────────────────────────
    total_a = 0
    for c in df["pin_title"].astype(str):
        for part in c.split("|"):
            if ":" in part:
                try: total_a += int(part.split(":")[-1].strip())
                except: pass
    elems.append(Paragraph(
        f"<b>Summary:</b> {len(df)} images with anomalies "
        f"• {total_a} anomalies detected", sn))
    elems.append(Spacer(1, 8))

    # ── Table ─────────────────────────────────────────────────────────────
    tw, th = 60, 45
    rows = [["Thumb", "Filename", "Lat", "Lon", "Anomalies", "Time"]]
    for _, row in df.iterrows():
        fname     = str(row["filename"])
        candidate = os.path.join(labeled_dir, fname)
        thumb_rl  = ""
        if os.path.exists(candidate):
            try:
                pil = Image.open(candidate); pil.thumbnail((tw, th))
                bio = BytesIO(); pil.save(bio, "JPEG"); bio.seek(0)
                thumb_rl = RLImage(ImageReader(bio), width=tw, height=th)
            except Exception:
                pass
        rows.append([thumb_rl, fname,
                     str(row.get("latitude",  "")),
                     str(row.get("longitude", "")),
                     str(row.get("pin_title", "")),
                     str(row.get("capture_time", ""))])

    tbl = Table(rows, colWidths=[70,130,70,70,130,80], repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0),  colors.HexColor("#3B3B3B")),
        ("TEXTCOLOR",  (0,0), (-1,0),  colors.white),
        ("TEXTCOLOR",  (0,1), (-1,-1), colors.black),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ("GRID",       (0,0), (-1,-1), 0.25, colors.grey),
        ("FONTSIZE",   (0,0), (-1,-1), 8),
        ("LEFTPADDING", (0,0),(-1,-1), 4),
        ("RIGHTPADDING",(0,0),(-1,-1), 4),
        ("TOPPADDING",  (0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    elems += [tbl, Spacer(1, 20)]

    # ── Footer ────────────────────────────────────────────────────────────
    if contact_info:
        foot = (f"Company: {contact_info.get('company','-')}  |  "
                f"Email: {contact_info.get('email','-')}  |  "
                f"Phone: {contact_info.get('phone','-')}")
    else:
        foot = "Solar Inspector — automated thermal anomaly detection"
    elems.append(Paragraph(foot, ss))
    doc.build(elems)

# ─────────────────────────────────────────────────────────────────────────────
#  FOLIUM MAP
# ─────────────────────────────────────────────────────────────────────────────

def build_folium_map(df, output_path):
    coords = df[["latitude","longitude"]].dropna()
    if coords.empty:
        return None
    center = [coords["latitude"].mean(), coords["longitude"].mean()]
    m = folium.Map(location=center, zoom_start=17,
                   tiles="Esri.WorldImagery", attr="Esri")
    for _, row in df.iterrows():
        try:
            lat, lon = float(row["latitude"]), float(row["longitude"])
        except Exception:
            continue
        popup = folium.Popup(
            f"<b>{row['filename']}</b><br>{row.get('pin_title','')}", max_width=300)
        folium.Marker(
            [lat, lon], popup=popup,
            icon=folium.Icon(color="red", icon="solar-panel", prefix="fa")
        ).add_to(m)
    m.save(output_path)
    return output_path

# ─────────────────────────────────────────────────────────────────────────────
#  GUI APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

class SolarInspectorApp(tb.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("Solar Inspector  —  Thermal Anomaly Detector")
        self.geometry("1000x720")
        self.resizable(True, True)

        # State
        self.model_path    = tk.StringVar()
        self.input_path    = tk.StringVar()   # folder, zip, or tif
        self.output_folder = tk.StringVar()
        self.mode          = tk.StringVar(value="jpg")   # jpg|tif|autolabel|train
        self.status_text   = tk.StringVar(value="Ready.")
        self.progress_var  = tk.IntVar(value=0)
        self.log_lines     = []
        self.results       = None   # (csv_path, kml_path, labeled_dir, df)

        # Training extra vars
        self.yaml_path     = tk.StringVar()
        self.epochs_var    = tk.StringVar(value="50")
        self.imgsz_var     = tk.StringVar(value="640")
        self.batch_var     = tk.StringVar(value="8")

        self._build_ui()

    # ── UI CONSTRUCTION ──────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top: mode selector ────────────────────────────────────────────
        mode_fr = ttk.Frame(self)
        mode_fr.pack(fill="x", padx=14, pady=(10,2))
        ttk.Label(mode_fr, text="Mode:", font=("",10,"bold")).pack(side="left")
        for txt, val in [("JPG Folder","jpg"),("GeoTIFF","tif"),
                         ("Auto-Label","autolabel"),("Train Model","train")]:
            ttk.Radiobutton(mode_fr, text=txt, variable=self.mode, value=val,
                            command=self._on_mode_change,
                            bootstyle="toolbutton-outline"
                            ).pack(side="left", padx=6)

        # ── Input fields ──────────────────────────────────────────────────
        top = ttk.LabelFrame(self, text="Inputs", padding=8)
        top.pack(fill="x", padx=14, pady=4)
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="YOLO Model (.pt):").grid(row=0,column=0,sticky="w")
        ttk.Entry(top, textvariable=self.model_path, width=60).grid(
            row=0,column=1,padx=6,sticky="ew")
        ttk.Button(top, text="Browse", bootstyle=PRIMARY,
                   command=self._choose_model).grid(row=0,column=2,padx=4)

        self.input_label = ttk.Label(top, text="Image Folder / ZIP:")
        self.input_label.grid(row=1,column=0,sticky="w",pady=4)
        ttk.Entry(top, textvariable=self.input_path, width=60).grid(
            row=1,column=1,padx=6,sticky="ew")
        ttk.Button(top, text="Browse", bootstyle=PRIMARY,
                   command=self._choose_input).grid(row=1,column=2,padx=4)

        ttk.Label(top, text="Output Folder:").grid(row=2,column=0,sticky="w")
        ttk.Entry(top, textvariable=self.output_folder, width=60).grid(
            row=2,column=1,padx=6,sticky="ew")
        ttk.Button(top, text="Browse", bootstyle=PRIMARY,
                   command=self._choose_output).grid(row=2,column=2,padx=4)

        # Training-specific row (hidden by default)
        self.train_fr = ttk.Frame(top)
        self.train_fr.grid(row=3,column=0,columnspan=3,sticky="ew",pady=(4,0))
        ttk.Label(self.train_fr, text="data.yaml:").pack(side="left")
        ttk.Entry(self.train_fr, textvariable=self.yaml_path, width=30).pack(
            side="left", padx=4)
        ttk.Button(self.train_fr, text="Browse",
                   command=self._choose_yaml).pack(side="left")
        ttk.Label(self.train_fr, text="  Epochs:").pack(side="left")
        ttk.Entry(self.train_fr, textvariable=self.epochs_var, width=5).pack(side="left")
        ttk.Label(self.train_fr, text="  ImgSz:").pack(side="left")
        ttk.Entry(self.train_fr, textvariable=self.imgsz_var, width=5).pack(side="left")
        ttk.Label(self.train_fr, text="  Batch:").pack(side="left")
        ttk.Entry(self.train_fr, textvariable=self.batch_var, width=4).pack(side="left")
        self.train_fr.grid_remove()   # hidden until train mode

        # ── Action buttons ────────────────────────────────────────────────
        act_fr = ttk.Frame(self)
        act_fr.pack(fill="x", padx=14, pady=6)
        ttk.Button(act_fr, text="▶  Run",
                   bootstyle=(SUCCESS, OUTLINE),
                   command=self._start).pack(side="left", padx=(0,6))
        self.map_btn = ttk.Button(act_fr, text="Show Map",
                                  bootstyle=INFO, command=self._open_map,
                                  state="disabled")
        self.map_btn.pack(side="left", padx=4)
        self.pdf_btn = ttk.Button(act_fr, text="PDF Report",
                                  bootstyle=INFO, command=self._generate_pdf,
                                  state="disabled")
        self.pdf_btn.pack(side="left", padx=4)
        self.zip_btn = ttk.Button(act_fr, text="Download ZIP",
                                  bootstyle=SECONDARY, command=self._save_zip,
                                  state="disabled")
        self.zip_btn.pack(side="left", padx=4)

        # ── Progress ──────────────────────────────────────────────────────
        pb_fr = ttk.Frame(self)
        pb_fr.pack(fill="x", padx=14)
        self.pb = ttk.Progressbar(pb_fr, bootstyle="success-striped",
                                  variable=self.progress_var, maximum=100)
        self.pb.pack(fill="x", side="left", expand=True, pady=4)
        ttk.Label(pb_fr, textvariable=self.status_text).pack(side="left", padx=8)

        # ── Log + Summary ─────────────────────────────────────────────────
        bot = ttk.Frame(self)
        bot.pack(fill="both", expand=True, padx=14, pady=8)

        log_fr = ttk.LabelFrame(bot, text="Log", padding=4)
        log_fr.pack(side="left", fill="both", expand=True)
        self.log_box = tk.Text(log_fr, height=20, bg="#1a1a1a", fg="#e0e0e0",
                               font=("Consolas",9), relief="flat")
        sb = ttk.Scrollbar(log_fr, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_box.pack(fill="both", expand=True)

        sum_fr = ttk.LabelFrame(bot, text="Summary", padding=4, width=280)
        sum_fr.pack(side="left", fill="y", padx=(8,0))
        sum_fr.pack_propagate(False)
        self.summary_box = tk.Text(sum_fr, bg="#1a1a1a", fg="#e0e0e0",
                                   font=("Consolas",9), relief="flat", wrap="word")
        self.summary_box.pack(fill="both", expand=True)
        ttk.Separator(sum_fr).pack(fill="x", pady=6)
        ttk.Label(sum_fr, text="Contact", font=("",9,"bold")).pack(anchor="w")
        ttk.Label(sum_fr,
                  text="YOUR_NAME\nYOUR_EMAIL@example.com",
                  justify="left").pack(anchor="w")

    # ── MODE SWITCHING ───────────────────────────────────────────────────────

    def _on_mode_change(self):
        m = self.mode.get()
        if m == "tif":
            self.input_label.config(text="GeoTIFF (.tif):")
        elif m in ("autolabel",):
            self.input_label.config(text="Raw Images Folder:")
        elif m == "train":
            self.input_label.config(text="Base Model (.pt):")
        else:
            self.input_label.config(text="Image Folder / ZIP:")

        if m == "train":
            self.train_fr.grid()
        else:
            self.train_fr.grid_remove()

    # ── BROWSE CALLBACKS ─────────────────────────────────────────────────────

    def _choose_model(self):
        p = filedialog.askopenfilename(filetypes=[("YOLO model","*.pt")])
        if p: self.model_path.set(p)

    def _choose_input(self):
        m = self.mode.get()
        if m == "tif":
            p = filedialog.askopenfilename(filetypes=[("GeoTIFF","*.tif *.tiff")])
        elif m == "jpg":
            # accept folder or ZIP
            choice = messagebox.askquestion(
                "Input type", "Use a ZIP file?\n(No = select a folder)")
            if choice == "yes":
                p = filedialog.askopenfilename(filetypes=[("ZIP","*.zip")])
            else:
                p = filedialog.askdirectory()
        else:
            p = filedialog.askdirectory()
        if p: self.input_path.set(p)

    def _choose_output(self):
        p = filedialog.askdirectory()
        if p: self.output_folder.set(p)

    def _choose_yaml(self):
        p = filedialog.askopenfilename(filetypes=[("YAML","*.yaml *.yml")])
        if p: self.yaml_path.set(p)

    # ── LOGGING (thread-safe) ────────────────────────────────────────────────

    def _log(self, msg):
        self.after(0, self._log_ui, msg)

    def _log_ui(self, msg):
        ts   = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.log_box.insert("end", line + "\n")
        self.log_box.see("end")
        self.log_lines.append(line)

    def _set_summary(self, text):
        self.after(0, self._set_summary_ui, text)

    def _set_summary_ui(self, text):
        self.summary_box.delete("1.0", "end")
        self.summary_box.insert("end", text)

    def _set_progress(self, cur, total, fname):
        pct = int(cur / total * 100)
        self.after(0, self.progress_var.set, pct)
        self.after(0, self.status_text.set, f"{fname}  ({cur}/{total})")
        if cur % max(1, total//20) == 0:
            self._log(f"Processed {cur}/{total}: {fname}")

    def _enable_result_buttons(self):
        self.after(0, self._enable_result_buttons_ui)

    def _enable_result_buttons_ui(self):
        for btn in (self.map_btn, self.pdf_btn, self.zip_btn):
            btn.config(state="normal")

    # ── START ────────────────────────────────────────────────────────────────

    def _start(self):
        mode    = self.mode.get()
        model_p = self.model_path.get().strip()
        inp     = self.input_path.get().strip()
        out     = self.output_folder.get().strip()

        if mode == "train":
            self._start_training(); return

        if not model_p:
            messagebox.showerror("Missing", "Please select a YOLO model (.pt).")
            return
        if not inp:
            messagebox.showerror("Missing", "Please select an input path.")
            return
        if not out:
            messagebox.showerror("Missing", "Please select an output folder.")
            return

        job_out = os.path.join(out, f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(job_out, exist_ok=True)

        self.progress_var.set(0)
        self.status_text.set("Starting…")
        self.results = None
        for btn in (self.map_btn, self.pdf_btn, self.zip_btn):
            btn.config(state="disabled")

        threading.Thread(target=self._worker,
                         args=(mode, model_p, inp, job_out),
                         daemon=True).start()

    def _worker(self, mode, model_p, inp, job_out):
        tmp_dir = None
        try:
            self._log(f"Mode: {mode} | Input: {inp}")

            if mode == "jpg":
                # accept folder or ZIP
                if inp.lower().endswith(".zip"):
                    self._log("Extracting ZIP…")
                    tmp_dir = unzip_to_temp(inp)
                    photo_dir = tmp_dir
                else:
                    photo_dir = inp

                csv_p, kml_p, lbl_dir, df = run_jpg_inspection(
                    photo_dir, model_p, job_out, self._set_progress)
                self.results = (csv_p, kml_p, lbl_dir, df)
                n_img  = len(df)
                n_anom = sum(
                    sum(int(x.split(":")[-1]) for x in r.split("|") if ":" in x)
                    for r in df["pin_title"].astype(str))
                self._set_summary(
                    f"Images with anomalies : {n_img}\n"
                    f"Total anomalies found : {n_anom}\n"
                    f"Output folder         : {job_out}\n"
                    f"CSV  : {os.path.basename(csv_p)}\n"
                    f"KML  : {os.path.basename(kml_p)}")
                self._enable_result_buttons()

            elif mode == "tif":
                lbl_img, kml_p = run_geotiff_inspection(
                    inp, model_p, job_out, self._set_progress)
                self._set_summary(
                    f"Labeled image : {os.path.basename(lbl_img)}\n"
                    f"KML overlay   : {os.path.basename(kml_p)}\n"
                    f"Open KML in Google Earth to view georeferenced overlay.")

            elif mode == "autolabel":
                yaml_p = run_autolabel(
                    inp, model_p, job_out,
                    progress_cb=self._set_progress)
                self._set_summary(
                    f"Dataset created at:\n{job_out}\n\n"
                    f"data.yaml: {yaml_p}\n\n"
                    f"Now switch to 'Train Model' mode to fine-tune.")

            self.after(0, self.progress_var.set, 100)
            self.after(0, self.status_text.set, "Completed ✓")
            self._log("Done.")

        except Exception as e:
            self._log(f"ERROR: {e}")
            self.after(0, messagebox.showerror, "Error", str(e))
            self.after(0, self.status_text.set, "Error")
        finally:
            if tmp_dir:
                try: shutil.rmtree(tmp_dir)
                except: pass

    # ── TRAINING ─────────────────────────────────────────────────────────────

    def _start_training(self):
        base   = self.model_path.get().strip()
        yaml   = self.yaml_path.get().strip()
        out    = self.output_folder.get().strip()
        if not base or not yaml or not out:
            messagebox.showerror(
                "Missing", "Please fill in Model, data.yaml and Output Folder.")
            return
        try:
            epochs = int(self.epochs_var.get())
            imgsz  = int(self.imgsz_var.get())
            batch  = int(self.batch_var.get())
        except ValueError:
            messagebox.showerror("Invalid", "Epochs, ImgSz and Batch must be integers.")
            return

        self.progress_var.set(0)
        self.status_text.set("Training…")

        def _train():
            try:
                self._log("Starting training…")
                run_training(base, yaml, epochs, imgsz, batch, out,
                             self._set_progress)
                self.after(0, self.status_text.set, "Training complete ✓")
                self.after(0, self.progress_var.set, 100)
                self._log("Training finished. Check the output folder for weights.")
            except Exception as e:
                self._log(f"Training ERROR: {e}")
                self.after(0, messagebox.showerror, "Training Error", str(e))

        threading.Thread(target=_train, daemon=True).start()

    # ── RESULT ACTIONS ───────────────────────────────────────────────────────

    def _open_map(self):
        if not self.results:
            return
        csv_p, kml_p, lbl_dir, df = self.results
        map_path = os.path.join(os.path.dirname(csv_p), "map.html")
        result   = build_folium_map(df, map_path)
        if result:
            webbrowser.open(map_path)
        else:
            messagebox.showinfo("No GPS data",
                                "No geolocated anomalies found.")

    def _generate_pdf(self):
        if not self.results:
            return
        csv_p, kml_p, lbl_dir, df = self.results
        save_p = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            initialfile="inspection_report.pdf",
            filetypes=[("PDF","*.pdf")])
        if not save_p:
            return
        try:
            contact = {"company":"Solar Vision Systems",
                       "email":"support@solarvision.ai",
                       "phone":"+1 555 123 4567"}
            logo = resource_path(os.path.join("assets","logo.png"))
            generate_pdf_report(csv_p, lbl_dir, save_p,
                                logo if os.path.exists(logo) else None,
                                contact)
            self._log(f"PDF saved: {save_p}")
            messagebox.showinfo("PDF saved", save_p)
        except Exception as e:
            self._log(f"PDF error: {e}")
            messagebox.showerror("PDF Error", str(e))

    def _save_zip(self):
        if not self.results:
            return
        csv_p, kml_p, lbl_dir, df = self.results
        save_p = filedialog.asksaveasfilename(
            defaultextension=".zip",
            initialfile="inspection_report.zip",
            filetypes=[("ZIP","*.zip")])
        if not save_p:
            return
        try:
            with zipfile.ZipFile(save_p, "w", zipfile.ZIP_DEFLATED) as z:
                z.write(csv_p, os.path.basename(csv_p))
                z.write(kml_p, os.path.basename(kml_p))
                for f in os.listdir(lbl_dir):
                    z.write(os.path.join(lbl_dir, f),
                            os.path.join("labeled_anomalies", f))
            self._log(f"ZIP saved: {save_p}")
            messagebox.showinfo("Saved", save_p)
        except Exception as e:
            self._log(f"ZIP error: {e}")
            messagebox.showerror("ZIP Error", str(e))


# ─────────────────────────────────────────────────────────────────────────────
#  CLI ENTRY POINT  (optional — for headless / server use)
# ─────────────────────────────────────────────────────────────────────────────

def cli_main():
    p = argparse.ArgumentParser(description="Solar Inspector — CLI mode")
    sub = p.add_subparsers(dest="cmd")

    # jpg
    s = sub.add_parser("jpg", help="Inspect JPG folder")
    s.add_argument("--model",  required=True)
    s.add_argument("--input",  required=True, help="Folder or ZIP")
    s.add_argument("--output", required=True)

    # tif
    s = sub.add_parser("tif", help="Inspect GeoTIFF")
    s.add_argument("--model",  required=True)
    s.add_argument("--input",  required=True, help=".tif file")
    s.add_argument("--output", required=True)

    # autolabel
    s = sub.add_parser("autolabel", help="Auto-label dataset")
    s.add_argument("--model",  required=True)
    s.add_argument("--input",  required=True, help="Raw images folder")
    s.add_argument("--output", required=True, help="Dataset output folder")

    # train
    s = sub.add_parser("train", help="Fine-tune YOLO")
    s.add_argument("--model",  required=True, help="Base .pt file")
    s.add_argument("--yaml",   required=True, help="data.yaml path")
    s.add_argument("--output", required=True)
    s.add_argument("--epochs", type=int, default=50)
    s.add_argument("--imgsz",  type=int, default=640)
    s.add_argument("--batch",  type=int, default=8)

    args = p.parse_args()

    def progress(cur, tot, fname):
        print(f"  [{cur}/{tot}] {fname}", end="\r")

    if args.cmd == "jpg":
        inp = args.input
        if inp.lower().endswith(".zip"):
            tmp = unzip_to_temp(inp); inp = tmp
        else:
            tmp = None
        csv_p, kml_p, _, df = run_jpg_inspection(
            inp, args.model, args.output, progress)
        if tmp: shutil.rmtree(tmp)
        print(f"\nDone. CSV: {csv_p}  KML: {kml_p}")

    elif args.cmd == "tif":
        lbl, kml_p = run_geotiff_inspection(
            args.input, args.model, args.output, progress)
        print(f"\nDone. Labeled: {lbl}  KML: {kml_p}")

    elif args.cmd == "autolabel":
        yaml_p = run_autolabel(args.input, args.model, args.output,
                               progress_cb=progress)
        print(f"\nDataset ready. data.yaml: {yaml_p}")

    elif args.cmd == "train":
        run_training(args.model, args.yaml,
                     args.epochs, args.imgsz, args.batch,
                     args.output, progress)
        print("\nTraining complete.")
    else:
        p.print_help()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # headless CLI if arguments are provided
        cli_main()
    else:
        # GUI mode
        try:
            from multiprocessing import freeze_support
            freeze_support()
        except ImportError:
            pass
        app = SolarInspectorApp()
        app.mainloop()
