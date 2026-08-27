import os
import sys
import base64
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

# === Imaging / ML ===
import cv2
import exifread
import pandas as pd
import simplekml
from ultralytics import YOLO

# GeoTIFF support
import rasterio
from rasterio.plot import reshape_as_image
import numpy as np


# ---------------------------
# Helpers
# ---------------------------
def resource_path(relative_path: str) -> str:
    """Get absolute path for dev & PyInstaller .exe"""
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


def dms_to_dd(dms_tag, ref):
    """Convert EXIF GPS format to decimal degrees"""
    dms = dms_tag.values
    degrees = float(dms[0].num) / float(dms[0].den)
    minutes = float(dms[1].num) / float(dms[1].den)
    seconds = float(dms[2].num) / float(dms[2].den)
    dd = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ["S", "W"]:
        dd *= -1
    return dd


# ---------- Color groups (same as your original) ----------
GROUP_COLORS = {
    "HotSpot": (0, 255, 255),        # Cyan
    "ByPassed": (0, 255, 0),         # Green
    "Diode": (255, 0, 255),          # Purple
    "Shadow": (255, 255, 0),         # Yellow
    "StringOpenCircuit": (255, 165, 0) # Orange
}

LABEL_GROUPS = {
    "MultiHotSpot": "HotSpot",
    "SingleHotSpot": "HotSpot",
    "MultiByPassed": "ByPassed",
    "SingleByPassed": "ByPassed",
    "SingleDiode": "Diode",
    "MultiDiode": "Diode",
    "Shadow": "Shadow",
    "StringOpenCircuit": "StringOpenCircuit",
}


# ==========================================================
# YOLO load (bundled model) — change this filename if needed
# ==========================================================
DEFAULT_MODEL_NAME = "pv_anomaly_yolo11s.pt"  # The model provided/attached


def load_model(custom_path: str | None = None):
    path = resource_path(custom_path or DEFAULT_MODEL_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {path}\nPlace '{DEFAULT_MODEL_NAME}' next to the .py/.exe or choose a custom model path.")
    return YOLO(path)


# ---------------------------
# Mode A: JPG folder -> EXIF pins KML (your original flow)
# ---------------------------
def run_detection(photo_folder, model_path, output_folder, progress_callback=None):
    os.makedirs(output_folder, exist_ok=True)
    labeled_dir = os.path.join(output_folder, "labeled_anomalies")
    os.makedirs(labeled_dir, exist_ok=True)

    model = YOLO(model_path)
    kml = simplekml.Kml()
    csv_data = []

    image_files = [f for f in os.listdir(photo_folder)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))]

    total = len(image_files)
    for idx, filename in enumerate(image_files, start=1):
        if progress_callback:
            progress_callback(idx, total, filename)

        image_path = os.path.join(photo_folder, filename)
        with open(image_path, 'rb') as f:
            tags = exifread.process_file(f, details=False)

        try:
            lat = dms_to_dd(tags['GPS GPSLatitude'], tags['GPS GPSLatitudeRef'].printable)
            lon = dms_to_dd(tags['GPS GPSLongitude'], tags['GPS GPSLongitudeRef'].printable)
        except KeyError:
            continue

        altitude = None
        if 'GPS GPSAltitude' in tags:
            alt_value = tags['GPS GPSAltitude'].values[0]
            altitude = float(alt_value.num) / float(alt_value.den)

        capture_time = str(tags.get('EXIF DateTimeOriginal', ''))
        original_img = cv2.imread(image_path)
        if original_img is None:
            continue

        gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        results = model.predict(source=gray_3ch, conf=0.35, save=False, verbose=False)
        anomaly_counts = {k: 0 for k in label_groups.keys()}

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = results[0].names[cls_id]
            if label not in anomaly_counts:
                continue

            anomaly_counts[label] += 1
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            group = label_groups[label]
            color = group_colors.get(group, (255, 255, 255))

            cv2.rectangle(original_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(original_img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if sum(anomaly_counts.values()) == 0:
            continue

        out_path = os.path.join(labeled_dir, filename)
        cv2.imwrite(out_path, original_img)

        # ---- Embed image in base64 for KML popup ----
        with open(out_path, "rb") as img_file:
            encoded = base64.b64encode(img_file.read()).decode('utf-8')
        img_tag = f'<img src="data:image/jpeg;base64,{encoded}" width="400">'

        # ---- Build anomaly summary ----
        pin_title = " | ".join([f"{k}: {v}" for k, v in anomaly_counts.items() if v > 0])
        csv_data.append({
            'filename': filename,
            'latitude': lat,
            'longitude': lon,
            'altitude_m': altitude,
            'capture_time': capture_time,
            'pin_title': pin_title
        })

        # ---- KML description with HTML and metadata ----
        desc = f"""<![CDATA[
        {img_tag}<br>
        <b>{pin_title}</b><br>
        <b>Altitude:</b> {altitude} m<br>
        <b>Time:</b> {capture_time}<br>
        ]]>
        """

        kml.newpoint(name=filename, coords=[(lon, lat)], description=desc)

    # ---- Save outputs ----
    csv_path = os.path.join(output_folder, "anomaly_metadata.csv")
    kml_path = os.path.join(output_folder, "anomaly_photos.kml")
    pd.DataFrame(csv_data).to_csv(csv_path, index=False)
    kml.save(kml_path)

    return csv_path, kml_path, labeled_dir, csv_data



# ---------------------------
# Mode B: GeoTIFF -> GroundOverlay KML (field overlay)
# ---------------------------

def run_detection_geotiff_overlay(tif_path: str, model_path: str | None):
    output_folder = os.path.dirname(tif_path)
    output_img = os.path.join(output_folder, "labeled_field.png")
    output_kml = os.path.join(output_folder, "thermal_overlay.kml")

    model = load_model(model_path)

    # Read GeoTIFF
    with rasterio.open(tif_path) as src:
        arr = reshape_as_image(src.read())  # (H, W) or (H, W, C)
        bounds = src.bounds

    # Ensure white-hot single band -> 3ch
    if arr.ndim == 2:
        white_hot = arr
    elif arr.shape[2] == 1:
        white_hot = arr[:, :, 0]
    else:
        # multi-band: take band-1 as thermal (adjust if needed)
        white_hot = arr[:, :, 0]

    # Normalize for better contrast (0..255) and convert to uint8
    white_hot = cv2.normalize(white_hot, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Convert to 3-channel for YOLO
    img_bgr = cv2.cvtColor(white_hot, cv2.COLOR_GRAY2BGR)

    # Detect
    results = model.predict(source=img_bgr, conf=0.40, save=False, verbose=False)

    # Draw boxes (single color; adjust by LABEL_GROUPS if your model uses same labels)
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = results[0].names[cls_id]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

        # If label mapped, use group color; else red
        group = LABEL_GROUPS.get(label)
        color = GROUP_COLORS.get(group, (0, 0, 255))
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img_bgr, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(output_img, img_bgr)

    # KML GroundOverlay
    kml = simplekml.Kml()
    ground = kml.newgroundoverlay(name="WhiteHot Thermal Field with Anomalies")
    ground.icon.href = output_img  # keep alongside KML for portability
    ground.latlonbox.north = bounds.top
    ground.latlonbox.south = bounds.bottom
    ground.latlonbox.east = bounds.right
    ground.latlonbox.west = bounds.left
    kml.save(output_kml)

    return output_img, output_kml


# ---------------------------
# GUI
# ---------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Solar Thermal Anomaly Desktop App")
        self.geometry("720x300")

        # Tabs for two modes
        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True)

        # ---- Tab 1: JPG folder -> EXIF pins ----
        frame1 = ttk.Frame(nb)
        nb.add(frame1, text="JPG Folder (EXIF pins)")

        self.model_var1 = tk.StringVar(value="")  # optional custom model
        self.folder_var = tk.StringVar()

        ttk.Label(frame1, text="(Optional) Custom YOLO Model .pt:").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(frame1, textvariable=self.model_var1, width=56).grid(row=0, column=1, padx=8)
        ttk.Button(frame1, text="Browse", command=self.choose_model1).grid(row=0, column=2, padx=8)

        ttk.Label(frame1, text="Photo Folder (.jpg with GPS EXIF):").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(frame1, textvariable=self.folder_var, width=56).grid(row=1, column=1, padx=8)
        ttk.Button(frame1, text="Browse", command=self.choose_folder).grid(row=1, column=2, padx=8)

        ttk.Button(frame1, text="Run Detection", command=self.start_jpg_mode).grid(row=2, column=0, columnspan=3, pady=14)

        # ---- Tab 2: GeoTIFF -> GroundOverlay ----
        frame2 = ttk.Frame(nb)
        nb.add(frame2, text="GeoTIFF Overlay (Google Earth)")

        self.model_var2 = tk.StringVar(value="")  # optional custom model
        self.tif_var = tk.StringVar()

        ttk.Label(frame2, text="(Optional) Custom YOLO Model .pt:").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(frame2, textvariable=self.model_var2, width=56).grid(row=0, column=1, padx=8)
        ttk.Button(frame2, text="Browse", command=self.choose_model2).grid(row=0, column=2, padx=8)

        ttk.Label(frame2, text="GeoTIFF (.tif):").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(frame2, textvariable=self.tif_var, width=56).grid(row=1, column=1, padx=8)
        ttk.Button(frame2, text="Browse", command=self.choose_tif).grid(row=1, column=2, padx=8)

        ttk.Button(frame2, text="Run Detection", command=self.start_tif_mode).grid(row=2, column=0, columnspan=3, pady=14)

        # Footer hint
        ttk.Label(self, text=f"Bundled model default: {DEFAULT_MODEL_NAME} (auto-loaded via resource_path)").pack(pady=4)

    # --- browse handlers ---
    def choose_model1(self):
        p = filedialog.askopenfilename(filetypes=[("YOLO model", "*.pt")])
        if p: self.model_var1.set(p)

    def choose_model2(self):
        p = filedialog.askopenfilename(filetypes=[("YOLO model", "*.pt")])
        if p: self.model_var2.set(p)

    def choose_folder(self):
        p = filedialog.askdirectory()
        if p: self.folder_var.set(p)

    def choose_tif(self):
        p = filedialog.askopenfilename(filetypes=[("GeoTIFF", "*.tif;*.tiff")])
        if p: self.tif_var.set(p)

    # --- run handlers ---
    def start_jpg_mode(self):
        folder = self.folder_var.get()
        if not folder:
            messagebox.showerror("Error", "Please select the photo folder (.jpg with GPS EXIF).")
            return
        try:
            run_detection_jpg_exif(folder, self.model_var1.get() or None)
            messagebox.showinfo("Done", f"Detection completed!\nOutputs saved next to your data folder.")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def start_tif_mode(self):
        tif = self.tif_var.get()
        if not tif:
            messagebox.showerror("Error", "Please select a GeoTIFF (.tif).")
            return
        try:
            out_img, out_kml = run_detection_geotiff_overlay(tif, self.model_var2.get() or None)
            messagebox.showinfo("Done", f"Created:\n{out_img}\n{out_kml}\n\nOpen the KML in Google Earth.")
        except Exception as e:
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    app = App()
    app.mainloop()
