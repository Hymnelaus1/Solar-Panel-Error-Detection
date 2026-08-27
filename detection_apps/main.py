# solar_inspector.py
import os
import sys
import zipfile
import tempfile
import shutil
import base64
import threading
import math
from io import BytesIO
from datetime import datetime

import cv2
import exifread
import pandas as pd
import simplekml
import folium
import webbrowser
from PIL import Image

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# ttkbootstrap for dark theme
import ttkbootstrap as tb
from ttkbootstrap.constants import *

# PDF
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

# YOLO
from ultralytics import YOLO

# ---------------------------
# Utilities & EXIF helpers
# ---------------------------
def resource_path(relative_path):
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


def dms_to_dd(dms_tag, ref):
    """Convert EXIF GPS DMS to decimal degrees."""
    dms = dms_tag.values
    degrees = float(dms[0].num) / float(dms[0].den)
    minutes = float(dms[1].num) / float(dms[1].den)
    seconds = float(dms[2].num) / float(dms[2].den)
    dd = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ['S', 'W']:
        dd *= -1
    return dd


def unzip_to_temp(zip_path):
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(tmp)
    return tmp


# ---------------------------
# Tiling helpers
# ---------------------------
def calculate_overlap(image_width, image_height, tile_size=640, max_overlap=300):
    max_dim = max(image_width, image_height)
    # heuristic: larger images -> more overlap (bounded)
    scale_ratio = max_dim / tile_size
    overlap = int(tile_size * 0.25 * min(scale_ratio / 5.0, 1.0))
    return min(overlap, max_overlap)


def split_image(image, tile_size=960, overlap=0):
    h, w = image.shape[:2]
    tiles = []
    positions = []
    stride = max(tile_size - overlap, 1)
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            x_end = min(x + tile_size, w)
            y_end = min(y + tile_size, h)
            tile = image[y:y_end, x:x_end].copy()
            tiles.append(tile)
            positions.append((x, y))
            if x_end == w and y_end == h:
                # reached corner - no more tiles needed in that row/column
                pass
    return tiles, positions


# ---------------------------
# Label groups & colors
# ---------------------------
LABEL_GROUPS = {
    "MultiHotSpot": "HotSpot",
    "SingleHotSpot": "HotSpot",
    "MultiByPassed": "ByPassed",
    "SingleByPassed": "ByPassed",
    "SingleDiode": "Diode",
    "MultiDiode": "Diode",
    "Shadow": "Shadow",
    "StringOpenCircuit": "StringOpenCircuit"
}

GROUP_COLORS = {
    "HotSpot": (0, 255, 255),
    "ByPassed": (0, 255, 0),
    "Diode": (255, 0, 255),
    "Shadow": (255, 255, 0),
    "StringOpenCircuit": (255, 165, 0)
}

# ---------------------------
# Detection core
# ---------------------------
def run_detection(photo_folder, model_path, output_folder, progress_cb=None, tile_threshold=2000):
    """
    photo_folder: directory with images
    model_path: .pt file
    output_folder: where to save results
    progress_cb: function(current_index, total, filename)
    tile_threshold: if max dimension > threshold, use tiling
    """
    os.makedirs(output_folder, exist_ok=True)
    labeled_dir = os.path.join(output_folder, "labeled_anomalies")
    os.makedirs(labeled_dir, exist_ok=True)

    # load model once
    model = YOLO(model_path)

    kml = simplekml.Kml()
    csv_rows = []

    # gather image files
    images = [f for f in os.listdir(photo_folder) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))]
    total = len(images)
    if total == 0:
        raise RuntimeError("No images found in the selected folder.")

    for idx, fname in enumerate(images, start=1):
        if progress_cb:
            progress_cb(idx, total, fname)

        img_path = os.path.join(photo_folder, fname)
        # read EXIF
        try:
            with open(img_path, "rb") as fh:
                tags = exifread.process_file(fh, details=False)
        except Exception:
            tags = {}

        try:
            lat = dms_to_dd(tags['GPS GPSLatitude'], tags['GPS GPSLatitudeRef'].printable)
            lon = dms_to_dd(tags['GPS GPSLongitude'], tags['GPS GPSLongitudeRef'].printable)
        except Exception:
            lat = None
            lon = None

        altitude = None
        if 'GPS GPSAltitude' in tags:
            try:
                alt_val = tags['GPS GPSAltitude'].values[0]
                altitude = float(alt_val.num) / float(alt_val.den)
            except Exception:
                altitude = None

        capture_time = str(tags.get('EXIF DateTimeOriginal', ''))

        img = cv2.imread(img_path)
        if img is None:
            continue

        need_tiling = max(img.shape[0], img.shape[1]) > tile_threshold
        tiles = [(img, 0, 0)]
        if need_tiling:
            overlap = calculate_overlap(img.shape[1], img.shape[0], tile_size=640)
            tile_size = 640
            t_tiles, positions = split_image(img, tile_size=tile_size, overlap=overlap)
            tiles = [(t, x, y) for t, (x, y) in zip(t_tiles, positions)]

        anomaly_counts = {k: 0 for k in LABEL_GROUPS.keys()}
        # accumulate boxes and offsets to draw on original
        boxes_to_draw = []

        for tile_img, x_off, y_off in tiles:
            # convert to white-hot grayscale three channels (if image is thermal grayscale)
            try:
                gray = cv2.cvtColor(tile_img, cv2.COLOR_BGR2GRAY)
                src_for_model = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            except Exception:
                src_for_model = tile_img

            results = model.predict(source=src_for_model, conf=0.35, save=False, verbose=False)
            if len(results) == 0:
                continue
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                label = results[0].names[cls_id]
                if label not in anomaly_counts:
                    # unknown label: still record as generic anomaly
                    anomaly_counts.setdefault(label, 0)
                anomaly_counts[label] += 1
                coords = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = coords
                boxes_to_draw.append((x1 + x_off, y1 + y_off, x2 + x_off, y2 + y_off, label))

        if sum(anomaly_counts.values()) == 0:
            # skip images without detected anomalies
            continue

        # draw on original image
        for (x1, y1, x2, y2, label) in boxes_to_draw:
            group = LABEL_GROUPS.get(label, None)
            if group:
                color = GROUP_COLORS.get(group, (255, 255, 255))
            else:
                color = (255, 255, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        out_path = os.path.join(labeled_dir, fname)
        cv2.imwrite(out_path, img)

        # embed image into KML with base64
        with open(out_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        img_tag = f'<img src="data:image/jpeg;base64,{encoded}" width="400">'

        pin_title = " | ".join([f"{k}: {v}" for k, v in anomaly_counts.items() if v > 0])

        csv_rows.append({
            "filename": fname,
            "latitude": lat,
            "longitude": lon,
            "altitude_m": altitude,
            "capture_time": capture_time,
            "pin_title": pin_title
        })

        desc = f"""<![CDATA[
        {img_tag}<br>
        <b>{pin_title}</b><br>
        <b>Altitude:</b> {altitude} m<br>
        <b>Time:</b> {capture_time}
        ]]>"""

        # if GPS exists, add KML marker
        if lat is not None and lon is not None:
            kml.newpoint(name=fname, coords=[(lon, lat)], description=desc)

    # save CSV and KML
    df = pd.DataFrame(csv_rows)
    csv_path = os.path.join(output_folder, "anomaly_metadata.csv")
    df.to_csv(csv_path, index=False)
    kml_path = os.path.join(output_folder, "anomaly_photos.kml")
    kml.save(kml_path)
    return csv_path, kml_path, labeled_dir, df


# ---------------------------
# PDF Report (ReportLab)
# ---------------------------
def generate_pdf_report(csv_path, labeled_dir, pdf_path, logo_path=None, contact_info=None):
    """
    Create a PDF report with table rows and thumbnails.
    contact_info: dict with 'company', 'email', 'phone'
    """
    df = pd.read_csv(csv_path)
    doc = SimpleDocTemplate(pdf_path, pagesize=A4,
                            rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)

    styles = getSampleStyleSheet()
    styleH = ParagraphStyle('Title', parent=styles['Heading1'], alignment=1, fontSize=18, textColor=colors.white)
    style_normal = ParagraphStyle('Normal', parent=styles['BodyText'], fontSize=9, textColor=colors.white)
    style_small = ParagraphStyle('Small', parent=styles['BodyText'], fontSize=8, textColor=colors.white)

    elements = []

    # Header - dark bar
    # We'll draw a "fake" dark header with a Table
    header_data = []
    logo_img = None
    if logo_path and os.path.exists(logo_path):
        try:
            pil = Image.open(logo_path)
            pil.thumbnail((120, 50))
            bio = BytesIO()
            pil.save(bio, format='PNG')
            bio.seek(0)
            logo_img = ImageReader(bio)
        except Exception:
            logo_img = None

    left = []
    if logo_img:
        left.append(RLImage(logo_path, width=120, height=50))
    else:
        left.append(Paragraph("<b>Solar Inspector</b>", styles['Heading2']))

    right = Paragraph(f"<b>Solar Inspection Report</b><br/>{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", styles['Heading3'])
    header_tbl = Table([[left, right]], colWidths=[200, 320])
    header_tbl.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#2B2B2B')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.white),
        ('INNER_PADDING', (0,0), (-1,-1), 6)
    ]))
    elements.append(header_tbl)
    elements.append(Spacer(1, 12))

    # Summary
    total_images = len(df)
    total_anomalies = 0
    for c in df['pin_title'].astype(str):
        # rough count: sum of numbers in strings
        for part in c.split("|"):
            if ":" in part:
                try:
                    total_anomalies += int(part.split(":")[-1].strip())
                except:
                    pass

    summary_para = Paragraph(f"<b>Summary:</b> {total_images} images with anomalies • {total_anomalies} anomalies detected", style_normal)
    elements.append(summary_para)
    elements.append(Spacer(1, 8))

    # Table headers (we'll include a thumbnail in the first column)
    table_data = [["Thumb", "Filename", "Latitude", "Longitude", "Anomalies", "Time"]]
    # limit thumbnail size
    thumb_w, thumb_h = 60, 45

    for _, row in df.iterrows():
        thumb_path = None
        fname = str(row['filename'])
        candidate = os.path.join(labeled_dir, fname)
        if os.path.exists(candidate):
            thumb_path = candidate
        # create small PIL thumbnail in-memory
        thumb_rl = ""
        if thumb_path:
            try:
                pil = Image.open(thumb_path)
                pil.thumbnail((thumb_w, thumb_h))
                bio = BytesIO()
                pil.save(bio, format='JPEG')
                bio.seek(0)
                thumb_rl = ImageReader(bio)
            except Exception:
                thumb_rl = ""
        table_data.append([thumb_rl, fname, str(row.get('latitude', '')), str(row.get('longitude', '')), str(row.get('pin_title', '')), str(row.get('capture_time', ''))])

    col_widths = [70, 130, 80, 80, 120, 80]
    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    tbl_style = TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3B3B3B')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.25, colors.grey),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
    ])
    tbl.setStyle(tbl_style)
    elements.append(tbl)
    elements.append(Spacer(1, 12))

    # Footer with contact
    contact_text = ""
    if contact_info:
        contact_text = f"Company: {contact_info.get('company','-')}  |  Email: {contact_info.get('email','-')}  |  Phone: {contact_info.get('phone','-')}"
    else:
        contact_text = "Contact support: support@yourcompany.com"

    footer = Paragraph(contact_text, style_small)
    elements.append(Spacer(1, 20))
    elements.append(footer)

    # Build PDF (use black/dark background by drawing rectangles is more complex;
    # here we keep text white on default, but header uses dark background.)
    doc.build(elements)


# ---------------------------
# GUI Application
# ---------------------------
class SolarInspectorApp(tb.Window):
    def __init__(self):
        super().__init__(themename="darkly")  # dark theme
        self.title("Solar Anomaly Inspector")
        self.geometry("900x640")

        # Variables
        self.model_path = tk.StringVar()
        self.zip_path = tk.StringVar()
        self.output_folder = tk.StringVar()
        self.status_text = tk.StringVar(value="Waiting for input...")
        self.progress_var = tk.IntVar(value=0)
        self.log_lines = []

        # Build UI
        self._build_ui()

        # placeholders for results
        self.results = None  # (csv_path, kml_path, labeled_dir, dataframe)

    def _build_ui(self):
        # Top frame - controls
        top = ttk.Frame(self)
        top.pack(fill='x', padx=12, pady=8)

        # Model selection
        ttk.Label(top, text="YOLO Model (.pt):").grid(row=0, column=0, sticky='w')
        ttk.Entry(top, textvariable=self.model_path, width=58).grid(row=0, column=1, padx=6)
        ttk.Button(top, text="Browse", bootstyle=PRIMARY, command=self._choose_model).grid(row=0, column=2, padx=6)

        # ZIP selection
        ttk.Label(top, text="Thermal Images ZIP:").grid(row=1, column=0, sticky='w', pady=6)
        ttk.Entry(top, textvariable=self.zip_path, width=58).grid(row=1, column=1, padx=6)
        ttk.Button(top, text="Browse", bootstyle=PRIMARY, command=self._choose_zip).grid(row=1, column=2, padx=6)

        # Output folder
        ttk.Label(top, text="Output Folder:").grid(row=2, column=0, sticky='w')
        ttk.Entry(top, textvariable=self.output_folder, width=58).grid(row=2, column=1, padx=6)
        ttk.Button(top, text="Browse", bootstyle=PRIMARY, command=self._choose_output).grid(row=2, column=2, padx=6)

        # Start / Inspect row
        controls = ttk.Frame(self)
        controls.pack(fill='x', padx=12, pady=(6, 12))
        ttk.Button(controls, text="🔍  Inspect", bootstyle=(SUCCESS, OUTLINE), command=self._start_inspection).pack(side='left', padx=(0,6))
        ttk.Button(controls, text="Show Map", bootstyle=INFO, command=self._open_map).pack(side='left', padx=6)
        ttk.Button(controls, text="Generate PDF Report", bootstyle=INFO, command=self._generate_pdf).pack(side='left', padx=6)
        ttk.Button(controls, text="Download ZIP Report", bootstyle=SECONDARY, command=self._save_report_zip).pack(side='left', padx=6)

        # Progress bar and status
        status_frame = ttk.Frame(self)
        status_frame.pack(fill='x', padx=12)
        self.pb = ttk.Progressbar(status_frame, bootstyle="success-stripes", variable=self.progress_var, maximum=100)
        self.pb.pack(fill='x', side='left', expand=True, pady=6)
        ttk.Label(status_frame, textvariable=self.status_text).pack(side='left', padx=8)

        # Log box and preview
        bottom = ttk.Frame(self)
        bottom.pack(fill='both', expand=True, padx=12, pady=10)

        # Left: logs
        left = ttk.Frame(bottom)
        left.pack(side='left', fill='both', expand=True)
        ttk.Label(left, text="Log").pack(anchor='w')
        self.log_box = tk.Text(left, height=18, bg="#1E1E1E", fg="#EDEDED")
        self.log_box.pack(fill='both', expand=True, padx=(0,6), pady=(4,0))

        # Right: preview / summary
        right = ttk.Frame(bottom, width=300)
        right.pack(side='left', fill='y')
        ttk.Label(right, text="Report Summary").pack(anchor='w')
        self.summary_text = tk.Text(right, height=12, bg="#1E1E1E", fg="#EDEDED")
        self.summary_text.pack(fill='both', padx=4, pady=(4,8))
        ttk.Label(right, text="Support").pack(anchor='w')
        support = ttk.Label(right, text="YOUR_NAME\nYOUR_EMAIL@example.com", justify='left')
        support.pack(anchor='w', pady=(4,0))

    # ---------------- UI callbacks ----------------
    def _choose_model(self):
        p = filedialog.askopenfilename(title="Select YOLO model (.pt)", filetypes=[("YOLO model", "*.pt")])
        if p:
            self.model_path.set(p)

    def _choose_zip(self):
        p = filedialog.askopenfilename(title="Select images ZIP", filetypes=[("ZIP file", "*.zip")])
        if p:
            self.zip_path.set(p)

    def _choose_output(self):
        p = filedialog.askdirectory(title="Select output folder")
        if p:
            self.output_folder.set(p)

    def _log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.log_box.insert('end', line + "\n")
        self.log_box.see('end')
        self.log_lines.append(line)

    def _update_summary(self, text):
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, text)

    # ---------------- main actions ----------------
    def _start_inspection(self):
        model_p = self.model_path.get().strip()
        zip_p = self.zip_path.get().strip()
        out_p = self.output_folder.get().strip()
        if not model_p or not zip_p or not out_p:
            messagebox.showerror("Missing input", "Please select model, zip file and output folder.")
            return
        # create working subfolder
        job_out = os.path.join(out_p, f"inspection_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(job_out, exist_ok=True)

        # unzip images to temp
        try:
            temp_dir = unzip_to_temp(zip_p)
        except Exception as e:
            messagebox.showerror("ZIP Error", f"Failed to unzip file: {e}")
            return

        # run detection in background thread
        def progress_cb(cur, total, fname):
            percent = int((cur / total) * 100)
            self.progress_var.set(percent)
            self.status_text.set(f"Processing {fname} ({cur}/{total})")
            # UI log occasionally for long runs
            if cur % 5 == 0:
                self._log(f"Processed {cur}/{total}: {fname}")

        def worker():
            try:
                self._log("Starting detection...")
                csv_path, kml_path, labeled_dir, df = run_detection(temp_dir, model_p, job_out, progress_cb)
                self.results = (csv_path, kml_path, labeled_dir, df)
                self._log("Detection finished.")
                # copy KML & CSV to output root for convenience
                shutil.copy(csv_path, os.path.join(job_out, os.path.basename(csv_path)))
                shutil.copy(kml_path, os.path.join(job_out, os.path.basename(kml_path)))
                self._update_summary(f"Images processed: {len(df)}\nResults folder: {job_out}\nCSV: {os.path.basename(csv_path)}\nKML: {os.path.basename(kml_path)}")
                self.status_text.set("Completed")
                self.progress_var.set(100)
            except Exception as e:
                self._log(f"Error: {e}")
                messagebox.showerror("Detection Error", str(e))
                self.status_text.set("Error")
            finally:
                # cleanup temp dir
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def _open_map(self):
        if not self.results:
            messagebox.showinfo("No results", "Run detection first to generate map.")
            return
        csv_path, kml_path, labeled_dir, df = self.results
        if df is None or df.empty:
            messagebox.showinfo("No GPS data", "No geolocated anomalies to show.")
            return
        # create folium map centered on first coordinate (use mean)
        coords = df[['latitude', 'longitude']].dropna()
        if coords.empty:
            messagebox.showinfo("No GPS data", "No geolocated anomalies to show.")
            return
        center = [coords['latitude'].mean(), coords['longitude'].mean()]
        m = folium.Map(location=center, zoom_start=17)
        for _, row in df.iterrows():
            try:
                lat = float(row['latitude'])
                lon = float(row['longitude'])
            except Exception:
                continue
            popup_html = f"<b>{row['filename']}</b><br>{row.get('pin_title','')}"
            folium.Marker([lat, lon], popup=popup_html).add_to(m)
        map_file = os.path.join(os.path.dirname(csv_path), "map.html")
        m.save(map_file)
        webbrowser.open(map_file)

    def _generate_pdf(self):
        if not self.results:
            messagebox.showinfo("No results", "Run detection first to generate a PDF.")
            return
        csv_path, kml_path, labeled_dir, df = self.results
        default_pdf = os.path.join(os.path.dirname(csv_path), "inspection_report.pdf")
        save_path = filedialog.asksaveasfilename(defaultextension=".pdf", initialfile=os.path.basename(default_pdf),
                                                 filetypes=[("PDF file", "*.pdf")])
        if not save_path:
            return
        # optional logo & contact
        logo_candidate = resource_path(os.path.join("assets", "logo.png"))
        contact_info = {"company": "Solar Vision Systems", "email": "support@solarvision.ai", "phone": "+1 555 123 4567"}
        try:
            self._log("Generating PDF report...")
            generate_pdf_report(csv_path, labeled_dir, save_path, logo_candidate if os.path.exists(logo_candidate) else None, contact_info)
            self._log(f"PDF saved: {save_path}")
            messagebox.showinfo("PDF saved", f"PDF report created at:\n{save_path}")
        except Exception as e:
            self._log(f"PDF error: {e}")
            messagebox.showerror("PDF Error", str(e))

    def _save_report_zip(self):
        if not self.results:
            messagebox.showinfo("No results", "Run detection first to save a report ZIP.")
            return
        csv_path, kml_path, labeled_dir, df = self.results
        save_zip = filedialog.asksaveasfilename(defaultextension=".zip", filetypes=[("ZIP file", "*.zip")], initialfile="inspection_report.zip")
        if not save_zip:
            return
        try:
            with zipfile.ZipFile(save_zip, "w") as z:
                z.write(csv_path, os.path.basename(csv_path))
                z.write(kml_path, os.path.basename(kml_path))
                # add images
                for f in os.listdir(labeled_dir):
                    z.write(os.path.join(labeled_dir, f), os.path.join("labeled_anomalies", f))
            messagebox.showinfo("Saved", f"Report ZIP saved to:\n{save_zip}")
            self._log(f"ZIP saved: {save_zip}")
        except Exception as e:
            messagebox.showerror("ZIP Error", str(e))
            self._log(f"ZIP error: {e}")


def main():
    app = SolarInspectorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
