import os
import cv2
import sys
import exifread
import base64
import pandas as pd
import simplekml
import tkinter as tk
from tkinter import filedialog, messagebox
from ultralytics import YOLO


def resource_path(relative_path):
    """Get absolute path for dev & PyInstaller .exe"""
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


def dms_to_dd(dms_tag, ref):
    """Convert EXIF GPS format to decimal degrees"""
    dms = dms_tag.values
    degrees = float(dms[0].num) / float(dms[0].den)
    minutes = float(dms[1].num) / float(dms[1].den)
    seconds = float(dms[2].num) / float(dms[2].den)
    dd = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ['S', 'W']:
        dd *= -1
    return dd


# ---------- Color groups ----------
group_colors = {
    "HotSpot": (0, 255, 255),        # Cyan
    "ByPassed": (0, 255, 0),         # Green
    "Diode": (255, 0, 255),          # Purple
    "Shadow": (255, 255, 0),         # Yellow
    "StringOpenCircuit": (255, 165, 0) # Orange
}

label_groups = {
    "MultiHotSpot": "HotSpot",
    "SingleHotSpot": "HotSpot",
    "MultiByPassed": "ByPassed",
    "SingleByPassed": "ByPassed",
    "SingleDiode": "Diode",
    "MultiDiode": "Diode",
    "Shadow": "Shadow",
    "StringOpenCircuit": "StringOpenCircuit"
}


def run_detection(photo_folder, model_path):
    output_folder = os.path.join(photo_folder, "labeled_anomalies")
    os.makedirs(output_folder, exist_ok=True)

    model = YOLO(model_path)

    kml = simplekml.Kml()
    csv_data = []

    for filename in os.listdir(photo_folder):
        if not filename.lower().endswith(".jpg"):
            continue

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

        white_hot = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        white_hot_3ch = cv2.cvtColor(white_hot, cv2.COLOR_GRAY2BGR)

        results = model.predict(source=white_hot_3ch, conf=0.35, save=False, verbose=False)

        anomaly_counts = {k: 0 for k in [
            "MultiHotSpot", "SingleHotSpot", "MultiByPassed", "SingleByPassed",
            "StringOpenCircuit", "Shadow", "SingleDiode", "MultiDiode"
        ]}

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = results[0].names[cls_id]

            if label in anomaly_counts:
                anomaly_counts[label] += 1
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

                group = label_groups.get(label, None)
                if group:
                    color = group_colors[group]
                else:
                    color = (255, 255, 255)  # default beyaz

                cv2.rectangle(original_img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(original_img, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if sum(anomaly_counts.values()) == 0:
            continue

        out_path = os.path.join(output_folder, filename)
        cv2.imwrite(out_path, original_img)

        with open(out_path, "rb") as img_file:
            encoded_string = base64.b64encode(img_file.read()).decode('utf-8')
        embedded_img_tag = f'<img src="data:image/jpeg;base64,{encoded_string}" width="400">'

        pin_title = " | ".join([f"{k}: {v}" for k, v in anomaly_counts.items() if v > 0])

        csv_data.append({
            'filename': filename,
            'latitude': lat,
            'longitude': lon,
            'altitude_m': altitude,
            'capture_time': capture_time,
            'pin_title': pin_title
        })

        desc = f"""<![CDATA[
        {embedded_img_tag}<br>
        <b>{pin_title}</b><br>
        <b>Altitude:</b> {altitude} m<br>
        <b>Time:</b> {capture_time}
        ]]>"""

        kml.newpoint(name=pin_title, coords=[(lon, lat)], description=desc)

    pd.DataFrame(csv_data).to_csv(os.path.join(photo_folder, "anomaly_metadata.csv"), index=False)
    kml.save(os.path.join(photo_folder, "anomaly_photos.kml"))

    messagebox.showinfo("Done", "Detection completed!\nResults saved in:\n" + photo_folder)


# ---------------- GUI ----------------
def main_gui():
    def choose_model():
        path = filedialog.askopenfilename(filetypes=[("YOLO model", "*.pt")])
        if path:
            model_var.set(path)

    def choose_folder():
        path = filedialog.askdirectory()
        if path:
            folder_var.set(path)

    def start_detection():
        model_path = model_var.get()
        folder_path = folder_var.get()
        if not model_path or not folder_path:
            messagebox.showerror("Error", "Please select model and photo folder first!")
            return
        run_detection(folder_path, model_path)

    root = tk.Tk()
    root.title("YOLO Anomaly Detector")

    tk.Label(root, text="Model File:").grid(row=0, column=0, sticky="w")
    model_var = tk.StringVar()
    tk.Entry(root, textvariable=model_var, width=50).grid(row=0, column=1)
    tk.Button(root, text="Browse", command=choose_model).grid(row=0, column=2)

    tk.Label(root, text="Photo Folder:").grid(row=1, column=0, sticky="w")
    folder_var = tk.StringVar()
    tk.Entry(root, textvariable=folder_var, width=50).grid(row=1, column=1)
    tk.Button(root, text="Browse", command=choose_folder).grid(row=1, column=2)

    tk.Button(root, text="Run Detection", command=start_detection,
              bg="green", fg="white", padx=20, pady=5).grid(row=2, column=0, columnspan=3, pady=10)

    root.mainloop()


if __name__ == "__main__":
    main_gui()
