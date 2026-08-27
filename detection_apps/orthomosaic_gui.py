import os
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
import rasterio
from rasterio.plot import reshape_as_image
from ultralytics import YOLO
import simplekml
import numpy as np

def run_detection(tif_path, model_path):
    output_folder = os.path.dirname(tif_path)
    output_img = os.path.join(output_folder, "labeled_field.png")
    output_kml = os.path.join(output_folder, "thermal_overlay.kml")

    # Load the YOLO model
    model = YOLO(model_path)

    # Read the GeoTIFF
    with rasterio.open(tif_path) as src:
        img = reshape_as_image(src.read())
        bounds = src.bounds

    # --- Channel handling for white-hot ---
    if img.ndim == 2:
        # Single band (grayscale)
        white_hot = img
    elif img.shape[2] == 1:
        # Single channel -> squeeze
        white_hot = img[:, :, 0]
    else:
        # Multi-band -> use only the first band (thermal data is usually in band 1)
        white_hot = img[:, :, 0]

    # Normalize to 0-255 for sharper contrast
    white_hot = cv2.normalize(white_hot, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Convert to BGR (YOLO expects 3 channels)
    img_bgr = cv2.cvtColor(white_hot, cv2.COLOR_GRAY2BGR)

    # --- Run YOLO detection ---
    results = model.predict(source=img_bgr, conf=0.40, save=False, verbose=False)

    # Draw the boxes
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = results[0].names[cls_id]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img_bgr, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Save the labeled image
    cv2.imwrite(output_img, img_bgr)

    # Build the KML for Google Earth
    kml = simplekml.Kml()
    ground = kml.newgroundoverlay(name="WhiteHot Thermal Field with Anomalies")
    ground.icon.href = output_img
    ground.latlonbox.north = bounds.top
    ground.latlonbox.south = bounds.bottom
    ground.latlonbox.east = bounds.right
    ground.latlonbox.west = bounds.left
    kml.save(output_kml)

    messagebox.showinfo("Done", f"Detection complete!\n\n"
                                f"Labeled image: {output_img}\n"
                                f"KML file: {output_kml}\n\n"
                                f"Open the KML in Google Earth to view overlay.")

# ---------------- GUI ----------------
def main_gui():
    def choose_model():
        path = filedialog.askopenfilename(filetypes=[("YOLO Model", "*.pt")])
        if path:
            model_var.set(path)

    def choose_tif():
        path = filedialog.askopenfilename(filetypes=[("GeoTIFF", "*.tif")])
        if path:
            tif_var.set(path)

    def start_detection():
        model_path = model_var.get()
        tif_path = tif_var.get()
        if not model_path or not tif_path:
            messagebox.showerror("Error", "Please select both YOLO model and GeoTIFF image!")
            return
        run_detection(tif_path, model_path)

    root = tk.Tk()
    root.title("YOLO Thermal Anomaly Detector")

    tk.Label(root, text="YOLO Model:").grid(row=0, column=0, sticky="w")
    model_var = tk.StringVar()
    tk.Entry(root, textvariable=model_var, width=50).grid(row=0, column=1)
    tk.Button(root, text="Browse", command=choose_model).grid(row=0, column=2)

    tk.Label(root, text="GeoTIFF Image:").grid(row=1, column=0, sticky="w")
    tif_var = tk.StringVar()
    tk.Entry(root, textvariable=tif_var, width=50).grid(row=1, column=1)
    tk.Button(root, text="Browse", command=choose_tif).grid(row=1, column=2)

    tk.Button(root, text="Run Detection", command=start_detection,
              bg="green", fg="white", padx=20, pady=5).grid(row=2, column=0, columnspan=3, pady=10)

    root.mainloop()

if __name__ == "__main__":
    main_gui()
