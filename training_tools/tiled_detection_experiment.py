import os
import cv2
import exifread
from ultralytics import YOLO
import simplekml

# --- CONFIG ---
PHOTO_FOLDER = "input_file"  # Your DJI images
MODEL_PATH = "runs/detect/train28/weights/best.pt"
OUTPUT_KML = "anomalies.kml"

# --- FUNCTIONS ---
def dms_to_dd(dms_tag, ref):
    dms = dms_tag.values
    degrees = float(dms[0].num) / float(dms[0].den)
    minutes = float(dms[1].num) / float(dms[1].den)
    seconds = float(dms[2].num) / float(dms[2].den)
    dd = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ['S', 'W']:
        dd *= -1
    return dd

def split_image(image, tile_size=960, overlap=0):
    h, w = image.shape[:2]
    tiles, positions = [], []
    stride = tile_size - overlap
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            x_end = min(x + tile_size, w)
            y_end = min(y + tile_size, h)
            tile = image[y:y_end, x:x_end].copy()
            tiles.append(tile)
            positions.append((x, y))
    return tiles, positions

def calculate_overlap(image_width, image_height, tile_size=640, max_overlap=200):
    max_dim = max(image_width, image_height)
    scale_ratio = max_dim / tile_size
    overlap = int(tile_size * 0.3 * min(scale_ratio / 10, 1))
    return min(overlap, max_overlap)

# --- MAIN ---
def main():
    model = YOLO(MODEL_PATH)
    kml = simplekml.Kml()

    for file in os.listdir(PHOTO_FOLDER):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            filepath = os.path.join(PHOTO_FOLDER, file)
            original = cv2.imread(filepath)

            if original is None:
                print(f"Image not loaded: {file}")
                continue

            # --- EXIF GPS extraction ---
            with open(filepath, 'rb') as f:
                tags = exifread.process_file(f, details=False)

            try:
                lat = dms_to_dd(tags['GPS GPSLatitude'], tags['GPS GPSLatitudeRef'].printable)
                lon = dms_to_dd(tags['GPS GPSLongitude'], tags['GPS GPSLongitudeRef'].printable)
            except KeyError:
                print(f"No GPS data for {file}")
                lat, lon = None, None

            # --- YOLO anomaly detection with tiling ---
            hgt, wid = original.shape[:2]
            tile_size = 640
            overlap = calculate_overlap(wid, hgt, tile_size)
            tiles, positions = split_image(original, tile_size=tile_size, overlap=overlap)

            anomalies_found = []

            for tile, (x_off, y_off) in zip(tiles, positions):
                results = model.predict(source=tile, conf=0.34, save=False, verbose=False)

                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0])
                    label = results[0].names[cls_id]
                    anomalies_found.append(label)

                    if label in ["MultiHotSpot", "SingleHotSpot"]:
                        color = (255, 0, 0)
                    elif label in ["MultiByPassed", "SingleByPassed"]:
                        color = (0, 255, 0)
                    elif label == "StringOpenCircuit":
                        color = (0, 0, 255)
                    else:
                        color = (125, 125, 0)

                    pt1 = (x1 + x_off, y1 + y_off)
                    pt2 = (x2 + x_off, y2 + y_off)

                    cv2.rectangle(original, pt1, pt2, color, 2)
                    cv2.putText(original, label, (pt1[0], pt1[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # --- Add anomalies to KML if GPS exists ---
            if lat is not None and lon is not None:
                desc = "Anomalies: " + ", ".join(anomalies_found) if anomalies_found else "No anomalies"
                kml.newpoint(name=file, coords=[(lon, lat)], description=desc)

            # --- Show image with detections ---
            cv2.imshow("Detections", original)
            key = cv2.waitKey(0)
            if key == 27:  # ESC to stop
                break

    # --- Save KML file ---
    kml.save(OUTPUT_KML)
    print(f"KML saved to {OUTPUT_KML}")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
