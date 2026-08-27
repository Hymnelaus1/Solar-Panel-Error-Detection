import os
import cv2
import random
import shutil
from ultralytics import YOLO
import matplotlib.pyplot as plt

# ---------------- PATH SETTINGS ----------------
input_folder = "PATH_TO_RAW_THERMAL_IMAGES"       # e.g. "./raw_thermal_images"
output_dataset = "PATH_TO_OUTPUT_DATASET"          # e.g. "./dataset"
model_path = "PATH_TO_YOUR_MODEL/pv_anomaly_yolo11s.pt"   # trained YOLO weights (.pt)

# ---------------- MODEL ----------------
model = YOLO(model_path)

# ---------------- COLLECT FILES ----------------
images = [f for f in os.listdir(input_folder) if f.lower().endswith((".jpg",".png",".jpeg"))]
random.shuffle(images)

n = len(images)
train_split = int(0.7*n)
val_split   = int(0.9*n)

splits = {
    "train": images[:train_split],
    "val": images[train_split:val_split],
    "test": images[val_split:]
}

# ---------------- HELPER ----------------
def convert_yolo_bbox(x1, y1, x2, y2, img_w, img_h):
    """Pascal VOC (xyxy) -> YOLO format"""
    x_center = (x1 + x2) / 2.0 / img_w
    y_center = (y1 + y2) / 2.0 / img_h
    width = (x2 - x1) / img_w
    height = (y2 - y1) / img_h
    return x_center, y_center, width, height

# ---------------- LABEL GROUPS AND COLORS ----------------
label_groups = {
    "MultiHotSpot": "hot",
    "SingleHotSpot": "hot",
    "MultiByPassed": "bypassed",
    "SingleByPassed": "bypassed",
    "StringOpenCircuit": "open",
    "Shadow": "shadow",
    "SingleDiode": "diode",
    "MultiDiode": "diode"
}

group_colors = {
    "hot": (255, 0, 0),
    "bypassed": (0, 255, 0),
    "open": (0, 0, 255),
    "shadow": (0, 255, 255),
    "diode": (255, 255, 0)
}

# ---------------- MAIN LOOP ----------------
for split, file_list in splits.items():
    img_out = os.path.join(output_dataset, "images", split)
    lbl_out = os.path.join(output_dataset, "labels", split)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    for fname in file_list:
        img_path = os.path.join(input_folder, fname)
        img = cv2.imread(img_path)
        if img is None: 
            continue
        h, w = img.shape[:2]

        # Run detection
        results = model.predict(img, conf=0.35, verbose=False)

        # Build the label file
        label_lines = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x_center, y_center, bw, bh = convert_yolo_bbox(x1, y1, x2, y2, w, h)
            label_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

        # Copy the image
        shutil.copy(img_path, os.path.join(img_out, fname))

        # Write the label file
        txt_name = os.path.splitext(fname)[0] + ".txt"
        with open(os.path.join(lbl_out, txt_name), "w") as f:
            f.write("\n".join(label_lines))

# ---------------- VISUALIZE TEST SAMPLES ----------------
def show_test_samples_with_bbox(split="test"):
    img_dir = os.path.join(output_dataset, "images", split)
    images = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    n_show = max(1, int(0.2 * len(images)))  # 10%
    sample_files = random.sample(images, n_show)

    for fname in sample_files:
        img_path = os.path.join(img_dir, fname)
        original_img = cv2.imread(img_path)
        if original_img is None:
            continue

        # White-hot thermal format
        white_hot = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        white_hot_3ch = cv2.cvtColor(white_hot, cv2.COLOR_GRAY2BGR)

        # Model prediction
        results = model.predict(source=white_hot_3ch, conf=0.35, save=False, verbose=False)

        # Draw bounding boxes
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = results[0].names[cls_id]

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            group = label_groups.get(label, None)
            color = group_colors.get(group, (255, 255, 255))

            cv2.rectangle(original_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(original_img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Show the image
        img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(6,6))
        plt.imshow(img_rgb)
        plt.axis("off")
        plt.title(f"{split} - {fname}")
        plt.show()

# Visualize the test split samples
show_test_samples_with_bbox()

print("Done - new dataset folders ready:", output_dataset)
