# -*- coding: utf-8 -*-
"""
Solar Panel Anomaly Detection - Gradio Web Demo

Usage:
    python webapp_demo.py --model pv_anomaly_yolo11s.pt
    MODEL_PATH=pv_anomaly_yolo11s.pt python webapp_demo.py
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter

import cv2
import gradio as gr
import pandas as pd
from PIL import Image
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

BOX_COLOR = (0, 255, 0)  # BGR


def to_white_hot_bgr(img_bgr):
    """Converts any BGR/colored-thermal-palette image to white-hot 3-channel uint8 for YOLO.
    The model is trained on white-hot imagery; running it on a colored palette (Ironbow,
    Rainbow, etc.) directly gives poor detections, so every image is converted before
    detection. Detections are then drawn back onto the original (unconverted) image so the
    output still looks like the source photo."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_detections(img_bgr, r, names):
    """Draws each detection box + class label onto img_bgr (in place) and returns it."""
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        label = names[int(box.cls)]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.putText(img_bgr, label, (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, BOX_COLOR, 2)
    return img_bgr

# Human-readable label for each class name, shown in the results table
CLASS_LABEL = {
    "MultiByPassed": "Multi Bypass",
    "MultiDiode": "Multi Diode",
    "MultiHotSpot": "Multi Hot Spot",
    "SingleByPassed": "Single Bypass",
    "SingleDiode": "Single Diode",
    "SingleHotSpot": "Single Hot Spot",
    "StringOpenCircuit": "String Open Circuit",
    "StringReversedPolarity": "String Reversed Polarity",
    "Shadow": "Shadow",
}


def resolve_model_path() -> str:
    parser = argparse.ArgumentParser(description="Solar panel anomaly detection web demo")
    parser.add_argument("--model", default=None, help="Path to the YOLO .pt model file")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args, _ = parser.parse_known_args()
    path = args.model or os.environ.get("MODEL_PATH") or "pv_anomaly_yolo11s.pt"
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Model not found: {path} (specify with --model or MODEL_PATH)"
        )
    return path, args.port


MODEL_PATH, SERVER_PORT = resolve_model_path()
model = YOLO(MODEL_PATH)


# --------------------------------------------------------------- Tab 1: Single-Image Detection
def detect(files, conf):
    """Runs anomaly detection on the uploaded images."""
    if not files:
        return [], pd.DataFrame(), "Please upload at least one image."

    annotated_images = []
    rows = []
    class_counter = Counter()

    for f in files:
        path = f.name if hasattr(f, "name") else f
        orig = cv2.imread(path, cv2.IMREAD_COLOR)
        fname = os.path.basename(path)
        if orig is None:
            continue

        results = model.predict(to_white_hot_bgr(orig), conf=conf, verbose=False)
        r = results[0]
        annotated_bgr = draw_detections(orig.copy(), r, model.names)
        annotated = Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))
        annotated_images.append((annotated, fname))

        for box in r.boxes:
            cls_name = model.names[int(box.cls)]
            class_counter[cls_name] += 1
            rows.append(
                {
                    "Image": fname,
                    "Class": cls_name,
                    "Label": CLASS_LABEL.get(cls_name, cls_name),
                    "Confidence": round(float(box.conf), 3),
                }
            )

    table = pd.DataFrame(rows)
    if class_counter:
        summary_lines = [
            f"- **{CLASS_LABEL.get(c, c)}** ({c}): {n}"
            for c, n in class_counter.most_common()
        ]
        summary = (
            f"**{sum(class_counter.values())} total detections:**\n" + "\n".join(summary_lines)
        )
    else:
        summary = "No anomalies detected."
    return annotated_images, table, summary


# --------------------------------------------------------------- Tab 2: Field Analysis
def _find_images_dir(root):
    """Finds the folder containing images after the ZIP is extracted (may be a subfolder)."""
    for dirpath, _, filenames in os.walk(root):
        if any(f.lower().endswith(IMG_EXTS) for f in filenames):
            return dirpath
    return None


def run_field_analysis(zip_file, meta_csv_file, agl, hfov, eps, conf, node_url, make_ortho):
    log_lines = []

    def emit(msg):
        log_lines.append(msg)
        return "\n".join(log_lines)

    if zip_file is None:
        yield emit("ERROR: upload a flight-folder ZIP file first."), None, None, None, None, None
        return

    work_dir = tempfile.mkdtemp(prefix="field_analysis_")
    out_dir = os.path.join(work_dir, "output")
    os.makedirs(out_dir, exist_ok=True)
    extract_dir = os.path.join(work_dir, "frames")

    try:
        zip_path = zip_file.name if hasattr(zip_file, "name") else zip_file
        yield emit(f"Extracting ZIP: {os.path.basename(zip_path)}"), None, None, None, None, None
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)

        images_dir = _find_images_dir(extract_dir)
        if images_dir is None:
            yield emit("ERROR: no images (jpg/png/tif) found inside the ZIP."), None, None, None, None, None
            return
        n_imgs = sum(1 for f in os.listdir(images_dir) if f.lower().endswith(IMG_EXTS))
        yield emit(f"{n_imgs} images found: {images_dir}"), None, None, None, None, None

        cmd = [
            sys.executable, os.path.join(HERE, "..", "field_pipeline", "field_analysis.py"),
            "--images", images_dir, "--model", MODEL_PATH, "--out", out_dir,
            "--hfov", str(hfov), "--eps", str(eps), "--conf", str(conf),
        ]
        if meta_csv_file is not None:
            meta_path = meta_csv_file.name if hasattr(meta_csv_file, "name") else meta_csv_file
            cmd += ["--meta-csv", meta_path]
        if agl:
            cmd += ["--agl", str(agl)]
        if make_ortho:
            cmd += ["--node-url", node_url]
        else:
            cmd += ["--skip-ortho"]

        yield emit("Starting analysis (can take a few minutes on CPU)..."), None, None, None, None, None

        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env,
        )
        for line in proc.stdout:
            yield emit(line.rstrip()), None, None, None, None, None
        proc.wait()

        if proc.returncode != 0:
            yield emit(f"\nERROR: field_analysis.py failed (exit code {proc.returncode})."), \
                None, None, None, None, None
            return

        def maybe(name):
            p = os.path.join(out_dir, name)
            return p if os.path.exists(p) else None

        yield (
            emit("\nDONE. You can download the files below."),
            maybe("faults.csv"),
            maybe("faults.kml"),
            maybe("field_map.html"),
            maybe("field_overlay.png"),
            maybe("field_report.pdf"),
        )
    except Exception as exc:  # surface a clear error in the Gradio UI without crashing the server
        yield emit(f"\nUNEXPECTED ERROR: {exc}"), None, None, None, None, None


with gr.Blocks(title="Solar Panel Anomaly Detection") as demo:
    gr.Markdown(
        "# Solar Panel Anomaly Detection\n"
        "*Solar Panel Thermal Anomaly Detection (YOLO)*"
    )

    with gr.Tabs():
        with gr.Tab("Single-Image Detection"):
            gr.Markdown("Upload thermal images and see the anomalies the model detects.")
            with gr.Row():
                with gr.Column(scale=1):
                    files_in = gr.File(
                        label="Thermal Images",
                        file_count="multiple",
                        file_types=["image"],
                    )
                    conf_slider = gr.Slider(
                        minimum=0.1, maximum=0.9, value=0.3, step=0.05,
                        label="Confidence Threshold",
                    )
                    run_btn = gr.Button("Detect", variant="primary")
                with gr.Column(scale=2):
                    gallery = gr.Gallery(label="Annotated Images", columns=2)
                    summary_md = gr.Markdown()
                    results_table = gr.Dataframe(label="Detection Results")

            run_btn.click(
                detect,
                inputs=[files_in, conf_slider],
                outputs=[gallery, results_table, summary_md],
            )

        with gr.Tab("Field Analysis (Flight)"):
            gr.Markdown(
                "Upload all frames from a flight (ZIP); the system runs detection, "
                "deduplicates repeated faults across overlapping frames, and "
                "(optionally) overlays them on an orthomosaic and generates a PDF report.\n\n"
                "> Runs on CPU; can take a few minutes for 40-150 frames."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    zip_in = gr.File(label="Flight Frames (ZIP)", file_types=[".zip"])
                    meta_csv_in = gr.File(
                        label="Metadata CSV (optional — for EXIF-less frames)",
                        file_types=[".csv"],
                    )
                    with gr.Row():
                        agl_in = gr.Number(label="Altitude above ground - AGL (m)", value=25)
                        hfov_in = gr.Number(label="Camera HFOV (degrees)", value=61)
                    with gr.Row():
                        eps_in = gr.Number(label="Clustering radius - eps (m)", value=2.0)
                        conf_in = gr.Slider(
                            minimum=0.1, maximum=0.9, value=0.3, step=0.05, label="Confidence Threshold"
                        )
                    ortho_check = gr.Checkbox(label="Build orthomosaic (requires WebODM/NodeODM)", value=False)
                    node_url_in = gr.Textbox(label="NodeODM URL", value="http://127.0.0.1:3000")
                    field_btn = gr.Button("Start Field Analysis", variant="primary")
                with gr.Column(scale=1):
                    log_box = gr.Textbox(label="Progress Log", lines=16, max_lines=30)

            with gr.Row():
                out_csv = gr.File(label="faults.csv")
                out_kml = gr.File(label="faults.kml")
                out_html = gr.File(label="field_map.html")
            with gr.Row():
                out_png = gr.File(label="field_overlay.png")
                out_pdf = gr.File(label="field_report.pdf")

            field_btn.click(
                run_field_analysis,
                inputs=[zip_in, meta_csv_in, agl_in, hfov_in, eps_in, conf_in, node_url_in, ortho_check],
                outputs=[log_box, out_csv, out_kml, out_html, out_png, out_pdf],
            )

if __name__ == "__main__":
    demo.queue().launch(share=False, server_port=SERVER_PORT)
