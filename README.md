# Solar Panel Anomaly Detection Using YOLO (Ultralytics)

![Example detection — raw thermal image on the left, model-flagged anomalies on the right](docs/example_detection.jpg)
*Raw thermal drone frame on the left, model-detected anomalies on the right (Shadow + MultiHotSpot)*

This project detects defects — hot spots, bypassed diodes, shadowing, and open/reversed-polarity strings — on photovoltaic (PV) solar panels using YOLO-based object detection on drone-captured thermal (infrared) imagery. The approach generalizes to other field equipment (e.g. wind turbines) with minor changes.

Multiple YOLO architectures (YOLOv8, YOLOv10, YOLO11) were evaluated on precision, recall, mAP, and inference speed; the current production model is a **YOLO11s** checkpoint (`pv_anomaly_yolo11s.pt`, 9.4M params, ~21.3 GFLOPs), trained on 10,000+ annotated thermal images. Other candidate checkpoints (YOLOv8n, YOLOv10s) were also trained and compared during the search — see [Training Results](#training-results).

It includes tools to auto-label raw thermal photos into a YOLO training dataset, fine-tune a YOLO model, run detection on JPG folders or GeoTIFF orthomosaics, and generate CSV/KML/PDF inspection reports with GPS-tagged anomaly locations viewable in Google Earth or an interactive web map. The training dataset and trained model weights are excluded from this repository due to their size — see below for how to regenerate/train your own.

## System Capabilities

- Deep learning–based anomaly detection in PV panels
- YOLO model training and optimization
- Support for dynamic .pt model loading
- Automated inference pipeline
- Metadata extraction (EXIF-based GPS parsing)
- Geospatial visualization via Google Maps integration
- Automated report generation
- Output packaging in compressed .zip format

## Methodology

1. Dataset preparation and annotation (10,000+ labeled images)
2. Model training and hyperparameter optimization
3. Performance evaluation and model selection
4. Deployment-ready inference system
5. GPS metadata extraction from input images
6. Automated anomaly localization on a map interface

This system provides a scalable and deployable framework for intelligent solar panel monitoring and fault diagnostics.

---

## Detected Classes

Anomaly classes (defined in `data.yaml`):
- `MultiHotSpot` / `SingleHotSpot` — Hot spot (cell fault)
- `MultiByPassed` / `SingleByPassed` — Bypassed diode/cell group
- `MultiDiode` / `SingleDiode` — Diode fault
- `Shadow` — Shading
- `StringOpenCircuit` — Open-circuit string
- `StringReversedPolarity` — Reversed-polarity connection (in some scripts)

## Training Results

The production model is **`pv_anomaly_yolo11s.pt`** (YOLO11s, 9.4M params). Numbers below are from a fresh `model.val()` run against the project's held-out validation split (512 images, 1634 instances) — the same split used for the fine-tune comparison, so the two rows are directly comparable.

| Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| **Production (`pv_anomaly_yolo11s.pt`, YOLO11s)** | **0.725** | **0.563** | **0.777** | **0.678** |
| Kaggle fine-tune attempt (22 epochs, lr0=0.0025) | 0.7175 | 0.543 | 0.797 | 0.671 |

The fine-tune attempt did **not** beat the existing production model on this identical validation split, despite training on additional data — see [Why the Fine-Tune Lost](#why-the-fine-tune-lost) below.

Per-class breakdown, production model (`pv_anomaly_yolo11s.pt`):

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| MultiByPassed | 34 | 0.887 | 0.919 | 0.939 | 0.789 |
| SingleByPassed | 270 | 0.898 | 0.878 | 0.931 | 0.776 |
| MultiHotSpot | 221 | 0.736 | 0.733 | 0.820 | 0.680 |
| SingleDiode | 134 | 0.843 | 0.649 | 0.786 | 0.637 |
| SingleHotSpot | 342 | 0.814 | 0.702 | 0.788 | 0.632 |
| Shadow | 463 | 0.806 | 0.636 | 0.722 | 0.508 |
| StringOpenCircuit | 70 | 0.733 | 0.714 | 0.699 | 0.463 |
| **MultiDiode** | 79 | 0.568 | 0.494 | **0.473** | 0.375 |
| **StringReversedPolarity** | 21 | 0.711 | 0.381 | **0.368** | 0.211 |

`MultiDiode` and `StringReversedPolarity` are the two weakest classes — both are data-starved (`StringReversedPolarity` has only 21 validation instances), not model-limited. That's the motivation for the active-learning loop in [Label Review App and the Active-Learning Loop](#label-review-app-and-the-active-learning-loop): more targeted labeled examples of these two fault types, not more hyperparameter tuning, is what moves their score.

**Real-flight spot-check:** running `field_pipeline/field_map.py` (with the white-hot conversion described in [Colored Thermal Cameras (Ironbow/Rainbow)](#colored-thermal-cameras-ironbowrainbow) below) on 200 raw ironbow-palette frames from an actual site inspection:

| Confidence | Raw detections | Deduplicated faults |
|---|---|---|
| 0.38 | 38 | 7 |
| 0.20 | 56 | 7 (recovers a `SingleHotSpot` the 0.38 run missed entirely) |
| 0.15 | 62 | 11 (more recall, but several new faults at 0.16-0.24 confidence — noisier) |

Confidence is a real recall/precision tradeoff on new sites the model hasn't seen: 0.38 is safe but misses weak-signal hot spots; 0.15 catches more but needs a human to confirm the low-confidence ones. `detection_apps/label_review.py` (see below) now defaults to **0.20** as a middle ground for exactly this reason — low enough to surface likely-missed hot spots for review, not so low that every review session is mostly false positives.

#### Other Candidate Runs

A few other checkpoints were also trained during the model search — not all the same architecture, confirmed by inspecting each checkpoint directly rather than assuming — evaluated on their own training-time validation split (not the identical held-out set used above, so not a perfectly controlled comparison with the table above — included for a rough sense of the search):

| Run | Architecture | Best epoch | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| `train13_best` | YOLOv8n (3.0M params) | 46 | 0.758 | 0.585 | 0.769 | 0.687 |
| `lasthope=_=` (100+ epoch run) | YOLOv10s (8.1M params) | 74 | 0.734 | 0.577 | 0.737 | 0.699 |
| `train13 + shadow` (adds Shadow class, fine-tuned from `train13_best`) | YOLOv8n (3.0M params) | 19 | 0.715 | 0.547 | 0.747 | 0.684 |

None of these ended up shipped — `pv_anomaly_yolo11s.pt` (YOLO11s) remains the production model.

![Confusion matrix — train13_best (experimental run, not shipped)](docs/train_confusion_matrix.png)
*Confusion matrix, `train13_best` — one of the experimental runs above, not the production model*

![Training curves — train13_best (experimental run, not shipped)](docs/train_results.png)
*Loss/precision/recall/mAP curves, `train13_best` — one of the experimental runs above, not the production model*

#### Why the Fine-Tune Lost

A 22-epoch fine-tune on fresh data was expected to improve on the production model but scored lower (mAP50 0.7175 vs. 0.725) on an identical validation split. Root cause: the fine-tune's learning rate (`lr0=0.0025`) was too aggressive for a model that had already converged well, partially overwriting good weights instead of refining them. Lesson for future fine-tunes on top of a good checkpoint: drop `lr0` by roughly an order of magnitude (0.0005–0.001), and treat a negative result on a fair held-out comparison as real signal rather than something to retrain away.

![Confusion matrix — fine-tune attempt](docs/finetune_confusion_matrix.png)
*Confusion matrix, fine-tune attempt (did not ship)*

![Training curves — fine-tune attempt](docs/finetune_results.png)
*Training curves, fine-tune attempt*

## What It Does

1. **Auto-labeling (`training_tools/autolabel.py`)** — Uses an existing YOLO model to auto-label raw thermal images, split them into `train/val/test`, and produce YOLO-format (`.txt`) label files.
2. **Model training (`training_tools/model_train.py`)** — Fine-tunes from existing weights with `ultralytics` YOLO on new data.
3. **Anomaly detection / reporting** — Several scripts support different input types:
   - `detection_apps/main.py`, `detection_apps/solar_inspector.py` — Scan JPG folders (or ZIP archives) that contain GPS EXIF data, flag anomalies, and produce `CSV` + `KML` (Google Earth) + a Folium map + a PDF report. Includes a desktop GUI (Tkinter/ttkbootstrap).
   - `detection_apps/orthomosaic_gui.py` (originally `kmz_gui.py`) — Runs detection on georeferenced **GeoTIFF** orthomosaics and produces a KML ground overlay (uses rasterio).
   - `detection_apps/simple_gui.py` — A simpler Tkinter-based, JPG-folder-only alternative / early version.
   - `detection_apps/test_app/solar_anomaly_app.py` — A PyInstaller-packageable, tabbed (JPG / GeoTIFF) simple desktop app variant (includes the `.spec` file).
   - `training_tools/exif_gps_report.py`, `training_tools/white_hot.py`, `training_tools/tiled_detection_experiment.py` — Helper/experimental scripts: EXIF/GPS + KML generation, grayscale (white-hot) conversion, tiled/overlapping detection experiments.
   - `training_tools/profile_dataset.py`, `training_tools/build_clean_dataset.py` — Audit a YOLO dataset (unique-source count, label integrity, class balance, train/val/test leakage) and rebuild a clean, leak-free, class-stratified re-split. See [docs/DATA_PROFILE.md](docs/DATA_PROFILE.md).
4. **`detection_apps/solar_inspector.py`** is the most up-to-date/comprehensive version: a single file offering 4 modes — JPG Folder, GeoTIFF, Auto-Label, and Model Training — runnable via GUI or CLI (`argparse`). It also does tiling + cross-tile NMS (`torchvision.ops.nms`) for more robust detection on large images.

## Tech Stack

- **Python 3**
- **Ultralytics YOLO** (`ultralytics`) — object detection / training
- **OpenCV** (`opencv-python`) — image processing, grayscale/white-hot conversion, box drawing
- **PyTorch / torchvision** — model inference, NMS
- **exifread** — GPS/EXIF extraction from drone photos
- **simplekml / folium** — Google Earth (KML) and interactive web map generation
- **rasterio** — GeoTIFF orthomosaic reading (georeferencing)
- **pandas** — CSV/metadata processing
- **reportlab / Pillow** — PDF report generation
- **ttkbootstrap / Tkinter** — desktop UI

## Project Structure

```
Solarpanelerrordetection/
├── detection_apps/            # User-facing GUI/CLI inspection apps
│   ├── main.py                 # JPG/ZIP folder -> detection + CSV/KML/PDF + GUI
│   ├── solar_inspector.py       # Most comprehensive version: 4-mode GUI + CLI
│   ├── orthomosaic_gui.py       # GeoTIFF -> KML ground overlay (rasterio)
│   ├── simple_gui.py            # Simple/early GUI variant
│   ├── label_review.py          # Desktop app for reviewing/correcting model predictions
│   └── test_app/
│       ├── solar_anomaly_app.py  # Tabbed (JPG / GeoTIFF) simple app
│       └── solar_anomaly_app.spec # PyInstaller packaging file
├── field_pipeline/            # Geospatial deduplication + orthomosaic overlay
│   ├── field_map.py             # Geographic deduplication of repeated fault detections
│   ├── ortho_overlay.py         # Overlay faults.csv onto an orthomosaic
│   └── field_analysis.py        # Single-command end-to-end field pipeline
├── training_tools/            # Dataset prep and model training
│   ├── autolabel.py             # Auto-label a dataset using an existing model
│   ├── model_train.py           # YOLO fine-tuning script
│   ├── exif_gps_report.py       # EXIF/GPS -> CSV + KML + scatter plot
│   ├── white_hot.py             # Batch grayscale (white-hot) conversion
│   └── tiled_detection_experiment.py # Tiled-detection experiment script
├── web/
│   └── webapp_demo.py         # Gradio web demo (single image + full flight)
├── data.yaml                   # YOLO dataset definition (classes, train/val/test paths)
├── docs/                       # README images (detection example, orthomosaic, training curves)
├── samples/                    # Small sample output images — for README visuals
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

> Note: `rasterio` may require extra system dependencies on some platforms (especially Windows). Skip it if you won't use GeoTIFF mode (`detection_apps/orthomosaic_gui.py`, the GeoTIFF tab in `detection_apps/solar_inspector.py`).

## Usage

**1) Detection + report on a JPG folder (GUI):**
```bash
python detection_apps/main.py
# or the full version:
python detection_apps/solar_inspector.py
```
The GUI lets you pick a YOLO model (`.pt`), a photo folder/ZIP, and an output folder. Outputs: annotated images, `anomaly_metadata.csv`, `anomaly_photos.kml`, an optional Folium map, and a PDF report.

**2) CLI (headless) usage — `solar_inspector.py`:**
```bash
python detection_apps/solar_inspector.py jpg --model pv_anomaly_yolo11s.pt --input ./photos --output ./out
python detection_apps/solar_inspector.py tif --model pv_anomaly_yolo11s.pt --input field.tif --output ./out
python detection_apps/solar_inspector.py autolabel --model pv_anomaly_yolo11s.pt --input ./raw_images --output ./dataset
python detection_apps/solar_inspector.py train --model pv_anomaly_yolo11s.pt --yaml data.yaml --output ./runs --epochs 50 --imgsz 640 --batch 8
```

**3) GeoTIFF (orthomosaic) detection:**
```bash
python detection_apps/orthomosaic_gui.py
```

**4) Auto-labeling your own dataset:**
Update the `input_folder`, `output_dataset`, and `model_path` variables in `training_tools/autolabel.py` with your own paths, then run:
```bash
python training_tools/autolabel.py
```

**5) Model training / fine-tuning:**
```bash
python training_tools/model_train.py
```
Update the `train/val/test` paths in `data.yaml` to point at your own dataset.

## About the Dataset and Model Weights

This repository does **not include the training dataset (images + labels) or the trained model weights (`.pt`)** — they're too large for GitHub. The `samples/` folder contains only a few small, representative example outputs (for README visuals).

To build your own dataset/model:
1. Collect your own thermal drone images (ideally JPGs with GPS EXIF data).
2. Pre-label with `training_tools/autolabel.py` using an existing YOLO model (e.g. a general `yolov8n.pt`), then manually correct/verify the labels (with Roboflow, CVAT, LabelImg, etc.).
3. Update `data.yaml` with your own class names and `train/val/test` folder paths.
4. Train/fine-tune the model with `training_tools/model_train.py` or `solar_inspector.py train`.
5. Select the resulting weights file (Ultralytics writes it to `runs/detect/train*/weights/best.pt`; this project renames it to `pv_anomaly_yolo11s.pt`) in `detection_apps/main.py` / `detection_apps/solar_inspector.py` to run detection and reporting.

## Security / Privacy Note

While auditing the code, the following personal/private information was found in the scripts and **replaced with placeholders**:
- Absolute local filesystem paths (`C:/Users/...`) belonging to the developer's machine in `autolabel.py` → replaced with `PATH_TO_RAW_THERMAL_IMAGES`, `PATH_TO_OUTPUT_DATASET`, `PATH_TO_YOUR_MODEL/pv_anomaly_yolo11s.pt`.
- A hardcoded name and email address in the "Contact" section of the `main.py` and `solar_inspector.py` GUIs → replaced with `YOUR_NAME` / `YOUR_EMAIL@example.com`.

No API keys, passwords, or other secrets were found.

## Field Map — Geographic Deduplication of Repeated Detections

The same panel fault gets detected in several overlapping consecutive drone frames and ends up counted multiple times in reports. `field_pipeline/field_map.py` solves this:

1. Each detection box's center is projected to a real ground coordinate (lat/lon) using the frame's GPS/altitude/gimbal-yaw data.
2. Same-class detections within `--eps` meters of each other are clustered → each cluster is reported as a **single physical fault**.
3. Outputs: `faults.csv` (fault list), `faults.kml` (Google Earth, with embedded fault photos), `field_map.html` (interactive Folium map over satellite imagery, with embedded fault photos), `annotated_faults/` (one annotated JPG per fault).

Metadata is read from two sources: XMP tags embedded in raw DJI JPGs (GPS, RelativeAltitude, GimbalYawDegree), or a CSV supplied via `--meta-csv` for processed/EXIF-less frames (`filename,latitude,longitude,altitude_m[,yaw_deg]`).

```bash
# Raw DJI frames (XMP metadata embedded in the file):
python field_pipeline/field_map.py --images FLIGHT_FOLDER --model pv_anomaly_yolo11s.pt --out field_output

# Processed frames + metadata CSV (altitude above ground given via --agl):
python field_pipeline/field_map.py --images FRAMES --model pv_anomaly_yolo11s.pt \
    --meta-csv dji_metadata.csv --agl 25 --hfov 61 --eps 2.0
```

Example from a real flight: 40 frames → 159 raw detections → 114 unique faults (1.4x duplication). Location accuracy is typically ±2-3 m with standard drone GPS; tune `--eps` to your panel-row spacing. For a full orthomosaic (a single stitched site image), merge the frames with [OpenDroneMap/WebODM](https://opendronemap.org) and feed the resulting GeoTIFF into `detection_apps/solar_inspector.py`.

### Embedded Fault Images in Google Earth and the Web Map

Every fault gets an annotated snapshot — the source frame with the detection box and label drawn on it — saved under `annotated_faults/` in the output folder. Both `faults.kml` (Google Earth) and `field_map.html` (the Folium web map) embed this image directly in the popup, so clicking a marker shows the actual thermal photo, not just coordinates and a class name:

<img src="docs/field_map_popup_example.png" alt="field_map.html popup showing the annotated fault image on click" width="600">

*Clicking a fault marker in `field_map.html` (or a placemark in Google Earth) opens this — the detection box drawn on the original frame, plus class, confidence, frame count, and source filename.*

### Colored Thermal Cameras (Ironbow/Rainbow)

The model is trained on **white-hot grayscale** thermal images (cold = dark, hot = bright — see `samples/`). Drone thermal cameras often default to a colored palette instead (Ironbow, Rainbow, Red Hot, etc.), which looks very different and hurts detection if fed to the model as-is.

`field_map.py`, `web/webapp_demo.py`, and `detection_apps/label_review.py`'s auto-labeling all convert every frame to white-hot **automatically** before running the model — a plain grayscale conversion (`cv2.cvtColor(..., COLOR_BGR2GRAY)`), matching exactly what `training_tools/white_hot.py` used to prepare the training data. (An earlier version of this added contrast normalization/histogram equalization on top, which looked reasonable but actually didn't match the training distribution and made detections worse — the fix was to keep it as plain as the original data prep script.) This conversion only touches the in-memory array handed to the model — the original file, its GPS/XMP metadata, and the displayed/output image are never modified.

If you're preparing a folder of colored-palette images for `label_review.py` ahead of time instead of relying on the automatic per-image conversion, use *File > Convert Folder to White-Hot...* in the app, or run:

```bash
python training_tools/white_hot.py
```

### Overlaying Faults on an Orthomosaic (`field_pipeline/ortho_overlay.py`)

Once flight frames have been turned into a single georeferenced orthomosaic via WebODM/ODM, you can overlay the `faults.csv` produced by `field_map.py` onto that image to show **the whole site and every fault in one image**:

```bash
python field_pipeline/ortho_overlay.py --ortho odm_orthophoto.tif --faults faults.csv --out field_overlay.png
```

Faults are marked with class-colored circles, with a legend in the top-left corner. Lat/lon coordinates are automatically reprojected into the orthomosaic's projection (usually UTM); faults falling outside the orthomosaic's extent are skipped and reported.

<img src="docs/full_site_orthomosaic.jpg" alt="Full-site orthomosaic generated from 1038 drone frames" width="420">

*Full-site orthomosaic built from 1038 drone frames with WebODM (fast-orthophoto mode, ~40 min CPU)*

## Web Demo (Gradio)

For a quick browser-based demo, launch a web UI with `web/webapp_demo.py`:

![Gradio web UI screenshot](docs/ui_screenshot.png)

```bash
pip install gradio
python web/webapp_demo.py --model pv_anomaly_yolo11s.pt
# or: MODEL_PATH=pv_anomaly_yolo11s.pt python web/webapp_demo.py
```

Then open `http://localhost:7860`. The UI has two tabs:

- **Single-Image Detection** — upload one or more thermal images, adjust the confidence threshold, and view the annotated images plus a class/confidence table.
- **Field Analysis (Flight)** — upload all frames from a flight as a ZIP (with an optional metadata CSV); `field_analysis.py` runs in the background, performing detection and geographic deduplication, and returns `faults.csv` / `faults.kml` / `field_map.html` / `field_report.pdf` as downloadable outputs. If the "Build orthomosaic" box is checked (requires a running NodeODM/WebODM), a `field_overlay.png` overlay is also produced; if unchecked, it runs in map+report-only mode without an orthomosaic. Tested end-to-end on a real flight: 15 frames, 57 raw detections → 41 unique faults.

> Note: This demo can be deployed for free on [Hugging Face Spaces](https://huggingface.co/spaces) — just upload `web/webapp_demo.py` as `app.py`, keep `field_pipeline/` alongside it, and upload your model weights as `pv_anomaly_yolo11s.pt` to a Space. The Field Analysis tab works on Spaces in no-orthomosaic mode (no NodeODM).

## Label Review App and the Active-Learning Loop

While `web/webapp_demo.py` is the public-facing demo, `detection_apps/label_review.py` is a desktop app **for your use only**: it's an "operator" tool for reviewing the model's predictions on new images, correcting them, manually adding missed labels, and growing the training dataset over time:

![Label Review desktop app — model auto-labels a white-hot thermal frame; the reviewer confirms, resizes, reclassifies, or adds boxes before approving each image into the dataset](docs/label_review_ui.png)
*A white-hot thermal frame auto-labeled by `pv_anomaly_yolo11s.pt`. The side panel lists every detected box, the color legend maps keys 1–9 to fault classes, the confidence slider sets the auto-label threshold, and "Approve and Next" writes the corrected YOLO `.txt` and advances. Progress shows as "X/Y reviewed".*

```bash
pip install PySide6
python detection_apps/label_review.py
```

In the app, use *File > Open Folder* to pick an image folder and *File > Load Model* to pick `pv_anomaly_yolo11s.pt`. The app auto-labels every unlabeled image (adjustable confidence threshold, **0.20 by default** — see [Real-flight spot-check](#training-results) for why), and for each image you can:

- **Drag** to draw a new box for a missed anomaly,
- **Click** to select a box, **drag a corner/edge handle** to resize it, **Delete** to remove it,
- Use **keys 1-9** to change the selected box's class (or the class of the next box you draw) — a **color legend** in the side panel shows which color maps to which fault type,
- Navigate with **← / →**, and save + advance with **"Approve and Next"**.

*File > Set Output Folder...* lets you choose where the labeled dataset gets written instead of the default `labels/` folder next to your images — useful for keeping a review session's output separate before merging it into the main dataset. *File > Convert Folder to White-Hot...* batch-converts a folder of colored-palette images to the white-hot format up front (see [Colored Thermal Cameras](#colored-thermal-cameras-ironbowrainbow)).

Progress is tracked as "`X/Y reviewed`" (`.label_review_state.json`). The result is a clean YOLO dataset, in an `images/` + `labels/` (or flat folder) layout, ready to feed directly into `training_tools/model_train.py` or a Kaggle training notebook.

**Active-learning loop:** review images from new field visits with this tool → fold the accumulated corrections into the existing dataset → fine-tune with `training_tools/model_train.py` (see [Why the Fine-Tune Lost](#why-the-fine-tune-lost) for the learning-rate lesson) → deploy the new `pv_anomaly_yolo11s.pt` in both `label_review.py` and `webapp_demo.py`. This is how the model gets stronger over time on data from your actual site, especially for the weak classes shown in [Training Results](#training-results).

> Docker/compatibility note: this tool is a fully standalone desktop app — no Docker, no network port — so it can run alongside the WebODM Docker stack (see the Field Map section) without conflict.

### Standalone .exe (no Python required)

`detection_apps/app_hub.py` is a single launcher window with a **Detection** menu for switching between tools (currently: Label Review) instead of running separate scripts from the command line. It's what gets packaged into a one-file Windows executable via PyInstaller — someone can download it and double-click, no Python install needed:

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name SolarPanelDetection \
    --collect-all ultralytics --collect-all torch --collect-all torchvision --collect-all cv2 \
    --paths detection_apps \
    detection_apps/app_hub.py
```

(Or reuse the committed spec: `pyinstaller detection_apps/SolarPanelDetection.spec`, run from the repo root.) The result is `dist/SolarPanelDetection.exe` — around 300+ MB since it bundles torch/ultralytics/OpenCV, which is also why it isn't committed to this repo (past GitHub's 100 MB file limit). Distribute it via [GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github) instead if you need to share the built binary.

## Roadmap

- **Fully automated active-learning loop** — close the loop between `label_review.py` and `model_train.py`: auto-label new images, accumulate reviewed corrections, and automatically trigger a fine-tune once enough new labeled data has built up, instead of doing each step by hand.
- **Web-based automation** — move the auto-label → review → retrain cycle behind a website, so new field data can be uploaded, labeled, and used to improve the model without touching the command line.
- **Model upgrades** — evaluate newer architectures (e.g. YOLOv10/YOLO12 or later) against the current YOLO11s production model as candidates for replacing it.
- **Weak-class data collection** — targeted collection of `StringReversedPolarity` and `MultiDiode` examples (see [Training Results](#training-results)) to close the biggest accuracy gaps.

## Acknowledgments

Thanks to **Selenka Enerji** for providing field access and the thermal drone imagery that this project's dataset and evaluations are built on.

## License

See the [LICENSE](LICENSE) file for details.
