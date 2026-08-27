# -*- coding: utf-8 -*-
"""
Field Analysis — a SINGLE-COMMAND end-to-end pipeline.

You give it a flight folder; the script then:
 1. Sends the frames to NodeODM to build an orthomosaic (WebODM must be installed),
 2. Runs field_map.py for detection + geographic deduplication,
 3. Runs ortho_overlay.py to mark faults on the orthomosaic,
 4. Produces a one-page PDF field report.

Outputs (in the --out folder): odm_orthophoto.tif, faults.csv, faults.kml,
field_map.html, field_overlay.png, field_report.pdf

Usage:
  python field_analysis.py --images FLIGHT_FOLDER --model pv_anomaly_yolo11s.pt --out report/
  python field_analysis.py --images FRAMES --model pv_anomaly_yolo11s.pt --out report/ \
      --meta-csv dji_metadata.csv --agl 25            # EXIF-less frames
  python field_analysis.py ... --ortho existing_ortho.tif   # skip the ODM step
  python field_analysis.py ... --skip-ortho              # no orthomosaic (map only)

NodeODM access: WebODM's processing node is not exposed externally in a
default install. Set up this one-time loopback bridge:
  docker run -d --name nodeodm-proxy --restart unless-stopped \
      --network webodm_default -p 127.0.0.1:3000:3000 alpine/socat \
      tcp-listen:3000,fork,reuseaddr tcp-connect:node-odx-1:3000
"""
import argparse
import csv
import io
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def log(msg):
    print(f"[field_analysis] {msg}", flush=True)


# ---------------------------------------------------------------- NodeODM
def odm_create_orthophoto(images_dir, node_url, out_dir, fast=True):
    """Uploads frames to NodeODM, returns the GeoTIFF path once the orthomosaic is done."""
    files = sorted(f for f in os.listdir(images_dir)
                   if f.lower().endswith(IMG_EXTS))
    if len(files) < 3:
        raise SystemExit(f"ERROR: {images_dir} needs at least 3 images")

    r = requests.get(f"{node_url}/info", timeout=10)
    r.raise_for_status()
    log(f"NodeODM {r.json().get('version')} ready, uploading {len(files)} frames")

    options = '[{"name":"fast-orthophoto","value":true},{"name":"feature-quality","value":"medium"}]' \
        if fast else '[{"name":"feature-quality","value":"high"}]'
    r = requests.post(f"{node_url}/task/new/init",
                      data={"name": f"field-analysis-{datetime.now():%Y%m%d-%H%M}",
                            "options": options}, timeout=30)
    uuid = r.json()["uuid"]

    for i in range(0, len(files), 25):
        batch = files[i:i + 25]
        payload = [("images", (f, open(os.path.join(images_dir, f), "rb"),
                    "image/jpeg")) for f in batch]
        try:
            r = requests.post(f"{node_url}/task/new/upload/{uuid}",
                              files=payload, timeout=600)
            if not r.json().get("success"):
                raise SystemExit(f"Upload error: {r.text[:200]}")
        finally:
            for _, (_, fh, _) in payload:
                fh.close()
        log(f"uploaded: {min(i + 25, len(files))}/{len(files)}")

    requests.post(f"{node_url}/task/new/commit/{uuid}", timeout=60)
    log(f"task started (uuid={uuid}), waiting for processing...")

    while True:
        info = requests.get(f"{node_url}/task/{uuid}/info", timeout=30).json()
        code = info.get("status", {}).get("code")
        if code == 40:
            break
        if code in (30, 50):
            raise SystemExit(f"ODM task failed: {info}")
        log(f"  processing... progress {info.get('progress', 0):.0f}%")
        time.sleep(60)

    log("orthomosaic ready, downloading...")
    r = requests.get(f"{node_url}/task/{uuid}/download/all.zip",
                     stream=True, timeout=1800)
    zpath = os.path.join(out_dir, "odm_all.zip")
    with open(zpath, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith("odm_orthophoto.tif"))
        z.extract(member, out_dir)
    os.remove(zpath)
    ortho = os.path.join(out_dir, *member.split("/"))
    log(f"orthomosaic: {ortho}")
    return ortho


# ---------------------------------------------------------------- sub-steps
def run_step(script, args_list):
    cmd = [sys.executable, os.path.join(HERE, script)] + args_list
    log(">> " + " ".join(os.path.basename(a) for a in cmd[1:3]))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    print(p.stdout)
    if p.returncode != 0:
        print(p.stderr, file=sys.stderr)
        raise SystemExit(f"{script} failed (exit code {p.returncode})")
    return p.stdout


# ---------------------------------------------------------------- PDF report
def build_pdf(out_dir, stats, overlay_png=None):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas as pdfcanvas
    from reportlab.lib.utils import ImageReader

    pdf_path = os.path.join(out_dir, "field_report.pdf")
    c = pdfcanvas.Canvas(pdf_path, pagesize=A4)
    w, h = A4
    y = h - 2 * cm

    c.setFont("Helvetica-Bold", 18)
    c.drawString(2 * cm, y, "Field Analysis Report")
    c.setFont("Helvetica", 10)
    y -= 0.7 * cm
    c.drawString(2 * cm, y, datetime.now().strftime("%d.%m.%Y %H:%M"))
    y -= 1 * cm

    c.setFont("Helvetica", 11)
    for line in stats["summary"]:
        c.drawString(2 * cm, y, line)
        y -= 0.55 * cm
    y -= 0.4 * cm

    if stats["class_counts"]:
        c.setFont("Helvetica-Bold", 12)
        c.drawString(2 * cm, y, "Faults by Class")
        y -= 0.6 * cm
        c.setFont("Helvetica", 10)
        for cls, n in stats["class_counts"].most_common():
            c.drawString(2.4 * cm, y, f"{cls}: {n}")
            y -= 0.5 * cm

    if overlay_png and os.path.exists(overlay_png):
        img = ImageReader(overlay_png)
        iw, ih = img.getSize()
        maxw, maxh = w - 4 * cm, y - 2.5 * cm
        scale = min(maxw / iw, maxh / ih)
        if scale > 0:
            c.drawImage(img, 2 * cm, y - ih * scale,
                        width=iw * scale, height=ih * scale)

    c.setFont("Helvetica-Oblique", 8)
    c.drawString(2 * cm, 1.2 * cm,
                 "Solarpanelerrordetection - generated by field_analysis.py")
    c.save()
    log(f"PDF report: {pdf_path}")
    return pdf_path


# ---------------------------------------------------------------- main flow
def main():
    ap = argparse.ArgumentParser(description="Single-command field analysis")
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-csv", default=None)
    ap.add_argument("--agl", type=float, default=None)
    ap.add_argument("--hfov", type=float, default=61.0)
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--node-url", default="http://127.0.0.1:3000")
    ap.add_argument("--ortho", default=None, help="Existing GeoTIFF (skips the ODM step)")
    ap.add_argument("--skip-ortho", action="store_true", help="Run without an orthomosaic")
    ap.add_argument("--slow", action="store_true", help="Full quality instead of fast-orthophoto")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 1) orthomosaic
    ortho = args.ortho
    if not ortho and not args.skip_ortho:
        ortho = odm_create_orthophoto(args.images, args.node_url,
                                      args.out, fast=not args.slow)

    # 2) detection + deduplication
    fm_args = ["--images", args.images, "--model", args.model,
               "--out", args.out, "--hfov", str(args.hfov),
               "--eps", str(args.eps), "--conf", str(args.conf)]
    if args.meta_csv:
        fm_args += ["--meta-csv", args.meta_csv]
    if args.agl:
        fm_args += ["--agl", str(args.agl)]
    stdout = run_step("field_map.py", fm_args)

    # 3) overlay
    overlay = None
    faults_csv = os.path.join(args.out, "faults.csv")
    if ortho and os.path.exists(faults_csv):
        overlay = os.path.join(args.out, "field_overlay.png")
        run_step("ortho_overlay.py", ["--ortho", ortho, "--faults", faults_csv,
                                       "--out", overlay])

    # 4) PDF
    counts = Counter()
    n_faults = 0
    if os.path.exists(faults_csv):
        with open(faults_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                counts[row["class"]] += 1
                n_faults += 1
    summary = [ln for ln in stdout.splitlines() if ln.strip()][-3:]
    summary.insert(0, f"Total unique faults: {n_faults}")
    if ortho:
        summary.append(f"Orthomosaic: {os.path.basename(ortho)}")
    build_pdf(args.out, {"summary": summary, "class_counts": counts}, overlay)

    log("DONE. Outputs: " + os.path.abspath(args.out))


if __name__ == "__main__":
    main()
