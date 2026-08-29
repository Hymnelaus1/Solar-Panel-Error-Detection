# External datasets — what's actually usable

Survey of publicly available thermal PV datasets, run August 2026 against the two things
this project is short of: **more unique scenes** and **consistent rare-class labels**
(see [DATA_PROFILE.md](DATA_PROFILE.md)).

Datasets are git-ignored. Downloaded copies live in `external_data/` locally.

## Usable

### 1. InfraredSolarModules — Raptor Maps (MIT)

<https://github.com/RaptorMaps/InfraredSolarModules>

20,000 single-module IR crops, **24×40 px**, 8-bit grayscale, one class label per crop.
Professionally annotated by a commercial PV inspection company.

| class | n | maps to ours |
|---|---|---|
| No-Anomaly | 10,000 | background |
| Cell | 1,877 | SingleHotSpot |
| Vegetation | 1,639 | *(new capability)* |
| **Diode** | **1,499** | SingleDiode |
| Cell-Multi | 1,288 | MultiHotSpot |
| Shadowing | 1,056 | Shadow |
| Cracking | 940 | *(new capability)* |
| Offline-Module | 827 | ~StringOpenCircuit |
| Hot-Spot | 249 | SingleHotSpot |
| Hot-Spot-Multi | 246 | MultiHotSpot |
| Soiling | 204 | *(new capability)* |
| **Diode-Multi** | **175** | MultiDiode |

**It is classification, not detection** — the crops are far too small to train a detector
on. Two real uses:

1. **Second-stage classifier.** Our detector localises an anomaly, we crop the box and
   classify it with a model trained here. This attacks the `MultiDiode` problem directly:
   1,674 consistently-labelled diode crops against our 374 inconsistent boxes.
2. **A labelling rule we did not have.** Visual inspection of the crops shows the
   professional convention plainly:
   - **Diode** = *one* substring band bright (≈ ⅓ of the module)
   - **Diode-Multi** = *two or more* substring bands bright
   - **Cell** vs **Cell-Multi** = one bright cell vs several
   - **Offline-Module** = the whole module uniformly warm

   Our `MultiDiode` boxes span 0.26 %–11.7 % of the frame (a 45× spread), which is not
   one visual concept. Adopting the substring-count rule above is the concrete fix.

No `StringReversedPolarity` equivalent — that class stays starved.

### 2. Thermal PV Panel Detection, Sindos/Thessaloniki (CC-BY-4.0)

<https://zenodo.org/records/16420123>

353 images, 640×512, white-hot grayscale, DJI Mavic 3T — **the same modality as ours**.
Already in YOLO format with train/val/test folders. **26,678 boxes, all one class: the PV
module itself** (the title says "fault detection", the labels do not).

Flight date `2023-02-13`; **zero overlap** with any frame in our dataset.

Use: train a panel-region detector, then discard fault detections that fall outside a
panel. Our auto-labelling run put boxes on bare ground and sky in the Bafa flight — this
removes that whole class of false positive without touching the fault model.

## Not usable

- **ThermoSolar-PV** (Kaggle `pkdarabi/solarpanel`, and the GitHub projects built on it) —
  this *is* our dataset. Our nine class names are its class names; every re-publication
  traces back to the same Roboflow project. Re-downloading adds nothing. It also explains
  the label inconsistency: the original is itself a merge of several sources.
- **PVEL-AD** (36,543 images) — electroluminescence, not thermal. Lab imaging of individual
  cells under current injection. Different modality, different failure signatures.
- **"Aerial Infrared Health Monitoring of Solar PV Farms at Scale"** (arXiv 2503.02128,
  6,155 farms) — by far the largest, but the paper carries no availability statement and
  no download link. Treat as unreleased unless the authors say otherwise.
- Assorted small Roboflow thermal sets (191–596 images, 200×160 px) — too small and too
  low-resolution to move the numbers, and several are re-exports of ThermoSolar-PV.

## The honest conclusion

There is no public dataset that fixes `StringReversedPolarity`. Nothing found has that
class at all. That gap closes only with our own flights, plus the
`autolabel.py` → `label_review.py` loop over the raw thermal folders.

What the external data *does* buy us: a consistent definition for the diode classes, a
20k-crop classifier corpus, three new fault types we don't currently detect
(vegetation, soiling, cracking), and a free false-positive filter.
