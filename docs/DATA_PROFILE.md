# Dataset profile & the clean re-split

Run `python training_tools/profile_dataset.py --src <dataset>` to reproduce the numbers
below on any YOLO-format split.

## What the profiler found on the training set (Aug 2026)

The working dataset is a merge of DJI thermal drone frames, orthomosaic crops, and a
few public sets, exported through Roboflow.

| metric | value | note |
|---|---|---|
| train image files | 8,143 | |
| **unique source photos** | **~2,371** | every photo baked out 2–6× by Roboflow *offline* augmentation |
| classes | 9 | |
| image size / mode | 640×640, grayscale (white-hot) | RGB container, R=G=B — no colour-palette contamination |
| polygon label lines | 156 (in ~9 files) | segmentation rows in a detection set |
| empty / missing labels | 20 | |
| out-of-bounds / degenerate boxes | 0 | |

### The real problem is data volume, not architecture

| class | train boxes | **unique source photos** | val mAP@50 (old model) |
|---|---|---|---|
| MultiByPassed | 365 | ~98 | 0.94 — distinctive, survives low N |
| MultiDiode | 981 | ~163 | 0.47 — visually confusable |
| **StringReversedPolarity** | 137 | **~36** | 0.37 |

`StringReversedPolarity` and `MultiDiode` are not model-limited, they are **data-starved**.
More epochs or a bigger backbone will not move them; more labelled scenes will.

`Shadow` (1,665 boxes) comes from **exactly one flight** (`2025-02-26 15:xx`). Any split
that keeps that flight intact leaves the other two splits with zero Shadow.

### Split leakage in the original train/val/test

| overlap | shared source photos |
|---|---|
| train ∩ valid | 47 |
| train ∩ test | 5 |
| valid ∩ test | 1 |

Plus 73 pairs of consecutive (<3 s apart) drone frames inside `valid`. The published
`0.725` baseline mAP is therefore optimistic by an estimated 2–4 points.

The **test set is unusable for model selection**: 68 images, 73 % Shadow, and *zero*
`MultiByPassed` / `StringReversedPolarity`.

## The clean re-split — `28_08_2026`

`training_tools/build_clean_dataset.py` rebuilds the dataset:

1. Collapse every `.rf.<hash>` variant group to one representative image (train with
   Ultralytics' online augmentation instead).
2. Drop near-duplicate images (dHash).
3. Convert polygon label rows to bounding boxes; clip/clamp coordinates.
4. Re-split by **group** — a source photo, or a tight burst of ~3 consecutive drone
   frames — so no augmented copy or overlapping burst straddles two splits.
5. Multi-label iterative stratification + a repair pass that guarantees every class
   appears in `valid` and `test` (needed for `Shadow`).

Result: **2,831 unique images**, 0 cross-split leakage, every class evaluable.

```
python training_tools/build_clean_dataset.py \
    --src "27.08.2025 ds" --out "28_08_2026" --val 0.13 --test 0.09 --seed 0
```

(Datasets are git-ignored; this script + `DATASET_CARD.md` in the output folder are the
reproducible record.)

## The leakage, measured

Three models scored on the clean `test` split — the only split that no model trained on,
except that the two trained on the *original* data did see those photos there (as
augmented copies):

| model | trained on | clean-test mAP50 | its own val mAP50 |
|---|---|---|---|
| production (yolo11s) | original | 0.9397 | — |
| yolo12s, 70 ep | original | 0.8855 | 0.7307 |
| yolo12s, 70 ep | clean split | **0.5818** | 0.6320 |

The middle row is the proof. A model should not score **15 points higher** on a held-out
test set than on its own validation set. It does here because that "test" set contains
photos it trained on, while its own val — drawn from the original, leaky split — is at
least partly honest. Production's 0.9397 is the same effect, larger.

The bottom row is the only number with no contamination anywhere in it.

Both 70-epoch runs were still climbing when they stopped, so that figure was a floor, not
a ceiling — equal epochs is not equal training when one set has 4× the files. The fair
test was a long run on the clean data.

### The long run settles it

300 epochs requested, **stopped at 264** by early stopping. Best validation mAP50 **0.6546
at epoch 178**; test mAP50 **0.5995**.

| epoch | 25 | 50 | 70 | 100 | 150 | 200 | 250 |
|---|---|---|---|---|---|---|---|
| val mAP50 | 0.443 | 0.525 | 0.576 | 0.601 | 0.627 | 0.619 | 0.613 |

It converged and then began to overfit — validation box-loss bottomed out at epoch 212 and
rose after. Quadrupling the epochs bought **+0.018 test mAP50** (0.5818 → 0.5995).

**≈0.60 test / ≈0.65 val is the real ceiling for 2,041 unique training images.** Every
number above it in this project's history — the README's 0.725 included — came from
evaluating on photos the model had trained on.

Per-class on the honest test split:

| class | mAP50 | | class | mAP50 |
|---|---|---|---|---|
| SingleByPassed | 0.891 | | SingleHotSpot | 0.606 |
| MultiByPassed | 0.778 | | Shadow | 0.560 |
| MultiHotSpot | 0.669 | | StringOpenCircuit | 0.537 |
| SingleDiode | 0.612 | | **MultiDiode** | **0.406** |
| | | | **StringReversedPolarity** | **0.337** |

### Two different problems, not one

Splitting the 264-epoch model's error into *did not find it* vs *found it and named it
wrong* (IoU 0.5, conf 0.25, on the clean test split):

| class | n | found | of those, named right |
|---|---|---|---|
| SingleByPassed | 117 | 91.5 % | 96.3 % |
| MultiHotSpot | 154 | 87.7 % | 84.4 % |
| **MultiDiode** | 37 | **86.5 %** | **59.4 %** |
| **SingleDiode** | 67 | **85.1 %** | **52.6 %** |
| MultiByPassed | 13 | 84.6 % | 81.8 % |
| SingleHotSpot | 96 | 75.0 % | 84.7 % |
| StringOpenCircuit | 45 | 73.3 % | 93.9 % |
| Shadow | 55 | 67.3 % | 100 % |
| StringReversedPolarity | 5 | 60.0 % | 100 % |

*(the last two rows rest on 5 and 13 instances — treat as indicative)*

The diode classes are **found more often than average and named worse than anything else**.
Where they go wrong is almost entirely into the hot-spot classes:

```
SingleDiode  -> MultiHotSpot   23     <- the single largest error in the model
MultiHotSpot <-> SingleHotSpot 11+11
MultiDiode   -> MultiHotSpot    9
MultiHotSpot -> SingleDiode     8
```

That is the same boundary the box-size histograms flagged (MultiDiode↔MultiHotSpot
distribution overlap 0.79, SingleDiode↔SingleHotSpot 0.65).

So the low `MultiDiode` mAP is **not** a detection failure. Shadow, StringOpenCircuit and
StringReversedPolarity are the opposite case — named perfectly whenever found, but found
only 60-73 % of the time. Those two need different fixes: a classifier for the first, more
data for the second.

### What this rules out

Three architectures (yolo11s, yolo12s, yolo11m) all land within 0.005 of each other on the
old split. Four times the epochs moves the clean number by 0.018. De-duplication and a
leak-free re-split do not raise it either — they only stop it being overstated.

Collapsing all nine classes into one `Anomaly` class does not help either. Trained the same
way and scored on localisation alone (the 9-class model's boxes collapsed to one class so
both answer the same question), the two are within noise of each other:

| conf | 1-class recall / F1 | 9-class recall / F1 |
|---|---|---|
| 0.15 | 0.868 / 0.642 | 0.854 / 0.678 |
| 0.25 | 0.839 / 0.716 | 0.827 / 0.710 |
| 0.40 | 0.739 / 0.737 | 0.781 / 0.743 |

Removing the naming pressure does not make the detector find more. (The 1-class model got
there in 70 epochs against the other's 264, which is a small efficiency win, not a
capability one.)

### What is left

- **A second-stage classifier**, for the diode↔hot-spot naming failure. The detector
  already localises those boxes; something else should name them. Raptor Maps supplies
  1,674 consistently-labelled diode crops against our 374 (see
  [EXTERNAL_DATA.md](EXTERNAL_DATA.md)).
- **Ensembling.** Weighted box fusion of two checkpoints raised per-class precision by
  10-28 points at equal recall — the only training-side change measured so far that helps.
- **Data**, for the classes that are missed rather than mislabelled: 2,371 unique photos,
  and `StringReversedPolarity` living in about 36 scenes.

## Next steps ranked

1. Track the clean-split mAP from now on and retire the old numbers. The README's 0.725
   was measured on a split that shares 47 source photos with its training set.
2. Grow the rare classes semi-automatically: `training_tools/autolabel.py` pre-labels the
   raw thermal folders with the current model, then `detection_apps/label_review.py` to
   correct — far cheaper than annotating from zero.
3. If a fresh model still can't clear the old baseline on the clean val, the ceiling is
   the ~2,371 unique images / 36-scene rare classes, and the effort belongs in data
   collection, not training.
