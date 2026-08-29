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

**But it is also undertrained, not overfit.** Both 70-epoch runs were still climbing when
they stopped (clean: +0.043 mAP50 over its last 15 epochs, val box-loss minimum at the
final epoch). Equal epochs is not equal training when one set has 4× the files: the clean
run saw a quarter of the gradient steps. A 300-epoch clean run is the fair test, and until
it finishes, **0.5818 is a floor, not the ceiling**.

## Next steps ranked

1. Track the clean-split mAP from now on and retire the old numbers. The README's 0.725
   was measured on a split that shares 47 source photos with its training set.
2. Grow the rare classes semi-automatically: `training_tools/autolabel.py` pre-labels the
   raw thermal folders with the current model, then `detection_apps/label_review.py` to
   correct — far cheaper than annotating from zero.
3. If a fresh model still can't clear the old baseline on the clean val, the ceiling is
   the ~2,371 unique images / 36-scene rare classes, and the effort belongs in data
   collection, not training.
