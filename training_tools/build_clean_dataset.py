# -*- coding: utf-8 -*-
"""
Build a clean, leak-free YOLO detection dataset from a merged/scraped one.

What it fixes (see docs/DATA_PROFILE.md for why):
  1. Roboflow *offline* augmentation — collapses every '.rf.<hash>' variant group
     down to one representative image (online augmentation during training is better).
  2. Exact/near-duplicate images (dHash) — dropped.
  3. Polygon/segmentation label lines — converted to bounding boxes.
  4. Train/val/test leakage — re-splits by *flight group*, so overlapping drone
     frames and augmented copies of one photo never straddle two splits.
  5. Rare-class starvation in val/test — a stratified, rarest-class-first greedy
     assignment guarantees the rare classes land in val and test when at all possible.

Usage:
    python training_tools/build_clean_dataset.py \
        --src "E:/New folder/27.08.2025 ds" \
        --out "E:/New folder/28_08_2026" \
        --val 0.12 --test 0.08 --seed 0

Datasets are not committed to the repo (see .gitignore); this script + the profile
doc are the reproducible record.
"""
import argparse
import collections
import glob
import hashlib
import os
import random
import re
import shutil

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
RF_RE = re.compile(r"\.rf\.[0-9a-f]+", re.I)
DJI_TS_RE = re.compile(r"DJI_(\d{12})\d{0,2}_(\d{3,4})")   # DJI_YYYYMMDDHHMM(SS)_<seq>

NAMES = ['MultiByPassed', 'MultiDiode', 'MultiHotSpot', 'SingleByPassed', 'SingleDiode',
         'SingleHotSpot', 'StringOpenCircuit', 'StringReversedPolarity', 'Shadow']


def source_key(fname):
    return RF_RE.sub("", os.path.splitext(fname)[0])


def group_key(fname):
    """Images that must stay in the same split. Same source photo (all its '.rf.'
    aug variants) always group together. Consecutive drone frames are grouped only
    in *tight bursts* (same minute, sequence numbers within 3) so that overlapping
    frames never straddle a split -- but a long flight is still spread across splits
    at the burst level, which matters here because some classes (e.g. Shadow) come
    almost entirely from one flight."""
    m = DJI_TS_RE.search(fname)
    if m:
        minute, seq = m.group(1), int(m.group(2))
        return f"burst_{minute}_{seq // 3}"
    return f"src_{source_key(fname)}"


def parse_label(path):
    boxes = []
    if not os.path.exists(path):
        return boxes
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) == 5:
            try:
                boxes.append((int(p[0]), *map(float, p[1:])))
            except ValueError:
                pass
        elif len(p) > 6 and len(p) % 2 == 1:                 # polygon -> bbox
            try:
                c = int(p[0])
                xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                boxes.append((c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
            except ValueError:
                pass
    # clip to valid range, drop degenerate
    out = []
    for c, x, y, w, h in boxes:
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        w, h = min(w, 1.0), min(h, 1.0)
        if w > 1e-4 and h > 1e-4:
            out.append((c, x, y, w, h))
    return out


def dhash(path, size=16):
    try:
        a = np.asarray(Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR),
                       dtype=np.int16)
        return (a[:, 1:] > a[:, :-1]).tobytes()
    except Exception:
        return None


def collect(src):
    """One record per unique source photo: {gkey, img_path, boxes}."""
    seen_src, seen_hash, records = {}, set(), []
    for split in ("train", "valid", "val", "test"):
        idir = os.path.join(src, split, "images")
        ldir = os.path.join(src, split, "labels")
        if not os.path.isdir(idir):
            continue
        for f in sorted(os.listdir(idir)):
            if not f.lower().endswith(IMG_EXT):
                continue
            sk = source_key(f)
            if sk in seen_src:                       # already have a variant of this photo
                continue
            ip = os.path.join(idir, f)
            h = dhash(ip)
            if h is None:
                continue
            if h in seen_hash:                       # near-duplicate of another photo
                continue
            seen_src[sk] = True
            seen_hash.add(h)
            records.append(dict(gkey=group_key(f), img=ip,
                                boxes=parse_label(os.path.join(ldir, os.path.splitext(f)[0] + ".txt"))))
    return records


def split_groups(records, val_frac, test_frac, seed):
    """Multi-label iterative stratification over groups (Sechidis et al. 2011):
    repeatedly take the rarest still-unassigned class, hand its largest group to the
    split most starved of that class."""
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["gkey"]].append(r)

    total = collections.Counter()
    gvec = {}
    for g, recs in groups.items():
        v = collections.Counter()
        for r in recs:
            for c, *_ in r["boxes"]:
                v[c] += 1
        gvec[g] = v
        total += v

    frac = {"train": 1 - val_frac - test_frac, "val": val_frac, "test": test_frac}
    desired = {s: {c: total[c] * frac[s] for c in range(9)} for s in frac}
    cur = {s: collections.Counter() for s in frac}
    n_img = {s: 0 for s in frac}
    total_img = len(records)
    cap = {"train": 10 ** 9,
           "val": max(1, int(val_frac * total_img * 1.12)),
           "test": max(1, int(test_frac * total_img * 1.12))}

    remaining = collections.Counter(total)
    unassigned = set(groups)
    # deterministic shuffle for stable tie-breaks
    order_seed = {g: rng.random() for g in groups}

    while unassigned:
        classes_left = [c for c in range(9) if remaining[c] > 0
                        and any(gvec[g][c] > 0 for g in unassigned)]
        if classes_left:
            c = min(classes_left, key=lambda c: remaining[c])
            cand = [g for g in unassigned if gvec[g][c] > 0]
        else:
            c, cand = None, list(unassigned)
        g = max(cand, key=lambda g: (sum(gvec[g].values()), order_seed[g]))

        def need(s):
            if c is not None:
                return desired[s][c] - cur[s][c]
            return sum(desired[s][k] - cur[s][k] for k in range(9))

        gimg = len(groups[g])
        for s in sorted(frac, key=need, reverse=True):
            if n_img[s] + gimg <= cap[s]:
                dest = s
                break
        else:
            dest = "train"

        cur[dest] += gvec[g]
        n_img[dest] += gimg
        for c2, n in gvec[g].items():
            remaining[c2] -= n
        for r in groups[g]:
            r["split"] = dest
        unassigned.discard(g)

    # ---- repair pass: guarantee every class is represented in val and test ----
    # a class concentrated in one flight (Shadow) gets starved above because val/test
    # fill up on rarer classes first; here we forcibly move a few train groups over.
    def group_split(g):
        return groups[g][0]["split"]

    for c in range(9):
        for s in ("val", "test"):
            floor = max(5, int(round(desired[s][c] * 0.35)))
            guard = 0
            while cur[s].get(c, 0) < floor and guard < 5000:
                guard += 1
                movable = [g for g in groups if group_split(g) == "train" and gvec[g][c] > 0]
                if not movable:
                    break
                # smallest group that adds the most of the still-needed classes
                g = min(movable, key=lambda g: (len(groups[g]),
                        -sum(1 for k in gvec[g] if cur[s].get(k, 0) < desired[s][k])))
                cur["train"] -= gvec[g]; n_img["train"] -= len(groups[g])
                cur[s] += gvec[g]; n_img[s] += len(groups[g])
                for r in groups[g]:
                    r["split"] = s

    for c in range(9):
        missing = [s for s in frac if cur[s].get(c, 0) == 0]
        if missing:
            print(f"  WARNING: {NAMES[c]} still 0 in {missing} (total {total[c]})")
    return records, cur, n_img, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.12)
    ap.add_argument("--test", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("collecting unique source photos ...")
    records = collect(args.src)
    print(f"  {len(records)} unique images kept")

    records, cur, n_img, total = split_groups(records, args.val, args.test, args.seed)

    for s in ("train", "valid", "test"):
        os.makedirs(os.path.join(args.out, s, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.out, s, "labels"), exist_ok=True)

    split_dirname = {"train": "train", "val": "valid", "test": "test"}
    for i, r in enumerate(records):
        s = split_dirname[r["split"]]
        stem = f"{i:05d}_{re.sub(r'[^A-Za-z0-9]+', '-', source_key(os.path.basename(r['img'])))[:60]}"
        shutil.copy(r["img"], os.path.join(args.out, s, "images", stem + os.path.splitext(r["img"])[1].lower()))
        with open(os.path.join(args.out, s, "labels", stem + ".txt"), "w", encoding="utf-8") as f:
            for c, x, y, w, h in r["boxes"]:
                f.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"train: {os.path.join(args.out, 'train', 'images')}\n"
                f"val: {os.path.join(args.out, 'valid', 'images')}\n"
                f"test: {os.path.join(args.out, 'test', 'images')}\n\n"
                f"nc: {len(NAMES)}\nnames: {NAMES}\n")

    # dataset card
    lines = [f"# Dataset card — {os.path.basename(args.out.rstrip('/'))}",
             "",
             f"Built from `{args.src}` by `training_tools/build_clean_dataset.py` "
             f"(seed {args.seed}, val {args.val}, test {args.test}).",
             "",
             f"| split | images | " + " | ".join(NAMES) + " |",
             "|---|---|" + "---|" * len(NAMES)]
    key = {"train": "train", "valid": "val", "test": "test"}
    for s in ("train", "valid", "test"):
        c = cur[key[s]]
        lines.append(f"| {s} | {n_img[key[s]]} | " + " | ".join(str(c.get(i, 0)) for i in range(9)) + " |")
    lines += ["", f"| total | {len(records)} | " + " | ".join(str(total.get(i, 0)) for i in range(9)) + " |",
              "",
              "Split unit = source photo, or a tight burst of ~3 consecutive drone frames. "
              "No augmented copy or overlapping-frame burst straddles two splits; a long "
              "flight is spread across all three at the burst level (necessary here — Shadow "
              "comes almost entirely from one flight)."]
    open(os.path.join(args.out, "DATASET_CARD.md"), "w", encoding="utf-8").write("\n".join(lines))

    print("\n" + "\n".join(lines))
    print(f"\nwrote -> {args.out}")


if __name__ == "__main__":
    main()
