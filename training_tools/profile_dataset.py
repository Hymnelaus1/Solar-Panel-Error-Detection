# -*- coding: utf-8 -*-
"""
Profile a YOLO detection dataset: structure, label integrity, class balance,
box geometry, and — most importantly for scraped/merged sets — how many *unique*
source photos actually back the file count, and whether the train/val/test splits
leak into each other.

Usage:
    python training_tools/profile_dataset.py --src "path/to/dataset"

Expects <src>/{train,valid,test}/{images,labels} in YOLO format. `valid` or `val`
are both accepted; missing splits are skipped.
"""
import argparse
import collections
import glob
import hashlib
import os
import re

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
RF_RE = re.compile(r"\.rf\.[0-9a-f]+", re.I)
DJI_RE = re.compile(r"DJI_(\d{10})")


def source_key(fname):
    """Filename with the Roboflow '.rf.<hash>' augmentation tag removed."""
    stem = os.path.splitext(fname)[0]
    return RF_RE.sub("", stem)


def parse_label(path):
    """Return (boxes, n_bad, n_poly). Polygon lines (odd field count > 5) are
    converted to their bounding box."""
    boxes, n_bad, n_poly = [], 0, 0
    if not os.path.exists(path):
        return boxes, n_bad, n_poly
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if not p:
            continue
        if len(p) == 5:
            try:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                boxes.append((c, x, y, w, h))
            except ValueError:
                n_bad += 1
        elif len(p) > 6 and len(p) % 2 == 1:
            try:
                c = int(p[0])
                xs = list(map(float, p[1::2]))
                ys = list(map(float, p[2::2]))
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                boxes.append((c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
                n_poly += 1
            except ValueError:
                n_bad += 1
        else:
            n_bad += 1
    return boxes, n_bad, n_poly


def dhash(path, size=16):
    try:
        img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
        a = np.asarray(img, dtype=np.int16)
        return hashlib.md5((a[:, 1:] > a[:, :-1]).tobytes()).hexdigest()
    except Exception:
        return None


def split_dir(src, name):
    for cand in ([name] if name != "valid" else ["valid", "val"]):
        if os.path.isdir(os.path.join(src, cand, "images")):
            return os.path.join(src, cand)
    return None


def profile_split(path, names):
    idir, ldir = os.path.join(path, "images"), os.path.join(path, "labels")
    imgs = sorted(f for f in os.listdir(idir) if f.lower().endswith(IMG_EXT))
    s = dict(n=len(imgs), boxes=0, bad=0, poly=0, empty=0, no_label=0,
             cls=collections.Counter(), cls_imgs=collections.defaultdict(set),
             sizes=collections.Counter(), modes=collections.Counter(),
             bpi=collections.Counter(), oob=0, tiny=0, huge=0,
             src_keys=set(), hashes={})
    for f in imgs:
        sk = source_key(f)
        s["src_keys"].add(sk)
        try:
            with Image.open(os.path.join(idir, f)) as im:
                s["sizes"][im.size] += 1
                s["modes"][im.mode] += 1
        except Exception:
            s.setdefault("corrupt", []).append(f)
            continue
        h = dhash(os.path.join(idir, f))
        if h:
            s["hashes"].setdefault(h, []).append(f)
        lp = os.path.join(ldir, os.path.splitext(f)[0] + ".txt")
        if not os.path.exists(lp):
            s["no_label"] += 1
            continue
        boxes, bad, poly = parse_label(lp)
        s["bad"] += bad
        s["poly"] += poly
        if not boxes:
            s["empty"] += 1
        s["bpi"][len(boxes)] += 1
        for c, x, y, w, h_ in boxes:
            s["boxes"] += 1
            s["cls"][c] += 1
            s["cls_imgs"][c].add(sk)
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h_ <= 1):
                s["oob"] += 1
            area = w * h_
            if area < 0.0009:
                s["tiny"] += 1
            if area > 0.5:
                s["huge"] += 1
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    args = ap.parse_args()

    names = ['MultiByPassed', 'MultiDiode', 'MultiHotSpot', 'SingleByPassed', 'SingleDiode',
             'SingleHotSpot', 'StringOpenCircuit', 'StringReversedPolarity', 'Shadow']

    splits = {}
    for nm in ("train", "valid", "test"):
        d = split_dir(args.src, nm)
        if d:
            splits[nm] = profile_split(d, names)

    for nm, s in splits.items():
        print(f"\n===== {nm.upper()} =====")
        print(f"files={s['n']}  unique source photos=~{len(s['src_keys'])}  "
              f"(x{s['n'] / max(len(s['src_keys']), 1):.1f})")
        print(f"boxes={s['boxes']}  boxes/img={s['boxes'] / max(s['n'], 1):.2f}  "
              f"modes={dict(s['modes'])}  sizes={s['sizes'].most_common(3)}")
        print(f"integrity: no_label={s['no_label']} empty={s['empty']} "
              f"bad_lines={s['bad']} polygons_converted={s['poly']} oob={s['oob']} "
              f"tiny(<19px)={s['tiny']} huge(>50%)={s['huge']}")
        dup = sum(len(v) - 1 for v in s["hashes"].values() if len(v) > 1)
        print(f"near-duplicate images within split (dhash): {dup}")
        print("class: boxes | unique source photos")
        for i, n in enumerate(names):
            print(f"  {n:24s} {s['cls'].get(i, 0):6d} | {len(s['cls_imgs'].get(i, [])):5d}")
        if s.get("corrupt"):
            print("CORRUPT:", s["corrupt"][:5])

    if {"train", "valid"} <= splits.keys():
        tr, va = splits["train"]["src_keys"], splits["valid"]["src_keys"]
        te = splits.get("test", {}).get("src_keys", set())
        print("\n===== SPLIT LEAKAGE (shared source photos) =====")
        print(f"train ∩ valid : {len(tr & va)}")
        print(f"train ∩ test  : {len(tr & te)}")
        print(f"valid ∩ test  : {len(va & te)}")
        # cross-split dhash collisions
        ht = {h for s in [splits['train']] for h in s['hashes']}
        hv = {h for h in splits['valid']['hashes']}
        print(f"train ↔ valid identical images (dhash): {len(ht & hv)}")


if __name__ == "__main__":
    main()
