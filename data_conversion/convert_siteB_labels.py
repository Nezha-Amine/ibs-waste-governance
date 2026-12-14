#!/usr/bin/env python3
"""
Convert Site B (CDW-Seg) COCO annotations to the CODD 10-class YOLO vocabulary.

Source dataset (NOT redistributed here): Figshare item 28573229 (CDW-Seg)
  https://doi.org/10.6084/m9.figshare.28573229

Class map used in the paper's Stage B cross-facility notebooks:
  cp / concrete -> concrete
  wt / timber -> wood
  hp / hard plastic, sp / soft plastic -> plastic
  pb / plasterboard -> gypsum_board
  (cardboard, fabric, fill dirt, steel, skip bin and other classes are dropped.)

Usage:
  python convert_siteB_labels.py --annotations /path/to/annotations.json \\
      --images-root /path/to/cdw_seg_images --out ./siteB_codd
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

NAMES = [
    "brick",
    "concrete",
    "foam",
    "general_w",
    "gypsum_board",
    "pipes",
    "plastic",
    "stone",
    "tile",
    "wood",
]

MAP_B = {
    "concrete": "concrete",
    "cp": "concrete",
    "timber": "wood",
    "wt": "wood",
    "hard plastic": "plastic",
    "hp": "plastic",
    "soft plastic": "plastic",
    "sp": "plastic",
    "plasterboard": "gypsum_board",
    "pb": "gypsum_board",
}


def norm(s: str) -> str:
    return s.strip().lower().replace("-", " ").replace("_", " ")


def convert(ann_paths, images_root: Path, out: Path):
    by_stem = {}
    for p in images_root.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            by_stem.setdefault(p.stem.lower(), p)

    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()

    n_img = n_obj = n_drop = 0
    per = Counter()
    unmapped = Counter()
    seen = set()
    cats_all = set()
    missing = 0

    for aj in ann_paths:
        d = json.load(open(aj))
        if not all(k in d for k in ("images", "annotations", "categories")):
            continue
        cats = {c["id"]: norm(c["name"]) for c in d["categories"]}
        cats_all |= set(cats.values())
        byimg = {}
        for a in d["annotations"]:
            byimg.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            stem = Path(im["file_name"]).stem.lower()
            if stem in seen:
                continue
            src_img = by_stem.get(stem)
            if src_img is None:
                missing += 1
                continue
            seen.add(stem)
            W0, H0 = im.get("width"), im.get("height")
            if not W0 or not H0:
                W0, H0 = Image.open(src_img).size
            out_lines = []
            for a in byimg.get(im["id"], []):
                src = cats.get(a["category_id"], "")
                if src not in MAP_B:
                    n_drop += 1
                    unmapped[src] += 1
                    continue
                x, y, bw, bh = a["bbox"]
                if bw < 2 or bh < 2:
                    continue
                tgt = MAP_B[src]
                per[tgt] += 1
                n_obj += 1
                out_lines.append(
                    f"{NAMES.index(tgt)} {(x + bw / 2) / W0:.6f} {(y + bh / 2) / H0:.6f} {bw / W0:.6f} {bh / H0:.6f}"
                )
            shutil.copy(src_img, out / "images" / (stem + src_img.suffix.lower()))
            (out / "labels" / (stem + ".txt")).write_text("\n".join(out_lines))
            n_img += 1

    names_yaml = {i: n for i, n in enumerate(NAMES)}
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images\nval: images\ntest: images\nnames: {names_yaml}\n"
    )
    summary = {
        "images": n_img,
        "objects_kept": n_obj,
        "objects_removed": n_drop,
        "per_class": dict(per),
        "unmapped": dict(unmapped),
        "source_classes": sorted(cats_all),
        "images_missing_file": missing,
        "mapping": MAP_B,
    }
    print(summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, nargs="+", required=True, help="One or more COCO JSON files")
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    convert(args.annotations, args.images_root, args.out)


if __name__ == "__main__":
    main()
