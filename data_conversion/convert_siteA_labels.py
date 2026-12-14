#!/usr/bin/env python3
"""
Convert Site A (Zenodo conveyor-rig) YOLO labels to the CODD 10-class vocabulary.

Source dataset (NOT redistributed here): Zenodo record 17447590
  https://zenodo.org/records/17447590

Class map used in the paper's Stage B cross-facility notebooks:
  brick, concrete, plastic / plastic bottle -> plastic, timber / wood -> wood
  (Reinforcement and other unmapped classes are dropped.)

Usage:
  python convert_siteA_labels.py --site-a-root /path/to/siteA_raw --out ./siteA_codd

The Site A root must contain a data.yaml and labels/*.txt next to images/.
"""
from __future__ import annotations

import argparse
import glob
import shutil
from collections import Counter
from pathlib import Path

import yaml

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

MAP_A = {
    "brick": "brick",
    "concrete": "concrete",
    "plastic": "plastic",
    "plastic bottle": "plastic",
    "timber": "wood",
    "wood": "wood",
}


def norm(s: str) -> str:
    return s.strip().lower().replace("-", " ").replace("_", " ")


def line_to_box(tokens):
    v = list(map(float, tokens))
    if len(v) == 4:
        return v
    xs, ys = v[0::2], v[1::2]
    return [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]


def convert(site_a_root: Path, out: Path):
    ymls = list(site_a_root.rglob("data.yaml"))
    if not ymls:
        raise SystemExit(f"No data.yaml under {site_a_root}")
    yml = ymls[0]
    names = yaml.safe_load(open(yml))["names"]
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]

    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()

    n_img = n_obj = n_drop = 0
    per = Counter()
    unmapped = Counter()
    for lab in yml.parent.rglob("labels/*.txt"):
        imgs = list((lab.parent.parent / "images").glob(glob.escape(lab.stem) + ".*"))
        if not imgs:
            continue
        out_lines = []
        for line in lab.read_text().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            src = norm(names[int(t[0])])
            if src in MAP_A:
                xc, yc, bw, bh = line_to_box(t[1:])
                tgt = MAP_A[src]
                per[tgt] += 1
                n_obj += 1
                out_lines.append(f"{NAMES.index(tgt)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            else:
                n_drop += 1
                unmapped[src] += 1
        name = f"{lab.parent.parent.name}_{imgs[0].name}"
        shutil.copy(imgs[0], out / "images" / name)
        (out / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(out_lines))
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
        "source_classes": names,
        "mapping": MAP_A,
    }
    print(summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site-a-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    convert(args.site_a_root, args.out)


if __name__ == "__main__":
    main()
