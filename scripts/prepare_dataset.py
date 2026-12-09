#!/usr/bin/env python3
"""Merge YOLO-format datasets (Roboflow exports + your own labels) into one, remapping
class names to ours, and split train/val/test by SOURCE GROUP (recording day / external
dataset) so near-identical consecutive frames never leak between splits.

    python scripts/prepare_dataset.py --out data/yolo \
        --src data/labeled/2026-08-14 data/labeled/2026-08-21 \
        --src ext/roboflow_vespa_crabro_velutina --val-groups 2026-08-21

Each --src folder must contain data.yaml (with `names`) and images/ + labels/ (any
sub-structure). Names not in CLASS_MAP are dropped (their boxes are removed).
"""
import argparse
import random
import shutil
from pathlib import Path

import yaml

OURS = ["vespa_velutina", "apis_mellifera", "vespa_crabro", "other_insect"]
# lower-cased source name -> our class name. Extend as you meet new datasets.
CLASS_MAP = {
    "vespa_velutina": "vespa_velutina", "vespa velutina": "vespa_velutina",
    "asian hornet": "vespa_velutina", "asian_hornet": "vespa_velutina", "asia_hornet": "vespa_velutina",
    "aziatische hoornaar": "vespa_velutina", "frelon asiatique": "vespa_velutina", "velutina": "vespa_velutina",
    "bee": "apis_mellifera", "honeybee": "apis_mellifera", "apis_mellifera": "apis_mellifera", "abeille": "apis_mellifera",
    "vespa_crabro": "vespa_crabro", "vespa crabro": "vespa_crabro", "european hornet": "vespa_crabro",
    "europese hoornaar": "vespa_crabro", "crabro": "vespa_crabro",
    "wasp": "other_insect", "gewone wesp": "other_insect", "fly": "other_insect", "other_insect": "other_insect",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", action="extend", required=True)
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--val-groups", nargs="*", default=[])
    ap.add_argument("--test-groups", nargs="*", default=[])
    ap.add_argument("--val-frac", type=float, default=0.15, help="if no --val-groups given")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    groups = [Path(s) for s in a.src]
    rnd = random.Random(a.seed)
    if not a.val_groups:
        k = max(1, round(len(groups) * a.val_frac))
        a.val_groups = [g.name for g in rnd.sample(groups, k)] if len(groups) > 1 else []
    stats = {}
    for g in groups:
        names = yaml.safe_load(open(g / "data.yaml"))["names"]
        names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
        remap = {i: OURS.index(CLASS_MAP[n.lower()]) for i, n in enumerate(names) if n.lower() in CLASS_MAP}
        split = "test" if g.name in a.test_groups else "val" if g.name in a.val_groups else "train"
        for img in g.rglob("*"):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lab = Path(str(img.with_suffix(".txt")).replace("/images/", "/labels/"))
            lines = []
            if lab.exists():
                for ln in lab.read_text().splitlines():
                    p = ln.split()
                    if p and int(p[0]) in remap:
                        lines.append(" ".join([str(remap[int(p[0])])] + p[1:]))
                        stats[OURS[remap[int(p[0])]]] = stats.get(OURS[remap[int(p[0])]], 0) + 1
            stem = f"{g.name}__{img.stem}"
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, out / "images" / split / f"{stem}{img.suffix}")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
    yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                    "test": "images/test", "names": OURS}, open(out / "data.yaml", "w"))
    print("instances:", stats, "| val groups:", a.val_groups)


if __name__ == "__main__":
    main()
