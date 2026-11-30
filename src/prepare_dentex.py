"""
Convert the DENTEX (MICCAI 2023) fully annotated panoramic X-ray set into YOLO format.

DENTEX ships COCO-style JSON where each box carries three labels:
  category_id_1 = quadrant, category_id_2 = tooth number, category_id_3 = diagnosis.
We only use the diagnosis label (categories_3), matched by NAME, not by id,
so the script does not depend on the id order in any particular release.

Usage:
  python src/prepare_dentex.py --dentex-root /path/to/DENTEX --out data/yolo --mode caries
Modes:
  caries  -> 1 class  : caries (Caries + Deep Caries merged)
  two     -> 2 classes: caries, deep_caries
  all     -> 4 classes: caries, deep_caries, periapical_lesion, impacted
"""
import argparse
import json
import random
import shutil
from pathlib import Path

NAME_MAP = {  # normalized DENTEX name -> our canonical name
    "caries": "caries",
    "deep caries": "deep_caries",
    "periapical lesion": "periapical_lesion",
    "impacted": "impacted",
    "impacted tooth": "impacted",
}

MODES = {
    "caries": {"caries": 0, "deep_caries": 0},
    "two": {"caries": 0, "deep_caries": 1},
    "all": {"caries": 0, "deep_caries": 1, "periapical_lesion": 2, "impacted": 3},
}
MODE_NAMES = {
    "caries": ["caries"],
    "two": ["caries", "deep_caries"],
    "all": ["caries", "deep_caries", "periapical_lesion", "impacted"],
}


def find_disease_json(root: Path) -> Path:
    """Find the COCO json that has diagnosis labels (categories_3)."""
    candidates = []
    for p in root.rglob("*.json"):
        try:
            with open(p) as f:
                head = f.read(4000)
        except OSError:
            continue
        if "categories_3" in head or "category_id_3" in head:
            candidates.append(p)
    if not candidates:
        # categories_3 may sit late in the file; fall back to a full parse
        for p in root.rglob("*.json"):
            try:
                if "categories_3" in json.load(open(p)):
                    candidates.append(p)
            except Exception:
                continue
    if not candidates:
        raise FileNotFoundError(f"No DENTEX diagnosis json (categories_3) under {root}")
    # prefer the training file if several
    candidates.sort(key=lambda p: ("train" not in p.name.lower(), len(str(p))))
    return candidates[0]


def build_index(base: Path) -> dict:
    return {p.name: p for p in base.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}


def find_image(json_dir: Path, file_name: str, index: dict) -> Path:
    for p in (json_dir / file_name, json_dir / "xrays" / file_name):
        if p.exists():
            return p
    hit = index.get(Path(file_name).name)
    if hit is None:
        raise FileNotFoundError(file_name)
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dentex-root", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/yolo"), type=Path)
    ap.add_argument("--mode", choices=MODES, default="caries")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    jpath = find_disease_json(args.dentex_root)
    coco = json.load(open(jpath))
    print(f"Using annotations: {jpath}")

    id_to_canon = {}
    for c in coco["categories_3"]:
        key = c["name"].strip().lower().replace("_", " ")
        if key not in NAME_MAP:
            print(f"WARNING: unknown diagnosis name {c['name']!r}, ignoring it")
            continue
        id_to_canon[c["id"]] = NAME_MAP[key]
    print("Diagnosis categories:", {k: v for k, v in id_to_canon.items()})

    cls_map = MODES[args.mode]
    images = {im["id"]: im for im in coco["images"]}
    labels = {iid: [] for iid in images}
    counts = {}
    for a in coco["annotations"]:
        canon = id_to_canon.get(a["category_id_3"])
        counts[canon] = counts.get(canon, 0) + 1
        if canon not in cls_map:
            continue
        im = images[a["image_id"]]
        W, H = im["width"], im["height"]
        x, y, w, h = a["bbox"]
        # clip to image, convert to normalized center format
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        labels[a["image_id"]].append(
            f"{cls_map[canon]} {cx:.6f} {cy:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"
        )
    print("Raw box counts per diagnosis:", counts)

    # Split by image. Each DENTEX panoramic is a different patient, so this is
    # also a patient-level split (no leakage between train and test).
    ids = sorted(images)
    random.Random(args.seed).shuffle(ids)
    n_test = int(len(ids) * args.test)
    n_val = int(len(ids) * args.val)
    splits = {
        "test": ids[:n_test],
        "val": ids[n_test:n_test + n_val],
        "train": ids[n_test + n_val:],
    }

    index = build_index(jpath.parent)
    print(f"Found {len(index)} images next to the annotation file")
    if args.out.exists():
        shutil.rmtree(args.out)
    summary = {}
    for split, sids in splits.items():
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)
        n_pos = n_box = 0
        for iid in sids:
            im = images[iid]
            src = find_image(jpath.parent, im["file_name"], index)
            dst = args.out / "images" / split / src.name
            shutil.copy2(src, dst)
            lines = labels[iid]
            (args.out / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines))
            n_pos += bool(lines)
            n_box += len(lines)
        summary[split] = {"images": len(sids), "images_with_target": n_pos, "boxes": n_box}

    names = MODE_NAMES[args.mode]
    yaml = [f"path: {args.out.resolve()}", "train: images/train", "val: images/val", "test: images/test",
            f"nc: {len(names)}", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (args.out / "data.yaml").write_text("\n".join(yaml) + "\n")
    json.dump({"mode": args.mode, "seed": args.seed, "splits": summary, "raw_counts": counts},
              open(args.out / "split_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
