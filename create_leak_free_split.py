"""
Leak-free train/val/test split for the railway obstacle dataset.

Images are linked into one group when EITHER
  (a) their perceptual hashes (original or mirrored) are within HASH_THRESHOLD bits, OR
  (b) they share the same source name (the file name before ".rf.<hash>"),
    which catches rotated / cropped / colour-shifted augmented copies that pHash misses.
Whole groups are then assigned to train / val / test, so no scene is shared between splits.
"""
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

# ================= CONFIGURATION =================
RAW_IMAGES_DIR = Path("dataset0/images")       # Folder containing all 1,552 images
RAW_LABELS_DIR = Path("dataset0/labels")       # Folder containing matching .txt labels
OUTPUT_DIR     = Path("dataset_clean_split_try")  # Output clean YOLO dataset directory

# Class IDs in the raw labels that mean "Empty Track" (placeholder boxes, removed).
EMPTY_TRACK_CLASS_IDS = {0}

HASH_THRESHOLD = 5           # pHash Hamming distance for "same scene"
SEED           = 42          # used when SEED_SEARCH == 0
SEED_SEARCH    = 500         # try seeds 0..N-1, keep the one closest to the target ratios (0 = off)
TARGET_RATIOS  = {"train": 0.70, "val": 0.15, "test": 0.15}
# =================================================


def source_key(filename: str) -> str:
    """Original source name: strips the '.rf.<hash>' suffix added by the export tool."""
    return filename.split(".rf.")[0] if ".rf." in filename else Path(filename).stem


def get_image_hashes(img_path: Path):
    """Perceptual hashes of the image and of its horizontal mirror."""
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        return [imagehash.phash(img), imagehash.phash(ImageOps.mirror(img))]


def filter_obstacle_lines(label_path: Path):
    """Keep only obstacle boxes (remapped to class 0); drop Empty Track placeholders."""
    if not label_path.exists():
        return []
    lines = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if int(float(parts[0])) not in EMPTY_TRACK_CLASS_IDS:
            lines.append("0 " + " ".join(parts[1:]))
    return lines


def assign_groups(pos_groups, neg_groups, seed):
    """Shuffle positive-containing and negative-only groups separately and cut 70/15/15."""
    rng = random.Random(seed)
    pos, neg = sorted(pos_groups), sorted(neg_groups)
    rng.shuffle(pos)
    rng.shuffle(neg)

    def cut(groups):
        n = len(groups)
        n_train = int(round(TARGET_RATIOS["train"] * n))
        n_val = int(round(TARGET_RATIOS["val"] * n))
        return groups[:n_train], groups[n_train:n_train + n_val], groups[n_train + n_val:]

    tr_p, va_p, te_p = cut(pos)
    tr_n, va_n, te_n = cut(neg)
    return {"train": set(tr_p + tr_n), "val": set(va_p + va_n), "test": set(te_p + te_n)}


def split_score(split_groups, groups_dict, records):
    """Lower is better: distance of image share and obstacle share from the targets."""
    total = len(records)
    total_pos = sum(r["label"] for r in records)
    score = 0.0
    for name, gset in split_groups.items():
        idxs = [i for g in gset for i in groups_dict[g]]
        score += abs(len(idxs) / total - TARGET_RATIOS[name])
        pos = sum(records[i]["label"] for i in idxs)
        score += abs(pos / max(1, total_pos) - TARGET_RATIOS[name])
    return score


def main():
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted(p for p in RAW_IMAGES_DIR.iterdir() if p.suffix.lower() in valid_exts)
    print(f"Found {len(image_files)} images. Computing perceptual hashes and filtering labels...")

    records = []
    for img_path in image_files:
        clean_lines = filter_obstacle_lines(RAW_LABELS_DIR / f"{img_path.stem}.txt")
        records.append({
            "img_path": img_path,
            "clean_lines": clean_lines,
            "hashes": get_image_hashes(img_path),
            "label": 1 if clean_lines else 0,
            "source": source_key(img_path.name),
        })

    # ---- Union-find over images ----
    parent = list(range(len(records)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # (a) near-duplicate images by perceptual hash (original or mirrored view)
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if min(h1 - h2 for h1 in records[i]["hashes"] for h2 in records[j]["hashes"]) <= HASH_THRESHOLD:
                union(i, j)

    # (b) copies that share the same source name
    first_with_source = {}
    for idx, rec in enumerate(records):
        if rec["source"] in first_with_source:
            union(idx, first_with_source[rec["source"]])
        else:
            first_with_source[rec["source"]] = idx

    # ---- Clean sequential group ids ----
    root_to_gid, groups_dict = {}, defaultdict(list)
    for idx, rec in enumerate(records):
        root = find(idx)
        gid = root_to_gid.setdefault(root, len(root_to_gid))
        rec["group_id"] = gid
        groups_dict[gid].append(idx)

    sizes = sorted((len(v) for v in groups_dict.values()), reverse=True)
    total_pos = sum(r["label"] for r in records)
    print(f"Total positives: {total_pos} | negatives: {len(records) - total_pos}")
    print(f"{len(records)} images -> {len(groups_dict)} independent groups "
          f"(largest: {sizes[:5]} images)")

    pos_groups = [g for g, idxs in groups_dict.items() if any(records[i]["label"] for i in idxs)]
    neg_groups = [g for g, idxs in groups_dict.items() if not any(records[i]["label"] for i in idxs)]

    # ---- Choose the seed whose split is closest to 70/15/15 ----
    if SEED_SEARCH > 0:
        best_seed = min(
            range(SEED_SEARCH),
            key=lambda s: split_score(assign_groups(pos_groups, neg_groups, s), groups_dict, records),
        )
    else:
        best_seed = SEED
    split_groups = assign_groups(pos_groups, neg_groups, best_seed)
    print(f"Using seed {best_seed}")

    # ---- Verify: no group and no source name in more than one split ----
    names = list(split_groups)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            assert split_groups[names[a]].isdisjoint(split_groups[names[b]]), "group leakage"
    source_to_splits = defaultdict(set)
    for split_name, gset in split_groups.items():
        for g in gset:
            for i in groups_dict[g]:
                source_to_splits[records[i]["source"]].add(split_name)
    shared = [s for s, v in source_to_splits.items() if len(v) > 1]
    assert not shared, f"{len(shared)} source names appear in more than one split"
    print("Leakage check passed: 0 shared groups, 0 shared source names.")

    # ---- Export dataset and manifest ----
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    with open(OUTPUT_DIR / "split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split", "source_group_id", "source_name", "has_obstacle", "num_boxes"])
        for split_name, gset in split_groups.items():
            img_out = OUTPUT_DIR / split_name / "images"
            lbl_out = OUTPUT_DIR / split_name / "labels"
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            indices = [i for g in sorted(gset) for i in groups_dict[g]]
            pos_count = 0
            for idx in indices:
                rec = records[idx]
                pos_count += rec["label"]
                shutil.copy2(rec["img_path"], img_out / rec["img_path"].name)
                (lbl_out / f"{rec['img_path'].stem}.txt").write_text(
                    "\n".join(rec["clean_lines"]), encoding="utf-8")
                writer.writerow([rec["img_path"].name, split_name, rec["group_id"],
                                 rec["source"], rec["label"], len(rec["clean_lines"])])
            print(f"{split_name.upper():5s}: {len(indices):4d} images | groups: {len(gset):3d} | "
                  f"positives: {pos_count:3d} | negatives: {len(indices) - pos_count:4d}")

    (OUTPUT_DIR / "data.yaml").write_text(
        f"path: {OUTPUT_DIR.resolve().as_posix()}\n"
        "train: train/images\nval: val/images\ntest: test/images\n"
        "nc: 1\nnames: ['obstacle']\n", encoding="utf-8")

    print(f"\nSaved clean dataset, manifest and data.yaml to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()