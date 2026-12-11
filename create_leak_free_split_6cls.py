import shutil
from pathlib import Path
from PIL import Image, ImageOps
import imagehash
import random
import csv
import json
from collections import Counter, defaultdict

import yaml

# ================= CONFIGURATION =================
RAW_IMAGES_DIR = Path("dataset/images")       # Folder containing all 1,552 images
RAW_LABELS_DIR = Path("dataset/labels")       # Folder containing matching .txt labels
RAW_DATA_YAML  = Path("dataset/data.yaml")    # Optional source class names
OUTPUT_DIR     = Path("dataset_clean_split_6cls")

CLASS_NAMES = ["Animal", "Car", "Person", "Rock", "Trash", "Tree"]
# Used only if RAW_DATA_YAML is absent. List names here in raw ID order.
RAW_CLASS_NAMES = ["Empty Track", *CLASS_NAMES]

HASH_THRESHOLD = 5    # Stricter threshold (4-6) so distinct railway scenes don't merge
SEED           = 42
# =================================================

def get_image_hashes(img_path: Path):
    """Compute perceptual hashes for original and horizontally flipped views."""
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        h_orig = imagehash.phash(img)
        h_flip = imagehash.phash(ImageOps.mirror(img))
    return [h_orig, h_flip]

def load_class_mapping():
    """Map raw IDs to the output class order, with None for Empty Track."""
    if RAW_DATA_YAML.is_file():
        source_names = yaml.safe_load(RAW_DATA_YAML.read_text(encoding="utf-8-sig"))
        source_names = source_names.get("names") if isinstance(source_names, dict) else None
        if not isinstance(source_names, (list, dict)) or not source_names:
            raise ValueError(f"{RAW_DATA_YAML} must contain a non-empty 'names' list or mapping.")
    else:
        source_names = RAW_CLASS_NAMES
        print(f"{RAW_DATA_YAML} not found. Using RAW_CLASS_NAMES: {RAW_CLASS_NAMES}")

    output_ids = {name.casefold(): index for index, name in enumerate(CLASS_NAMES)}
    output_ids["empty track"] = None
    raw_entries = source_names.items() if isinstance(source_names, dict) else enumerate(source_names)
    mapping = {}
    for raw_id, name in raw_entries:
        if not str(raw_id).isdecimal() or not isinstance(name, str):
            raise ValueError(f"Invalid source class entry: {raw_id!r}: {name!r}")
        normalized = " ".join(name.replace("_", " ").replace("-", " ").casefold().split())
        if normalized not in output_ids:
            raise ValueError(f"Unsupported raw class {raw_id}: {name!r}. Check the source class names.")
        mapping[int(raw_id)] = output_ids[normalized]
    return mapping


def filter_obstacle_lines(label_path: Path, class_mapping):
    """Remap obstacle boxes and strip Empty Track placeholders."""
    if not label_path.exists():
        return []
    valid_lines = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        location = f"{label_path}:{line_number}"
        try:
            raw_id = float(parts[0])
        except ValueError as error:
            raise ValueError(f"{location}: invalid class ID {parts[0]!r}.") from error
        if not raw_id.is_integer() or int(raw_id) not in class_mapping:
            raise ValueError(f"{location}: unknown class ID {parts[0]!r}. Check the source class mapping.")

        output_id = class_mapping[int(raw_id)]
        if output_id is None:
            continue
        try:
            coords = [float(value) for value in parts[1:]]
        except ValueError as error:
            raise ValueError(f"{location}: bounding-box coordinates must be numeric.") from error
        if len(coords) != 4 or not all(0 <= value <= 1 for value in coords) or min(coords[2:]) <= 0:
            raise ValueError(f"{location}: expected four normalized coordinates with positive width and height.")
        valid_lines.append(f"{output_id} " + " ".join(parts[1:]))
    return valid_lines


def main():
    random.seed(SEED)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted(p for p in RAW_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in valid_exts)
    if not image_files:
        raise ValueError(f"No supported images found in {RAW_IMAGES_DIR}.")
    class_mapping = load_class_mapping()
    print(f"Found {len(image_files)} images. Computing perceptual hashes & filtering labels...")

    records = []
    missing_labels = 0
    for img_path in image_files:
        label_path = RAW_LABELS_DIR / f"{img_path.stem}.txt"
        if not label_path.exists():
            missing_labels += 1
        clean_lines = filter_obstacle_lines(label_path, class_mapping)
        records.append({
            "img_path": img_path,
            "clean_lines": clean_lines,
            "hashes": get_image_hashes(img_path),
            "label": 1 if len(clean_lines) > 0 else 0,
            "group_id": None
        })

    # Cluster near-duplicates using Union-Find (connected components)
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

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            min_dist = min(h1 - h2 for h1 in records[i]["hashes"] for h2 in records[j]["hashes"])
            if min_dist <= HASH_THRESHOLD:
                union(i, j)

    # Map roots to clean sequential group IDs
    root_to_gid = {}
    groups_dict = defaultdict(list)
    for idx, rec in enumerate(records):
        root = find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        gid = root_to_gid[root]
        rec["group_id"] = gid
        groups_dict[gid].append(idx)

    total_pos = sum(r["label"] for r in records)
    total_neg = len(records) - total_pos
    if total_pos == 0:
        raise ValueError("No obstacle boxes remain. Check the source labels and class mapping.")
    print(f"Total Positives: {total_pos} | Total Negatives: {total_neg}")
    if missing_labels:
        print(f"Warning: {missing_labels} images had no label file and were treated as background.")
    print(f"Clustered {len(records)} images into {len(groups_dict)} perceptual-hash groups.")

    # Separate groups into positive-containing groups and negative-only groups for balanced 70/15/15 split
    pos_groups = [gid for gid, idxs in groups_dict.items() if any(records[i]["label"] == 1 for i in idxs)]
    neg_groups = [gid for gid, idxs in groups_dict.items() if all(records[i]["label"] == 0 for i in idxs)]

    random.shuffle(pos_groups)
    random.shuffle(neg_groups)

    def split_group_list(g_list):
        n = len(g_list)
        n_train = int(round(0.70 * n))
        n_val   = int(round(0.15 * n))
        return g_list[:n_train], g_list[n_train:n_train + n_val], g_list[n_train + n_val:]

    tr_p, va_p, te_p = split_group_list(pos_groups)
    tr_n, va_n, te_n = split_group_list(neg_groups)

    split_groups = {
        "train": set(tr_p + tr_n),
        "val":   set(va_p + va_n),
        "test":  set(te_p + te_n),
    }

    # Verify zero group leakage
    assert split_groups["train"].isdisjoint(split_groups["val"])
    assert split_groups["train"].isdisjoint(split_groups["test"])
    assert split_groups["val"].isdisjoint(split_groups["test"])

    # Export clean dataset + split_manifest.csv
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "split_manifest.csv"

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split", "source_group_id", "has_obstacle", "num_boxes"])

        for split_name, g_set in split_groups.items():
            img_out = OUTPUT_DIR / split_name / "images"
            lbl_out = OUTPUT_DIR / split_name / "labels"
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            indices = [idx for gid in sorted(g_set) for idx in groups_dict[gid]]
            pos_count = 0
            box_counts = Counter()
            for idx in indices:
                rec = records[idx]
                pos_count += rec["label"]
                box_counts.update(int(line.split(maxsplit=1)[0]) for line in rec["clean_lines"])
                shutil.copy2(rec["img_path"], img_out / rec["img_path"].name)
                lbl_file = lbl_out / f"{rec['img_path'].stem}.txt"
                lbl_file.write_text("\n".join(rec["clean_lines"]), encoding="utf-8")
                writer.writerow([rec["img_path"].name, split_name, rec["group_id"], rec["label"], len(rec["clean_lines"])])

            print(f"{split_name.upper():5s}: {len(indices):4d} images | Positives: {pos_count:3d} | Negatives: {len(indices)-pos_count:4d}")
            print("  Boxes per class: " + ", ".join(
                f"{name}={box_counts[class_id]}" for class_id, name in enumerate(CLASS_NAMES)
            ))

    data_yaml = OUTPUT_DIR / "data.yaml"
    data_yaml.write_text(
        f"path: {json.dumps(OUTPUT_DIR.resolve().as_posix(), ensure_ascii=False)}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES!r}\n",
        encoding="utf-8",
    )

    print(f"\nSaved clean dataset and audit manifest to: {OUTPUT_DIR}")
    print(f"Saved YOLO configuration to: {data_yaml}")

if __name__ == "__main__":
    main()
