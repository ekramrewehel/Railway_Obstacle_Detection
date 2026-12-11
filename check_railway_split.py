"""Count six-class YOLO labels and flag filename matches across railway splits."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re


CLASS_NAMES = ("Animal", "Car", "Person", "Rock", "Trash", "Tree")
CLASS_IDS = {str(index): index for index in range(len(CLASS_NAMES))}
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPORT_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$", re.IGNORECASE)


def read_class_ids(label_path, issues):
    class_ids = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] not in CLASS_IDS:
            issues.append(f"{label_path}:{line_number}: expected a class ID from 0 to 5 and four box coordinates")
            continue
        class_ids.append(CLASS_IDS[fields[0]])
    return class_ids


def audit(dataset):
    source_names = defaultdict(lambda: defaultdict(list))
    issues = []
    for split in SPLITS:
        image_dir = dataset / split / "images"
        label_dir = dataset / split / "labels"
        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        boxes = Counter()
        images_per_class = Counter()
        empty_labels = 0
        missing_labels = 0
        for image in images:
            source_name = EXPORT_SUFFIX.sub("", image.stem).casefold()
            source_names[source_name][split].append(image.relative_to(dataset))
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                missing_labels += 1
                issues.append(f"Missing label for {image.relative_to(dataset)}")
                continue
            issue_count = len(issues)
            class_ids = read_class_ids(label, issues)
            boxes.update(class_ids)
            images_per_class.update(set(class_ids))
            if not class_ids and len(issues) == issue_count:
                empty_labels += 1

        print(f"{split.upper()}: {len(images)} images, {empty_labels} empty labels, {missing_labels} missing labels")
        print("  Boxes per class: " + ", ".join(
            f"{name}={boxes[index]}" for index, name in enumerate(CLASS_NAMES)
        ))
        print("  Images per class: " + ", ".join(
            f"{name}={images_per_class[index]}" for index, name in enumerate(CLASS_NAMES)
        ))
        absent = [name for index, name in enumerate(CLASS_NAMES) if boxes[index] == 0]
        if absent:
            print(f"  Classes with zero boxes: {', '.join(absent)}")

    matches = {name: members for name, members in source_names.items() if len(members) > 1}
    print(f"\nBase filenames appearing in multiple splits: {len(matches)}")
    for name, members in sorted(matches.items()):
        print(f"  {name}")
        for split in SPLITS:
            for path in members.get(split, []):
                print(f"    {path}")

    if issues:
        print(f"\nLabel issues: {len(issues)}")
        for issue in issues:
            print(f"  {issue}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=Path("dataset_clean_split_6cls"))
    args = parser.parse_args()
    for split in SPLITS:
        for folder in ("images", "labels"):
            directory = args.dataset / split / folder
            if not directory.is_dir():
                parser.error(f"Expected dataset folder {directory}")
    audit(args.dataset)


if __name__ == "__main__":
    main()
