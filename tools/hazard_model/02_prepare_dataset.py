"""
Step 2: Prepare reviewed dataset into train/val/test (80/10/10) and write data.yaml.

Unlabelled images (such as hard negatives: shelves, benches, fences, tiled floors)
are placed into the training split with empty .txt label files so the model learns
not to fire false alarms on them.
"""

import argparse
import random
import shutil
from pathlib import Path
import yaml

FINAL_CLASSES = [
    "stairs_up",
    "stairs_down",
    "curb",
    "pothole",
    "auto_rickshaw",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def copy_pair(img_path: Path, lbl_path: Path | None, out_img_dir: Path, out_lbl_dir: Path) -> None:
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_path, out_img_dir / img_path.name)
    target_lbl = out_lbl_dir / f"{img_path.stem}.txt"
    if lbl_path is not None and lbl_path.exists():
        shutil.copy2(lbl_path, target_lbl)
    else:
        target_lbl.write_text("", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split reviewed dataset into train/val/test and write data.yaml.")
    parser.add_argument("--images", required=True, type=Path, help="Folder of reviewed images.")
    parser.add_argument("--labels", required=True, type=Path, help="Folder of reviewed YOLO .txt labels.")
    parser.add_argument("--output", required=True, type=Path, help="Output dataset root folder.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for 80/10/10 split.")
    args = parser.parse_args()

    all_images = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not all_images:
        print(f"No images found under {args.images}")
        return

    labelled: list[tuple[Path, Path]] = []
    hard_negatives: list[Path] = []

    for img_path in all_images:
        lbl_path = args.labels / f"{img_path.stem}.txt"
        has_boxes = lbl_path.exists() and any(line.strip() for line in lbl_path.read_text(encoding="utf-8").splitlines())
        if has_boxes:
            labelled.append((img_path, lbl_path))
        else:
            hard_negatives.append(img_path)

    rng = random.Random(args.seed)
    rng.shuffle(labelled)

    n = len(labelled)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    splits = {
        "train": labelled[:n_train],
        "val": labelled[n_train : n_train + n_val],
        "test": labelled[n_train + n_val :],
    }

    for split_name, pairs in splits.items():
        for img_path, lbl_path in pairs:
            copy_pair(img_path, lbl_path, args.output / "images" / split_name, args.output / "labels" / split_name)

    # Keep all unlabelled images (hard negatives) in train with empty label files.
    for neg_img in hard_negatives:
        copy_pair(neg_img, None, args.output / "images" / "train", args.output / "labels" / "train")

    data_yaml = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(FINAL_CLASSES),
        "names": FINAL_CLASSES,
    }
    yaml_path = args.output / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    print(
        f"Prepared dataset at {args.output}:\n"
        f"  train: {len(splits['train'])} labelled + {len(hard_negatives)} unlabelled hard negatives\n"
        f"  val:   {len(splits['val'])}\n"
        f"  test:  {len(splits['test'])}\n"
        f"  data.yaml written to {yaml_path}"
    )


if __name__ == "__main__":
    main()
