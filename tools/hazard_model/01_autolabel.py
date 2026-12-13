"""
Step 1: Auto-label raw photos using YOLO-World (offline on PC only).

Prompts YOLO-World for: staircase, steps, curb, pothole, auto rickshaw.
Both "staircase" and "steps" are written under class 0 ("staircase") so the human
reviewer can split them into "stairs_up" and "stairs_down" in Roboflow or CVAT.
"""

import argparse
from pathlib import Path
import cv2
from ultralytics import YOLOWorld

# Prompts sent to YOLO-World (index 0 and 1 both map to draft label "staircase")
WORLD_PROMPTS = [
    "staircase",
    "steps",
    "curb",
    "pothole",
    "auto rickshaw",
]

# Draft classes written to labels/*.txt before manual review splits staircase -> stairs_up / stairs_down
DRAFT_CLASSES = [
    "staircase",
    "curb",
    "pothole",
    "auto_rickshaw",
]

PROMPT_TO_DRAFT_ID = {
    0: 0,  # staircase -> staircase
    1: 0,  # steps -> staircase
    2: 1,  # curb -> curb
    3: 2,  # pothole -> pothole
    4: 3,  # auto rickshaw -> auto_rickshaw
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label photos with YOLO-World.")
    parser.add_argument("--images", required=True, type=Path, help="Folder of raw photos.")
    parser.add_argument("--output", required=True, type=Path, help="Output folder for labels and previews.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold (default: 0.25).")
    parser.add_argument("--weights", default="yolov8s-worldv2.pt", help="YOLO-World checkpoint.")
    args = parser.parse_args()

    labels_dir = args.output / "labels"
    previews_dir = args.output / "previews"
    labels_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    # Write draft classes.txt so CVAT/Roboflow imports label names cleanly.
    (labels_dir / "classes.txt").write_text("\n".join(DRAFT_CLASSES) + "\n", encoding="utf-8")

    model = YOLOWorld(args.weights)
    model.set_classes(WORLD_PROMPTS)

    image_paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        print(f"No images found under {args.images}")
        return

    processed = 0
    skipped = 0
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[SKIP] Could not open image: {img_path}")
            skipped += 1
            continue

        h, w = img.shape[:2]
        results = model.predict(img, conf=args.conf, verbose=False)
        boxes = results[0].boxes if results else None

        yolo_lines = []
        preview = img.copy()

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                prompt_cls = int(box.cls[0].item())
                draft_cls = PROMPT_TO_DRAFT_ID.get(prompt_cls)
                if draft_cls is None:
                    continue
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                yolo_lines.append(f"{draft_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                label_text = f"{DRAFT_CLASSES[draft_cls]} {conf:.2f}"
                cv2.rectangle(preview, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
                cv2.putText(
                    preview,
                    label_text,
                    (int(x1), max(20, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 200, 255),
                    2,
                )

        stem = img_path.stem
        (labels_dir / f"{stem}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        cv2.imwrite(str(previews_dir / f"{stem}.jpg"), preview)
        processed += 1

    print(f"Done. Processed {processed} images, skipped {skipped}. Labels saved to {labels_dir}")


if __name__ == "__main__":
    main()
