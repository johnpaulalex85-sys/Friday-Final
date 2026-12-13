"""
Step 4: Export trained YOLOv8n to TFLite (float16 default, optional int8),
copy hazards.tflite + hazards_labels.txt into Android assets, evaluate test
precision/recall per class, and count false alarms per 100 negative images.
"""

import argparse
import shutil
from pathlib import Path
import cv2
import yaml
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_exported_tflite(export_result: str | Path, int8: bool) -> Path:
    p = Path(export_result)
    if p.is_file() and p.suffix == ".tflite":
        return p
    search_root = p if p.is_dir() else p.parent
    candidates = sorted(search_root.rglob("*.tflite"))
    if not candidates:
        raise FileNotFoundError(f"Could not locate exported .tflite file under {search_root}")
    tag = "int8" if int8 else "float16"
    for c in candidates:
        if tag in c.name:
            return c
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and evaluate hazards.tflite.")
    parser.add_argument("--weights", required=True, type=Path, help="Path to trained best.pt.")
    parser.add_argument("--data", required=True, type=Path, help="Path to data.yaml.")
    parser.add_argument("--imgsz", type=int, default=320, choices=[320, 416], help="Export/eval image size.")
    parser.add_argument("--int8", action="store_true", help="Export int8 quantized TFLite (requires --calib-dir or data.yaml).")
    parser.add_argument("--calib-dir", type=Path, default=None, help="Calibration images folder/yaml for int8.")
    parser.add_argument("--negatives", type=Path, default=None, help="Folder of hazard-free images to measure false alarms.")
    parser.add_argument("--conf", type=float, default=0.45, help="App confidence threshold for evaluation (default: 0.45).")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "app" / "src" / "main" / "assets",
        help="Android assets output folder.",
    )
    args = parser.parse_args()

    data_cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    class_names: list[str] = list(data_cfg["names"])

    model = YOLO(str(args.weights))

    export_kwargs = {
        "format": "tflite",
        "imgsz": args.imgsz,
        "half": not args.int8,
        "int8": args.int8,
    }
    if args.int8:
        export_kwargs["data"] = str(args.calib_dir or args.data)

    exported = model.export(**export_kwargs)
    tflite_path = find_exported_tflite(exported, int8=args.int8)

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    dest_model = args.assets_dir / "hazards.tflite"
    dest_labels = args.assets_dir / "hazards_labels.txt"
    shutil.copy2(tflite_path, dest_model)
    dest_labels.write_text("\n".join(class_names) + "\n", encoding="utf-8")
    print(f"Copied model to {dest_model}")
    print(f"Wrote labels to {dest_labels}")

    # Evaluate test split precision & recall per class
    print("\n--- Test Split Evaluation ---")
    metrics = model.val(data=str(args.data), split="test", imgsz=args.imgsz, conf=args.conf, verbose=False)
    for idx, name in enumerate(class_names):
        p, r, ap50, _ = metrics.box.class_result(idx)
        print(f"  {name:<15} precision={p:.3f}  recall={r:.3f}  mAP50={ap50:.3f}")

    # Count false alarms on hazard-free negative images
    if args.negatives is not None and args.negatives.exists():
        neg_images = sorted(p for p in args.negatives.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if not neg_images:
            print(f"\nNo negative images found in {args.negatives}")
            return
        total_fa = 0
        images_with_fa = 0
        opened = 0
        for neg_path in neg_images:
            img = cv2.imread(str(neg_path))
            if img is None:
                continue
            opened += 1
            res = model.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False)
            n_boxes = len(res[0].boxes) if res and res[0].boxes is not None else 0
            if n_boxes > 0:
                images_with_fa += 1
                total_fa += n_boxes
        per_100 = (total_fa / max(opened, 1)) * 100.0
        print(
            f"\n--- Negative Images Check (conf={args.conf}) ---\n"
            f"  Evaluated {opened} negative images: {total_fa} false boxes across {images_with_fa} images\n"
            f"  False alarms per 100 negative images: {per_100:.1f}"
        )


if __name__ == "__main__":
    main()
