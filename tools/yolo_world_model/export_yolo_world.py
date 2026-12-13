"""
Export YOLO-Worldv2 (yolov8s-worldv2) as a unified primary object + stair
detection ONNX model (`yolo_world.onnx` + `yolo_world_labels.txt`) for Vision Assistant.

Combines the 80 COCO classes from `app/src/main/assets/labels.txt` with
stair prompts (`staircase`, `stairs`, `steps`, `flight of stairs`).
"""

import argparse
import shutil
from pathlib import Path
import numpy as np
import onnxruntime as ort
from ultralytics import YOLOWorld

STAIR_PROMPTS = [
    "staircase",
    "stairs",
    "steps",
    "flight of stairs",
]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_assets = repo_root / "app" / "src" / "main" / "assets"

    parser = argparse.ArgumentParser(description="Export unified YOLO-Worldv2 ONNX model (COCO + stairs).")
    parser.add_argument("--weights", default="yolov8s-worldv2.pt", help="YOLO-Worldv2 checkpoint path.")
    parser.add_argument("--imgsz", type=int, default=320, help="Square ONNX input size (default: 320).")
    parser.add_argument(
        "--coco-labels",
        type=Path,
        default=default_assets / "labels.txt",
        help="Path to base COCO labels.txt.",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=default_assets,
        help="Destination Android assets directory.",
    )
    args = parser.parse_args()

    coco_classes = [
        line.strip()
        for line in args.coco_labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_prompts = coco_classes + [p for p in STAIR_PROMPTS if p not in coco_classes]

    model = YOLOWorld(args.weights)
    model.set_classes(all_prompts)

    exported = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False))
    if not exported.exists():
        raise FileNotFoundError(f"Expected ONNX export missing: {exported}")

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    dest_model = args.assets_dir / "yolo_world.onnx"
    dest_labels = args.assets_dir / "yolo_world_labels.txt"
    shutil.copy2(exported, dest_model)
    dest_labels.write_text("\n".join(all_prompts) + "\n", encoding="utf-8")

    sess = ort.InferenceSession(str(dest_model), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    size_mb = dest_model.stat().st_size / (1024 * 1024)
    print(f"Exported {dest_model} ({size_mb:.2f} MB), output shape={out.shape}")
    print(f"Wrote {dest_labels} ({len(all_prompts)} classes: {len(coco_classes)} COCO + {len(all_prompts) - len(coco_classes)} stair prompts)")


if __name__ == "__main__":
    main()
