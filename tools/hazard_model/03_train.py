"""
Step 3: Train a small YOLOv8n hazard detector.

Keeps mosaic and HSV augmentations enabled (important for daylight/dim-light and
varied camera angles) with early stopping.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n hazard detector.")
    parser.add_argument("--data", required=True, type=Path, help="Path to data.yaml.")
    parser.add_argument("--imgsz", type=int, default=320, choices=[320, 416], help="Input image size (320 or 416).")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs (default: 100).")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience in epochs.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--project", default="runs", help="Ultralytics output project directory.")
    parser.add_argument("--name", default="hazard_train", help="Run name.")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
