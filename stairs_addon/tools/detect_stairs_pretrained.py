"""
Stair detection with PRETRAINED models only (no training needed).

Two independent checks are combined:
  1. YOLO-World (open-vocabulary detector): finds stair-like objects by text prompt.
  2. CLIP (zero-shot scene classifier): judges the whole image as
     "looking up stairs" / "looking down stairs" / "no stairs".

Install:
    pip install ultralytics transformers torch pillow opencv-python

Run on images:
    python detect_stairs_pretrained.py photo1.jpg photo2.jpg
Run on webcam:
    python detect_stairs_pretrained.py --cam
"""
import sys
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLOWorld
from transformers import CLIPModel, CLIPProcessor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Model 1: YOLO-World --------------------------------------------------
STAIR_PROMPTS = [
    "staircase", "stairs", "steps", "flight of stairs", "spiral staircase",
    "outdoor steps", "stair railing", "marble stairs", "concrete steps",
]
yolo = YOLOWorld("yolov8s-worldv2.pt")  # auto-downloads
yolo.set_classes(STAIR_PROMPTS)

# ---- Model 2: CLIP --------------------------------------------------------
CLIP_ID = "openai/clip-vit-base-patch32"
clip = CLIPModel.from_pretrained(CLIP_ID).to(DEVICE).eval()
proc = CLIPProcessor.from_pretrained(CLIP_ID)
SCENES = [
    "a photo looking up a staircase",          # 0 up
    "a photo looking down a staircase",        # 1 down
    "a photo of a flat floor with tile pattern",
    "a photo of a plain wall",
    "a photo of a ramp",
    "a photo of a room",
    "a photo of a street or corridor",
]


def clip_scene(img: Image.Image):
    inputs = proc(text=SCENES, images=img, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        probs = clip(**inputs).logits_per_image.softmax(dim=1)[0].cpu().numpy()
    up, down = float(probs[0]), float(probs[1])
    return up, down, up + down


def analyse(img: Image.Image):
    # YOLO-World detections
    res = yolo.predict(img, conf=0.15, verbose=False)[0]
    boxes = [
        (STAIR_PROMPTS[int(c)], float(s), b.tolist())
        for c, s, b in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy)
    ]
    best_det = max((s for _, s, _ in boxes), default=0.0)

    up, down, clip_stairs = clip_scene(img)

    # Fuse: either strong detector hit, or CLIP says stairs, or both moderately
    score = max(best_det, clip_stairs, 0.5 * (best_det + clip_stairs) * 1.3)
    has_stairs = (best_det >= 0.35) or (clip_stairs >= 0.55) or (best_det >= 0.2 and clip_stairs >= 0.35)

    direction = "unknown"
    if has_stairs:
        # CLIP's up/down is the weakest part: require a clear margin
        if down > up * 1.5:
            direction = "DOWN"
        elif up > down * 1.5:
            direction = "UP"
    return {
        "stairs": has_stairs,
        "direction": direction,
        "confidence": round(min(score, 1.0), 2),
        "yolo_best": round(best_det, 2),
        "clip_stairs": round(clip_stairs, 2),
        "clip_up": round(up, 2),
        "clip_down": round(down, 2),
        "boxes": boxes,
    }


def message(r):
    if not r["stairs"]:
        return "No stairs detected."
    if r["direction"] == "DOWN":
        return "CAUTION: stairs going down ahead."
    if r["direction"] == "UP":
        return "Stairs going up ahead."
    return "CAUTION: stairs ahead (direction unclear)."


def run_images(paths):
    for p in paths:
        r = analyse(Image.open(p).convert("RGB"))
        print(f"\n{p}\n  {message(r)}")
        print({k: v for k, v in r.items() if k != "boxes"})


def run_cam():
    import cv2
    cap = cv2.VideoCapture(0)
    recent = []  # temporal smoothing: need 3 of last 5 frames
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = analyse(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        recent = (recent + [r["stairs"]])[-5:]
        confirmed = sum(recent) >= 3
        text = message(r) if confirmed else "No stairs detected."
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        for name, s, (x1, y1, x2, y2) in r["boxes"]:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.imshow("stairs", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()


if __name__ == "__main__":
    if "--cam" in sys.argv:
        run_cam()
    elif len(sys.argv) > 1:
        run_images(sys.argv[1:])
    else:
        print(__doc__)
