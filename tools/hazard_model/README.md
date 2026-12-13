# Offline Hazard Model Training Pipeline (`tools/hazard_model`)

This folder contains a 4-step offline pipeline to build `hazards.tflite` and `hazards_labels.txt` for **Vision Assistant**.

- **Why a second tiny YOLOv8n model instead of YOLO-World on the phone?**
  YOLO-World is too slow for real-time hazard alerts on mobile phones. Here we use **YOLO-World only offline on a PC** to draft initial bounding boxes, review them by hand, and train a fast `YOLOv8n` model (`imgsz=320` or `416`) that runs locally on Android.

> **Licence Notice (Important):**
> Ultralytics code (`ultralytics`) and Ultralytics pretrained weights (`yolov8s-worldv2.pt`, `yolov8n.pt`) are licensed under **AGPL-3.0**. If you plan to distribute or use this model commercially outside open-source AGPL-3.0 terms, you must check the AGPL-3.0 licence obligations or obtain a commercial licence from Ultralytics.

---

## Final Classes (Training Order)
`0: stairs_up`
`1: stairs_down`
`2: curb`
`3: pothole`
`4: auto_rickshaw`

> **Important reviewer note:** `01_autolabel.py` prompts YOLO-World with `"staircase"` and `"steps"`, which map to a single placeholder class (`staircase`). YOLO-World cannot reliably tell whether stairs go up or down from a static prompt. **During manual review in Roboflow or CVAT, you must split every `"staircase"` box into `stairs_up` (class `0`) or `stairs_down` (class `1`).**

---

## Step-by-Step Workflow

### 0. Install Python Dependencies
Use a Python 3.10+ virtual environment on a PC/laptop (with a GPU if available):
```bash
cd tools/hazard_model
pip install -r requirements.txt
```

### 1. Collect Photos & Auto-Label with YOLO-World (`01_autolabel.py`)
Put your raw walking photos (plus negative photos with no hazards, such as shelves, benches, fences, and tiled floors) into a folder such as `raw_photos/`.
```bash
python 01_autolabel.py --images path/to/raw_photos --output path/to/autolabeled --conf 0.25
```
This creates:
- `autolabeled/labels/*.txt` (YOLO-format labels + `classes.txt`)
- `autolabeled/previews/*.jpg` (images with drawn boxes to inspect quickly)

### 2. Review & Correct Labels by Hand (Roboflow or CVAT)
1. Upload `raw_photos/` and `autolabeled/labels/` to **CVAT** or **Roboflow**.
2. Fix any missed boxes or false boxes.
3. **Split `"staircase"` / `"steps"` into `stairs_up` or `stairs_down`**.
4. Leave hard-negative photos (benches, shelves, fences, plain/tiled floors with no hazards) **unlabelled** — do not delete them!
5. Export the reviewed dataset in **YOLOv8 / YOLO 1.1 format** (`images/` and `labels/` folders) to, say, `reviewed_dataset/`.

### 3. Split Dataset & Create `data.yaml` (`02_prepare_dataset.py`)
Splits labelled images into **80% train / 10% val / 10% test** (deterministic seed), places **unlabelled hard-negative images into `train/`** with empty `.txt` files, and writes `data.yaml`.
```bash
python 02_prepare_dataset.py \
  --images path/to/reviewed_dataset/images \
  --labels path/to/reviewed_dataset/labels \
  --output path/to/prepared_dataset \
  --seed 42
```
*(Optional)* If you also have a separate folder of negative images reserved specifically to measure false alarms on the test split (used in Step 5), keep ~100 clean negative photos in `path/to/test_negatives/`.

### 4. Train YOLOv8n (`03_train.py`)
Trains `yolov8n.pt` at `imgsz=320` (recommended for phone speed; use `--imgsz 416` if distant potholes/kerbs need extra detail), for `100` epochs with mosaic & HSV augmentations enabled and early stopping:
```bash
python 03_train.py --data path/to/prepared_dataset/data.yaml --imgsz 320 --epochs 100
```
Wait for training to finish; best weights are saved to `runs/hazard_train/weights/best.pt`.

### 5. Export to TFLite, Copy to Android Assets & Evaluate (`04_export_and_eval.py`)
Exports **float16 TFLite** by default (or pass `--int8 --calib-dir path/to/prepared_dataset/images/val` for int8 quantization), copies `hazards.tflite` and `hazards_labels.txt` into `app/src/main/assets/`, prints per-class Precision & Recall on `test`, and counts false alarms per 100 negative images:
```bash
python 04_export_and_eval.py \
  --weights runs/hazard_train/weights/best.pt \
  --data path/to/prepared_dataset/data.yaml \
  --negatives path/to/test_negatives \
  --conf 0.45
```

### 6. Rebuild the Android App
```bash
./gradlew.bat assembleDebug
```
On the first run on your phone, Vision Assistant runs the **Speed Gate** over ~20 frames to verify `hazards.tflite` stays within the 40 ms / 25% FPS drop budget.
