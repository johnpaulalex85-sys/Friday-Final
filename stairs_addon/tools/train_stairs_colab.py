# Train a stairs detector and export stairs.tflite
# Run in Google Colab (Runtime > Change runtime type > T4 GPU)
# Each "# %%" marks a separate Colab cell.

# %% 1. Install
# !pip install -q ultralytics roboflow

# %% 2. Download a dataset
# Go to https://universe.roboflow.com and search "stairs".
# Pick a dataset with up AND down stairs, check its license,
# click "Download Dataset" > format "YOLOv8" > copy the code snippet.
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("WORKSPACE_NAME").project("PROJECT_NAME")
dataset = project.version(1).download("yolov8")
print("Classes:", dataset.location)

# %% 3. Train
from ultralytics import YOLO

IMG_SIZE = 320  # keep the same value in your Android code

model = YOLO("yolov8n.pt")  # nano = fast on phones
model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=80,
    imgsz=IMG_SIZE,
    batch=32,
    patience=20,
)

# %% 4. Check quality BEFORE exporting
metrics = model.val()
print("mAP50:", metrics.box.map50)
# Also look at runs/detect/train/confusion_matrix.png
# Many stairs predicted on background = false alarms (bad).
# Missed stairs = dangerous. Add more images if either is high.

# %% 5. Export to TFLite
best = YOLO("runs/detect/train/weights/best.pt")
best.export(format="tflite", imgsz=IMG_SIZE)  # add int8=True for smaller/faster

# %% 6. Package files
import glob, shutil, os

os.makedirs("out", exist_ok=True)
tfl = glob.glob("runs/detect/train/weights/best_saved_model/*float32.tflite")[0]
shutil.copy(tfl, "out/stairs.tflite")

names = best.names  # {0: 'stairs_down', 1: 'stairs_up', ...}
with open("out/stairs_labels.txt", "w") as f:
    for i in sorted(names):
        f.write(names[i] + "\n")

shutil.make_archive("stairs_model", "zip", "out")
print("Done. Download stairs_model.zip from the Colab file panel.")
print("Put stairs.tflite and stairs_labels.txt in app/src/main/assets/")
