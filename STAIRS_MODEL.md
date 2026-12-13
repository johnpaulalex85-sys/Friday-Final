# Training and Exporting the Stairs Detection Model (`stairs.tflite`)

Vision Assistant runs an optional second YOLOv8n TFLite model (`app/src/main/assets/stairs.tflite`) to detect staircases going up (`stairs_up`) and going down (`stairs_down`). If `stairs.tflite` is absent, the app skips stair detection cleanly without crashing.

## 1. Prepare the Dataset (Roboflow)
1. Download or assemble a stairs dataset from **Roboflow Universe** (YOLO v8 export format) containing two classes:
   - `stairs_up`
   - `stairs_down`
2. Include varied lighting (daylight, indoor dim light), floor textures (plain, tile, shiny/reflective), distances, and viewing angles (chest height and hand height).
3. Verify `data.yaml` lists the exact class names in order:
   ```yaml
   names:
     - stairs_up
     - stairs_down
   ```

## 2. Train YOLOv8n with Ultralytics
Install Ultralytics and train at `imgsz=320` (faster on low-end phones) or `imgsz=416` (better small/distant step recall):

```bash
pip install ultralytics
yolo detect train model=yolov8n.pt data=path/to/data.yaml imgsz=320 epochs=80 batch=16
```

## 3. Export to TFLite
Export the trained `best.pt` weights to float32 TFLite:

```bash
yolo export model=runs/detect/train/weights/best.pt format=tflite imgsz=320
```

This generates `runs/detect/train/weights/best_saved_model/best_float32.tflite`.

## 4. Install into the Android App
1. Copy the exported `.tflite` file into the app assets as `stairs.tflite`:
   - `app/src/main/assets/stairs.tflite`
2. Ensure `app/src/main/assets/stairs_labels.txt` has **one class per line in the exact training order** from `data.yaml`:
   ```text
   stairs_up
   stairs_down
   ```
3. Rebuild and run the app in Android Studio or with `./gradlew.bat assembleDebug`.
