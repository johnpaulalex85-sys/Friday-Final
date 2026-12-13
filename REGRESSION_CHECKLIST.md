# Regression & Unified YOLO-World Test Checklist

Branch: `feature/yolo-world` (preserving stable `main` at `6b6e62a` and dual-model snapshot `feature/stair-detection` at `9e00501`)

## Model & Runtime Architecture
- **Primary Object + Stair Detector (`YoloWorldDetector` / ONNX Runtime):**
  - Replaced `yolov8n.tflite` with `app/src/main/assets/yolo_world.onnx` (YOLOv8s-worldv2, 320x320) and `app/src/main/assets/yolo_world_labels.txt` (80 COCO classes from `labels.txt` + `staircase`, `stairs`, `steps`, `flight of stairs`).
  - Uses `com.microsoft.onnxruntime:onnxruntime-android:1.27.0` (`numThreads = 4`).
- **Preserved TFLite & ML Kit Features:**
  - `mobilefacenet.tflite` + ML Kit face detection (`FaceRecognizer`) — unchanged.
  - Optional `hazards.tflite` (`HazardDetector` + `Detector.kt` + `HazardTracker`) — unchanged.
  - Optional `currency.tflite` (`CurrencyRecognizer`) — unchanged.
  - ML Kit OCR (`TextReader`, `LabelReader`), ML Kit Barcode (`BarcodeReader`), `ColourNamer`, `WallDetector`, `HazardEngine`, `SceneDescriber`, `FeedbackEngine`, `Speaker`, `VoiceController`, gestures, TalkBack, headset/volume keys, foreground service — unchanged.

---

## Automated Unit & Regression Checks (`testDebugUnitTest`)
- [x] All 29 `CommandParser` voice intents preserved (`Describe`, `ReadText`, `WhoIsThis`, faces, alerts, speech rate, torch, practice, continuous listening, intro, `CheckStairs`, `CheckCurb`, `CheckHole`, `ScanBarcode`, `IdentifyColour`, `ReadLabel`, `IdentifyCurrency`, `Help`)
- [x] `HazardEngine` alerts & cooldowns for COCO objects, walls, `stairs_up`/`stairs_down`, and YOLO-World `"stairs"`
- [x] COCO false-bench suppression when overlapping `"stairs"` (`suppressCocoFalseBenchForStairs`)
- [x] `SceneDescriber` scene & stair query formatting
- [x] `YoloWorldParser` unified 84-class parsing, per-class thresholds (`stairs` 0.28 / COCO 0.35), letterbox unpadding, label normalization, and NMS
- [x] `StairTemporalTracker` 2-of-3 confirmation + 1-frame close-stair fast-track

---

## On-Device Manual Regression Checklist (Physical Android Phone)
- [ ] **Everyday object detection (YOLO-World):** Detects COCO objects (`person`, `chair`, `car`, `bottle`, etc.) with green/red boxes and spoken alerts.
- [ ] **Stair detection (YOLO-World):** Detects indoor/outdoor stairs, speaks `"I think there are stairs..."` / `"Stop. Stairs..."`, plays stepped stair audio/vibration cue, and responds to *"Are there stairs?"*.
- [ ] **Face detection & recognition:** `"Who is this"` and `"Remember face"` work with `mobilefacenet.tflite`.
- [ ] **Offline OCR & medicine label reader:** `"Read text"` and `"Read label"` work offline.
- [ ] **Barcode, colour, wall detection, scene description:** All work normally.
- [ ] **Gestures, TalkBack, headset & volume keys, background/screen-off mode:** All work normally.
- [ ] **Performance check on device:** Verify camera FPS, latency, RAM, CPU, and battery on target Android hardware.
