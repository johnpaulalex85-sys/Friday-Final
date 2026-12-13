# Unified YOLO-World Object + Stair Detection Model (`tools/yolo_world_model`)

Exports `yolov8s-worldv2` to an offline ONNX model (`yolo_world.onnx` + `yolo_world_labels.txt`) combining the 80 COCO classes from `app/src/main/assets/labels.txt` with stair detection prompts (`staircase`, `stairs`, `steps`, `flight of stairs`).

## Export to Android Assets

```bash
cd tools/yolo_world_model
pip install -r requirements.txt
python export_yolo_world.py --imgsz 320
```

This generates:
- `app/src/main/assets/yolo_world.onnx`
- `app/src/main/assets/yolo_world_labels.txt`
