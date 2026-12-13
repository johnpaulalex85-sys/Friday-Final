# Face Recognition Evaluation & Threshold Calibration (`tools/face_eval`)

Evaluates `app/src/main/assets/mobilefacenet.tflite` on your own test set (`>= 10` people with `>= 5` images each) using the exact same eye alignment `(38.3, 51.7)` / `(73.5, 51.5)` and L2-normalized embeddings as the Android app.

## Usage
```bash
cd tools/face_eval
pip install -r requirements.txt
python evaluate_faces.py --dataset path/to/face_testset --write-settings
```

The script reports:
- **AUC**
- **Equal Error Rate (EER)**
- **TAR @ FAR = 1%** (target `>= 0.95` per NFR1)
- Calibrated `t_accept` and `t_reject` (written to `app/src/main/assets/face_settings.json` with `--write-settings`).
