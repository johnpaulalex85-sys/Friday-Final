# Currency Note Classifier Training (`tools/currency_model`)

This folder trains an optional on-device TFLite image classifier (`currency.tflite` and `currency_labels.txt`) for Indian rupee notes using **MobileNetV3-Small** (Keras / TensorFlow).

If `currency.tflite` or `currency_labels.txt` is not present in `app/src/main/assets/`, Vision Assistant skips currency recognition cleanly and speaks *"Currency recognition is not installed."*

---

## 1. Prepare Your Dataset (One Folder per Class)
Organize photos of each denomination (front and back separately) plus a `"background"` class for empty hands/tables:

```text
currency_dataset/
├── 10_front/
├── 10_back/
├── 20_front/
├── 20_back/
├── 50_front/
├── 50_back/
├── 100_front/
├── 100_back/
├── 200_front/
├── 200_back/
├── 500_front/
├── 500_back/
└── background/
```

Include varied lighting (daylight, warm indoor light), slight tilts, folds, and partial occlusion.

---

## 2. Train and Export to TFLite
```bash
cd tools/currency_model
pip install -r requirements.txt
python train_currency.py --data path/to/currency_dataset --epochs 25
```

This script:
1. Splits the dataset 80% train / 20% validation.
2. Fine-tunes `MobileNetV3Small` (`224x224`, expecting `[0..1]` float32 RGB input, matching `CurrencyRecognizer.kt`).
3. Exports float16 `currency.tflite` and `currency_labels.txt` directly into `app/src/main/assets/` (or `--assets-dir`).

> **Note:** Model accuracy depends entirely on your collected photos. Never rely on this classifier to check whether a banknote is genuine or counterfeit.
