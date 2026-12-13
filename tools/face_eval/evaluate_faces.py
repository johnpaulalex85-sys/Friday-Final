"""
ROC evaluation and threshold calibration for MobileFaceNet (app/src/main/assets/mobilefacenet.tflite).

Requirements (Section 7 / NFR1):
- Evaluates a directory of >= 10 people with >= 5 images per person.
- Applies the same eye-landmark similarity transform to (38.3, 51.7) and (73.5, 51.5) in 112x112
  and the same ((p - 127.5) / 128.0) + L2 normalization as the Android app.
- Reports AUC, EER, TAR at FAR = 1%, and calibrated T_ACCEPT / T_REJECT thresholds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REF_LEFT_EYE = (38.3, 51.7)
REF_RIGHT_EYE = (73.5, 51.5)
OUTPUT_SIZE = 112


def load_tflite_interpreter(model_path: Path):
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path))
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
        return Interpreter(model_path=str(model_path))
    except ImportError:
        pass
    import tensorflow as tf  # type: ignore
    return tf.lite.Interpreter(model_path=str(model_path))


def detect_eyes_and_box(img_bgr: np.ndarray) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[int, int, int, int]]]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    roi_gray = gray[y : y + int(h * 0.65), x : x + w]
    eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(14, 14))
    if len(eyes) >= 2:
        top_two = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        centers = sorted([(x + ex + ew * 0.5, y + ey + eh * 0.5) for (ex, ey, ew, eh) in top_two], key=lambda p: p[0])
        return centers[0], centers[1], (int(x), int(y), int(w), int(h))

    # Fallback eye estimate inside detected box
    return (x + w * 0.34, y + h * 0.40), (x + w * 0.66, y + h * 0.40), (int(x), int(y), int(w), int(h))


def align_face(img_bgr: np.ndarray, left_eye: Tuple[float, float], right_eye: Tuple[float, float]) -> np.ndarray:
    sx1, sy1 = left_eye
    sx2, sy2 = right_eye
    sdx, sdy = sx2 - sx1, sy2 - sy1
    dist_sq = sdx * sdx + sdy * sdy
    if dist_sq < 1e-4:
        return cv2.resize(img_bgr, (OUTPUT_SIZE, OUTPUT_SIZE))
    ddx = REF_RIGHT_EYE[0] - REF_LEFT_EYE[0]
    ddy = REF_RIGHT_EYE[1] - REF_LEFT_EYE[1]
    a = (sdx * ddx + sdy * ddy) / dist_sq
    b = (sdx * ddy - sdy * ddx) / dist_sq
    tx = REF_LEFT_EYE[0] - (a * sx1 - b * sy1)
    ty = REF_LEFT_EYE[1] - (b * sx1 + a * sy1)
    M = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)
    return cv2.warpAffine(img_bgr, M, (OUTPUT_SIZE, OUTPUT_SIZE), flags=cv2.INTER_LINEAR)


def embed_aligned(interpreter, aligned_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    inp = np.expand_dims((rgb - 127.5) / 128.0, axis=0)
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(in_idx, inp)
    interpreter.invoke()
    vec = interpreter.get_tensor(out_idx)[0].astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def compute_roc_metrics(genuine: np.ndarray, impostor: np.ndarray) -> Dict[str, float]:
    thresholds = np.linspace(-1.0, 1.0, 2001)
    tars = []
    fars = []
    for t in thresholds:
        tars.append(float(np.mean(genuine >= t)))
        fars.append(float(np.mean(impostor >= t)))
    tars_arr = np.array(tars)
    fars_arr = np.array(fars)

    # Sort by increasing FAR for trapezoidal AUC
    order = np.argsort(fars_arr)
    auc = float(np.trapz(tars_arr[order], fars_arr[order]))

    # Equal Error Rate (FAR == FRR = 1 - TAR)
    frrs_arr = 1.0 - tars_arr
    eer_idx = int(np.argmin(np.abs(fars_arr - frrs_arr)))
    eer = float((fars_arr[eer_idx] + frrs_arr[eer_idx]) * 0.5)

    # TAR at FAR <= 1%
    valid_1pct = np.where(fars_arr <= 0.01)[0]
    if len(valid_1pct) > 0:
        best_idx = int(valid_1pct[0])  # lowest threshold whose FAR <= 1%
        tar_at_1pct = float(tars_arr[best_idx])
        t_accept = float(thresholds[best_idx])
    else:
        tar_at_1pct = 0.0
        t_accept = float(thresholds[-1])

    # Possible match floor (FAR <= 10% or EER threshold - 0.12)
    t_reject = max(0.30, round(min(float(thresholds[eer_idx]) - 0.10, t_accept - 0.15), 3))

    return {
        "auc": auc,
        "eer": eer,
        "tar_at_far_1pct": tar_at_1pct,
        "t_accept": round(t_accept, 4),
        "t_reject": round(t_reject, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and calibrate Vision Assistant MobileFaceNet model.")
    parser.add_argument("--dataset", required=True, help="Root directory with one subfolder per person (>=10 people, >=5 images each).")
    parser.add_argument(
        "--model",
        default=str(Path(__file__).resolve().parents[2] / "app" / "src" / "main" / "assets" / "mobilefacenet.tflite"),
        help="Path to mobilefacenet.tflite",
    )
    parser.add_argument(
        "--settings",
        default=str(Path(__file__).resolve().parents[2] / "app" / "src" / "main" / "assets" / "face_settings.json"),
        help="Path to face_settings.json",
    )
    parser.add_argument("--write-settings", action="store_true", help="Update t_accept and t_reject in face_settings.json")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    person_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])
    if len(person_dirs) < 10:
        raise SystemExit(f"Expected >= 10 people in {dataset_dir}, found {len(person_dirs)}")

    interpreter = load_tflite_interpreter(Path(args.model))
    interpreter.allocate_tensors()

    embeddings_by_person: Dict[str, List[np.ndarray]] = {}
    for pdir in person_dirs:
        imgs = [p for p in sorted(pdir.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        vecs: List[np.ndarray] = []
        for img_path in imgs:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            det = detect_eyes_and_box(bgr)
            if det is None:
                continue
            left_eye, right_eye, _ = det
            aligned = align_face(bgr, left_eye, right_eye)
            vecs.append(embed_aligned(interpreter, aligned))
        if len(vecs) < 5:
            raise SystemExit(f"Person '{pdir.name}' produced only {len(vecs)} usable images (need >= 5).")
        embeddings_by_person[pdir.name] = vecs

    genuine_scores: List[float] = []
    impostor_scores: List[float] = []

    names = sorted(embeddings_by_person.keys())
    for i, name_a in enumerate(names):
        vecs_a = embeddings_by_person[name_a]
        for p in range(len(vecs_a)):
            for q in range(p + 1, len(vecs_a)):
                genuine_scores.append(float(np.dot(vecs_a[p], vecs_a[q])))
        for j in range(i + 1, len(names)):
            vecs_b = embeddings_by_person[names[j]]
            for va in vecs_a:
                for vb in vecs_b:
                    impostor_scores.append(float(np.dot(va, vb)))

    metrics = compute_roc_metrics(np.array(genuine_scores), np.array(impostor_scores))
    print(f"People evaluated: {len(names)}")
    print(f"Genuine pairs:    {len(genuine_scores)}")
    print(f"Impostor pairs:   {len(impostor_scores)}")
    print(f"AUC:              {metrics['auc']:.4f}")
    print(f"EER:              {metrics['eer']:.4f}")
    print(f"TAR @ FAR=1%:     {metrics['tar_at_far_1pct']:.4f}")
    print(f"Calibrated T_ACCEPT: {metrics['t_accept']:.4f}")
    print(f"Calibrated T_REJECT: {metrics['t_reject']:.4f}")
    if metrics["tar_at_far_1pct"] < 0.95:
        print("WARNING: TAR @ FAR=1% is below the 0.95 target (NFR1). Consider replacing the model.")

    if args.write_settings:
        settings_path = Path(args.settings)
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        data["t_accept"] = metrics["t_accept"]
        data["t_reject"] = metrics["t_reject"]
        settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {settings_path}")


if __name__ == "__main__":
    main()
