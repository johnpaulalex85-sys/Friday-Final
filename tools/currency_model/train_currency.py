"""
Train an optional MobileNetV3-Small currency note classifier from a folder-per-class dataset
and export float16 currency.tflite + currency_labels.txt into app/src/main/assets/.
"""

import argparse
from pathlib import Path
import tensorflow as tf


def build_model(num_classes: int, img_size: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), dtype=tf.float32)

    # Augmentations during training; bypassed at inference.
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.08)(x)
    x = tf.keras.layers.RandomZoom(0.12)(x)
    x = tf.keras.layers.RandomContrast(0.15)(x)

    # CurrencyRecognizer.kt feeds [0..1] RGB; convert [0..1] -> [-1..1] for MobileNetV3Small.
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0)(x)

    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        include_preprocessing=False,
        weights="imagenet",
        pooling="avg",
    )
    backbone.trainable = True
    # Freeze early layers so small datasets generalize cleanly.
    for layer in backbone.layers[:-30]:
        layer.trainable = False

    x = backbone(x, training=False)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small currency classifier and export TFLite.")
    parser.add_argument("--data", required=True, type=Path, help="Dataset root containing one subfolder per class.")
    parser.add_argument("--imgsz", type=int, default=224, help="Input image size (default: 224).")
    parser.add_argument("--epochs", type=int, default=25, help="Max epochs (default: 25).")
    parser.add_argument("--batch", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "app" / "src" / "main" / "assets",
        help="Destination Android assets directory.",
    )
    args = parser.parse_args()

    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.data,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(args.imgsz, args.imgsz),
        batch_size=args.batch,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(args.imgsz, args.imgsz),
        batch_size=args.batch,
    )

    class_names = list(train_ds.class_names)
    print(f"Classes ({len(class_names)}): {class_names}")

    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)
    train_ds = train_ds.map(lambda img, y: (rescale(img), y)).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda img, y: (rescale(img), y)).prefetch(tf.data.AUTOTUNE)

    model = build_model(len(class_names), args.imgsz)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Validation accuracy: {val_acc:.3f} (loss={val_loss:.3f})")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    out_model = args.assets_dir / "currency.tflite"
    out_labels = args.assets_dir / "currency_labels.txt"
    out_model.write_bytes(tflite_bytes)
    out_labels.write_text("\n".join(class_names) + "\n", encoding="utf-8")
    print(f"Exported {out_model} ({len(tflite_bytes) / 1024:.1f} KB) and {out_labels}")


if __name__ == "__main__":
    main()
