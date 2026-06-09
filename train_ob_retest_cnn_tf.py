"""TensorFlow/Keras trainer for the generated OB retest dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
VISION_ROOT = Path(__file__).resolve().parent
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from ob_retest_vision.rules import LABELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a TensorFlow CNN on OB retest images.")
    parser.add_argument("--dataset-dir", default="vision_ob_retest/runtime/ob_retest_dataset")
    parser.add_argument("--output-dir", default="vision_ob_retest/runtime/ob_retest_model")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is not installed. Install vision_ob_retest/requirements_vision.txt on the cloud first."
        ) from exc

    tf.keras.utils.set_random_seed(args.seed)

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels_path = dataset_dir / "labels.csv"
    if not labels_path.exists():
        raise SystemExit(f"Missing {labels_path}. Run generate_ob_retest_dataset.py first.")

    frame = pd.read_csv(labels_path)
    frame = frame[frame["label"].isin(LABELS)].copy()
    if frame.empty:
        raise SystemExit("Dataset contains no usable rows.")

    train_ds = _make_dataset(tf, frame[frame["split"] == "train"], dataset_dir, args, training=True)
    val_ds = _make_dataset(tf, frame[frame["split"] == "val"], dataset_dir, args, training=False)
    test_ds = _make_dataset(tf, frame[frame["split"] == "test"], dataset_dir, args, training=False)

    model = _build_model(tf, args.image_size, len(LABELS), args.learning_rate)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_ob_retest_cnn.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True),
    ]
    class_weight = _class_weights(frame[frame["split"] == "train"])
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )
    metrics = model.evaluate(test_ds, return_dict=True) if len(frame[frame["split"] == "test"]) else {}
    model.save(output_dir / "last_ob_retest_cnn.keras")

    payload = {
        "labels": LABELS,
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
        "test_metrics": {key: float(value) for key, value in metrics.items()},
        "args": vars(args),
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved TensorFlow model outputs to {output_dir.resolve()}")


def _make_dataset(tf, frame: pd.DataFrame, dataset_dir: Path, args: argparse.Namespace, training: bool):
    if frame.empty:
        raise SystemExit(f"No rows found for split {'train' if training else 'eval'}.")
    paths = [str(dataset_dir / image_path) for image_path in frame["image"].tolist()]
    labels = frame["label_id"].astype("int32").to_numpy()
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(buffer_size=min(len(paths), 4096), seed=args.seed, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path, label: (_load_image(tf, path, args.image_size, training), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)


def _load_image(tf, path, image_size: int, training: bool):
    image = tf.io.read_file(path)
    image = tf.io.decode_png(image, channels=3)
    image = tf.image.resize(image, (image_size, image_size), method="bilinear")
    image = tf.cast(image, tf.float32) / 255.0
    if training:
        image = tf.image.random_brightness(image, max_delta=0.08)
        image = tf.image.random_contrast(image, lower=0.90, upper=1.12)
    return image


def _build_model(tf, image_size: int, num_classes: int, learning_rate: float):
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = inputs
    for filters in (32, 64, 128, 192, 256):
        x = tf.keras.layers.Conv2D(filters, 3, strides=2, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("swish")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("swish")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(128, activation="swish")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _class_weights(frame: pd.DataFrame) -> dict[int, float]:
    counts = frame["label_id"].value_counts().to_dict()
    total = max(len(frame), 1)
    weights = {}
    for label_id in range(len(LABELS)):
        count = max(int(counts.get(label_id, 0)), 1)
        weights[label_id] = float(total / (len(LABELS) * count))
    return weights


if __name__ == "__main__":
    main()
