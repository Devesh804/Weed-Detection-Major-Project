"""CNN training & evaluation script matching CNNPart.ipynb, exporting artifacts for the web app.

Run on Google Colab (GPU runtime) after unzipping `yolo_data.zip` ("crops/*" -> /content/crops):
    python cnn_training/train_cnn.py --crops-dir /content/crops --output-dir /content/drive/MyDrive/weed_cnn --backbones mobilenetv2 efficientnetb0 resnet50

After training finishes, copy the generated files from `output-dir` into `models/cnn/` in this repo:
  - *_stage2_best.keras
  - class_names.json
  - cnn_metrics.json
  - *_confusion_matrix.png / *_training_curves.png
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

BACKBONES = {
    "mobilenetv2": (
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
    ),
    "efficientnetb0": (
        tf.keras.applications.EfficientNetB0,
        tf.keras.applications.efficientnet.preprocess_input,
    ),
    "resnet50": (
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet50.preprocess_input,
    ),
}


def load_datasets(crops_dir: Path):
    def make_ds(split: str, shuffle: bool):
        return tf.keras.utils.image_dataset_from_directory(
            str(crops_dir / split),
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            seed=42,
        )

    tr_raw = make_ds("train", True)
    va_raw = make_ds("val", False)
    te_raw = make_ds("test", False)
    class_names = tr_raw.class_names
    assert class_names == va_raw.class_names == te_raw.class_names

    cnt = Counter(os.path.basename(os.path.dirname(p)) for p in tr_raw.file_paths)
    class_weights = {
        i: len(tr_raw.file_paths) / (len(class_names) * cnt[c])
        for i, c in enumerate(class_names)
    }

    autotune = tf.data.AUTOTUNE
    return (
        tr_raw.prefetch(autotune),
        va_raw.prefetch(autotune),
        te_raw.prefetch(autotune),
        class_names,
        class_weights,
    )


def build_model(name: str, num_classes: int, lr: float = 1e-3):
    layers = tf.keras.layers
    aug = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.25),
            layers.RandomZoom(0.2),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.2),
        ],
        name="train_augmentation",
    )
    base_cls, prep = BACKBONES[name]
    base = base_cls(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,), pooling="avg")
    base.trainable = False

    inp = tf.keras.Input(IMG_SIZE + (3,))
    x = base(prep(aug(inp)), training=False)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def save_plots(name: str, history: dict, cm: np.ndarray, class_names: list[str], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["accuracy"], label="Train Acc")
    axes[0].plot(history["val_accuracy"], label="Val Acc")
    axes[0].set_title(f"{name} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["loss"], label="Train Loss")
    axes[1].plot(history["val_loss"], label="Val Loss")
    axes[1].set_title(f"{name} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_training_curves.png", dpi=150)
    plt.close(fig)

    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name} Normalized Confusion Matrix (Test Split)")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def train_and_evaluate(
    name: str,
    tr,
    va,
    te,
    class_names: list[str],
    class_weights: dict[int, float],
    out_dir: Path,
    epochs1: int,
    epochs2: int,
    unfreeze: int,
) -> dict:
    def make_cbs(tag: str):
        return [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(
                str(out_dir / f"{tag}_best.keras"), monitor="val_accuracy", save_best_only=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
        ]

    model, base = build_model(name, len(class_names))
    h1 = model.fit(tr, validation_data=va, epochs=epochs1, class_weight=class_weights, callbacks=make_cbs(f"{name}_stage1"))

    base.trainable = True
    for layer in base.layers[:-unfreeze]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    h2 = model.fit(tr, validation_data=va, epochs=epochs2, class_weight=class_weights, callbacks=make_cbs(f"{name}_stage2"))

    history = {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history}

    best_path = out_dir / f"{name}_stage2_best.keras"
    eval_model = tf.keras.models.load_model(str(best_path), compile=False) if best_path.exists() else model

    y_true = np.concatenate([y.numpy() for _, y in te], axis=0)
    t0 = time.perf_counter()
    probs = eval_model.predict(te, verbose=False)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_true))
    y_pred = np.argmax(probs, axis=1)

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    save_plots(name, history, cm, class_names, out_dir)

    return {
        "backbone": name,
        "checkpoint": best_path.name,
        "test_accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "inference_ms_per_crop": round(float(elapsed_ms), 2),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in class_names
        },
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops-dir", type=Path, default=Path("/content/crops"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/drive/MyDrive/weed_cnn"))
    parser.add_argument("--backbones", nargs="+", default=["mobilenetv2", "efficientnetb0", "resnet50"])
    parser.add_argument("--epochs1", type=int, default=20)
    parser.add_argument("--epochs2", type=int, default=15)
    parser.add_argument("--unfreeze", type=int, default=30)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te, class_names, class_weights = load_datasets(args.crops_dir)
    (args.output_dir / "class_names.json").write_text(json.dumps(class_names), encoding="utf-8")

    summaries = []
    for name in args.backbones:
        print(f"\n=== Training {name} ===")
        summaries.append(
            train_and_evaluate(name, tr, va, te, class_names, class_weights, args.output_dir, args.epochs1, args.epochs2, args.unfreeze)
        )

    best_model = max(summaries, key=lambda m: m["macro_f1"])
    payload = {
        "best_backbone": best_model["backbone"],
        "models": summaries,
    }
    (args.output_dir / "cnn_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved CNN metrics to", args.output_dir / "cnn_metrics.json")


if __name__ == "__main__":
    main()
