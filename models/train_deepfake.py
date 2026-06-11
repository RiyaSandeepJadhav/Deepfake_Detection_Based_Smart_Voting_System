from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Tuple

import tensorflow as tf

BASE = Path(__file__).resolve().parent.parent

DATASET_ROOT = BASE / "dataset" / "deepfake_dataset"
TRAIN_DIR_DEFAULT = DATASET_ROOT / "train"
VAL_DIR_DEFAULT = DATASET_ROOT / "val"  # optional

OUT_DIR = BASE / "dataset"
OUT_MODEL = OUT_DIR / "deepfake_model.h5"
OUT_WEIGHTS = OUT_DIR / "deepfake_cnn.h5"
OUT_REPORT = OUT_DIR / "training_report.json"

CLASS_NAMES = ["real", "fake"]  # 0=real, 1=fake


def _iter_images(folder: Path) -> Iterable[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def _count_images(folder: Path) -> int:
    return sum(1 for _ in _iter_images(folder))


def build_model(input_shape: Tuple[int, int, int]) -> tf.keras.Model:
    """CNN architecture aligned with models/deepfake_model.py so weights are compatible."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def ensure_dataset(train_dir: Path, val_dir: Optional[Path]) -> None:
    missing = []
    for name in CLASS_NAMES:
        if not (train_dir / name).exists():
            missing.append(str(train_dir / name))

    if missing:
        raise FileNotFoundError(
            "Missing training folders. Create exactly:\n"
            + "\n".join(f"- {p}" for p in missing)
        )

    # Show counts early to catch common mistakes
    train_counts = {name: _count_images(train_dir / name) for name in CLASS_NAMES}
    if any(v == 0 for v in train_counts.values()):
        raise FileNotFoundError(
            "Training folders exist but are empty. Add images to:\n"
            + "\n".join(f"- {train_dir / name}" for name in CLASS_NAMES)
        )

    if val_dir is not None and val_dir.exists():
        missing_val = []
        for name in CLASS_NAMES:
            if not (val_dir / name).exists():
                missing_val.append(str(val_dir / name))
        if missing_val:
            raise FileNotFoundError(
                "Validation folder exists but is missing class subfolders:\n"
                + "\n".join(f"- {p}" for p in missing_val)
            )

        val_counts = {name: _count_images(val_dir / name) for name in CLASS_NAMES}
        if any(v == 0 for v in val_counts.values()):
            raise FileNotFoundError(
                "Validation folders exist but are empty. Add images to:\n"
                + "\n".join(f"- {val_dir / name}" for name in CLASS_NAMES)
            )


def make_datasets(
    train_dir: Path,
    val_dir: Optional[Path],
    img_size: Tuple[int, int],
    batch_size: int,
    seed: int,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    common_args = dict(
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    if val_dir is not None and val_dir.exists():
        train_ds = tf.keras.utils.image_dataset_from_directory(train_dir, **common_args)
        val_ds = tf.keras.utils.image_dataset_from_directory(val_dir, **common_args)
    else:
        # If you don't create dataset/deepfake_dataset/val, we split train automatically.
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="training",
            **common_args,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="validation",
            **common_args,
        )

    # Augmentation is applied only for training; it does NOT change the model architecture.
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.15),
        ]
    )

    def prep_train(x, y):
        x = augment(x, training=True)
        x = tf.cast(x, tf.float32) / 255.0
        return x, y

    def prep_eval(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        return x, y

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(prep_train, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(prep_eval, num_parallel_calls=autotune).prefetch(autotune)

    return train_ds, val_ds


def train(
    train_dir: Path,
    val_dir: Optional[Path],
    img_size: Tuple[int, int],
    batch_size: int,
    epochs: int,
    seed: int,
) -> None:
    ensure_dataset(train_dir, val_dir)

    tf.keras.backend.clear_session()

    train_ds, val_ds = make_datasets(train_dir, val_dir, img_size, batch_size, seed)

    model = build_model((img_size[0], img_size[1], 3))

    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save both full model + weights. App prefers loading the full model first.
    model.save(str(OUT_MODEL))
    model.save_weights(str(OUT_WEIGHTS))

    report = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "tensorflow_version": tf.__version__,
        "train_dir": str(train_dir),
        "val_dir": str(val_dir) if (val_dir is not None and val_dir.exists()) else None,
        "class_names": CLASS_NAMES,
        "img_size": [int(img_size[0]), int(img_size[1])],
        "batch_size": int(batch_size),
        "epochs_requested": int(epochs),
        "epochs_ran": int(len(history.history.get("loss", []))),
        "final_metrics": {k: float(v[-1]) for k, v in history.history.items() if isinstance(v, list) and v},
        "output_model": str(OUT_MODEL),
        "output_weights": str(OUT_WEIGHTS),
    }

    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Saved full model: {OUT_MODEL}")
    print(f"Saved weights:    {OUT_WEIGHTS}")
    print(f"Training report:  {OUT_REPORT}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train deepfake detection CNN for this project")
    p.add_argument("--train-dir", default=str(TRAIN_DIR_DEFAULT), help="Path to train folder")
    p.add_argument(
        "--val-dir",
        default=str(VAL_DIR_DEFAULT),
        help="Optional path to val folder (if it exists it will be used)",
    )
    p.add_argument("--img-size", default="128", help="Image size (single int, e.g. 128)")
    p.add_argument("--batch-size", default="16", help="Batch size")
    p.add_argument("--epochs", default="10", help="Epochs")
    p.add_argument("--seed", default="42", help="Random seed")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    img = int(args.img_size)

    train(
        train_dir=Path(args.train_dir),
        val_dir=Path(args.val_dir) if args.val_dir else None,
        img_size=(img, img),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        seed=int(args.seed),
    )

