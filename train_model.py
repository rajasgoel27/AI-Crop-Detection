import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0


def build_model(num_classes: int) -> tf.keras.Model:
    base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    base.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = layers.Rescaling(scale=255.0)(inputs)
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EfficientNetB0 for crop disease detection.")
    parser.add_argument("--dataset", required=True, help="Path to dataset root (train/ and val/ subfolders).")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--output-dir", default="models", help="Directory to save model artifacts.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError("Dataset must contain train/ and val/ folders.")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=(224, 224),
        batch_size=args.batch_size,
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=(224, 224),
        batch_size=args.batch_size,
        shuffle=False,
    )

    class_names = train_ds.class_names
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    model = build_model(num_classes=len(class_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save(output_dir / "plant_disease_efficientnet.keras")
    (output_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    print(f"Saved model to {output_dir / 'plant_disease_efficientnet.keras'}")
    print(f"Saved class labels to {output_dir / 'class_names.json'}")


if __name__ == "__main__":
    main()
