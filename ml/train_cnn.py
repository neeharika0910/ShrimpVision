import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

from preprocess import IMG_SIZE, preprocess_image

DATASET_DIR = Path("ml/dataset")
MODEL_DIR = Path("ml/models")
MODEL_PATH = MODEL_DIR / "shrimp_cnn.keras"
CLASSES_PATH = MODEL_DIR / "class_names.json"

EPOCHS = 15
BATCH_SIZE = 16
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset():
    class_dirs = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No class folders found in {DATASET_DIR.resolve()}")

    class_names = [d.name for d in class_dirs]
    X, y = [], []

    for idx, cls_dir in enumerate(class_dirs):
        for img_file in cls_dir.rglob("*"):
            if img_file.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                X.append(preprocess_image(str(img_file)))
                y.append(idx)
            except ValueError:
                print(f"Skipping unreadable file: {img_file}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), class_names


def build_model(num_classes: int) -> tf.keras.Model:
    data_aug = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ]
    )

    base = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = data_aug(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    X, y, class_names = load_dataset()
    print(f"Loaded {len(X)} images across {len(class_names)} classes: {class_names}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(len(class_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        )
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation accuracy: {val_acc:.2%} (loss: {val_loss:.4f})")

    model.save(MODEL_PATH)
    CLASSES_PATH.write_text(json.dumps(class_names, indent=2))
    print(f"Saved model to {MODEL_PATH} and classes to {CLASSES_PATH}")


if __name__ == "__main__":
    main()