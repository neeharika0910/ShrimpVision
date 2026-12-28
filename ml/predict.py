import json
from pathlib import Path
import numpy as np
import tensorflow as tf

from preprocess import preprocess_image

MODEL_PATH = Path("ml/models/shrimp_cnn.keras")
CLASSES_PATH = Path("ml/models/class_names.json")

_model = None
_class_names = None


def _load_artifacts():
    global _model, _class_names
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
        _class_names = json.loads(CLASSES_PATH.read_text())
    return _model, _class_names


def predict_image(image_path: str) -> dict:
    model, class_names = _load_artifacts()
    img = np.expand_dims(preprocess_image(image_path), axis=0)
    probs = model.predict(img, verbose=0)[0]

    top_idx = int(np.argmax(probs))
    return {
        "predicted_class": class_names[top_idx],
        "confidence": round(float(probs[top_idx]) * 100, 2),
        "probabilities": {
            cls: round(float(p) * 100, 2) for cls, p in zip(class_names, probs)
        },
    }


if __name__ == "__main__":
    import sys

    print(predict_image(sys.argv[1]))