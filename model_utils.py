import json
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.applications.efficientnet import preprocess_input
except Exception:  # pragma: no cover - optional dependency at runtime
    tf = None
    preprocess_input = None


class DiseaseModelService:
    """Loads a trained EfficientNet model and serves predictions with fallback."""

    def __init__(
        self,
        model_path: str = "models/plant_disease_efficientnet.keras",
        labels_path: str = "models/class_names.json",
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.model = None
        self.class_names: List[str] = []
        self.mode = "mock"
        self._try_load()

    def _try_load(self) -> None:
        if tf is None or preprocess_input is None:
            self.mode = "mock"
            return

        if not self.model_path.exists() or not self.labels_path.exists():
            self.mode = "mock"
            return

        self.model = tf.keras.models.load_model(self.model_path)
        self.class_names = json.loads(self.labels_path.read_text(encoding="utf-8"))
        self.mode = "real"

    def _preprocess_for_efficientnet(self, image_array: np.ndarray) -> np.ndarray:
        # API currently normalizes to [0, 1]; EfficientNet preprocessing expects [0, 255].
        image_255 = image_array * 255.0
        return preprocess_input(image_255)

    def predict(self, image_array: np.ndarray, available_labels: List[str]) -> Tuple[str, float, str]:
        if self.mode == "real" and self.model is not None and self.class_names:
            processed = self._preprocess_for_efficientnet(image_array)
            probs = self.model.predict(processed, verbose=0)[0]
            class_idx = int(np.argmax(probs))
            predicted_label = self.class_names[class_idx]
            confidence = float(probs[class_idx])
            return predicted_label, round(confidence, 4), "real"

        # Fallback keeps API operational before model training is complete.
        predicted_label = random.choice(available_labels)
        confidence = round(random.uniform(0.72, 0.98), 4)
        return predicted_label, confidence, "mock"
