from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
from typing import Dict, List

import numpy as np
from model_utils import DiseaseModelService

app = FastAPI(title="AI-Based Crop Disease Detection API", version="1.0.0")

# Allow local Next.js frontend during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DISEASE_DATABASE: Dict[str, Dict[str, List[str] | str]] = {
    "Potato___Late_blight": {
        "display_name": "Potato Late Blight",
        "preventive_measures": [
            "Apply copper-based fungicides every 7-10 days.",
            "Remove and destroy infected plant debris immediately.",
            "Ensure proper spacing for good air circulation.",
            "Avoid overhead irrigation; use drip irrigation instead.",
            "Plant certified disease-resistant potato varieties.",
        ],
    },
    "Tomato___Early_blight": {
        "display_name": "Tomato Early Blight",
        "preventive_measures": [
            "Apply chlorothalonil or mancozeb fungicide sprays.",
            "Remove lower infected leaves and dispose of them.",
            "Mulch around the base to prevent soil splash.",
            "Rotate crops and avoid planting tomatoes in the same spot yearly.",
            "Water at the base of the plant in the morning.",
        ],
    },
    "Corn_(maize)___Common_rust": {
        "display_name": "Corn Common Rust",
        "preventive_measures": [
            "Plant rust-resistant corn hybrids when possible.",
            "Apply foliar fungicides (propiconazole) at early rust stages.",
            "Scout fields regularly for early detection.",
            "Maintain balanced soil nutrition, especially potassium.",
            "Avoid late planting dates that coincide with humid weather.",
        ],
    },
    "Grape___Black_rot": {
        "display_name": "Grape Black Rot",
        "preventive_measures": [
            "Apply myclobutanil or mancozeb fungicides before bloom.",
            "Prune and remove all mummified berries and infected wood.",
            "Ensure good canopy airflow through proper training.",
            "Avoid wetting foliage during irrigation.",
            "Clean up fallen leaves and debris after harvest.",
        ],
    },
    "Healthy": {
        "display_name": "Healthy Leaf",
        "preventive_measures": [
            "Continue regular monitoring for early signs of disease.",
            "Maintain balanced fertilization (N-P-K).",
            "Practice crop rotation to prevent soil-borne pathogens.",
            "Keep the field free of weeds that can harbor pests.",
            "Ensure adequate drainage to avoid waterlogging.",
        ],
    },
}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
model_service = DiseaseModelService()


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Resize to 224x224 and normalize to [0, 1] for MobileNetV2-like input."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224), Image.Resampling.LANCZOS)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


@app.get("/")
def root() -> Dict[str, str]:
    return {"message": "Crop Disease Detection API is running."}


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> Dict[str, str]:
    return {
        "recommended_model": "EfficientNetB0 transfer learning",
        "active_inference_mode": model_service.mode,
        "model_path": "models/plant_disease_efficientnet.keras",
        "labels_path": "models/class_names.json",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, str | float | List[str]]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")

    extension = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{extension or 'unknown'}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image_array = preprocess_image(image_bytes)
        predicted_class, confidence, inference_mode = model_service.predict(
            image_array=image_array,
            available_labels=list(DISEASE_DATABASE.keys()),
        )

        if predicted_class not in DISEASE_DATABASE:
            predicted_class = "Healthy"

        disease_info = DISEASE_DATABASE[predicted_class]

        return {
            "predicted_disease": str(disease_info["display_name"]),
            "confidence_score": confidence,
            "preventive_measures": list(disease_info["preventive_measures"]),
            "inference_mode": inference_mode,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
