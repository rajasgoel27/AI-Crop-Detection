# Model Recommendation for Crop Disease Detection

## Recommended Model
Use **EfficientNetB0 transfer learning** as the first production baseline.

## Why This Model
- Better accuracy-efficiency tradeoff than many older CNNs due to compound scaling.
- Strong transfer-learning behavior for domain-specific image classification tasks.
- Lighter than larger EfficientNet variants, so it is practical for API inference.

## Comparison Summary
- **MobileNetV2**: faster and smaller, good for low-resource deployment, often slightly lower top-end accuracy.
- **EfficientNetB0**: usually higher accuracy at similar practical inference cost for classification tasks.
- **EfficientNetB3/B4**: can improve accuracy further but increases latency and memory usage.

## Sources Reviewed
- EfficientNet paper: https://arxiv.org/abs/1905.11946
- MobileNetV2 paper: https://arxiv.org/abs/1801.04381

## Decision for This Project
Start with EfficientNetB0 and benchmark against your current MobileNetV2 baseline on your PlantVillage split.
Track:
- Top-1 accuracy
- Macro F1 score
- Inference latency (ms/image)
- Model size (MB)
