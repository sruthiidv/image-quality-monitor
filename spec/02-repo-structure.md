# Repository structure

| Path | Purpose |
|---|---|
| `backend/app/main.py` | FastAPI endpoints, lifespan readiness, error handling. |
| `backend/app/ml/features.py` | Shared quality patch features and aggregation. |
| `backend/app/ml/quality_model.py` | Five-output Random Forest artifact loader and inference. |
| `backend/app/ml/resnet_features.py` | CPU-only, local-weight ResNet-18 feature extractor and whole-image patch grid. |
| `backend/app/ml/defect_model.py` | Small defect classifier loader, image threshold, and heatmap. |
| `backend/app/services/` | Upload validation and combined product decision. |
| `backend/app/db/` | SQLite completed-analysis persistence. |
| `backend/tests/` | API and feature/heatmap tests. |
| `frontend/src/` | React upload, result, heatmap, and history UI. |
| `ml/configs/quality-model.json` | Fixed seed, damage cutoffs, score weights. |
| `ml/scripts/build_manifest.py` | Verify and split all 900 DIV2K HR originals before damage generation. |
| `ml/scripts/generate_quality_versions.py`, `build_quality_versions.py` | Eight synthetic quality versions and labels. |
| `ml/scripts/build_visa_manifest.py`, `train_defect_model.py` | Grouped VisA 60/20/20 split, mask-labelled balanced patches, and classifier fitting. |
| `ml/scripts/prepare_resnet18_weights.py` | Explicit official weight download and verification during setup. |
| `ml/scripts/evaluate_quality_model.py`, `evaluate_defect_model.py`, `evaluate_phone_photos.py` | Frozen final test reports. |
| `ml/data/`, `ml/artifacts/` | Ignored datasets, generated images, and model weights/artifacts. |
| `ml/manifests/`, `ml/reports/` | Compact split/config manifests and evaluation reports; private phone labels are ignored. |
| `spec/` | Product, architecture, API, data/model, and implementation plan. |

Training and runtime must share quality feature extraction and defect patch/encoder code. Never commit DIV2K, VisA, phone images, synthetic quality outputs, ResNet weights, or classifier artifacts. Keep compact manifests and measured reports where redistribution and privacy allow.
