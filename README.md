# Image Quality Monitor

Local React, FastAPI, and SQLite application for image quality and potential visual defects. Every successful upload runs both CPU models. Actual trained artifacts and measured test reports are not included; the API reports unready until both models and the local ResNet-18 weights exist.

## Data and credits

The quality Random Forest uses the 800 public training and 100 public validation HR photos from [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/), split by original photo into 700 train, 100 validation, and 100 test before synthetic quality damage. DIV2K is for academic research only. It predicts blur, noise, underexposure, overexposure, and severe degradation.

The defect classifier uses the original [VisA release and annotations](https://github.com/amazon-science/spot-diff) by Zou, Jeong, Pemula, Zhang, and Dabeer, licensed **CC BY 4.0**. Place all 12 category folders under ignored `ml/data/visa/`, retaining `Data/Images/{Normal,Anomaly}` and `Data/Masks/Anomaly`. A project-specific fixed-seed 60/20/20 split groups near-identical views and separates normal and defective images per category. VisA's published one-class split is not used for this supervised classifier. Do not commit or redistribute either dataset, private phone photos, or model weights.

Defect detection learned from VisA's **12 object types** and may be unreliable on other images. The app accepts any valid supported image; its defect score is not a calibrated probability, and the heatmap shows patch evidence rather than exact boundaries.

## Setup

Use Python 3.11/3.12, Node 20+, and npm. From the repository root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
.\.venv\Scripts\python.exe -m pip install -e './backend[dev]'
cd frontend
npm install
cd ..
```

On macOS/Linux, use `.venv/bin/python`. The ResNet-18 weights come from official torchvision `ResNet18_Weights.IMAGENET1K_V1`; `prepare_resnet18_weights.py` explicitly downloads and verifies them during setup. Inference loads only the local file and never downloads weights.

## Train and evaluate

```powershell
.\.venv\Scripts\python.exe ml/scripts/build_manifest.py
.\.venv\Scripts\python.exe ml/scripts/review_strengths.py
# Inspect mild quality changes and set the cutoff in ml/configs/quality-model.json.
.\.venv\Scripts\python.exe ml/scripts/build_quality_versions.py
.\.venv\Scripts\python.exe ml/scripts/prepare_resnet18_weights.py
.\.venv\Scripts\python.exe ml/scripts/train_quality_model.py
.\.venv\Scripts\python.exe ml/scripts/build_visa_manifest.py
# Review the ignored VisA split summary and repeated-view groups before fitting.
.\.venv\Scripts\python.exe ml/scripts/train_defect_model.py
# Freeze both models and thresholds before these test runs.
.\.venv\Scripts\python.exe ml/scripts/evaluate_quality_model.py
.\.venv\Scripts\python.exe ml/scripts/evaluate_defect_model.py
.\.venv\Scripts\python.exe ml/scripts/evaluate_phone_photos.py --labels ml/manifests/phone_labels.csv
```

Known multiple views can be supplied to `build_visa_manifest.py --groups path/to/groups.csv` with `image,item_id` columns and image paths relative to `ml/data/visa/`. Keep the resulting split manifest fixed for training and testing. Defective 224-pixel training patches are labelled from nonzero VisA mask pixels; good and defective patches are balanced. Frozen ResNet-18 features feed a small logistic regression classifier. The image-level threshold is chosen on VisA validation only. The held-out VisA test reports overall and per-category ROC-AUC, precision, recall, F1, confusion matrix, false alarms, and failure examples. Report only metrics from actual runs.

The quality model uses eight versions per DIV2K original, including severe JPEG compression with missing or scrambled blocks. Quality training damage is synthetic. The 30–50 separately hand-labelled phone photos are an additional external evaluation, never a training or threshold source. See [model workflow](ml/README.md) and [data/model specification](spec/04-data-and-model.md).

## Run locally

After both artifacts exist:

```powershell
$env:DATABASE_PATH = 'data/analyses.sqlite3'
$env:QUALITY_ARTIFACT_PATH = 'ml/artifacts/quality.joblib'
$env:DEFECT_ARTIFACT_PATH = 'ml/artifacts/defect.joblib'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Run `npm run dev` in `frontend/` and open `http://localhost:5173`, or use `docker compose up --build`. `POST /api/v1/analyses` accepts a multipart `file`; history and detail endpoints are described in the [API contract](spec/03-api-contract.md). Upload bytes are not saved by default.

The 0–100 product score is an application summary, not a standardized image-quality score. Existing quality problems in DIV2K originals can cause noisy clean labels. Do not claim measured accuracy until training and test reports exist.
