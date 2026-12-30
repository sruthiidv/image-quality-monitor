# Image Quality Monitor

Local React, FastAPI, and SQLite app for image quality and potential visual defects. Both required models train and validate on **DIV2K only**. MVTec AD and hand-labelled phone photos are final external tests. Real trained artifacts and measured evaluation reports are not included yet; the API reports unready until both models and the local ResNet-18 weights exist.

## Requirements and data

Use Python 3.11/3.12, Node 20+, npm, and optionally Docker Compose. CPU PyTorch/torchvision are required; CPU training and whole-image scanning can be lengthy.

Download the 800 public train HR and 100 public validation HR originals from [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) into ignored `ml/data/div2k/`. DIV2K is for academic research only. Download [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/) bottle, leather, and tile to `ml/data/mvtec_ad/{bottle,leather,tile}/test/...`; use only official `test` folders. MVTec AD is CC BY-NC-SA 4.0. Credit both dataset creators in submissions and respect their terms. Do not commit or redistribute DIV2K, MVTec, private phone photos, synthetic image outputs, or model weights.

## Setup

From the repository root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
.\.venv\Scripts\python.exe -m pip install -e './backend[dev]'
cd frontend
npm install
cd ..
```

On macOS/Linux, use `.venv/bin/python`. The backend dependency file pins the same PyTorch versions; install the CPU wheels first to avoid a GPU build.

## Training and final testing

Read [the model workflow](ml/README.md) and [data/model specification](spec/04-data-and-model.md). Manually screen **all 900 DIV2K originals** before the split. Remove originals already blurry, noisy, or badly exposed. The fixed-seed split targets about 700 train, 100 validation, 100 test, adjusted after exclusions. Every derived image and patch inherits its original's split.

```powershell
.\.venv\Scripts\python.exe ml/scripts/inspect_div2k.py
.\.venv\Scripts\python.exe ml/scripts/make_audit_gallery.py
# Complete all decisions in ml/manifests/quality_audit.csv.
.\.venv\Scripts\python.exe ml/scripts/build_manifest.py
.\.venv\Scripts\python.exe ml/scripts/review_strengths.py
# Review mild damage and set validated cutoffs in ml/configs/quality-model.json.
.\.venv\Scripts\python.exe ml/scripts/build_quality_versions.py
.\.venv\Scripts\python.exe ml/scripts/prepare_resnet18_weights.py
.\.venv\Scripts\python.exe ml/scripts/train_quality_model.py
.\.venv\Scripts\python.exe ml/scripts/train_defect_model.py
# Freeze models and thresholds before these final tests.
.\.venv\Scripts\python.exe ml/scripts/evaluate_quality_model.py
.\.venv\Scripts\python.exe ml/scripts/evaluate_defect_div2k.py
.\.venv\Scripts\python.exe ml/scripts/evaluate_defect_model.py
.\.venv\Scripts\python.exe ml/scripts/evaluate_phone_photos.py --labels ml/manifests/phone_labels.csv
```

The quality model is a five-output Random Forest for blur, noise, underexposure, overexposure, and severe degradation. Severe degradation includes heavy JPEG compression plus missing or scrambled rectangular blocks. The defect classifier uses frozen pretrained ResNet-18 patch features and a small classifier trained on five synthetic masked defect families, with clean and quality-damaged negatives. It scans the full image on CPU and returns `detected` or `not_detected`, a score, and a patch heatmap.

The weights are official torchvision [`ResNet18_Weights.IMAGENET1K_V1`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), acquired explicitly during setup from [PyTorch's weights file](https://download.pytorch.org/models/resnet18-f37072fd.pth), verified, and kept beside the classifier artifact. Inference loads `weights=None` then the local file, so it never downloads weights. MVTec and phone images never train models or choose thresholds. The 30-50 phone photos need frozen manual quality and visible-defect labels; their results are reported separately. Until reports exist, do not claim measured accuracy.

## Run locally

After both artifacts and weights have been trained:

```powershell
$env:DATABASE_PATH = 'data/analyses.sqlite3'
$env:QUALITY_ARTIFACT_PATH = 'ml/artifacts/quality.joblib'
$env:DEFECT_ARTIFACT_PATH = 'ml/artifacts/defect.joblib'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Run `npm run dev` inside `frontend/` and open `http://localhost:5173`. Alternatively, use `docker compose up --build`; Compose mounts artifacts read-only and keeps SQLite in a named volume.

## API

- `POST /api/v1/analyses`: multipart `file`; returns the saved result.
- `GET /api/v1/analyses?limit=20&offset=0`: recent history.
- `GET /api/v1/analyses/{id}`: saved detail.
- `GET /api/v1/health`: returns `503` until both models, weights, and database are ready.
- `http://localhost:8000/docs`: interactive API docs.

```bash
curl -F "file=@sample.png" http://localhost:8000/api/v1/analyses
```

Uploaded image bytes are not saved by default. See the [full API contract](spec/03-api-contract.md).

## Limits

Both models learn from synthetic changes on DIV2K. MVTec bottle/leather/tile and phone results measure transfer; they do not establish accuracy on arbitrary images. The heatmap indicates high-scoring patches, not exact defect boundaries. Model scores are not calibrated probabilities. The 0-100 score is an application summary, not a standard scientific IQA score.
