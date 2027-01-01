# Image Quality Monitor

Image Quality Monitor is a local web app that checks uploaded photos for image-quality problems and potential defects in the objects pictured. Upload a JPEG, PNG, or WebP to see an overall score, an assessment of acceptable, degraded, or potentially defective, and a breakdown of detected issues. The result also shows severity, model scores, measurements such as brightness and sharpness, and a patch-level defect heatmap. Recent analyses are available in the app's history.

## How it works

- **Image quality.** Five scikit-learn Random Forest classifiers look for blur, noise, underexposure, overexposure, and severe degradation such as heavy compression or damaged pixel blocks. They use measurements from native-resolution patches across the photo and were trained on full DIV2K photos with varied synthetic damage.
- **Visual defects.** A frozen ResNet-18 extracts patch features, and a logistic regression classifier trained on masked VisA examples scores each patch. The highest patch score drives the potential-defect flag. The heatmap shows where the model responded and gives an approximate location.
- **Overall score.** The app starts at 100 and subtracts each detected quality issue's score multiplied by its weight. A potential defect subtracts another 20 points. The app rounds the result to one decimal place and floors it at zero.
- **Application stack.** React, TypeScript, and Vite power the interface. FastAPI validates uploads and serves the analysis API, Pillow and NumPy handle image processing, and SQLite saves analysis history. Both models run locally on CPU. Docker Compose runs the frontend and API together.

Model binaries are supplied separately. See [Evaluation results](#evaluation-results) for measured results.

## Reviewer setup with Docker Compose

[docker-compose.yml](docker-compose.yml) builds the API from the [backend Dockerfile](backend/Dockerfile) and serves the React build through Nginx using the [frontend Dockerfile](frontend/Dockerfile). It mounts the model files read-only and keeps SQLite history in a named volume.

1. Start Docker Desktop or a Docker Engine installation with the Compose plugin. Run the commands from the repository root.
2. Place the trained artifacts supplied separately in `ml/artifacts/`. Compose mounts this directory at `/models` and expects these files:

   | File | Used for |
   | --- | --- |
   | `quality_expanded_full_photo.joblib` | Five quality checks |
   | `defect.joblib` | VisA defect classification |
   | `resnet18-f37072fd.pth` | Frozen ResNet-18 weights, stored beside `defect.joblib` |

   If you need the ResNet-18 weights, run `python ml/scripts/prepare_resnet18_weights.py` to download and verify the official file. This script uses the Python standard library. Once the files are in place, inference loads the models locally.

3. Start the app:

   ```powershell
   docker compose up --build
   ```

4. In a second terminal, check API readiness:

   ```powershell
   curl.exe --fail http://localhost:8000/api/v1/health
   ```

   Use `curl` on macOS or Linux. The response should show `"status":"ok"`, model version `quality-rf-expanded-full-photo-1`, and `defect_model_ready` and `database_ready` set to `true`. If the response is 503, check that all three artifact files exist and run `docker compose logs api`.

5. Open [the app](http://localhost:5173), upload an image, and refresh to check Recent analyses. The API creates its SQLite schema automatically in `/data/analyses.sqlite3`. The Compose volume `analysis-data` keeps history across restarts and ordinary `docker compose down`. To retain history, omit `--volumes` when stopping the app. [API contract](spec/03-api-contract.md)

## API quick reference

The local API base URL is `http://localhost:8000/api/v1`. Use [Swagger UI](http://localhost:8000/docs) to try requests in a browser. See the [API contract](spec/03-api-contract.md) for complete response examples and error codes.

| Method and endpoint | What it does |
| --- | --- |
| `POST /api/v1/analyses` | Uploads one image, runs both models, and saves the result. Returns `201 Created` with the analysis ID and full result. |
| `GET /api/v1/analyses?limit=20&offset=0` | Lists saved analyses, newest first. The maximum page size is 100. |
| `GET /api/v1/analyses/{analysis_id}` | Retrieves one saved analysis by ID. Returns `404` if it does not exist. |
| `GET /api/v1/health` | Reports whether both models and the database are ready. Returns `503` if startup is incomplete or a component is unavailable. |

Upload requests use `multipart/form-data` with a field named `file`. The default limit is **10 MiB** for JPEG, PNG, or WebP files. Replace `.\sample.jpg` with the path to your image:

```powershell
$base = 'http://localhost:8000/api/v1'
$analysis = curl.exe --fail-with-body -F 'file=@.\sample.jpg' "$base/analyses" | ConvertFrom-Json
$analysis
curl.exe --fail-with-body "$base/analyses?limit=20&offset=0"
curl.exe --fail-with-body "$base/analyses/$($analysis.id)"
```

The analysis JSON includes the overall score and label, detected quality issues with severity and model scores, image statistics, the potential defect result and heatmap, and both model versions. Invalid uploads return a structured error, such as `400 image_decode_failed` for unreadable images or `413 file_too_large` for files over the configured limit.

## Data and credits

The quality Random Forest uses the 800 public training and 100 public validation HR photos from [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/), split by original photo into 700 train, 100 validation, and 100 test before synthetic quality damage. DIV2K is for academic research only. It predicts blur, noise, underexposure, overexposure, and severe degradation.

The defect classifier uses the original [VisA release and annotations](https://github.com/amazon-science/spot-diff) by Zou, Jeong, Pemula, Zhang, and Dabeer, licensed **CC BY 4.0**. Place all 12 category folders under ignored `ml/data/visa/`, retaining `Data/Images/{Normal,Anomaly}` and `Data/Masks/Anomaly`. A project-specific fixed-seed 60/20/20 split groups near-identical views and separates normal and defective images per category. VisA's published one-class split is not used for this supervised classifier. Do not commit or redistribute either dataset, private phone photos, or model weights.

Defect detection learned from VisA's **12 object types** and may be unreliable on other images. The app accepts any valid supported image; its defect score is not a calibrated probability, and the heatmap shows patch evidence rather than exact boundaries.

## Evaluation results

Both models used validation data to choose their detection thresholds. The following results use held-out test data and the saved thresholds.

### Image quality

The expanded full-photo model was tested on **800 examples from 100 held-out DIV2K photos**. Each photo supplied an unchanged reference and seven synthetic variants. Each issue was evaluated as a separate binary prediction, so an image could count toward more than one issue. [Full quality test report](ml/reports/quality_expanded_full_photo_test.json)

| Issue | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Blur | 83.0% | 83.0% | 83.0% |
| Noise | 96.8% | 92.0% | 94.4% |
| Underexposure | 93.6% | 78.0% | 85.1% |
| Overexposure | 86.5% | 85.3% | 85.9% |
| Severe degradation | 90.2% | 64.5% | 75.2% |

Noise scored highest. The model caught 39 of 40 Gaussian blur examples, 7 of 14 mild motion-blur examples, and 5 of 14 mild camera-shake examples. Uneven shadows accounted for 28 of 33 underexposure misses. Scrambled blocks accounted for 48 of 71 severe-degradation misses. These measurements describe performance on synthetic damage and leave real-photo performance open.

### Potential visual defects

The VisA model was tested on **2,163 held-out images** across 12 categories. It scored **0.778 ROC-AUC**, **39.2% precision**, **30.4% recall**, and **34.3% F1**. It flagged 73 of 240 defective images, missed 167, and raised 113 false alarms on 1,923 normal images. The saved threshold missed most defects in this test. Use the heatmap as approximate patch evidence, and interpret results cautiously on objects outside VisA's categories. [VisA test report with per-category results and failure examples](ml/reports/defect_test.json)

## Python and Node setup for development or retraining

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
.\.venv\Scripts\python.exe ml/scripts/prepare_resnet18_weights.py
.\.venv\Scripts\python.exe ml/scripts/run_expanded_quality.py manifest
.\.venv\Scripts\python.exe -u ml/scripts/run_expanded_quality.py train --workers 4
.\.venv\Scripts\python.exe ml/scripts/build_visa_manifest.py
# Review the ignored VisA split summary and repeated-view groups before fitting.
.\.venv\Scripts\python.exe ml/scripts/train_defect_model.py
# Freeze both models and thresholds before these test runs.
.\.venv\Scripts\python.exe -u ml/scripts/run_expanded_quality.py test --workers 4
.\.venv\Scripts\python.exe ml/scripts/evaluate_defect_model.py
```

Known multiple views can be supplied to `build_visa_manifest.py --groups path/to/groups.csv` with `image,item_id` columns and image paths relative to `ml/data/visa/`. Keep the resulting split manifest fixed for training and testing. Defective 224-pixel training patches are labelled from nonzero VisA mask pixels; good and defective patches are balanced. Frozen ResNet-18 features feed a small logistic regression classifier. The image-level threshold is chosen on VisA validation only. The held-out VisA test reports overall and per-category ROC-AUC, precision, recall, F1, confusion matrix, false alarms, and failure examples. Report only metrics from actual runs.

The final quality model uses eight native-resolution versions of each entire DIV2K photo and samples patches across the full image. The original quality model remains available as a baseline. A separate phone-photo evaluation can use frozen manual labels and the final artifacts. [Full-photo training plan](spec/06-expanded-quality-training-plan.md) · [Model workflow](ml/README.md)

## Run locally

After both artifacts exist:

```powershell
$env:DATABASE_PATH = 'data/analyses.sqlite3'
$env:QUALITY_ARTIFACT_PATH = 'ml/artifacts/quality_expanded_full_photo.joblib'
$env:DEFECT_ARTIFACT_PATH = 'ml/artifacts/defect.joblib'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Run `npm run dev` in `frontend/` and open `http://localhost:5173`, or use `docker compose up --build`. `POST /api/v1/analyses` accepts a multipart `file`; history and detail endpoints are described in the [API contract](spec/03-api-contract.md). Upload bytes are not saved by default.

The 0–100 product score summarizes the issues detected by the app. Existing quality problems in DIV2K originals can make the clean labels noisy. The quality metrics apply to held-out photos with synthetic damage.
