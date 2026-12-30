# Image Quality Monitor — Architecture

## 1. Architectural decisions

| Decision | Choice | Why |
|---|---|---|
| Backend | Python + FastAPI | Python has mature image/ML libraries; FastAPI provides a small, typed REST API and automatic OpenAPI docs. |
| Frontend | React + Vite + TypeScript | Fast iteration, explicit API types, and a familiar component model. |
| Quality model | scikit-learn multi-output Random Forest on engineered features | The assessment accepts classical ML; this avoids training a large network while keeping a learned decision component that is easy to inspect. |
| Image processing | OpenCV + NumPy | Decode and consistently process images and calculate interpretable quality features. |
| Database | SQLite | No separate server is required for the assessment MVP; a repository layer can later support PostgreSQL. |
| Defect model | Separate narrow anomaly detector behind an interface | KADID does not contain product-defect labels; separate data/model prevents misleadingly mixing tasks. |
| Packaging | Docker Compose | Makes frontend/backend/model setup reproducible on another machine. |

## 2. System context

```mermaid
flowchart LR
  User --> Web[React web app]
  Web --> API[FastAPI service]
  API --> Quality[Quality inference]
  API --> Defect[Scoped defect inference]
  Quality --> Features[OpenCV feature extraction]
  Quality --> Model[Random Forest artifact]
  Defect --> DefectArtifact[Separate defect artifact]
  API --> DB[(SQLite)]
```

The defect component is required in the submitted application. During development, or when a particular image cannot be assessed within the detector's documented scope, the API returns `not_evaluated` rather than implying a negative result. An unavailable required detector must make service readiness fail.

## 3. Runtime request flow

1. Browser posts a multipart image to `POST /api/v1/analyses`.
2. API checks request size, extension/content type, and successful decode. Use decoded pixel data rather than trusting the filename or MIME type.
3. API normalizes color and dimensions for feature extraction; preserve original aspect ratio for global features. Do not silently crop away potentially relevant content.
4. Feature extractor computes the same named features and order used in training.
5. Quality model returns per-issue scores. Threshold and severity policy converts scores to detected issues.
6. Required scoped defect adapter runs independently for images within its documented scope.
7. Score builder combines supported quality issues and defect result under documented rules.
8. Repository stores result JSON plus searchable columns and timestamp.
9. API responds with the persisted result. Frontend renders it and refreshes history.

## 4. Quality ML design

### 4.1 Task formulation

Use a multi-label classification target with independent labels for `blur`, `noise`, `underexposure`, and `overexposure`. KADID provides one artificial distortion per distorted example, so initial labels are mostly one-hot; clean references have all four labels set to false. Treat KADID darkening and brightening as proxies for under/overexposure. If combined synthetic examples are added, generate them only within the training partition and record their origin. Severe degradation is represented by a high-severity finding or the documented low-score boundary, not by claiming an additional KADID label.

### 4.2 Features

Implement one deterministic feature extractor shared by training and inference. Candidate feature set:

| Feature group | Candidate features | Reason |
|---|---|---|
| Brightness/exposure | Mean and standard deviation of luminance; low/high clipped pixel fractions; luminance percentiles | Captures darkening, brightening, and dynamic range. |
| Sharpness | Variance of Laplacian; gradient magnitude mean/variance; edge density | Captures loss of high-frequency detail. |
| Noise | High-pass residual robust standard deviation; local variance summaries | Estimates grain while reducing dependence on global brightness. |
| Contrast/color | Luminance percentile range; contrast; saturation mean/std | Helps distinguish contrast and color shifts from exposure. |
| General image | Width, height, aspect ratio, grayscale proportion, entropy | Adds context and helps identify unusual inputs. |

#### Required assessment capability mapping

| Required capability | Implementation | Data/model boundary |
|---|---|---|
| Blur / insufficient sharpness | Laplacian and gradient features plus learned blur prediction; severity policy distinguishes low/medium/high impact. | KADID blur distortion families. |
| Underexposure | Luminance statistics and dark-pixel fraction plus learned underexposure-like prediction. | KADID darkening is a proxy, not camera exposure ground truth. |
| Overexposure | Luminance statistics and bright-pixel fraction plus learned overexposure-like prediction. | KADID brightening is a proxy, not camera exposure ground truth. |
| Image noise | High-pass residual and local-variance features plus learned noise prediction. | KADID noise families. |
| Image corruption | Validate type/size and attempt decode. Return a structured 4xx error for unreadable/corrupt files; do not return a fabricated quality result. | Backend validation, before features/model. |
| Severe degradation | Report high severity when validated issue severity or the documented overall score crosses its severe boundary. | Derived from quality model outputs and score policy; include in evaluation/failure discussion. |
| Potential visual defect | Run one separate, narrowly scoped defect/anomaly detector trained or fitted and evaluated on suitable held-out labelled data; report `not_evaluated` only when an image cannot be assessed within its documented scope. | Separate from KADID and the four-output quality model. |

Features must be tested for numerical stability on small, flat, grayscale, and very large images. Use explicit resize limits for cost control and consistent feature computations; record the policy in training metadata.

### 4.3 Model and thresholds

- Baseline: `RandomForestClassifier` wrapped with a multi-output strategy or one binary Random Forest per issue.
- Tune a small set of parameters using validation data; avoid an unnecessarily broad search in a 48-hour assessment.
- Select per-issue thresholds using validation precision/recall tradeoffs and state the selected operating point.
- Store feature names, class names, threshold values, library versions, split manifest, training timestamp, and model version alongside the serialized model.
- At inference, fail readiness if model feature schema/version does not match the application.

### 4.4 Required scoped defect detector

Keep defect inference behind `DefectDetector.predict(image)`. Choose one fixed MVTec AD category and a specific anomaly scope (for example, scratches on screws), subject to the dataset terms and actual labels. Train or fit a separate detector using only permitted training data, select its decision threshold without using the final test set, and evaluate it on held-out labelled normal and defective examples. Report per-class support, confusion counts, precision, recall, F1, and representative false positives and false negatives; add ROC-AUC or an anomaly metric when appropriate. Document the category, split, threshold, model version, and limits separately from the quality model. Do not train it from KADID. Return `detected`, `not_detected`, or `not_evaluated`, plus score and model metadata. A heatmap is optional and should only be shown if the chosen method yields meaningful localization.

### 4.5 Dataset protocol

- Primary source: KADID-10k images, distortion metadata/filenames, and quality ratings.
- Parse labels from the documented dataset metadata/filename mapping; verify the mapping with a sample manifest before training.
- Split by the 81 pristine source-image IDs, not by individual distorted files. Persist the split manifest so evaluation can be reproduced.
- Report per-issue precision, recall, F1, support, and confusion information where applicable. Include a small qualitative error table.
- Report KADID results separately from any additional synthetic combinations or external dataset.
- Do not put downloaded datasets or large trained artifacts in Git. Provide a script/instructions to obtain data and store artifacts in ignored local paths. Confirm dataset license/attribution requirements before redistribution.

## 5. Quality score policy

The API output score is computed from issue confidence and severity penalties, then clamped to `[0, 100]`. Store the individual issue outputs so the overall score is not an opaque result. Keep threshold/weight configuration versioned. A detected scoped defect may lower the score and change the label to `POTENTIALLY_DEFECTIVE`; document exactly how. The score must not be described as calibrated or standardized.

## 6. Persistence model

SQLite table `analyses`:

| Column | Type | Notes |
|---|---|---|
| `id` | TEXT primary key | UUID. |
| `created_at` | TEXT | UTC ISO-8601 timestamp. |
| `original_filename` | TEXT | Sanitized display name only. |
| `content_type` | TEXT | Detected/validated image type. |
| `width`, `height` | INTEGER | Decoded dimensions. |
| `quality_score` | REAL | 0–100. |
| `quality_label` | TEXT | Enumerated label. |
| `issues_json` | TEXT | Ordered issue entries. |
| `image_stats_json` | TEXT | Small set of explainable measurements. |
| `model_version` | TEXT | Quality model version. |
| `defect_status` | TEXT | `detected`, `not_detected`, `not_evaluated`. |
| `defect_score` | REAL nullable | Separate detector output if available. |

Avoid persisting raw image content in the MVP. Add pagination to history even if the initial UI shows only a small recent page.

## 7. Deployment topology

Docker Compose starts the API and frontend. The API mounts a persistent local volume for SQLite and read-only paths for both required model artifacts. The frontend calls the API using a configurable base URL. The API loads both model artifacts once at startup; `/health` reports readiness only when quality and scoped defect inference can run. Local deployment is sufficient; cloud deployment is optional.

## 8. Security and reliability basics

- Enforce maximum upload bytes and decoded pixel count.
- Validate decoded format, not just extension; catch decoder exceptions.
- Generate server-side IDs and sanitize filenames before storing/displaying.
- Do not execute or trust uploaded content as code or paths.
- Configure CORS only for the frontend origin used in deployment.
- Do not log image bytes or unnecessarily sensitive filenames.
- Return a structured error body and appropriate 4xx/5xx code.
