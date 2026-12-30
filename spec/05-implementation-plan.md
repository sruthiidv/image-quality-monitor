# Image Quality Monitor — End-to-End Implementation Plan

This plan turns the assessment brief and [product specification](00-product-spec.md) into a working local submission. The deliverable is a browser app, API, SQLite history, a trained and evaluated image-quality model, and a separately trained or fitted and evaluated visual-defect detector. This document is a plan; its steps and results have not yet been carried out.

## Assessment constraints and submission target

- Complete the work as a reproducible full-stack application that runs outside the development machine. Local Docker Compose deployment meets the assessment; public hosting is optional.
- Use a learned model for decisions. Do not use external AI or vision APIs or require API keys.
- Detect blur, noise, underexposure-like darkening, overexposure-like brightening, severe degradation, and potential visual defects on every valid uploaded image. Reject corrupt or unreadable files with an error.
- Save completed analyses, provide history, show the uploaded image and result in the UI, and explain predictions with image measurements and model details.
- Include source code, setup and database instructions, API examples, training method, separate evaluation results, failure cases, sample images, and deployment instructions.

The [architecture](01-architecture.md), [API contract](03-api-contract.md), and [data/model specification](04-data-and-model.md) define the proposed contracts. If a later implementation choice changes one, update the affected specification and this plan together.

## Defect behavior and evidence boundary

Accept any valid supported image. Run both the quality model and one shared visual-anomaly detector on every successful upload. The UI has no defect category selection. Every successful response reports `detected` or `not_detected` for the defect component; if either required model cannot run, return a structured error and do not save a fabricated completed analysis.

Train or fit the detector across multiple object and texture categories in MVTec AD, provisionally all available categories after a data and compute audit. A shared model avoids asking the user to identify an object. MVTec's industrial images still cannot establish accuracy on arbitrary photos, so include a separate small, labelled external-domain evaluation if a suitable licensed dataset is available, and explicitly report what remains untested. The model, preprocessing, categories, and decision threshold must be frozen before the final test evaluation. An unavailable artifact makes readiness fail.

## Setup and repository foundations

1. **Confirm the development environment.** Record supported Python and Node versions, Docker/Compose availability, disk space, and whether the training environment has enough memory for the selected datasets. The current repository contains the `spec/` documents and no app code, so this is a greenfield implementation.
2. **Create the project layout.** Add `backend/`, `frontend/`, `ml/`, `sample-images/`, root `README.md`, `SPEC.md`, `.env.example`, `.gitignore`, and `docker-compose.yml` following [the repository structure](02-repo-structure.md). Point documentation links at the existing `spec/` directory unless the documentation is deliberately moved.
3. **Pin dependencies.** Use a Python project file and lock or constrained requirements for FastAPI, image processing, scikit-learn, database support, testing, and multipart uploads. Use a lockfile for the Vite/React/TypeScript frontend. Record versions in model metadata.
4. **Define configuration.** Set API host/port, frontend API URL, CORS origin, SQLite path, quality and defect artifact paths, maximum upload bytes (target default 10 MiB), maximum decoded pixels, and feature resize limit through environment variables. Supply safe local defaults in `.env.example`.
5. **Protect generated data.** Ignore downloaded datasets, extracted images, upload bytes, database files, caches, and large model artifacts. Commit small configuration, split manifests, reports, and permitted demo assets. Check licenses before committing any dataset image or model-derived asset.

**Verify:** a fresh checkout can install dependencies from documented commands; config loads; ignored data stays out of Git; the repository tree matches the chosen paths.

## Data acquisition and audit

### KADID-10k quality data

1. Link the official [KADID-10k dataset page](https://database.mmsp-kn.de/kadid-10k-database.html) in the README. Have the developer download it from the official source into ignored `ml/data/kadid10k/`; do not commit or silently redistribute it. Record attribution and any source terms.
2. Inspect the extracted images, metadata CSV, pristine references, ratings, filename patterns, and distortion names/IDs. Confirm that the release contains the expected 81 source images and 10,125 distorted images before assuming the mapping in [the data specification](04-data-and-model.md).
3. Build `ml/manifests/dataset_manifest.csv` with path, source ID, distortion ID/name, level, four issue labels, rating, and origin. Review a sampled manifest of each mapped family and clean reference. Decide explicitly how to handle distortion families outside the four target issues; do not silently label them clean.
4. Create a fixed, seeded split by pristine source ID, roughly 70/15/15 for train/validation/test. Save source IDs, file counts, seed, and split-manifest hash. Every derived image from a source stays in its one split.

### Defect data

1. Link the official [MVTec AD dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and document its **CC BY-NC-SA 4.0** terms. Download the dataset through the official access path into ignored `ml/data/mvtec_ad/`. Verify the available categories, folder labels, and usable image counts.
2. Audit normal training images and normal/defective test images in every selected category. Record dimensions, duplicate or related images, category and defect-family counts, and labels. Keep category and defect-family metadata for stratified reporting even though the UI has no category selector.
3. Reserve seeded normal training examples for threshold selection. Keep official test images untouched until the detector and threshold are fixed. Record the split and preprocessing in a defect manifest. Investigate a suitable, independently labelled non-MVTec set for an external-domain check; keep its result separate from the MVTec test metric.

**Verify:** audit scripts fail clearly on missing folders, changed metadata, unexpected classes, or split overlap; sample manifest rows can be traced to real images; no test image influences training or threshold selection.

## Shared image handling and feature extraction

1. Implement streaming upload-byte limits, decoded-pixel limits, supported JPEG/PNG/WebP verification, and safe decoder exception handling. Use the decoded image as the format authority. Sanitize filenames for display and never use them as paths.
2. Decode consistently to RGB and grayscale. Preserve the full frame and aspect ratio. Define a deterministic maximum analysis dimension for cost control, and record the resize and color policy in model metadata.
3. Implement one versioned feature extractor imported by both the training scripts and backend. Start with luminance mean/std/percentiles and clipped fractions, Laplacian variance, gradient summaries, robust high-pass residual noise estimate, local variance, contrast, saturation, entropy, edge density, and dimensions/aspect ratio.
4. Make features finite on tiny, flat, grayscale, and large inputs. If a valid image cannot be processed safely, return a structured processing error instead of NaN or a fabricated score.

**Verify:** training and runtime produce the same ordered feature vector for the same sample; edge-case images produce finite output or a documented structured error; oversized/corrupt uploads fail before inference and persistence.

## Quality model training and evaluation

1. Train a simple baseline first, then a bounded Random Forest search for four independent binary outputs. Fit only on training sources. Inspect class support and use class weighting or training-only resampling if justified.
2. Select one threshold per issue on the validation split using an explicit precision/recall objective. Define validation-informed low/medium/high severity cutoffs. Freeze thresholds before test evaluation. Keep model scores described as uncalibrated unless calibration is measured.
3. Define and version the 0–100 score formula, weights, acceptable boundary, and severe-degradation boundary. State how an evaluated defect affects the final label and, if applicable, score. Preserve issue scores and explanatory statistics in the result.
4. Evaluate once on the held-out source-aware test split. Save per-issue support, precision, recall, F1, TP/FP/FN/TN, thresholds, and representative false positives and false negatives. Report source counts as well as image counts. If combined synthetic distortions are added, derive them only from training sources and report their evaluation separately.
5. Save model and metadata together: model/feature-schema versions, feature order and units, preprocessing, labels, thresholds, score policy, config, seed, split hash, package versions, training time, attribution, and limitations. Reject an incompatible artifact at backend startup.

**Verify:** training is reproducible from the documented seed and manifests; no held-out source enters fitting or tuning; the API loads the exact evaluated artifact; the report does not claim general camera-image accuracy from KADID alone.

## Required defect model and evaluation

1. Build separate defect preprocessing and inference for a single shared model across the audited MVTec categories. Compare a compact feature-based one-class baseline with a feasible pretrained local feature extractor plus an anomaly scorer, subject to measured runtime and memory. The deployed choice must be fitted on permitted normal training images and run without an external inference service. Do not treat KADID labels as defect labels.
2. Choose one global anomaly threshold using only reserved normal validation images and a stated false-positive target. Save the detector, preprocessing, categories, threshold, dataset split/hash, pretrained-weight provenance if used, and package versions.
3. Evaluate the frozen detector on official held-out normal and defective images. Save pooled and per-category support, TP/FP/FN/TN, precision, recall, F1, a suitable ranking metric, and examples of both error types. Report results by defect family where counts allow. If an independent labelled external-domain set is available, evaluate it separately; never turn a small sanity check into a claim of general accuracy.
4. Integrate `DefectDetector.predict(image)` with the API and UI for every valid upload. Return `detected` or `not_detected` on a successful analysis. A model failure returns a structured error without persisting a completed result. Ensure the required artifact loads and runs in Docker; readiness fails if it does not.
5. Add a localization heatmap only if the selected method yields a meaningful, evaluated map. It is bonus work, not a substitute for image-level defect metrics.

**Verify:** repeatable pooled and per-category defect report; no held-out defect image entered fitting or threshold selection; normal and defective images plus an ordinary non-MVTec image exercise the full API/UI flow; every successful result contains a defect decision; a missing detector artifact makes health return 503.

## Backend and persistence

1. Create FastAPI app startup/lifespan that initializes the SQLite schema, loads both artifacts once, checks feature compatibility, and reports readiness. Keep a repository layer separate from routes and image processing.
2. Implement `POST /api/v1/analyses` as multipart upload. Validate, decode, extract quality features, run both required inference paths for every valid image, build issues/score/label, persist only completed results, and return `201` with the stored ID and UTC timestamp.
3. Implement paginated newest-first `GET /api/v1/analyses`, `GET /api/v1/analyses/{id}`, and readiness-aware `GET /api/v1/health`. Use the exact enums and error envelope in [the API contract](03-api-contract.md). Keep OpenAPI docs enabled for local development.
4. Persist sanitized filename, validated content type, dimensions, score, label, ordered issues, statistics, quality-model version, and defect result/metadata needed to reconstruct a history detail. Do not retain uploaded bytes by default. Make database files persistent in Compose.
5. Handle empty/unsupported/undecodable and oversized files with structured 4xx errors; model and database readiness failures with 503; unexpected processing errors with a safe 500. Avoid stack traces and image bytes in responses or logs.

**Verify:** API contract examples pass with sample uploads; detail equals the saved POST result; history order and pagination work; invalid uploads leave database count unchanged; model/schema failure prevents a false healthy status.

## Frontend

1. Build a responsive single-page React interface with image picker, immediate local preview, analyze action, upload progress/loading state, and clear errors. Accept all supported images without asking the user to choose an object category.
2. Show the score, label, each detected issue and severity/model score, selected image statistics, and separate defect finding. Explain the detector's training domain and the limits of its result on images unlike the evaluation data.
3. Load paginated recent history after a successful POST and on initial page load. Open a saved detail result. Since images are not stored by default, history shows saved analysis data and filename, while the current upload preview remains in browser memory only.
4. Keep frontend TypeScript types aligned with the API schemas and configure the API URL for local and Compose deployment.

**Verify:** browser walkthrough covers a valid quality issue, normal and defective industrial samples, an ordinary non-MVTec photo, invalid file, empty history, saved detail, narrow viewport, and backend-unavailable state.

## Packaging, documentation, and final submission

1. Write backend and frontend Dockerfiles and Compose configuration. Mount persistent SQLite storage and read-only evaluated artifacts. Configure service URL and CORS correctly; use a health check that reflects both models and database readiness.
2. Write a README with prerequisites, exact install and run commands, dataset acquisition, training/evaluation commands, artifact placement, database setup, API examples, deployment, and troubleshooting. Add separate quality and defect model cards or concise report sections with metrics, limits, attribution, and failure cases.
3. Include small, redistributable sample images covering sharp/blurred, bright/dark, noisy, corrupt input, industrial normal/defective cases, and an ordinary photo when licenses permit. If dataset images cannot be redistributed, provide a script or exact instructions for generating/locating permitted local samples instead.
4. Perform a fresh-checkout rehearsal: obtain datasets, regenerate manifests, train/evaluate both models, start Compose, analyze samples in the browser, retrieve saved history, restart services, and verify persistence and health. Record measured runtime and any remaining limitations.

**Submission gate:** both required models are present and separately evaluated; the full browser/API/database flow works in a clean local Compose run; sample cases demonstrate the required capabilities; all setup and evidence are documented. Public deployment, batch analysis, CI/CD, calibration, and heatmaps are optional additions after this gate.

## Suggested 48-hour work order

| Window | Focus | Exit evidence |
|---|---|---|
| Hours 0–4 | Environment, data access, category audit, repository skeleton | Both datasets accessible; category and label mapping recorded. |
| Hours 4–14 | Shared validation/features, manifests, splits, first quality and defect baselines | Reproducible feature vectors and baseline reports; leakage checks pass. |
| Hours 14–24 | Thresholds, final held-out evaluations, artifact metadata | Separate quality and defect reports with frozen thresholds and failure cases. |
| Hours 24–34 | Backend, SQLite, API contracts, readiness | Sample requests persist and retrieve results; invalid uploads do not persist. |
| Hours 34–42 | Frontend and Compose integration | Complete browser flow runs through deployed containers. |
| Hours 42–48 | Fresh-run rehearsal, documentation, samples, fixes | Submission gate satisfied and remaining limits stated. |

These are planning targets, not measured estimates. Dataset access and the defect detector are the earliest risks, so audit them before spending time on UI polish.

## Interpretation of results outside the evaluation data

The app will run defect detection on every valid image and show the resulting `detected` or `not_detected` status with a visible note that its measured accuracy comes from the evaluated datasets. Do not add an automatic out-of-domain or uncertainty flag without a separately validated domain check. The report should include ordinary-photo examples and a separate labelled external-domain metric if suitable data can be obtained, while avoiding a claim of universal defect accuracy.
