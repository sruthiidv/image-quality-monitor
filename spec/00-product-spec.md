# Image Quality Monitor — product specification

## Goal

Accept any valid JPEG, PNG, or WebP image and return a saved quality assessment and potential visual-defect result. The application runs locally in a browser with a FastAPI backend, React frontend, SQLite history, and CPU inference. It does not call a hosted vision service.

## Required behavior

| ID | Requirement | Acceptance |
|---|---|---|
| FR-01 | Upload one image | Validate type, decoder, byte size, and pixel limits; show a preview. |
| FR-02 | Quality assessment | Five trained Random Forest outputs: blur, noise, underexposure, overexposure, severe degradation. Return detected issues, severity, model score, 0-100 product score, and label. |
| FR-03 | Defect assessment | Run the frozen-ResNet-18-feature patch classifier on **every** valid upload. Return `detected` or `not_detected`, confidence score, and heatmap. Scan the whole image. |
| FR-04 | History | Persist completed analyses and retrieve paginated recent results and detail by ID. |
| FR-05 | Failure handling | Return structured errors for invalid uploads or missing/failed models; do not save a fabricated result. Readiness fails if either required model is unavailable. |
| FR-06 | Reproducibility | Document dataset boundaries, splits, recipes, pretrained weights, model training, thresholds, test metrics, credits, and limitations. |

## Score and labels

The quality Random Forest produces five independent image-level scores. Apply validation-selected thresholds to form issues. The product score starts at 100, subtracts configured weighted quality penalties, and is clamped to `[0,100]`. A detected visual defect subtracts another 20 points and sets `POTENTIALLY_DEFECTIVE`. Otherwise quality issues or a score below the acceptable boundary set `DEGRADED`; the remaining case is `ACCEPTABLE`. Scores are application summaries, not standardized IQA or calibrated probabilities.

## Data and evaluation

Both models train and validate **only on DIV2K**. Use all 900 public HR originals without screening or exclusions and split by original with a fixed seed before generating synthetic quality damage and visible, masked defects: exactly 700/100/100 train/validation/test. Quality uses eight generated versions per original; severe degradation includes heavy compression and missing/scrambled rectangular blocks. Defect training uses five synthetic families and clean or quality-damaged negative patches. Pre-existing quality problems in some originals may make clean labels noisy; disclose this limitation.

MVTec AD bottle, leather, and tile **test** images and 30-50 hand-labelled phone photos are final external tests only; they never set model weights or thresholds. Report quality precision/recall/F1/confusion counts per issue; defect ROC-AUC, precision/recall/F1/confusion counts overall and by MVTec category; separate phone results and failure cases. State that quality and defect supervision are synthetic. Do not commit dataset images, phone photos, or model artifacts. See [data/model details](04-data-and-model.md).

## Submission

Provide working local app/API, SQLite history, model training and final evaluation reports, sample demonstration instructions, tests, README setup/deployment instructions, dataset and ResNet weight provenance, credits, and honest limitations. The API accepts any valid supported image without a category selector.
