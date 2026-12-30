# Image Quality Monitor — Product Specification

**Repository:** `image-quality-monitor`  
**Document status:** Draft for implementation  
**Assessment context:** IIIT Hyderabad Smart City Lab software internship assessment  
**Implementation target:** A reproducible local full-stack application, with optional public deployment

## 1. Product summary

Image Quality Monitor accepts one image at a time, estimates its visual quality, identifies supported quality problems, and saves the result for later viewing. The application uses a trained classical machine-learning model based on image-quality features. It does not call a hosted vision or AI service.

## 2. Goals

- Detect blur, noise, darkening/underexposure-like degradation, and brightening/overexposure-like degradation.
- Reject invalid or unreadable uploads safely.
- Return an overall score, quality label, and issue list in a stable JSON format.
- Persist analyses and let a user review recent results.
- Use KADID-10k as the primary labelled source for the quality model, with source-aware evaluation.
- Train, evaluate, and deploy a separate visual-defect detector using suitable labelled data; run it on every valid uploaded image and state the limits of its evaluation domain.
- Provide reproducible setup, training, API, and deployment instructions.

## 3. Non-goals

- General-purpose identification of every possible visual defect.
- Medical, forensic, or safety-critical image judgements.
- Calling hosted AI, vision, or image-quality APIs.
- User accounts, authentication, or multi-tenant access control in the assessment MVP.
- Batch processing, cloud hosting, CI/CD, or model monitoring in the initial implementation.

## 4. Users and main workflow

The primary user is an assessment reviewer or applicant demonstrating the project.

1. User selects an image in the web interface.
2. Frontend previews the image and sends it to the backend.
3. Backend validates and decodes it, computes features, and runs the local model.
4. Backend returns a score, label, issue predictions, and a small set of image statistics.
5. Backend stores the result; frontend displays it and refreshes analysis history.
6. User can open a history item and inspect its saved result.

## 5. Functional requirements

| ID | Requirement | Priority | Acceptance condition |
|---|---|---:|---|
| FR-01 | Upload one image for analysis | Must | A supported image is accepted and receives a result. |
| FR-02 | Validate file type, size, and decodability | Must | Unsupported, oversized, empty, or unreadable uploads return a clear client error and do not crash the service. |
| FR-03 | Predict blur, noise, underexposure-like darkening, and overexposure-like brightening | Must | Response contains an independent prediction/confidence for each detected issue. |
| FR-04 | Produce overall score and quality label | Must | Every successful analysis returns a 0–100 score and one documented label. |
| FR-05 | Save analysis result | Must | Successful result is stored in SQLite and has a stable ID and timestamp. |
| FR-06 | Retrieve analysis history and individual result | Must | History endpoint returns saved records; detail endpoint returns one record. |
| FR-07 | Show upload, analysis, result, history, loading, and error states | Must | User can complete the main flow in the browser without using the API manually. |
| FR-08 | Expose service health | Must | Health endpoint reports service and model readiness. |
| FR-09 | Explain predictions with image statistics | Must | Result shows measurements such as brightness and sharpness alongside model outputs. |
| FR-10 | Detect potential visual defects | Must | A separate detector is trained or fitted, evaluated on held-out labelled defect data, and runs for every successful upload. Per-category metrics, failure cases, and domain limits are visible in docs and UI. |
| FR-11 | Show Grad-CAM or a localized defect heatmap | Could | Only implement if the defect model supports meaningful localization; not required for the classical ML quality model. |

## 6. Quality labels and score contract

- `ACCEPTABLE`: no issue probability crosses its validation-selected threshold, no defect is detected, and score is at or above the configured acceptable boundary.
- `DEGRADED`: one or more quality issues cross threshold, without a detected visual defect.
- `POTENTIALLY_DEFECTIVE`: the separate defect detector flags an anomaly above its documented threshold. This is a potential finding, especially for images outside the evaluated domain.

The score is a product-level 0–100 summary, not a standardized scientific measurement. Compute it from issue probabilities and severity penalties, clamp it to `[0, 100]`, and document the weights and thresholds in the model card. Select issue thresholds using validation data rather than assuming 0.5 is optimal. Do not treat a model probability as calibrated probability unless calibration has been measured.

## 7. Non-functional requirements

- **Local inference:** no uploaded image leaves the local deployment for model inference.
- **Reproducibility:** training configuration, random seed, data split manifests, model versions, and evaluation results for both required models are recorded.
- **Robustness:** malformed files and model-loading failures produce structured errors.
- **Privacy:** store only the result and filename by default; do not retain uploaded image bytes after analysis unless a documented local setting explicitly enables it.
- **Portability:** fresh setup works from documented commands; Docker Compose is the preferred packaged local run path.
- **Usability:** responsive single-page interface with explicit loading, success, empty-history, and error states.

## 8. Out of scope / known limitations

- KADID uses artificial distortions. Predictions on natural camera failures may differ.
- KADID has 81 pristine source images; all variants from one source must remain in one data split.
- Single-distortion labels do not fully represent real images containing multiple simultaneous issues. Combined synthetic training examples may be added, but their results must be reported separately.
- Darkening/brightening are proxies for under/overexposure, not proof of camera exposure error.
- Defect predictions run for any valid image, but measured reliability is limited to the evaluated data domains; the UI and reports must state this clearly.

## 9. Definition of done

The project is ready to submit when the required app flow works locally; the quality model is trained and evaluated on a held-out source-aware split; the defect detector is trained or fitted, evaluated on held-out labelled defect data with pooled and per-category results, and runs on every valid upload; saved analyses can be retrieved; setup and API instructions are complete; sample images and results cover quality issues and defects; and limitations, dataset attribution, evaluation domain, and separate metrics for both tasks are stated clearly.
