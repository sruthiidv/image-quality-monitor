# Image Quality Monitor — Data and Model Specification

**Repository:** `image-quality-monitor`  
**Status:** Draft for implementation  
**Primary quality model:** scikit-learn multi-label Random Forest over engineered image features  
**Primary dataset:** KADID-10k

## 1. Purpose

This document specifies what data the quality model uses, how labels are derived, how leakage is avoided, what features are extracted, and how predictions become the API result. Visual-defect detection is a separate task and must not use KADID labels as defect labels.

## 2. Dataset sources and use

### 2.1 KADID-10k: primary image-quality dataset

KADID-10k contains 81 pristine reference images and 10,125 artificially distorted images: 25 distortion types at five levels for each reference. Its listed distortions include Gaussian/lens/motion blur, multiple noise types, brightening, darkening, JPEG/JPEG2000 compression, and contrast changes. It also provides subjective image-quality ratings.

Use KADID for the quality model’s image-level labels and evaluation. Do not describe its darkening/brightening labels as ground-truth camera exposure faults; map them to `underexposure_like` and `overexposure_like` internally, and show the simpler user-facing labels only with a limitation note. Verify the downloaded release’s metadata and naming conventions before writing the mapping script.

### 2.2 Optional additional synthetic data

KADID already consists of synthetic distortions, so generating more is not required to obtain the basic single-distortion labels. Additional controlled degradation is only for a stated gap, such as training on two simultaneous issues or adding severities beyond the selected examples.

Rules for additional synthetic data:

- Generate variants only from training-source images after the source-level split is fixed.
- Record the source image, transformations, random seed, parameters, and resulting multi-label target in a manifest.
- Keep validation/test examples independent by source image. Do not create training variants from held-out test sources.
- Report results on KADID and on any additional synthetic set separately.
- Do not claim that more transformed copies create more independent image content.

### 2.3 Separate defect dataset

KADID does not contain object-defect ground truth. For the required defect detector, use suitable labelled data such as multiple MVTec AD categories after checking data access and license terms. Keep that data, model, thresholds, and metrics separate from the KADID quality task. The submitted application must include a working trained or fitted detector that runs on every valid uploaded image and has a held-out evaluation. Report per-category metrics and make clear that industrial-data performance does not establish performance on arbitrary photos.

## 3. Label schema

Quality target is a four-element multi-label vector:

| Output | Positive KADID distortion families | Notes |
|---|---|---|
| `blur` | Gaussian, lens, and motion blur | Each severity level maps to the same binary issue label; retain level for analysis. |
| `noise` | White, color-component, impulse, and multiplicative noise | Denoising distortion is not automatically labelled as noise without an explicit mapping decision. |
| `underexposure` | Darken | Proxy for dark image quality degradation, not camera exposure ground truth. |
| `overexposure` | Brighten | Proxy for bright image quality degradation, not camera exposure ground truth. |

Clean reference images have all four labels false. Other KADID distortion types are not silently assigned to one of the four issues. They can be excluded from this model’s training, or added as explicit extra labels such as compression/contrast after the mapping is documented.

KADID examples generally represent a single distortion family at a time. A multi-label output supports multiple predicted issues, but combined-issue behavior is not established unless examples containing combinations are added and evaluated.

## 4. Data manifest and split policy

Create `ml/manifests/dataset_manifest.csv` with at least:

```text
path,source_id,distortion_id,distortion_name,severity,labels,quality_rating,origin
```

Create `ml/manifests/split_manifest.csv` with `source_id` and `split` (`train`, `validation`, `test`). All images derived from one pristine reference image must remain in exactly one split. Use a fixed random seed and stratify the source-level assignment as far as the small source count allows. Save the manifest and never revise it in response to test performance.

Suggested initial split: approximately 70%/15%/15% of the 81 source images. Because each source has many derivative images, report the number of source images as well as the number of files in each split. If a source-level split produces visibly imbalanced issue counts, document the assignment; do not move individual derivatives across splits to fix balance.

## 5. Image preprocessing and feature extraction

The training pipeline and backend inference must call the same versioned feature-extraction function. Decode to RGB and grayscale consistently. Reject decode failures before inference. Preserve full-frame composition for global quality features; avoid cropping that may remove the issue being assessed.

Candidate features:

| Feature | Definition / interpretation |
|---|---|
| Luminance mean | Average luminance; useful for darkening/brightening. |
| Luminance standard deviation | Global brightness spread. |
| Low/high clipped fractions | Share of pixels near black/white; helps identify under/overexposure-like cases. |
| Luminance percentiles | Robust brightness range, less sensitive to a few outliers. |
| Laplacian variance | Common sharpness proxy; low values can indicate blur but also smooth content. |
| Gradient magnitude summaries | Edge strength and distribution, supporting sharpness. |
| High-pass residual estimate | Robust estimate of fine-grained noise. |
| Local variance summaries | Captures spatial variation related to texture/noise. |
| Contrast and saturation summaries | Helps distinguish contrast/color changes from exposure. |
| Entropy and edge density | General image-content context; not direct defect evidence. |
| Width, height, aspect ratio | Input context and validation diagnostics. |

Feature names, units, image resize policy, color conversion, and ordering must be persisted in model metadata. Test features on grayscale, tiny, flat-color, and high-resolution samples. Handle NaN/Inf explicitly and fail with a structured processing error if a feature cannot be computed safely.

## 6. Model training

### 6.1 Baseline

Train one binary `RandomForestClassifier` per issue, or a scikit-learn multi-output wrapper with the same independent binary targets. Use a bounded, small hyperparameter search over tree count, depth, and minimum leaf size. Save the random seed and configuration. A simpler baseline is useful for checking that feature extraction and label mapping are wired correctly.

### 6.2 Class imbalance

Inspect label counts before fitting. Use class weighting or training-only resampling if needed. Never resample validation/test data. Report per-issue support so a high metric on a rare class is not misrepresented.

### 6.3 Threshold selection

Random Forest probabilities are scores and may not be calibrated. Choose a separate decision threshold for each issue on validation data based on the intended precision/recall tradeoff. Do not automatically use 0.5. Store thresholds in the model configuration and version them with the model.

### 6.4 Model artifact

Store model artifact and metadata together. Metadata should include:

- model and feature-schema version;
- feature names and expected order;
- issue label names;
- thresholds and severity mapping;
- training configuration and random seed;
- source-aware split manifest identifier/hash;
- package versions and training timestamp;
- dataset attribution and known limitations.

The backend should refuse readiness if the artifact is missing or its feature schema does not match runtime code.

## 7. Evaluation protocol

Evaluate only on the held-out source-aware test split after choices are complete. Report per issue:

- precision, recall, F1, and support;
- confusion matrix or equivalent TP/FP/FN/TN counts;
- chosen validation threshold;
- example false positives and false negatives.

Include a macro or aggregate summary only alongside per-issue metrics. Describe KADID as artificially distorted data and avoid claiming performance on arbitrary natural camera images from KADID results alone. If synthetic combinations are used, report them separately and say they are synthetic.

## 8. Inference-to-API mapping

For each issue, model emits a score in `[0,1]`. Apply its versioned threshold; for a positive issue, map score ranges to `low`, `medium`, or `high` severity using validation-informed, documented cutoffs. If probability calibration has not been evaluated, call the field `confidence` only as the assessment’s requested model score and describe it as uncalibrated.

Calculate `quality_score` from a documented weighted penalty based on detected issue scores/severity and clamp to `[0,100]`. The score is an application summary, not a standard IQA measurement. Return the model version and a compact subset of explanatory image statistics. A defect result is attached independently and must not be represented as a KADID prediction.

## 9. Required defect model and evaluation

```text
DefectDetector.predict(image) ->
  status: detected | not_detected
  defect_type: optional string
  score: optional float in [0, 1]
  localization: optional heatmap/reference
```

Choose and record a defect dataset split that keeps related examples from leaking across training, validation, and test. Train or fit one shared detector using permitted training data from multiple categories, choose its threshold on validation data, and evaluate once on held-out labelled normal and defective examples. Report pooled and per-category support, TP/FP/FN/TN, precision, recall, F1, and representative false positives and false negatives; report ROC-AUC or another suitable anomaly metric when applicable. Record the categories, split, preprocessing, threshold, model version, and limitations in a separate model card or report. An independently labelled external-domain evaluation can test transfer to other images, but must be reported separately. Do not count KADID quality metrics as defect metrics.

The selected categories, train/test protocol, labels, model type, and failure cases belong in the README/model card. The detector runs on every valid image; if it cannot run, return a structured error without saving an analysis. The submitted service must report unready when the required defect model cannot run. Grad-CAM is not applicable to the Random Forest quality model; use feature importance for that model. A heatmap can be added to the separate defect feature only when supported and evaluated.

## 10. Reproducibility checklist

- Dataset acquisition and attribution are documented.
- Label mapping is inspectable and covered by a sample manifest.
- Split is by pristine source ID and committed as a small manifest.
- Feature extraction code is shared by train and inference.
- Random seeds, config, and dependencies are recorded.
- Test metrics and failure cases are saved.
- The defect detector has its own held-out metrics and failure cases, and its artifact loads in the submitted app.
- Dataset and large model files are excluded from Git.
- The same model artifact can be loaded by the API without external AI services.
