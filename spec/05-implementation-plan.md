# End-to-end implementation plan

The deliverable is a local React UI, FastAPI backend, SQLite history, five-output quality Random Forest, and a separate frozen-ResNet-18-feature defect classifier. Every successful upload runs both models. The final data and model rules are in [04-data-and-model.md](04-data-and-model.md).

## 1. Environment and acquisition

1. Install Python 3.11/3.12, Node 20+, npm, and optionally Docker Compose. Install backend dependencies including CPU PyTorch and torchvision, plus frontend packages.
2. Obtain the **800 public DIV2K train HR and 100 public DIV2K validation HR** originals from the [official DIV2K page](https://data.vision.ee.ethz.ch/cvl/DIV2K/) under ignored `ml/data/div2k/`. Do not use the publisher's private test release. Record all 900 source IDs and release partitions.
3. Obtain MVTec AD bottle, leather, and tile from the [official MVTec page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/). Only their `test` folders are used, exclusively for final testing. Collect 30-50 consented phone photos and hand-label five quality issues and visible defect for a separate final test. Keep data and private label paths outside Git.
4. Run `prepare_resnet18_weights.py` while online. It downloads official torchvision `ResNet18_Weights.IMAGENET1K_V1` weights from `download.pytorch.org` and verifies the SHA-256 prefix. Bundle the verified file with the classifier artifact for offline inference.

## 2. Screening and split

1. Run `inspect_div2k.py` and `make_audit_gallery.py`. Visually review **every** original for pre-existing blur, noise, and bad exposure. Mark `keep` or `exclude`, reason, and reviewer in the audit sheet. Resolve all undecided rows.
2. Run `build_manifest.py` with fixed seed `20261230`. Split **by original photo before generating damage**. Aim for 700 train, 100 validation, 100 test, adjusting proportions after exclusions. Preserve the manifest and verify no original ID crosses splits.
3. Review strength examples with `review_strengths.py`, choose a DIV2K-validation-supported mild cutoff, and freeze the recipe config before final testing.

## 3. Quality model

1. Generate eight versions per original: clean, blur, noise, underexposed, overexposed, severe degradation, mixed blur/noise, and mixed exposure/compression. Severe degradation includes heavy JPEG compression plus missing or scrambled rectangular blocks. Record strength, seed, damage parameters, version, and all five binary labels.
2. Train Random Forest outputs on training originals' native-resolution patches. Use the same 512-pixel patch extraction and image-level aggregation in training and the app. Address class imbalance using training data only.
3. Select issue thresholds on DIV2K validation. Freeze model, thresholds, feature schema, and score weights. Evaluate once on DIV2K test originals; report per-output precision, recall, F1, TP/FP/FN/TN, support, and failure cases. State that damage is synthetic.

## 4. Defect model

1. On DIV2K **training** originals, draw five visible synthetic families: scratches, branching cracks, stains, irregular holes, pasted patches. Keep a mask for each example. Label a patch positive only if at least 32 visible mask pixels fall within its box. Draw clean, blur, noise, dark, bright, and heavily compressed negatives.
2. Extract 512-dimensional features from every selected training patch with frozen pretrained ResNet-18 on CPU. Fit a small balanced logistic regression classifier. Never fit on MVTec or phone images.
3. Scan all image patches with 224-pixel stride and right/bottom edge coverage, without the quality model's four-crop or 64-patch limit. Aggregate by maximum patch score; choose the **image-level** detection threshold on DIV2K validation only. Produce an image-aligned patch-score heatmap, `detected`/`not_detected`, and confidence score.
4. Freeze classifier, weights checksum, threshold, and preprocessing. Evaluate held-out DIV2K originals with synthetic defects, then run final MVTec AD **test** images for bottle, leather, and tile. Report overall and per-category ROC-AUC, precision, recall, F1, confusion counts, and failures. Test phone photos separately; no test set can alter the model or threshold.

## 5. App, persistence, and verification

1. Validate JPEG, PNG, WebP and size/pixel limits. Return structured errors for invalid uploads and failed model loading. Do not persist raw upload bytes by default.
2. Run both models on every successful upload. Compute the quality score, apply the 20-point detected-defect penalty, and save the result including defect status, confidence, and heatmap in SQLite. Implement history/detail endpoints and UI preview, issues, heatmap, and saved analyses.
3. Verify synthetic labels/masks, full-image scan edge coverage, heatmap encoding, API persistence/errors, frontend build, and local deployment. Supply API examples, model provenance, limitations, credits, and honest measured results. Artifacts and all DIV2K/MVTec/private images remain ignored by Git. Run inference offline to confirm no weight downloads.

## Current execution boundary

Implementation and automated tests can be completed without the images. Actual model training, threshold selection, and measured DIV2K/MVTec/phone evaluation require the full screened DIV2K pool and the separately labelled phone set. Do not claim accuracy before those reports exist.
