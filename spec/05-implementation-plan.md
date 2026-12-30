# End-to-end implementation plan

The deliverable is a local React UI, FastAPI backend, SQLite history, a five-output DIV2K quality Random Forest, and a VisA-trained frozen-ResNet-18-feature defect classifier. Each successful upload runs both models. [04-data-and-model.md](04-data-and-model.md) defines the final data and model rules.

## 1. Environment and data

1. Install Python 3.11/3.12, Node 20+, npm, CPU PyTorch/torchvision, and backend/frontend packages.
2. Put the 800 public DIV2K train HR and 100 validation HR originals under ignored `ml/data/div2k/`. Do not use the publisher's private test release.
3. Put the original [VisA](https://github.com/amazon-science/spot-diff) 12-category tree under ignored `ml/data/visa/`, preserving normal/anomalous images and anomaly masks. Credit VisA (CC BY 4.0) and DIV2K (academic research only). Collect 30–50 separately hand-labelled phone photos for final external evaluation. Commit none of these images.
4. Run `prepare_resnet18_weights.py` during setup to obtain and verify official torchvision `IMAGENET1K_V1` weights. Keep the file beside the classifier artifact for offline CPU inference.

## 2. Split before fitting

1. Run `build_manifest.py` to split all 900 DIV2K originals, fixed seed `20261230`, exactly 700/100/100 train/validation/test. Keep derivatives with their original.
2. Run `build_visa_manifest.py` to inventory each category's normal and defective images and masks. Group near-identical views of one item using explicit item IDs, view names, and visual hashes. Review group assignments; provide a mapping for any repeated views missed by heuristics. Split both labels approximately 60/20/20 per category with the fixed seed. Freeze the manifest before training.

## 3. Quality model

1. Review synthetic damage strength on DIV2K validation and freeze the mild cutoff.
2. Generate eight quality versions per original, including blur, noise, low/high exposure, heavy compression with missing/scrambled blocks, and mixes. Train five Random Forest outputs using native-resolution 512-pixel patches and the shared runtime extractor.
3. Set issue thresholds on DIV2K validation. Test once on held-out DIV2K originals. Report per-output precision, recall, F1, confusion counts, support, and failure cases. State that quality training damage is synthetic.

## 4. Defect model

1. Use VisA train images and supplied masks to label 224-pixel patches: at least 32 nonzero mask pixels means defective. Sample good patches from normal images and balance the two classes. Do not train on validation or test.
2. Extract frozen ResNet-18 patch features on CPU and fit balanced logistic regression. Scan every patch of each validation image and set the image-level max-score threshold on VisA validation only.
3. Freeze classifier, threshold, preprocessing, weights checksum, and split manifest hash. Run `evaluate_defect_model.py` on held-out VisA test once. Report overall and each category's ROC-AUC, precision, recall, F1, confusion matrix, false alarms, and failure examples. Report only measured values.
4. Run the separate phone-photo test with both frozen models. State that defect detection learned from 12 VisA object types and may be unreliable elsewhere.

## 5. App and verification

1. Validate uploads and return structured errors for bad files or unavailable models. Do not save raw uploads by default.
2. Run both models on every successful upload, compute product score, save completed results with defect status, confidence, and heatmap to SQLite, and show history/detail in the UI.
3. Test grouped split integrity, mask-based labels, full-image scan/heatmap, API persistence and failures, frontend build, and offline inference. Include model provenance, licenses, limitations, and honest measured reports.

## Current execution boundary

Code and automated tests can be checked without VisA. Actual defect training, validation threshold selection, and VisA test metrics require the 12-category VisA images and masks. Do not claim accuracy until those runs finish.
