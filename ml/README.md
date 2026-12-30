# Model workflow

The quality Random Forest trains and validates on DIV2K with synthetic quality damage only. Use all 900 public HR originals, split by photo with fixed seed `20261230` into 700/100/100 before generating damage. It produces blur, noise, underexposure, overexposure, and severe-degradation outputs. Its eight image versions and native 512-pixel patch features are detailed in [the data/model spec](../spec/04-data-and-model.md).

The defect classifier trains on **VisA normal and defective images**, not generated defects. Keep the original 12-category VisA tree and masks in ignored `ml/data/visa/`. `build_visa_manifest.py` groups near-identical views using explicit item IDs, view names, and conservative visual hashes, then assigns grouped normal and defective images to approximately 60/20/20 train/validation/test per category. Review `visa_split.summary.json` and supply `--groups` for known item views that need explicit grouping. The split manifest is ignored and must be kept with the experiment. Missing or empty anomaly masks stop preparation.

Train on balanced good and mask-positive defective 224-pixel patches. A defective patch needs at least 32 nonzero VisA mask pixels. Frozen CPU ResNet-18 ImageNet features feed balanced logistic regression. The weights are official torchvision `ResNet18_Weights.IMAGENET1K_V1`; prepare and verify them before training. Runtime uses the local file only. Score every image patch and use the maximum score for the image. Select the image threshold on VisA validation only; evaluate the frozen model on VisA test once. Report ROC-AUC, precision, recall, F1, confusion counts, false alarms, and failure examples overall and for each category. Scores are not calibrated probabilities; heatmaps show patch evidence.

Run from the repository root after installing backend dependencies:

```text
python ml/scripts/build_manifest.py
python ml/scripts/review_strengths.py
python ml/scripts/build_quality_versions.py
python ml/scripts/prepare_resnet18_weights.py
python ml/scripts/train_quality_model.py
python ml/scripts/build_visa_manifest.py
python ml/scripts/train_defect_model.py
python ml/scripts/evaluate_quality_model.py
python ml/scripts/evaluate_defect_model.py
python ml/scripts/evaluate_phone_photos.py --labels ml/manifests/phone_labels.csv
```

Review quality damage strength before fitting, and freeze both thresholds before final tests. The separately labelled 30–50 phone photos are an additional external test; they never train either model or set thresholds. Keep DIV2K, VisA, phone photos, split details derived from private data, and model weights out of Git. Credit [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0) in submissions. Defect detection learned from 12 VisA object types and may be unreliable elsewhere. Report only measured results from actual runs.
