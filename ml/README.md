# Model workflow

The submitted quality model uses five Random Forest outputs for blur, noise, underexposure, overexposure, and severe degradation. Split all 900 public HR DIV2K originals by photo with seed `20261230` into 700 train, 100 validation, and 100 test originals before generating damage. The expanded recipe generates eight versions per full-resolution photo and extracts native-resolution patch features across the image. The original model remains a baseline. [Expanded training plan](../spec/06-expanded-quality-training-plan.md)

The defect classifier trains on **VisA normal and defective images**, not generated defects. Keep the original 12-category VisA tree and masks in ignored `ml/data/visa/`. `build_visa_manifest.py` groups near-identical views using explicit item IDs, view names, and conservative visual hashes, then assigns grouped normal and defective images to approximately 60/20/20 train/validation/test per category. Review `visa_split.summary.json` and supply `--groups` for known item views that need explicit grouping. The split manifest is ignored and must be kept with the experiment. Missing or empty anomaly masks stop preparation.

Train on balanced good and mask-positive defective 224-pixel patches. In the submitted training run, a defective patch needed at least **one nonzero pixel in the VisA ground-truth mask**. This labels patches during training. At inference, frozen CPU ResNet-18 ImageNet features feed a logistic regression classifier, and the maximum patch score is compared with the image-level threshold selected on VisA validation. The weights are official torchvision `ResNet18_Weights.IMAGENET1K_V1`. Prepare and verify them before training. Runtime loads the local weights file. The [held-out VisA report](reports/defect_test.json) includes ROC-AUC, precision, recall, F1, confusion counts, false alarms, and failure examples overall and for each category. Scores are not calibrated probabilities. Heatmaps show patch evidence.

Run from the repository root after installing backend dependencies:

```text
python ml/scripts/build_manifest.py
python ml/scripts/prepare_resnet18_weights.py
python ml/scripts/run_expanded_quality.py manifest
python -u ml/scripts/run_expanded_quality.py train --workers 4
python ml/scripts/build_visa_manifest.py
python ml/scripts/train_defect_model.py
python -u ml/scripts/run_expanded_quality.py test --workers 4
python ml/scripts/evaluate_defect_model.py
```

Review quality damage strength before fitting, and freeze both thresholds before final tests. The separately labelled 30–50 phone photos are an additional external test; they never train either model or set thresholds. Keep DIV2K, VisA, phone photos, split details derived from private data, and model weights out of Git. Credit [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0) in submissions. Defect detection learned from 12 VisA object types and may be unreliable elsewhere. Report only measured results from actual runs.
