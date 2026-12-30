# Model workflow

Both models train and validate on the 900 public DIV2K HR originals (800 train release plus 100 validation release). Manually screen all originals, then split retained **photos** with seed `20261230` before synthetic damage, targeting about 700/100/100 train/validation/test. [Data/model spec](../spec/04-data-and-model.md) explains labels, patches, evaluation, and licenses.

Run from the repository root with backend dependencies installed:

```text
python ml/scripts/inspect_div2k.py
python ml/scripts/make_audit_gallery.py
# Fill keep/exclude, reason, reviewer for every row in ml/manifests/quality_audit.csv.
python ml/scripts/build_manifest.py
python ml/scripts/review_strengths.py
# Review mild levels and set the cutoffs in ml/configs/quality-model.json.
python ml/scripts/build_quality_versions.py
python ml/scripts/prepare_resnet18_weights.py
python ml/scripts/train_quality_model.py
python ml/scripts/train_defect_model.py
# Freeze both model artifacts and thresholds before final tests.
python ml/scripts/evaluate_quality_model.py
python ml/scripts/evaluate_defect_div2k.py
python ml/scripts/evaluate_defect_model.py
python ml/scripts/evaluate_phone_photos.py --labels ml/manifests/phone_labels.csv
```

The quality Random Forest uses eight versions per original and five binary outputs. Its severe-degradation recipe applies heavy JPEG compression and missing or scrambled rectangular blocks. The defect pipeline draws scratches, branching cracks, stains, irregular holes, and pasted patches with masks; only visibly masked patches are positive. Clean, blur, noise, dark, bright, and heavily compressed patches supply negatives. Frozen torchvision `ResNet18_Weights.IMAGENET1K_V1` features feed a balanced logistic regression classifier. The weight preparation script fetches and verifies official PyTorch weights **only during setup**; runtime loads the local file with no download. All inference is CPU-only.

MVTec AD bottle, leather, and tile **official test images only** and 30-50 consented phone photos are external final tests. They never fit either model or choose thresholds. Copy `phone_labels.example.csv` to ignored `phone_labels.csv`, enter frozen hand labels, and report its results separately. The MVTec evaluation script reads only `test` folders. No dataset images, private photos/labels, or model artifacts belong in Git. Reports are written to `ml/reports/`; report measured values only after the real runs finish.
