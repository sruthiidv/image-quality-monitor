# Data and model specification

## Data boundaries

The quality model trains and validates on **DIV2K only**. Combine its 800 public training and 100 public validation HR originals. Use all 900 photos without screening and split by original with fixed seed `20261230` into exactly 700 train, 100 validation, and 100 test before synthetic quality damage. All derivatives stay with their original. Original DIV2K photos may already have quality problems, making some clean labels noisy. DIV2K is for academic research only.

The defect model trains and validates on **VisA only**. Use its original 12-category normal and anomalous photos and supplied anomaly masks. With fixed seed `20261230`, split **both** normal and defective photos approximately 60/20/20 per category into train, validation, and test. Group known views of one item before assigning splits. The manifest builder uses an optional explicit item-ID mapping, view-name patterns, and conservative visual hashes; inspect its output for unrecognized repeated views. No image, patch, or item group crosses partitions. Do not use VisA's published one-class split, which trains only on normal photos. VisA is CC BY 4.0; credit its authors and DIV2K in the README. Do not commit dataset images, masks, private phone photos, or model weights.

## Quality Random Forest

Generate eight deterministic versions per DIV2K original: clean, blur, noise, underexposed, overexposed, severe degradation, mixed blur/noise, and mixed exposure/compression. Severe degradation includes heavy JPEG compression and missing or scrambled rectangular blocks. Vary intensity from mild to severe; choose the minimum positive strength using DIV2K validation, then freeze it. Store five binary labels: `blur`, `noise`, `underexposure`, `overexposure`, `severe_degradation`.

Use native 512-pixel patches at 256-pixel stride with right/bottom coverage and at most 64 spread samples. Shared training/runtime features capture sharpness, noise, texture, colour, and exposure. Aggregate top 10% scores for blur, noise, and severe degradation; average exposure scores. Set five thresholds on DIV2K validation only. Test once on DIV2K test; report per-output precision, recall, F1, support, TP/FP/FN/TN, failure examples, and the synthetic-training limitation.

## VisA visual-defect classifier

Label training patches using nonzero pixels in VisA's supplied anomaly masks. A 224-pixel patch is defective when at least 32 mask pixels fall inside it; sample normal patches from normal photos. Balance defective and good training patches. Preserve per-image and per-category split boundaries; neither validation nor test patches fit the classifier. Reject missing, empty, or size-mismatched anomaly masks.

Use frozen torchvision `ResNet18_Weights.IMAGENET1K_V1` as a 512-dimensional patch feature extractor on CPU. Explicitly download and verify the official `https://download.pytorch.org/models/resnet18-f37072fd.pth` file during setup. At inference construct `resnet18(weights=None)`, verify and load the local file, remove `fc`, resize patches to 224×224, and normalize by ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Fit a small balanced logistic regression on frozen training features. No inference-time downloads.

Scan **every** 224-pixel patch at 224-pixel stride, including right/bottom edges, without a patch-count cap. The image score is the maximum patch score. Choose its detection threshold from VisA validation images only. Return `detected` or `not_detected`, a confidence score in `[0,1]`, and an image-aligned PNG heatmap. The heatmap shows patch evidence rather than pixel-exact segmentation; confidence is not a calibrated probability.

Freeze model, threshold, weights checksum, and manifest hash before using VisA test **once**. Report overall and per-category ROC-AUC, precision, recall, F1, support, confusion matrix, false alarms, and representative false positives/negatives. Report only results from actual runs. The classifier learned from VisA's 12 object types and may be unreliable on other images.

## Phone-photo test and API mapping

Separately evaluate 30–50 consented phone photos with frozen manual labels for five quality outputs and visible defect. They do not fit either model or choose thresholds. Report their quality and defect metrics and failures separately from DIV2K and VisA.

Every successful upload runs both models. A detected defect lowers the product score by 20 and sets `POTENTIALLY_DEFECTIVE`; otherwise quality issues and the score boundary determine `DEGRADED` or `ACCEPTABLE`. A model failure returns an error and saves no completed analysis. Record seeds, splits, thresholds, model and weights hashes, and package versions. The product score is not a standardized IQA score.
