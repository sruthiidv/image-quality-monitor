# Data and model specification

## Data boundaries

Both models train and select thresholds using **DIV2K only**. Pool its 800 public training and 100 public validation high-resolution originals (900 photos). Use every original without screening or exclusions. Split by original photo with fixed seed `20261230` before generating any damage: exactly 700 train, 100 validation, and 100 test. All derivatives of an original stay in its assigned split. DIV2K publisher release labels are recorded as provenance, not reused as this project's split. Some originals may already be blurry, noisy, or poorly exposed; their clean-version labels may therefore be wrong. State this limitation when interpreting evaluation results.

MVTec AD **bottle, leather, and tile test images only** and 30-50 hand-labelled phone photos are external final tests. They never enter training, preprocessing selection, recipe selection, or threshold selection. Do not use MVTec's `train/good` for this project. Keep all images, synthetic outputs, private labels, and large model files out of Git. DIV2K is academic-research-only; MVTec AD is CC BY-NC-SA 4.0. Credit both datasets in the README.

The split command verifies the 900 unique public HR IDs and writes the original-level manifest directly from the image folders.

## Quality Random Forest

Generate eight deterministic versions of each DIV2K original: clean, blur, noise, underexposed, overexposed, severe degradation, mixed blur plus noise, and mixed exposure plus compression. Severe degradation applies JPEG quality 8 **and** missing or scrambled rectangular blocks; alternate block types by deterministic seed. Vary other damage from mild to severe. The configured minimum strength sets mild alterations that are too subtle to count positive. Validate that cutoff using DIV2K validation only, then freeze it before testing. Store five binary labels: `blur`, `noise`, `underexposure`, `overexposure`, `severe_degradation`. Balance classes with class weights or training-only sampling where needed.

Use native-resolution 512-pixel patches at 256-pixel stride, including right/bottom edges; spread-sample a maximum of 64 patches. The shared training/runtime extractor computes local sharpness, noise, texture, color, and global exposure features. For blur, noise, and severe degradation, aggregate the top 10% patch scores; for exposure outputs, average patch scores. Select five image-level thresholds from DIV2K validation. Test once on held-out DIV2K originals. Report precision, recall, F1, support, and TP/FP/FN/TN per output, strength and mixed-case performance, and failure examples. State clearly that quality damage in training is synthetic.

## Visual-defect classifier

Draw deterministic synthetic **scratches, branching cracks, stains, irregular holes, and pasted patches** on DIV2K training originals. Preserve a pixel mask for every synthetic example (generated in memory or stored only under ignored data paths). A 224-pixel patch is positive only when at least 32 mask pixels of the visibly drawn defect fall inside it; otherwise it is not labelled positive. Train negative patches from clean, blurred, noisy, dark, bright, and heavily JPEG-compressed DIV2K training images. The defect model does not use MVTec images for fitting.

Use frozen torchvision `ResNet18_Weights.IMAGENET1K_V1` image classification weights as a 512-dimensional feature extractor. Explicitly acquire the official file from `https://download.pytorch.org/models/resnet18-f37072fd.pth` during setup/training, verify the official SHA-256 prefix, and store it beside the classifier artifact. At inference construct `resnet18(weights=None)`, load and verify that local file, replace `fc` with identity, and run CPU inference only. Resize each patch to 224×224, convert to RGB, and normalize by ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. No weights download occurs during inference. Train a small balanced logistic regression classifier on these frozen patch features.

Scan the **whole image** with a 224-pixel stride, including right/bottom edge positions and without a patch-count cap. Score every patch. The image score is the maximum patch defect score; select its detection threshold on DIV2K validation images with synthetic defects and non-defect quality changes. Return `detected` or `not_detected`, a score in `[0,1]`, and an image-aligned PNG heatmap of patch scores. The heatmap shows patch evidence, not pixel-accurate segmentation. The score is not a calibrated probability.

Once model and threshold are frozen, evaluate on MVTec AD's official `test` folders only. Report ROC-AUC, precision, recall, F1, support, and confusion counts overall and for each of bottle, leather, and tile; list false positives and false negatives. This is an external transfer test, not a source of tuning data.
Also evaluate synthetic defects and quality-damaged negatives on held-out DIV2K test originals, overall and by synthetic family, without changing the threshold. Report this separately from MVTec transfer results.

## Phone-photo test and API mapping

Collect 30-50 consented phone photos and freeze hand labels for five quality outputs and visible defect. Run both frozen models once; report quality metrics per output and defect ROC-AUC, precision, recall, F1, confusion counts, and representative failures separately from DIV2K and MVTec. Do not commit private photo bytes or paths.

Each successful upload runs both models. A detected defect lowers the product score by 20 points and sets `POTENTIALLY_DEFECTIVE`; otherwise existing quality issues and score boundary determine `DEGRADED` or `ACCEPTABLE`. If either model fails, return an error and save no completed analysis. Record seeds, split manifests, recipes, thresholds, model and weight hashes, and package versions. Never describe the score as a standardized IQA score or the model scores as calibrated probabilities without evidence.
