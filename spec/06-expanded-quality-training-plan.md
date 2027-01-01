# Overnight full quality-model training plan

This plan specifies the expanded synthetic damage recipe for training the five Random Forest quality outputs on 700 DIV2K originals.

## 100-original blur trial before expanding the full run

Run `.\.venv\Scripts\python.exe -u ml/scripts/train_blur_variants.py` from the repository root. The trial uses 100 training originals and the existing 100 validation and 100 test originals. It generates native-size crops in the size range of typical uploads. Each crop produces two sharpness negatives (original and JPEG re-encoded) and six positives (Gaussian, motion, defocus, regional, camera shake, and defocus mixed with noise and JPEG compression). Blur strengths rotate from mild to severe. A regional blur patch counts as positive when at least half its width falls inside the synthetic blur region.

The script selects the new threshold using validation and compares both blur pilots on the same synthetic test images. It saves `ml/artifacts/quality_blur_variants.joblib` and `ml/reports/quality_blur_variants.json`. Compare overall precision, recall and F1 alongside misses per blur family and false positives on the two negative variants. Inspect real uploads separately as examples.

## Scope

- Use the fixed DIV2K original-photo split: about 700 train, 100 validation and 100 test images.
- Generate clean, single-issue and mixed-issue variants in memory after splitting by original photo.
- Train five independent outputs: `blur`, `noise`, `underexposure`, `overexposure` and `severe_degradation`.
- Select each issue threshold from DIV2K validation only. Keep the DIV2K test set untouched until the final evaluation.
- Do not commit DIV2K images or generated images.

## Synthetic damage for the 700-original run

| Quality output | Variants to generate | Strength and placement |
| --- | --- | --- |
| Blur | Gaussian, motion, defocus, regional and camera-shake blur | Mild, medium and severe. Vary motion direction, defocus radius, and the size and position of affected regions. |
| Noise | Gaussian, salt-and-pepper and sensor-like color noise | Low, medium and severe. Vary noise amplitude, impulse density and color-channel behavior as appropriate. |
| Underexposure | Overall darkening, uneven shadows and color-preserving low-light effects | Use multiple brightness levels. Vary the location and extent of shadows. |
| Overexposure | Overall brightening, highlight clipping and uneven bright regions | Use multiple brightness levels. Vary the amount of clipping and the location and extent of bright regions. |
| Severe degradation | Heavy JPEG compression, missing rectangular blocks, scrambled rectangular blocks, and compression combined with block damage | Vary JPEG quality and the size, number and placement of damaged blocks. |

- Distribute families and strength levels across originals with a fixed seed. Record the family, strength and active labels for each variant so coverage and failure cases can be audited.
- Keep clean controls. Use multiple labels for mixed variants when each corresponding issue is visibly present. Set minimum visible strengths before running the final test. Reserve the severe degradation label for the compression and block damage recipes at severe settings.
- Keep features at native patch resolution. For regional changes, use the affected area when assigning patch labels. Apply the same patch extraction and image-level aggregation in validation, test and app inference.
- Select each output's cutoff on validation. In addition to the five output metrics, report misses by damage family and strength, and false positives on clean controls.

The expanded pipeline uses the entire native-resolution photo for all eight examples in training, validation and test. It generates the damage at the original dimensions, then samples patches across the full image using the same feature extractor as the app. The 700 training originals yield 5,600 examples. Full-photo processing takes longer than the earlier crop-based experiment.

## Before leaving it overnight

1. Confirm that the DIV2K folders and manifest exist:

   ```powershell
   Test-Path ml/data/div2k
   Test-Path ml/manifests/quality_originals.csv
   ```

2. Confirm the manifest counts:

   ```powershell
   Import-Csv ml/manifests/quality_originals.csv | Group-Object split | Select-Object Name,Count
   ```

   Expected counts are approximately `train 700`, `validation 100`, `test 100`.

3. Make sure the laptop is charging, sleep is disabled for the run, and no other large training job is using the CPU or disk.

4. Check that the repository has enough free disk space for reports and the artifact. Source images are read in place; synthetic variants are not saved.

## Training command

Run from the repository root in the project virtual environment.

```powershell
.\.venv\Scripts\python.exe ml/scripts/run_expanded_quality.py manifest
.\.venv\Scripts\python.exe -u ml/scripts/run_expanded_quality.py train --workers 4
```

The `-u` flag keeps progress visible immediately. Expected progress includes `train: processed .../700 originals`, five model fitting messages, validation progress, and two final `Saved` lines.

`--workers` sets how many photos can be processed concurrently during feature extraction. The default is four workers or the number of available logical CPUs, whichever is smaller. Use `--workers 1` for serial extraction. Increase the setting if Task Manager shows enough available memory during a run. Random Forest fitting uses available logical CPUs separately.

To save a transcript, start it in the same PowerShell terminal before running the commands.

```powershell
Start-Transcript -Path ml/reports/quality_training_overnight.log
```

Stop the transcript after the training command finishes.

```powershell
Stop-Transcript
```

## What the run produces

- `ml/manifests/quality_versions_expanded_full_photo.csv` records the recipe and split for each example.
- `ml/artifacts/quality_expanded_full_photo.joblib` contains the five fitted Random Forest estimators, feature schema and thresholds.
- `ml/reports/quality_expanded_full_photo_validation.json` contains the validation metrics and selected thresholds. The application derives severity cutoffs from these thresholds.
- `ml/reports/quality_training_overnight.log`: optional terminal transcript.

The report must identify the model version, seed, split-manifest hash, training count, validation count and synthetic-data note.

## Morning verification

1. Check that the files exist and have non-zero size:

   ```powershell
   Get-Item ml/artifacts/quality_expanded_full_photo.joblib,ml/reports/quality_expanded_full_photo_validation.json | Select-Object FullName,Length,LastWriteTime
   ```

2. Inspect the validation metrics:

   ```powershell
   Get-Content ml/reports/quality_expanded_full_photo_validation.json
   ```

   Check precision, recall and F1 separately for all five outputs. Do not report a single aggregate score as if it represented every issue.

3. Run the untouched DIV2K test evaluation:

   ```powershell
   .\.venv\Scripts\python.exe -u ml/scripts/run_expanded_quality.py test --workers 4
   ```

   The test report is written to `ml/reports/quality_expanded_full_photo_test.json`.

4. Inspect one suspicious image without changing the model:

   ```powershell
   .\.venv\Scripts\python.exe ml/scripts/inspect_quality_image.py "C:\path\to\image.jpg" --artifact ml/artifacts/quality_expanded_full_photo.joblib
   ```

   This prints raw issue scores, thresholds, severity and the highest-scoring patch locations.

## Acceptance and reporting

- Report precision, recall, F1 and confusion counts per issue on the untouched test split.
- State that quality training and labels are synthetic transformations of DIV2K images.
- Record any failure cases, especially real-looking blur or exposure changes that are not represented by the synthetic generator.
- Do not tune thresholds on the test results. If the test result is poor, change the generator or training recipe, then rerun training and validation before a new final test.

## Recovery

An interrupted training stage must restart from the beginning. Reuse the expanded manifest if the recipe and original-photo split are unchanged. The original artifact and reports remain available at their existing paths for comparison.
