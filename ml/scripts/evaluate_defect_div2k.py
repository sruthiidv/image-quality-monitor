"""Final synthetic-defect test on held-out DIV2K original photos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import ROOT, config
from evaluate_defect_model import metrics
from generate_defects import FAMILIES, MIN_VISIBLE_PIXELS, draw_defect, mask_pixels, seed_for
from train_defect_model import NEGATIVES, load_split, negative_version
from app.ml.defect_model import DefectModel
from app.ml.resnet_features import patch_boxes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--div2k", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    parser.add_argument("--artifact", type=Path, default=ROOT / "ml/artifacts/defect.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/defect_div2k_test.json")
    args = parser.parse_args()
    rows = load_split(args.manifest, "test")
    model = DefectModel(args.artifact)
    seed = int(config()["seed"])
    labels, scores, predictions, errors = [], [], [], []
    by_family = {family: {"labels": [], "scores": [], "predictions": []} for family in FAMILIES}
    for index, row in enumerate(rows):
        with Image.open(args.div2k / row["path"]) as source:
            image = source.convert("RGB")
        family = FAMILIES[index % len(FAMILIES)]
        damaged, mask = draw_defect(image, family, seed_for(row["original_id"], family, seed))
        if not any(mask_pixels(mask, box) >= MIN_VISIBLE_PIXELS for box in patch_boxes(*image.size)):
            raise ValueError(f"No visible held-out defect for {row['original_id']}")
        negative = negative_version(image, NEGATIVES[index % len(NEGATIVES)], seed + index)
        for candidate, label in ((damaged, 1), (negative, 0)):
            _, patch_scores = model.score_image(candidate)
            score = float(np.max(patch_scores)); prediction = int(score >= model.threshold)
            labels.append(label); scores.append(score); predictions.append(prediction)
            family_rows = by_family[family]
            family_rows["labels"].append(label); family_rows["scores"].append(score); family_rows["predictions"].append(prediction)
            if prediction != label:
                errors.append({"original_id": row["original_id"], "family": family, "label": label, "score": score})
    report = {"model_version": model.version, "threshold_source": "DIV2K validation only",
              "overall": metrics(np.asarray(labels), np.asarray(scores), np.asarray(predictions)),
              "families": {family: metrics(np.asarray(items["labels"]), np.asarray(items["scores"]), np.asarray(items["predictions"]))
                           for family, items in by_family.items() if items["labels"]},
              "errors": errors[:30], "note": "Synthetic defects on held-out DIV2K originals; no test-based tuning."}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
