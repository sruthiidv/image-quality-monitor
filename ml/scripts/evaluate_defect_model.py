"""Final, read-only external test on official MVTec AD test folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from common import ROOT
from app.ml.defect_model import DefectModel

CATEGORIES = ("bottle", "leather", "tile")


def metrics(labels: np.ndarray, scores: np.ndarray, predictions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "support_good": int(np.sum(labels == 0)), "support_defective": int(np.sum(labels == 1)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mvtec", type=Path, default=ROOT / "ml/data/mvtec_ad")
    parser.add_argument("--artifact", type=Path, default=ROOT / "ml/artifacts/defect.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/defect_test.json")
    args = parser.parse_args()
    model = DefectModel(args.artifact)
    by_category = {}
    all_labels, all_scores, all_predictions = [], [], []
    for category in CATEGORIES:
        paths = sorted((args.mvtec / category / "test").glob("*/*.png"))
        if not paths:
            raise SystemExit(f"No official test images for {category}")
        labels, scores, predictions = [], [], []
        errors = []
        for path in paths:
            with Image.open(path) as image:
                image.load()
                _, patch_scores = model.score_image(image)
            label = int(path.parent.name != "good")
            score = float(np.max(patch_scores))
            predicted = int(score >= model.threshold)
            labels.append(label); scores.append(score); predictions.append(predicted)
            if predicted != label:
                errors.append(str(path.relative_to(args.mvtec)))
        by_category[category] = {**metrics(np.asarray(labels), np.asarray(scores), np.asarray(predictions)), "errors": errors[:30]}
        all_labels.extend(labels); all_scores.extend(scores); all_predictions.extend(predictions)
    report = {"model_version": model.version, "threshold_source": "DIV2K validation only",
              "categories": by_category,
              "overall": metrics(np.asarray(all_labels), np.asarray(all_scores), np.asarray(all_predictions)),
              "note": "MVTec AD test images were never used to fit the classifier or choose the threshold."}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
