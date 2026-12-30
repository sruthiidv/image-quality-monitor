"""Separate final test of 30-50 hand-labelled, consented phone photos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from common import ROOT, read_rows
from app.ml.features import OUTPUTS
from app.ml.quality_model import QualityModel
from app.ml.defect_model import DefectModel


def binary_metrics(targets: np.ndarray, predictions: np.ndarray, scores: np.ndarray | None = None) -> dict:
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    result = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
              "precision": float(precision_score(targets, predictions, zero_division=0)),
              "recall": float(recall_score(targets, predictions, zero_division=0)),
              "f1": float(f1_score(targets, predictions, zero_division=0))}
    if scores is not None:
        result["roc_auc"] = float(roc_auc_score(targets, scores)) if len(np.unique(targets)) == 2 else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=ROOT / "ml/manifests/phone_labels.csv")
    parser.add_argument("--quality", type=Path, default=ROOT / "ml/artifacts/quality.joblib")
    parser.add_argument("--defect", type=Path, default=ROOT / "ml/artifacts/defect.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/phone_test.json")
    args = parser.parse_args()
    rows = read_rows(args.labels)
    if not 30 <= len(rows) <= 50:
        raise SystemExit("The separately labelled phone set must contain 30-50 images.")
    quality, defect = QualityModel(args.quality), DefectModel(args.defect)
    targets, predictions, defect_targets, defect_predictions, defect_scores, errors = [], [], [], [], [], []
    for row in rows:
        with Image.open(row["path"]) as image:
            image.load()
            _, issues, _ = quality.predict(image)
            decision = defect.predict(image)
        expected = [int(row[name]) for name in OUTPUTS]
        actual = [int(name in {issue["type"] for issue in issues}) for name in OUTPUTS]
        expected_defect, actual_defect = int(row["defect"]), int(decision["status"] == "detected")
        targets.append(expected); predictions.append(actual)
        defect_targets.append(expected_defect); defect_predictions.append(actual_defect)
        defect_scores.append(float(decision["confidence"]))
        if expected != actual or expected_defect != actual_defect:
            errors.append({"image": Path(row["path"]).name, "expected_quality": expected,
                           "predicted_quality": actual, "expected_defect": expected_defect,
                           "predicted_defect": actual_defect})
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    report = {"count": len(rows),
              "quality": {name: binary_metrics(targets[:, i], predictions[:, i]) for i, name in enumerate(OUTPUTS)},
              "defect": binary_metrics(np.asarray(defect_targets), np.asarray(defect_predictions), np.asarray(defect_scores)),
              "errors": errors[:30],
              "note": "Phone photos were not used for training, recipe choice, or thresholds."}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
