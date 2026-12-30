"""Evaluate the frozen defect model once on held-out VisA test images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from common import ROOT, fingerprint, read_rows
from app.ml.defect_model import DefectModel


def metrics(labels: np.ndarray, scores: np.ndarray, predictions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {"support_good": int(np.sum(labels == 0)), "support_defective": int(np.sum(labels == 1)),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "false_alarms": int(fp),
            "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visa", type=Path, default=ROOT / "ml/data/visa")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/visa_split.csv")
    parser.add_argument("--artifact", type=Path, default=ROOT / "ml/artifacts/defect.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/defect_test.json")
    args = parser.parse_args()
    if args.report.exists():
        raise SystemExit(f"VisA test report already exists; preserve the one-time result: {args.report}")
    model = DefectModel(args.artifact)
    artifact = __import__("joblib").load(args.artifact)
    expected = artifact["metadata"]["split_manifest_sha256"]
    if fingerprint(args.manifest) != expected:
        raise ValueError("VisA split manifest changed after training")
    rows = [row for row in read_rows(args.manifest) if row["split"] == "test"]
    if not rows:
        raise SystemExit("No held-out VisA test images")
    categories = sorted({row["category"] for row in rows})
    by_category = {}
    all_labels, all_scores, all_predictions = [], [], []
    for category in categories:
        labels, scores, predictions, failures = [], [], [], []
        for row in (row for row in rows if row["category"] == category):
            with Image.open(args.visa / row["image"]) as source:
                image = source.convert("RGB")
            _, patch_scores = model.score_image(image)
            label = int(row["label"] == "defective")
            score = float(np.max(patch_scores))
            predicted = int(score >= model.threshold)
            labels.append(label); scores.append(score); predictions.append(predicted)
            if predicted != label:
                failures.append({"image": row["image"], "expected": row["label"],
                                 "predicted": "defective" if predicted else "good", "score": score})
        by_category[category] = {**metrics(np.asarray(labels), np.asarray(scores), np.asarray(predictions)),
                                 "failure_examples": failures[:20]}
        all_labels.extend(labels); all_scores.extend(scores); all_predictions.extend(predictions)
    report = {"model_version": model.version, "threshold_source": "VisA validation only",
              "manifest_sha256": expected, "categories": by_category,
              "overall": metrics(np.asarray(all_labels), np.asarray(all_scores), np.asarray(all_predictions)),
              "note": "Held-out VisA test images were used once after training and threshold selection."}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
