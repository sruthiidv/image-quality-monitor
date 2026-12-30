"""Evaluate a frozen quality artifact on original-level test images once."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from common import ROOT, fingerprint, read_rows
from train_quality_model import cases, positive_scores
from app.ml.features import OUTPUTS, aggregate_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    parser.add_argument("--versions", type=Path, default=ROOT / "ml/manifests/quality_versions.csv")
    parser.add_argument("--artifact", type=Path, default=ROOT / "ml/artifacts/quality.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/quality_test.json")
    args = parser.parse_args()
    artifact = joblib.load(args.artifact)
    if artifact["metadata"]["split_manifest_sha256"] != fingerprint(args.manifest):
        raise SystemExit("Manifest differs from the frozen training split.")
    if artifact["metadata"]["version_manifest_sha256"] != fingerprint(args.versions):
        raise SystemExit("Version manifest differs from frozen training recipes.")
    if artifact["metadata"]["generation_config_sha256"] != fingerprint(ROOT / "ml/configs/quality-model.json"):
        raise SystemExit("Generation config differs from frozen training recipes.")
    scores, labels, examples = [], [], []
    for original_id, version, features, target, _ in cases(read_rows(args.manifest), args.data, "test"):
        scores.append(aggregate_scores(positive_scores(artifact["estimators"], features)))
        labels.append(target)
        examples.append({"original_id": original_id, "version": version})
    if not scores:
        raise SystemExit("No held-out test originals in manifest.")
    scores, labels = np.asarray(scores), np.asarray(labels)
    metrics = {}
    for index, name in enumerate(OUTPUTS):
        pred = scores[:, index] >= artifact["metadata"]["thresholds"][index]
        tn, fp, fn, tp = confusion_matrix(labels[:, index], pred, labels=[0, 1]).ravel()
        errors = [{**examples[i], "score": round(float(scores[i, index]), 4)} for i in range(len(examples)) if pred[i] != labels[i, index]]
        metrics[name] = {
            "support": int(labels[:, index].sum()), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": float(precision_score(labels[:, index], pred, zero_division=0)),
            "recall": float(recall_score(labels[:, index], pred, zero_division=0)),
            "f1": float(f1_score(labels[:, index], pred, zero_division=0)),
            "errors": errors[:20],
        }
    report = {"model_version": artifact["metadata"]["model_version"], "split_sha256": fingerprint(args.manifest),
              "originals": len(set(example["original_id"] for example in examples)), "versions": len(examples),
              "synthetic_training": True, "metrics": metrics}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
