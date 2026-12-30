"""Train the five-output quality baseline without touching the held-out test split."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import numpy as np
import joblib
from PIL import Image
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from common import ROOT, config, fingerprint, read_rows
from generate_quality_versions import VERSIONS, make_version
from app.ml.features import FEATURE_NAMES, FEATURE_VERSION, OUTPUTS, aggregate_scores, extract_quality_features


def cases(rows: list[dict], data_root: Path, split: str):
    selected = [row for row in rows if row["split"] == split]
    completed = 0
    for row in selected:
        path = data_root / row["path"]
        with Image.open(path) as source:
            source.load()
            for version in VERSIONS:
                image, labels, parameters = make_version(source, row["original_id"], version)
                features, _ = extract_quality_features(image)
                yield row["original_id"], version, features, np.asarray(labels, dtype=int), parameters
        completed += 1
        if completed % 25 == 0 or completed == len(selected):
            print(f"{split}: processed {completed}/{len(selected)} originals", flush=True)


def positive_scores(estimators, features: np.ndarray) -> np.ndarray:
    return np.column_stack([
        estimator.predict_proba(features)[:, list(estimator.classes_).index(1)]
        if 1 in estimator.classes_ else np.zeros(len(features), dtype=float)
        for estimator in estimators
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    parser.add_argument("--versions", type=Path, default=ROOT / "ml/manifests/quality_versions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/artifacts/quality.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/quality_validation.json")
    args = parser.parse_args()
    rows = read_rows(args.manifest)
    version_rows = read_rows(args.versions)
    if not rows or not any(row["split"] == "train" for row in rows) or not any(row["split"] == "validation" for row in rows):
        raise SystemExit("Manifest needs DIV2K train and validation originals.")
    expected_versions = 8 * len(rows)
    if len(version_rows) != expected_versions:
        raise SystemExit("Synthetic version manifest is missing or incomplete.")
    cfg = config()
    print("Extracting training features and fitting five Random Forest outputs...", flush=True)
    train_features, train_labels = [], []
    train_cases = 0
    for _, _, features, labels, _ in cases(rows, args.data, "train"):
        train_features.append(features)
        train_labels.append(np.repeat(labels.reshape(1, -1), len(features), axis=0))
        train_cases += 1
    x_train = np.concatenate(train_features)
    y_train = np.concatenate(train_labels)
    estimators = []
    for index, name in enumerate(OUTPUTS):
        if len(np.unique(y_train[:, index])) != 2:
            raise SystemExit(f"Output {name} lacks positive or negative training examples.")
        model = RandomForestClassifier(
            n_estimators=120, max_depth=16, min_samples_leaf=4,
            class_weight="balanced_subsample", n_jobs=1, random_state=cfg["seed"] + index,
        )
        model.fit(x_train, y_train[:, index])
        estimators.append(model)
    validation_scores, validation_labels = [], []
    print("Selecting issue thresholds using DIV2K validation only...", flush=True)
    for _, _, features, labels, _ in cases(rows, args.data, "validation"):
        validation_scores.append(aggregate_scores(positive_scores(estimators, features)))
        validation_labels.append(labels)
    scores = np.asarray(validation_scores)
    labels = np.asarray(validation_labels)
    thresholds, cutoffs, metrics = [], [], {}
    for index, name in enumerate(OUTPUTS):
        candidates = np.linspace(0.1, 0.9, 33)
        values = [(f1_score(labels[:, index], scores[:, index] >= threshold, zero_division=0), threshold) for threshold in candidates]
        _, threshold = max(values, key=lambda pair: (pair[0], pair[1]))
        predictions = scores[:, index] >= threshold
        thresholds.append(float(threshold))
        cutoffs.append([float(min(0.95, threshold + (1 - threshold) / 3)), float(min(0.99, threshold + 2 * (1 - threshold) / 3))])
        metrics[name] = {
            "threshold": float(threshold), "support": int(labels[:, index].sum()),
            "precision": precision_score(labels[:, index], predictions, zero_division=0),
            "recall": recall_score(labels[:, index], predictions, zero_division=0),
            "f1": f1_score(labels[:, index], predictions, zero_division=0),
        }
    metadata = {
        "model_version": cfg["model_version"], "feature_version": FEATURE_VERSION,
        "feature_names": list(FEATURE_NAMES), "outputs": list(OUTPUTS),
        "thresholds": thresholds, "severity_cutoffs": cutoffs, "weights": cfg["weights"],
        "acceptable_boundary": cfg["acceptable_boundary"],
        "seed": cfg["seed"], "split_manifest_sha256": fingerprint(args.manifest),
        "version_manifest_sha256": fingerprint(args.versions),
        "generation_config_sha256": fingerprint(ROOT / "ml/configs/quality-model.json"),
        "training_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "training_cases": train_cases, "training_patches": int(len(x_train)),
        "dataset": "All 900 DIV2K public HR originals (800 train release + 100 validation release), resplit by original ID without screening",
        "limitation": "Quality damage is synthetic; some original photos may already have quality problems, so clean labels can be noisy. Phone-photo generalization must be measured separately.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"estimators": estimators, "metadata": metadata}, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"metadata": metadata, "validation_metrics": metrics}, indent=2, default=float), encoding="utf-8")
    print(f"Saved {args.output} and {args.report}")


if __name__ == "__main__":
    main()
