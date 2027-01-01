"""Build, train or test the expanded five-output model on full DIV2K photos."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from itertools import groupby
import json

import joblib
from joblib import Parallel, delayed
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from common import ROOT, config, fingerprint, read_rows, write_rows
from expanded_quality_recipes import FIELDS, RECIPE_VERSION, manifest_rows, render
from train_quality_model import positive_scores
from app.ml.features import FEATURE_NAMES, FEATURE_VERSION, OUTPUTS, aggregate_scores, extract_quality_features


def photo_cases(versions, data):
    with Image.open(data / versions[0]["path"]) as source:
        original = source.convert("RGB")
    results = []
    for row in versions:
        image, target, patches = render(original, row)
        features, _ = extract_quality_features(image)
        results.append((row, features, target, patches))
        del image
    return results


def cases(rows, data, split, workers=1):
    selected = [row for row in rows if row["split"] == split]
    photos = [list(group) for _, group in groupby(selected, key=lambda row: row["original_id"])]
    print(f"{split}: extracting features with up to {min(workers, len(photos))} photo workers", flush=True)
    # Keep manifest order for reproducibility. Each thread returns only feature arrays and labels.
    with Parallel(n_jobs=workers, backend="threading", return_as="generator",
                  batch_size=1, pre_dispatch=workers) as pool:
        results = pool(delayed(photo_cases)(versions, data) for versions in photos)
        for index, photo in enumerate(results, 1):
            yield from photo
            if index % 25 == 0 or index == len(photos):
                print(f"{split}: processed {index}/{len(photos)} originals", flush=True)


def predictions(rows, data, split, estimators, workers):
    examples, scores, labels = [], [], []
    for row, features, target, _ in cases(rows, data, split, workers):
        scores.append(aggregate_scores(positive_scores(estimators, features)))
        labels.append(target)
        examples.append({"original_id": row["original_id"], "variant": row["variant"],
                         "damage": json.loads(row["damage"])})
    return examples, np.asarray(scores), np.asarray(labels)


def summarize(examples, scores, labels, thresholds):
    report = {}
    for index, issue in enumerate(OUTPUTS):
        truth = labels[:, index]
        pred = scores[:, index] >= thresholds[index]
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        families = {}
        errors = []
        clean_fp = 0
        for example, label, hit, score in zip(examples, truth, pred, scores[:, index]):
            if bool(label) != hit and len(errors) < 20:
                errors.append({**example, "expected": int(label), "detected": bool(hit), "score": float(score)})
            if example["variant"] == "clean" and hit:
                clean_fp += 1
            for recipe in example["damage"]:
                if recipe["issue"] == issue:
                    bucket = families.setdefault(recipe["family"], {}).setdefault(
                        recipe["level"], {"detected": 0, "missed": 0})
                    bucket["detected" if hit else "missed"] += 1
        report[issue] = dict(threshold=float(thresholds[index]), tn=int(tn), fp=int(fp),
                             fn=int(fn), tp=int(tp), clean_false_positives=clean_fp,
                             precision=float(precision_score(truth, pred, zero_division=0)),
                             recall=float(recall_score(truth, pred, zero_division=0)),
                             f1=float(f1_score(truth, pred, zero_division=0)),
                             by_family_and_strength=families, errors=errors)
    return report


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("manifest", "train", "test"))
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    parser.add_argument("--versions", type=Path, default=ROOT / "ml/manifests/quality_versions_expanded_full_photo.csv")
    parser.add_argument("--artifact", type=Path, default=ROOT / "ml/artifacts/quality_expanded_full_photo.joblib")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, joblib.cpu_count()),
                        help="Concurrent photo workers for train, validation and test feature extraction.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    originals = read_rows(args.manifest)
    splits = Counter(row["split"] for row in originals)
    if len({row["original_id"] for row in originals}) != len(originals):
        raise SystemExit("Original IDs must be unique across all splits.")
    if set(splits) != {"train", "validation", "test"}:
        raise SystemExit("Expected train, validation and test originals.")
    cfg = config()
    expected = manifest_rows(originals, cfg["seed"])
    if args.stage == "manifest":
        write_rows(args.versions, expected, FIELDS)
        print(f"Saved {len(expected)} variants for {dict(splits)} to {args.versions}")
        return
    rows = read_rows(args.versions)
    if rows != [{key: str(value) for key, value in row.items()} for row in expected]:
        raise SystemExit("Expanded variants differ from the current original split and recipe. Regenerate the manifest.")
    provenance = {
        "recipe_version": RECIPE_VERSION,
        "image_scope": "full_photo_native_resolution",
        "split_manifest_sha256": fingerprint(args.manifest),
        "version_manifest_sha256": fingerprint(args.versions),
    }
    report_stage = "validation" if args.stage == "train" else "test"
    report_path = args.report or ROOT / f"ml/reports/quality_expanded_full_photo_{report_stage}.json"
    if args.stage == "train":
        features, labels = [], []
        for _, values, _, patches in cases(rows, args.data, "train", args.workers):
            features.append(values)
            labels.append(patches)
        x_train, y_train = np.concatenate(features), np.concatenate(labels)
        estimators = []
        for index, issue in enumerate(OUTPUTS):
            if len(np.unique(y_train[:, index])) != 2:
                raise SystemExit(f"Training patches for {issue} need both labels.")
            print(f"Fitting {issue} on {len(x_train)} patches", flush=True)
            estimator = RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=4,
                                               class_weight="balanced_subsample", n_jobs=-1,
                                               random_state=cfg["seed"] + index)
            estimator.fit(x_train, y_train[:, index])
            estimator.n_jobs = 1
            estimators.append(estimator)
        examples, scores, labels = predictions(rows, args.data, "validation", estimators, args.workers)
        candidates = np.linspace(0.05, 0.95, 37)
        thresholds = [
            float(max(candidates, key=lambda threshold: (
                f1_score(labels[:, index], scores[:, index] >= threshold, zero_division=0), threshold)))
            for index in range(len(OUTPUTS))
        ]
        metadata = dict(provenance, model_version="quality-rf-expanded-full-photo-1", feature_version=FEATURE_VERSION,
                        feature_names=list(FEATURE_NAMES), outputs=list(OUTPUTS), thresholds=thresholds,
                        weights=cfg["weights"], acceptable_boundary=cfg["acceptable_boundary"],
                        seed=cfg["seed"], train_originals=splits["train"], training_patches=len(x_train),
                        validation_originals=splits["validation"], synthetic_training=True)
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimators": estimators, "metadata": metadata}, args.artifact)
        print(f"Saved {args.artifact}")
        save_report(report_path, dict(metadata=metadata,
                                      validation_metrics=summarize(examples, scores, labels, thresholds)))
    else:
        artifact = joblib.load(args.artifact)
        metadata = artifact["metadata"]
        if any(metadata.get(key) != value for key, value in provenance.items()):
            raise SystemExit("Test manifest or recipe differs from training.")
        examples, scores, labels = predictions(rows, args.data, "test", artifact["estimators"], args.workers)
        save_report(report_path, dict(metadata=metadata, test_originals=splits["test"],
                                      test_cases=len(examples),
                                      metrics=summarize(examples, scores, labels, metadata["thresholds"])))


if __name__ == "__main__":
    main()
