"""Fit a balanced VisA patch classifier; select image threshold on validation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ROOT, fingerprint, read_rows
from app.ml.defect_model import DEFECT_FEATURE_VERSION
from app.ml.resnet_features import ResNetPatchEncoder, patch_boxes

SEED = 20261230
MIN_MASK_PIXELS = 32
MAX_PATCHES_PER_IMAGE = 4


def mask_counts(mask: Image.Image, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    pixels = np.asarray(mask)
    if pixels.ndim == 3:
        pixels = np.any(pixels != 0, axis=2)
    else:
        pixels = pixels != 0
    return np.asarray([np.count_nonzero(pixels[top:bottom, left:right])
                       for left, top, right, bottom in boxes])


def positive_patch_indices(mask: Image.Image, boxes: list[tuple[int, int, int, int]]) -> list[int]:
    return np.flatnonzero(mask_counts(mask, boxes) >= MIN_MASK_PIXELS).tolist()


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    candidates = np.unique(np.concatenate(([0.0, 1.0], scores)))
    ranked = []
    for threshold in candidates:
        predictions = scores >= threshold
        ranked.append((f1_score(labels, predictions, zero_division=0),
                       recall_score(labels, predictions, zero_division=0),
                       -float(threshold), float(threshold)))
    _, _, _, threshold = max(ranked)
    predictions = scores >= threshold
    return threshold, {"precision": float(precision_score(labels, predictions, zero_division=0)),
                       "recall": float(recall_score(labels, predictions, zero_division=0)),
                       "f1": float(f1_score(labels, predictions, zero_division=0)),
                       "positive_images": int(labels.sum()), "negative_images": int(len(labels) - labels.sum())}


def load_rows(manifest: Path, split: str) -> list[dict[str, str]]:
    rows = [row for row in read_rows(manifest) if row["split"] == split]
    if not rows:
        raise ValueError(f"No VisA {split} images in {manifest}")
    return rows


def sample_boxes(row: dict, root: Path, rng: np.random.Generator) -> list[tuple[int, int, int, int]]:
    with Image.open(root / row["image"]) as source:
        boxes = patch_boxes(*source.size)
    if row["label"] == "good":
        picks = rng.choice(len(boxes), size=min(MAX_PATCHES_PER_IMAGE, len(boxes)), replace=False)
        return [boxes[int(index)] for index in picks]
    with Image.open(root / row["mask"]) as source:
        if source.size != (boxes[-1][2], boxes[-1][3]):
            raise ValueError(f"Mask size mismatch: {row['mask']}")
        positive = positive_patch_indices(source, boxes)
    if not positive:
        raise ValueError(f"No visibly masked patch in {row['mask']}")
    picks = rng.choice(positive, size=min(MAX_PATCHES_PER_IMAGE, len(positive)), replace=False)
    return [boxes[int(index)] for index in picks]


def image_score(row: dict, root: Path, encoder: ResNetPatchEncoder, classifier) -> float:
    with Image.open(root / row["image"]) as source:
        image = source.convert("RGB")
    features = encoder.encode(image, patch_boxes(*image.size))
    return float(np.max(classifier.predict_proba(features)[:, 1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visa", type=Path, default=ROOT / "ml/data/visa")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/visa_split.csv")
    parser.add_argument("--weights", type=Path, default=ROOT / "ml/artifacts/resnet18-f37072fd.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/artifacts/defect.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/defect_validation.json")
    args = parser.parse_args()
    train, validation = load_rows(args.manifest, "train"), load_rows(args.manifest, "validation")
    checksum = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    encoder = ResNetPatchEncoder(args.weights, checksum)
    rng = np.random.default_rng(SEED)
    features_by_label: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for index, row in enumerate(train):
        boxes = sample_boxes(row, args.visa, rng)
        with Image.open(args.visa / row["image"]) as source:
            vectors = encoder.encode(source, boxes)
        features_by_label[int(row["label"] == "defective")].extend(vectors)
        if (index + 1) % 100 == 0:
            print(f"Extracted VisA training patches: {index + 1}/{len(train)}", flush=True)
    count = min(len(features_by_label[0]), len(features_by_label[1]))
    if count < 100:
        raise SystemExit("Too few good or masked defective VisA training patches")
    good = rng.choice(len(features_by_label[0]), size=count, replace=False)
    defective = rng.choice(len(features_by_label[1]), size=count, replace=False)
    vectors = np.asarray([features_by_label[0][i] for i in good] + [features_by_label[1][i] for i in defective])
    labels = np.asarray([0] * count + [1] * count)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))
    classifier.fit(vectors, labels)
    validation_labels, validation_scores = [], []
    for index, row in enumerate(validation):
        validation_labels.append(int(row["label"] == "defective"))
        validation_scores.append(image_score(row, args.visa, encoder, classifier))
        if (index + 1) % 100 == 0:
            print(f"Scanned VisA validation images: {index + 1}/{len(validation)}", flush=True)
    threshold, metrics = best_threshold(np.asarray(validation_labels), np.asarray(validation_scores))
    metadata = {"model_version": "defect-visa-resnet18-1", "feature_version": DEFECT_FEATURE_VERSION,
                "image_threshold": threshold, "weights_file": args.weights.name, "weights_sha256": checksum,
                "weights_source": "torchvision ResNet18_Weights.IMAGENET1K_V1 (official PyTorch weights)",
                "source_dataset": "VisA", "categories": sorted({row["category"] for row in train}),
                "seed": SEED, "split_manifest_sha256": fingerprint(args.manifest),
                "train_images": len(train), "validation_images": len(validation),
                "balanced_patches_per_class": count, "positive_mask_pixels_min": MIN_MASK_PIXELS,
                "training_utc": datetime.now(timezone.utc).isoformat(),
                "limitation": "Defect detection learned from VisA's 12 object types and may be unreliable elsewhere."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.weights.resolve().parent != args.output.resolve().parent:
        raise ValueError("ResNet-18 weights must reside beside the classifier artifact for offline inference")
    joblib.dump({"classifier": classifier, "metadata": metadata}, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"metadata": metadata, "validation": metrics}, indent=2), encoding="utf-8")
    print(f"Saved {args.output} and {args.report}")


if __name__ == "__main__":
    main()
