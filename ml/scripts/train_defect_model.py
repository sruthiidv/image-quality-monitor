"""Train a small patch classifier on screened DIV2K training originals only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ROOT, config, read_rows
from generate_defects import FAMILIES, MIN_VISIBLE_PIXELS, draw_defect, mask_pixels, seed_for
from generate_quality_versions import _compress, _noise
from app.ml.defect_model import DEFECT_FEATURE_VERSION
from app.ml.resnet_features import ResNetPatchEncoder, patch_boxes

NEGATIVES = ("clean", "blur", "noise", "dark", "bright", "compressed")


def negative_version(image: Image.Image, version: str, seed: int) -> Image.Image:
    if version == "clean":
        return image.convert("RGB")
    if version == "blur":
        return image.filter(ImageFilter.GaussianBlur(3))
    if version == "noise":
        return _noise(image, 0.65, seed)
    if version == "dark":
        return ImageEnhance.Brightness(image).enhance(0.35)
    if version == "bright":
        return ImageEnhance.Brightness(image).enhance(1.8)
    if version == "compressed":
        return _compress(image, 8)
    raise ValueError(version)


def load_split(manifest: Path, split: str) -> list[dict[str, str]]:
    rows = [row for row in read_rows(manifest) if row["split"] == split]
    if not rows:
        raise ValueError(f"No screened DIV2K {split} originals in {manifest}")
    return rows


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
    return threshold, {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "positive_images": int(labels.sum()), "negative_images": int(len(labels) - labels.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--div2k", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    parser.add_argument("--weights", type=Path, default=ROOT / "ml/artifacts/resnet18-f37072fd.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/artifacts/defect.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "ml/reports/defect_validation.json")
    args = parser.parse_args()
    train, validation = load_split(args.manifest, "train"), load_split(args.manifest, "validation")
    seed = int(config()["seed"])
    checksum = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    encoder = ResNetPatchEncoder(args.weights, checksum)
    vectors, labels, counts = [], [], {family: 0 for family in FAMILIES}
    for index, row in enumerate(train):
        with Image.open(args.div2k / row["path"]) as source:
            image = source.convert("RGB")
        boxes = patch_boxes(*image.size)
        family = FAMILIES[index % len(FAMILIES)]
        damaged, mask = draw_defect(image, family, seed_for(row["original_id"], family, seed))
        positive_boxes = [box for box in boxes if mask_pixels(mask, box) >= MIN_VISIBLE_PIXELS]
        if not positive_boxes:
            raise ValueError(f"No visible positive patch for {row['original_id']}")
        chosen = max(positive_boxes, key=lambda box: mask_pixels(mask, box))
        vectors.append(encoder.encode(damaged, [chosen])[0]); labels.append(1); counts[family] += 1
        clean_box = boxes[index % len(boxes)]
        vectors.append(encoder.encode(image, [clean_box])[0]); labels.append(0)
        negative_kind = NEGATIVES[1 + index % (len(NEGATIVES) - 1)]
        negative = negative_version(image, negative_kind, seed + index)
        vectors.append(encoder.encode(negative, [clean_box])[0]); labels.append(0)
        if (index + 1) % 25 == 0:
            print(f"Extracted training features: {index + 1}/{len(train)}", flush=True)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))
    classifier.fit(np.asarray(vectors), np.asarray(labels))
    image_labels, image_scores = [], []
    for index, row in enumerate(validation):
        with Image.open(args.div2k / row["path"]) as source:
            image = source.convert("RGB")
        boxes = patch_boxes(*image.size)
        family = FAMILIES[index % len(FAMILIES)]
        damaged, mask = draw_defect(image, family, seed_for(row["original_id"], family, seed))
        if not any(mask_pixels(mask, box) >= MIN_VISIBLE_PIXELS for box in boxes):
            raise ValueError(f"No visible validation defect for {row['original_id']}")
        for candidate, label in ((damaged, 1), (negative_version(image, NEGATIVES[index % len(NEGATIVES)], seed + index), 0)):
            scores = classifier.predict_proba(encoder.encode(candidate, boxes))[:, 1]
            image_scores.append(float(np.max(scores))); image_labels.append(label)
        if (index + 1) % 10 == 0:
            print(f"Scanned validation images: {index + 1}/{len(validation)}", flush=True)
    threshold, metrics = best_threshold(np.asarray(image_labels), np.asarray(image_scores))
    metadata = {
        "model_version": "defect-resnet18-1", "feature_version": DEFECT_FEATURE_VERSION,
        "image_threshold": threshold, "weights_file": args.weights.name, "weights_sha256": checksum,
        "weights_source": "torchvision ResNet18_Weights.IMAGENET1K_V1 (official PyTorch image classification weights)",
        "train_original_count": len(train), "validation_original_count": len(validation),
        "train_patch_count": len(labels), "positive_family_counts": counts,
        "negative_types": list(NEGATIVES), "minimum_visible_mask_pixels": MIN_VISIBLE_PIXELS,
        "seed": seed, "training_utc": datetime.now(timezone.utc).isoformat(),
        "limitation": "Defect supervision is synthetic DIV2K; MVTec AD and phone photos are external tests only.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.weights.resolve().parent != args.output.resolve().parent:
        raise ValueError("ResNet-18 weights must reside beside the classifier artifact for offline inference")
    joblib.dump({"classifier": classifier, "metadata": metadata}, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"metadata": metadata, "validation": metrics}, indent=2), encoding="utf-8")
    print(f"Saved {args.output} and {args.report}")


if __name__ == "__main__":
    main()
