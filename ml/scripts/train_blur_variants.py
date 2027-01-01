"""Train and compare a DIV2K blur pilot using several synthetic blur families."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageFilter
from scipy.signal import fftconvolve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from common import ROOT, config, fingerprint, read_rows
from app.ml.features import FEATURE_NAMES, FEATURE_VERSION, extract_quality_features, patch_boxes
from app.ml.quality_model import QualityModel


FAMILIES = ('gaussian', 'motion', 'defocus', 'regional', 'camera_shake', 'mixed')
STRENGTHS = ((1.5, 3.0), (3.0, 6.0), (6.0, 12.0))


def convolve(image: Image.Image, kernel: np.ndarray) -> Image.Image:
    radius = kernel.shape[0] // 2
    rgb = np.asarray(image, dtype=np.float32)
    rgb = np.pad(rgb, ((radius, radius), (radius, radius), (0, 0)), mode='edge')
    filtered = fftconvolve(rgb, (kernel / kernel.sum())[..., None], mode='valid', axes=(0, 1))
    return Image.fromarray(np.rint(np.clip(filtered, 0, 255)).astype(np.uint8))


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert('RGB')


def variants(image: Image.Image, rng: np.random.Generator, index: int):
    yield 'clean', None, image, None
    yield 'clean_jpeg', None, jpeg(image, 65), None
    for offset, family in enumerate(FAMILIES):
        level = (index + offset) % len(STRENGTHS)
        strength = rng.uniform(*STRENGTHS[level])
        extent = int(np.ceil(strength))
        kernel = np.zeros((2 * extent + 1, 2 * extent + 1), dtype=np.float32)
        region = None
        if family in ('gaussian', 'regional'):
            blurred = image.filter(ImageFilter.GaussianBlur(strength))
            if family == 'regional':
                width, height = image.size
                boundary = round(width * rng.uniform(0.60, 0.75))
                if rng.integers(2):
                    region = (0, 0, boundary, height)
                else:
                    region = (width - boundary, 0, width, height)
                mask = Image.new('L', image.size)
                mask.paste(255, region)
                blurred = Image.composite(blurred, image, mask.filter(ImageFilter.GaussianBlur(12)))
        elif family in ('defocus', 'mixed'):
            y, x = np.ogrid[-extent:extent + 1, -extent:extent + 1]
            kernel[x * x + y * y <= strength * strength] = 1
            blurred = convolve(image, kernel)
            if family == 'mixed':
                noisy = np.asarray(blurred, dtype=np.float32) + rng.normal(0, 2, (*image.size[::-1], 3))
                blurred = jpeg(Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)), 65)
        else:
            angle = rng.uniform(0, np.pi)
            t = np.linspace(-strength, strength, 4 * extent + 1)
            bend = 0.35 * strength * np.sin(t / strength * np.pi) if family == 'camera_shake' else 0
            x = np.rint(t * np.cos(angle) - bend * np.sin(angle)).astype(int)
            y = np.rint(t * np.sin(angle) + bend * np.cos(angle)).astype(int)
            np.add.at(kernel, (np.clip(y, -extent, extent) + extent, np.clip(x, -extent, extent) + extent), 1)
            blurred = convolve(image, kernel)
        yield family, level, blurred, region


def patch_label(box, region) -> bool:
    left, _, right, _ = box
    overlap = max(0, min(right, region[2]) - max(left, region[0]))
    return overlap >= 0.5 * (right - left)


def examples(rows, data, seed, split):
    for index, row in enumerate(rows):
        rng = np.random.default_rng([seed, int(row['original_id'])])
        with Image.open(data / row['path']) as source:
            width = min(source.width, int(rng.integers(600, 961)))
            height = min(source.height, int(rng.integers(410, 711)))
            x = int(rng.integers(source.width - width + 1))
            y = int(rng.integers(source.height - height + 1))
            image = source.crop((x, y, x + width, y + height)).convert('RGB')
        boxes = patch_boxes(*image.size)
        for family, level, variant, region in variants(image, rng, index):
            features, _ = extract_quality_features(variant)
            label = int(level is not None)
            patches = [patch_label(box, region) if region else label for box in boxes]
            yield features, label, patches, family, level
        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            print(f'{split}: {index + 1}/{len(rows)} originals', flush=True)


def image_score(estimator, features):
    scores = estimator.predict_proba(features)[:, 1]
    return float(np.sort(scores)[-max(1, int(np.ceil(len(scores) * 0.1))):].mean())


def metrics(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                precision=precision_score(labels, predictions, zero_division=0),
                recall=recall_score(labels, predictions, zero_division=0),
                f1=f1_score(labels, predictions, zero_division=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'ml/data/div2k')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'ml/manifests/quality_originals.csv')
    parser.add_argument('--baseline', type=Path, default=ROOT / 'ml/artifacts/quality_blur_pilot.joblib')
    parser.add_argument('--output', type=Path, default=ROOT / 'ml/artifacts/quality_blur_variants.joblib')
    parser.add_argument('--report', type=Path, default=ROOT / 'ml/reports/quality_blur_variants.json')
    args = parser.parse_args()
    rows = read_rows(args.manifest)
    subsets = {split: [row for row in rows if row['split'] == split][:100]
               for split in ('train', 'validation', 'test')}
    if any(len(rows) != 100 for rows in subsets.values()):
        raise SystemExit('Expected 100 originals per split')
    baseline = QualityModel(args.baseline)
    if baseline.outputs != ('blur',):
        raise SystemExit('Baseline must be a blur-only artifact')
    seed = int(config()['seed'])
    features, labels = [], []
    for values, _, patches, _, _ in examples(subsets['train'], args.data, seed, 'train'):
        features.append(values)
        labels.extend(patches)
    estimator = RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=4,
                                       class_weight='balanced', n_jobs=-1, random_state=seed)
    estimator.fit(np.concatenate(features), labels)
    # Small images need only a few patches, so avoid dispatching 120 tree jobs per prediction.
    estimator.n_jobs = 1
    baseline.estimators[0].n_jobs = 1
    validation = [(label, image_score(estimator, values)) for values, label, _, _, _ in
                  examples(subsets['validation'], args.data, seed, 'validation')]
    truth, scores = np.asarray(validation).T
    threshold = float(max(np.linspace(0.10, 0.95, 35),
                          key=lambda t: (f1_score(truth, scores >= t, zero_division=0), t)))
    metadata = dict(model_version='quality-rf-blur-variants-1', feature_version=FEATURE_VERSION,
                    feature_names=list(FEATURE_NAMES), output='blur', threshold=threshold, seed=seed,
                    train_originals=100, training_patches=len(labels), validation_originals=100,
                    split_manifest_sha256=fingerprint(args.manifest), synthetic=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(estimator=estimator, metadata=metadata), args.output)
    print(f'Saved {args.output}', flush=True)
    test = [(label, family, level, image_score(estimator, values), image_score(baseline.estimators[0], values))
            for values, label, _, family, level in examples(subsets['test'], args.data, seed, 'test')]
    report = dict(metadata=metadata, validation=metrics(truth, scores >= threshold),
                  baseline_version=baseline.version, test_originals=100, test_images=len(test), test={})
    for name, column, cutoff in (('expanded', 3, threshold), ('baseline', 4, float(baseline.thresholds[0]))):
        report['test'][name] = dict(threshold=cutoff,
                                    overall=metrics([row[0] for row in test], [row[column] >= cutoff for row in test]),
                                    by_variant={family: metrics([row[0] for row in test if row[1] == family],
                                                                [row[column] >= cutoff for row in test if row[1] == family])
                                                for family in ('clean', 'clean_jpeg', *FAMILIES)})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved {args.report}')


if __name__ == '__main__':
    main()
