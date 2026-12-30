"""One quality feature and patch policy shared by training and inference."""

from __future__ import annotations

import math
import numpy as np
from PIL import Image

PATCH_SIZE = 512
PATCH_STRIDE = 256
MAX_PATCHES = 64
FEATURE_VERSION = "quality-patches-v1"
OUTPUTS = ("blur", "noise", "underexposure", "overexposure", "severe_degradation")
FEATURE_NAMES = (
    "luma_mean", "luma_std", "luma_p05", "luma_p50", "luma_p95",
    "dark_fraction", "bright_fraction", "laplacian_variance", "gradient_mean",
    "edge_fraction", "highpass_mad", "local_variance", "contrast",
    "saturation_mean", "entropy", "global_luma_mean", "global_dark_fraction",
    "global_bright_fraction", "width_log", "height_log", "aspect_ratio",
)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _global_features(image: Image.Image) -> tuple[float, float, float]:
    # A thumbnail is sufficient for global exposure; native pixels are retained for patches.
    thumb = image.copy()
    thumb.thumbnail((1024, 1024))
    luma = _luma(np.asarray(thumb.convert("RGB"), dtype=np.float32) / 255.0)
    return float(luma.mean()), float(np.mean(luma < 0.03)), float(np.mean(luma > 0.97))


def _starts(length: int) -> list[int]:
    if length <= PATCH_SIZE:
        return [0]
    starts = list(range(0, length - PATCH_SIZE + 1, PATCH_STRIDE))
    if starts[-1] != length - PATCH_SIZE:
        starts.append(length - PATCH_SIZE)
    return starts


def patch_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    boxes = [
        (x, y, min(x + PATCH_SIZE, width), min(y + PATCH_SIZE, height))
        for y in _starts(height) for x in _starts(width)
    ]
    if len(boxes) > MAX_PATCHES:
        indexes = np.linspace(0, len(boxes) - 1, MAX_PATCHES, dtype=int)
        boxes = [boxes[int(i)] for i in indexes]
    return boxes


def _patch_features(patch: Image.Image, global_values: tuple[float, float, float], size: tuple[int, int]) -> list[float]:
    rgb = np.asarray(patch.convert("RGB"), dtype=np.float32) / 255.0
    gray = _luma(rgb)
    # Neighbour computations avoid interpreting image boundaries as texture.
    if min(gray.shape) < 3:
        gray = np.pad(gray, ((0, max(0, 3 - gray.shape[0])), (0, max(0, 3 - gray.shape[1]))), mode="edge")
    core = gray[1:-1, 1:-1]
    north, south = gray[:-2, 1:-1], gray[2:, 1:-1]
    west, east = gray[1:-1, :-2], gray[1:-1, 2:]
    lap = north + south + west + east - 4 * core
    gx, gy = (east - west) / 2, (south - north) / 2
    gradient = np.sqrt(gx * gx + gy * gy)
    residual = core - (north + south + west + east) / 4
    bins = np.histogram(gray, bins=32, range=(0, 1))[0].astype(np.float64)
    bins /= max(bins.sum(), 1)
    nonzero = bins[bins > 0]
    entropy = float(-(nonzero * np.log2(nonzero)).sum())
    p05, p50, p95 = np.percentile(gray, [5, 50, 95])
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    width, height = size
    values = [
        gray.mean(), gray.std(), p05, p50, p95,
        np.mean(gray < 0.03), np.mean(gray > 0.97), lap.var(),
        gradient.mean(), np.mean(gradient > 0.08),
        np.median(np.abs(residual - np.median(residual))),
        np.mean((core - (north + south + west + east) / 4) ** 2),
        p95 - p05, saturation.mean(), entropy,
        *global_values, math.log1p(width), math.log1p(height), width / max(height, 1),
    ]
    result = [float(value) for value in values]
    if len(result) != len(FEATURE_NAMES) or not all(math.isfinite(v) for v in result):
        raise ValueError("non_finite_features")
    return result


def extract_quality_features(image: Image.Image) -> tuple[np.ndarray, dict[str, float | int]]:
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("invalid_dimensions")
    globals_ = _global_features(image)
    rows = [_patch_features(image.crop(box), globals_, image.size) for box in patch_boxes(width, height)]
    stats = {
        "width": width, "height": height, "brightness_mean": round(globals_[0], 5),
        "dark_fraction": round(globals_[1], 5), "bright_fraction": round(globals_[2], 5),
        "sharpness_laplacian_variance": round(float(np.mean([row[7] for row in rows])), 6),
        "patch_count": len(rows),
    }
    return np.asarray(rows, dtype=np.float32), stats


def aggregate_scores(patch_scores: np.ndarray) -> np.ndarray:
    """Aggregate N x 5 patch scores into the documented image-level policy."""
    scores = np.asarray(patch_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != len(OUTPUTS) or scores.shape[0] == 0:
        raise ValueError("invalid_patch_scores")
    top_count = max(1, math.ceil(scores.shape[0] * 0.1))
    output = np.empty(len(OUTPUTS), dtype=np.float64)
    for index in range(len(OUTPUTS)):
        column = scores[:, index]
        output[index] = (np.sort(column)[-top_count:].mean() if index in (0, 1, 4) else column.mean())
    if not np.isfinite(output).all():
        raise ValueError("non_finite_scores")
    return output
