"""Deterministic synthetic damage for the expanded DIV2K experiment."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from PIL import Image, ImageFilter

from app.ml.features import OUTPUTS, patch_boxes
from train_blur_variants import convolve, jpeg


RECIPE_VERSION = "div2k-expanded-full-photo-v1"
FAMILIES = (
    ("gaussian", "motion", "defocus", "regional", "camera_shake"),
    ("gaussian", "salt_and_pepper", "sensor_color"),
    ("darkening", "uneven_shadows", "color_preserving_low_light"),
    ("brightening", "highlight_clipping", "uneven_bright_regions"),
    ("heavy_jpeg", "missing_blocks", "scrambled_blocks", "compression_and_blocks"),
)
LEVELS = ("mild", "medium", "severe")
FIELDS = ["original_id", "path", "split", "variant", "seed", "damage"]


def manifest_rows(originals, seed):
    counts = {}
    rows = []
    for original in originals:
        split = original["split"]
        index = counts.get(split, 0)
        counts[split] = index + 1
        singles = []
        for offset, (issue, families) in enumerate(zip(OUTPUTS, FAMILIES)):
            slot = index + offset
            singles.append({
                "issue": issue,
                "family": families[slot % len(families)],
                "level": LEVELS[slot // len(families) % len(LEVELS)],
            })
        variants = [("clean", [])]
        variants.extend((recipe["issue"], [recipe]) for recipe in singles)
        variants.extend((("mixed_blur_noise", singles[:2]),
                         ("mixed_exposure_degradation", [singles[2 + index % 2], singles[4]])))
        for variant, damage in variants:
            key = f"{seed}:{original['original_id']}:{variant}"
            variant_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
            rows.append({**{field: original[field] for field in FIELDS[:3]},
                         "variant": variant, "seed": variant_seed, "damage": json.dumps(damage)})
    return rows


def _region(image, rng):
    width, height = image.size
    if rng.integers(2):
        end = max(1, round(width * rng.uniform(0.58, 0.78)))
        left = 0 if rng.integers(2) else width - end
        return left, 0, left + end, height
    end = max(1, round(height * rng.uniform(0.58, 0.78)))
    top = 0 if rng.integers(2) else height - end
    return 0, top, width, top + end


def _blend(image, changed, region):
    mask = Image.new("L", image.size)
    mask.paste(255, region)
    return Image.composite(changed, image, mask.filter(ImageFilter.GaussianBlur(12)))


def _blur(image, family, level, rng):
    low, high = ((1.5, 3), (3, 6), (6, 12))[level]
    strength = rng.uniform(low, high)
    if family in ("gaussian", "regional"):
        return image.filter(ImageFilter.GaussianBlur(strength))
    radius = int(np.ceil(strength))
    if family == "defocus":
        y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        kernel = (x*x + y*y <= strength*strength).astype(np.float32)
    else:
        kernel = np.zeros((2*radius + 1, 2*radius + 1), dtype=np.float32)
        angle = rng.uniform(0, np.pi)
        t = np.linspace(-strength, strength, 4*radius + 1)
        bend = 0.35 * strength * np.sin(np.pi*t/strength) if family == "camera_shake" else 0
        x = np.rint(t*np.cos(angle) - bend*np.sin(angle)).astype(int)
        y = np.rint(t*np.sin(angle) + bend*np.cos(angle)).astype(int)
        np.add.at(kernel, (np.clip(y, -radius, radius) + radius,
                           np.clip(x, -radius, radius) + radius), 1)
    return convolve(image, kernel)


def _noise(image, family, level, rng):
    pixels = np.asarray(image, dtype=np.float32)
    if family == "salt_and_pepper":
        draw = rng.random(pixels.shape[:2])
        fraction = (0.008, 0.025, 0.065)[level]
        pixels[draw < fraction/2] = 0
        pixels[draw > 1 - fraction/2] = 255
    else:
        sigma = (6, 15, 30)[level]
        noise = rng.standard_normal(pixels.shape, dtype=np.float32) * sigma
        if family == "sensor_color":
            noise *= (0.45 + 0.85 * np.sqrt(pixels / 255)) * np.array([1.15, 0.65, 1.35], dtype=np.float32)
        pixels += noise
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _exposure(image, family, level):
    pixels = np.asarray(image, dtype=np.float32) / 255
    if family == "color_preserving_low_light":
        # Scale channels together according to luminance, retaining RGB ratios.
        luma = pixels @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        pixels *= (0.35 + 0.65 * luma[..., None]) * (0.84, 0.66, 0.42)[level]
    elif family in ("darkening", "uneven_shadows"):
        pixels *= (0.72, 0.52, 0.30)[level]
    elif family == "highlight_clipping":
        white_point = (0.83, 0.69, 0.53)[level]
        pixels /= white_point
    else:
        pixels += (0.10, 0.21, 0.36)[level]
    return Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))


def _degrade(image, family, level, rng):
    if family in ("heavy_jpeg", "compression_and_blocks"):
        image = jpeg(image, (16, 9, 4)[level])
    if family == "heavy_jpeg":
        return image
    pixels = np.asarray(image).copy()
    height, width = pixels.shape[:2]
    scrambled = family == "scrambled_blocks" or (family == "compression_and_blocks" and rng.integers(2))
    for _ in range(level + 2):
        fraction = (0.10, 0.15, 0.21)[level] * rng.uniform(0.75, 1.25)
        w, h = max(1, int(width*fraction)), max(1, int(height*fraction))
        x, y = int(rng.integers(width-w+1)), int(rng.integers(height-h+1))
        tile = pixels[y:y+h, x:x+w]
        if scrambled:
            src_x, src_y = (x + width//2) % (width-w+1), (y + height//2) % (height-h+1)
            tile[:] = pixels[src_y:src_y+h, src_x:src_x+w].copy()
        else:
            tile[:] = 0
    return Image.fromarray(pixels)


def render(image, row):
    rng = np.random.default_rng(int(row["seed"]))
    recipes = json.loads(row["damage"])
    boxes = patch_boxes(*image.size)
    image_labels = np.zeros(len(OUTPUTS), dtype=np.int8)
    patch_labels = np.zeros((len(boxes), len(OUTPUTS)), dtype=np.int8)
    for recipe in recipes:
        issue, family, strength = recipe["issue"], recipe["family"], LEVELS.index(recipe["level"])
        column = OUTPUTS.index(issue)
        region = None
        if issue == "blur":
            changed = _blur(image, family, strength, rng)
        elif issue == "noise":
            changed = _noise(image, family, strength, rng)
        elif issue == "severe_degradation":
            changed = _degrade(image, family, strength, rng)
        else:
            changed = _exposure(image, family, strength)
        if family in ("regional", "uneven_shadows", "uneven_bright_regions"):
            region = _region(image, rng)
            changed = _blend(image, changed, region)
        image = changed
        image_labels[column] = 1
        if region is None:
            patch_labels[:, column] = 1
        else:
            left, top, right, bottom = region
            for index, (x1, y1, x2, y2) in enumerate(boxes):
                overlap = max(0, min(x2, right)-max(x1, left)) * max(0, min(y2, bottom)-max(y1, top))
                patch_labels[index, column] = 2*overlap >= (x2-x1)*(y2-y1)
    return image, image_labels, patch_labels
