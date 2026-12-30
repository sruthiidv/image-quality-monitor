"""Deterministic visible synthetic defects with pixel masks; never save source images."""

from __future__ import annotations

import hashlib
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FAMILIES = ("scratch", "branching_crack", "stain", "irregular_hole", "pasted_patch")
MIN_VISIBLE_PIXELS = 32


def seed_for(original_id: str, family: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{original_id}:{family}".encode()).digest()[:8], "big")


def mask_pixels(mask: Image.Image, box: tuple[int, int, int, int]) -> int:
    return int(np.count_nonzero(np.asarray(mask.crop(box))))


def draw_defect(original: Image.Image, family: str, seed: int) -> tuple[Image.Image, Image.Image]:
    if family not in FAMILIES:
        raise ValueError(family)
    rng = random.Random(seed)
    rgb = original.convert("RGB")
    width, height = rgb.size
    mask = Image.new("L", rgb.size, 0)
    painter = ImageDraw.Draw(mask)
    cx, cy = rng.randrange(width // 4, max(width // 4 + 1, 3 * width // 4)), rng.randrange(height // 4, max(height // 4 + 1, 3 * height // 4))
    high_contrast_color = (18, 18, 22) if sum(rgb.getpixel((cx, cy))) / 3 > 128 else (245, 245, 235)
    span = max(16, min(width, height) // 8)
    line_width = max(3, min(width, height) // 180)
    if family in ("scratch", "branching_crack"):
        points = [(cx - span, cy - span // 2)]
        for i in range(1, 6):
            points.append((cx - span + i * 2 * span // 5, cy - span // 2 + i * span // 5 + rng.randint(-span // 4, span // 4)))
        painter.line(points, fill=255, width=line_width, joint="curve")
        if family == "branching_crack":
            for point in points[1:5]:
                painter.line([point, (point[0] + rng.randint(-span // 2, span // 2), point[1] + rng.randint(span // 3, span))], fill=255, width=max(2, line_width // 2))
    else:
        vertices = []
        for i in range(12):
            angle = 2 * np.pi * i / 12
            radius = rng.uniform(span * 0.4, span)
            vertices.append((round(cx + np.cos(angle) * radius), round(cy + np.sin(angle) * radius)))
        painter.polygon(vertices, fill=255)
        if family == "irregular_hole":
            inner = [(round(cx + (x - cx) * 0.35), round(cy + (y - cy) * 0.35)) for x, y in vertices]
            painter.polygon(inner, fill=0)
    if family == "stain":
        mask = mask.filter(ImageFilter.GaussianBlur(max(1, span // 10)))
        overlay = Image.new("RGB", rgb.size, high_contrast_color)
        alpha = mask.point(lambda value: round(value * 0.75))
        result = Image.composite(overlay, rgb, alpha)
    elif family == "pasted_patch":
        shifted = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        shifted = Image.blend(shifted, Image.new("RGB", rgb.size, high_contrast_color), 0.65)
        result = Image.composite(shifted, rgb, mask)
    else:
        overlay = Image.new("RGB", rgb.size, high_contrast_color)
        result = Image.composite(overlay, rgb, mask)
    # Only changed pixels with visible RGB contrast can label a positive patch.
    difference = np.max(np.abs(np.asarray(result, dtype=np.int16) - np.asarray(rgb, dtype=np.int16)), axis=2)
    visible = (np.asarray(mask) > 16) & (difference >= 12)
    return result, Image.fromarray((visible.astype(np.uint8) * 255), "L")
