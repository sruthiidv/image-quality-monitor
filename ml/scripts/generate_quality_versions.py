"""Deterministic, in-memory synthetic versions; generated images are not committed."""

from __future__ import annotations

from io import BytesIO
import hashlib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from common import config

VERSIONS = ("clean", "blur", "noise", "underexposed", "overexposed", "severe_degradation", "mixed_a", "mixed_b")


def strength_for(original_id: str, version: str) -> float:
    seed = config()["seed"]
    digest = hashlib.sha256(f"{seed}:{original_id}:{version}".encode()).digest()
    return 0.1 + (int.from_bytes(digest[:4], "big") / 2**32) * 0.9


def _noise(image: Image.Image, strength: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    noise = rng.normal(0, 4 + strength * 45, size=array.shape)
    return Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8))


def _compress(image: Image.Image, quality: int) -> Image.Image:
    stream = BytesIO()
    image.convert("RGB").save(stream, format="JPEG", quality=quality, subsampling=2)
    stream.seek(0)
    with Image.open(stream) as decoded:
        return decoded.convert("RGB")


def _block_damage(image: Image.Image, seed: int, scrambled: bool) -> Image.Image:
    rng = np.random.default_rng(seed)
    data = np.asarray(image.convert("RGB")).copy()
    height, width = data.shape[:2]
    for _ in range(3):
        block_w = max(8, min(width, round(width * rng.uniform(0.06, 0.16))))
        block_h = max(8, min(height, round(height * rng.uniform(0.06, 0.16))))
        x = int(rng.integers(0, max(1, width - block_w + 1)))
        y = int(rng.integers(0, max(1, height - block_h + 1)))
        block = data[y:y + block_h, x:x + block_w]
        if scrambled:
            data[y:y + block_h, x:x + block_w] = np.flip(block, axis=1)
        else:
            data[y:y + block_h, x:x + block_w] = 0
    return Image.fromarray(data)


def make_version(original: Image.Image, original_id: str, version: str,
                 strength_override: float | None = None) -> tuple[Image.Image, list[int], dict]:
    if version not in VERSIONS:
        raise ValueError(version)
    cfg = config()
    strength = strength_for(original_id, version) if strength_override is None else float(strength_override)
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    seed = int.from_bytes(hashlib.sha256(f"noise:{original_id}:{version}:{cfg['seed']}".encode()).digest()[:8], "big")
    image = original.convert("RGB")
    labels = [0, 0, 0, 0, 0]
    active = strength >= cfg["minimum_strength"]
    severe = strength >= cfg["severe_strength"]
    parameters = {"strength": round(strength, 6), "seed": seed}
    if version in ("blur", "mixed_a"):
        radius = 0.2 + 4 * strength
        image = image.filter(ImageFilter.GaussianBlur(radius))
        labels[0] = int(active)
        parameters["blur_radius"] = radius
    if version in ("noise", "mixed_a"):
        image = _noise(image, strength, seed)
        labels[1] = int(active)
        parameters["noise_sigma"] = 4 + strength * 45
    if version == "underexposed" or (version == "mixed_b" and int(hashlib.sha256(original_id.encode()).hexdigest(), 16) % 2 == 0):
        factor = 1 - 0.8 * strength
        image = ImageEnhance.Brightness(image).enhance(factor)
        labels[2] = int(active)
        parameters["brightness_factor"] = factor
    if version == "overexposed" or (version == "mixed_b" and "brightness_factor" not in parameters):
        factor = 1 + 1.4 * strength
        image = ImageEnhance.Brightness(image).enhance(factor)
        labels[3] = int(active)
        parameters["brightness_factor"] = factor
    if version in ("severe_degradation", "mixed_b"):
        quality = 8 if version == "severe_degradation" else max(8, round(85 - strength * 77))
        image = _compress(image, quality)
        labels[4] = int(version == "severe_degradation" or severe)
        parameters["jpeg_quality"] = quality
        if version == "severe_degradation":
            scrambled = bool(seed % 2)
            image = _block_damage(image, seed, scrambled)
            parameters["block_damage"] = "scrambled" if scrambled else "missing"
    if version != "clean" and severe:
        labels[4] = 1
    return image, labels, parameters
