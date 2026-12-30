"""CPU-only patch feature extractor; inference loads local, verified weights."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

PATCH_SIZE = 224
PATCH_STRIDE = 224


def _starts(length: int) -> list[int]:
    if length <= PATCH_SIZE:
        return [0]
    positions = list(range(0, length - PATCH_SIZE + 1, PATCH_STRIDE))
    if positions[-1] != length - PATCH_SIZE:
        positions.append(length - PATCH_SIZE)
    return positions


def patch_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    if width < 1 or height < 1:
        raise ValueError("invalid_dimensions")
    return [(x, y, min(x + PATCH_SIZE, width), min(y + PATCH_SIZE, height))
            for y in _starts(height) for x in _starts(width)]


class ResNetPatchEncoder:
    def __init__(self, weights_path: Path, expected_sha256: str):
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing local ResNet-18 weights: {weights_path}")
        actual = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if actual != expected_sha256:
            raise ValueError("ResNet-18 weights checksum differs from training artifact")
        import torch
        from torchvision import models, transforms

        self.torch = torch
        self.transform = transforms.Compose([
            transforms.Resize((PATCH_SIZE, PATCH_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        network = models.resnet18(weights=None)
        network.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        network.fc = torch.nn.Identity()
        network.eval().requires_grad_(False)
        self.network = network.to("cpu")

    def encode(self, image: Image.Image, boxes: list[tuple[int, int, int, int]], batch_size: int = 16) -> np.ndarray:
        outputs = []
        rgb = image.convert("RGB")
        with self.torch.inference_mode():
            for start in range(0, len(boxes), batch_size):
                batch = self.torch.stack([self.transform(rgb.crop(box)) for box in boxes[start:start + batch_size]])
                outputs.append(self.network(batch).cpu().numpy())
        return np.concatenate(outputs).astype(np.float32)
