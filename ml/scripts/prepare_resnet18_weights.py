"""Explicit training-time download of official torchvision ResNet-18 weights."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from common import ROOT

OFFICIAL_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
OFFICIAL_SHA256 = "f37072fd"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "ml/artifacts/resnet18-f37072fd.pth")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
        if not digest.startswith(OFFICIAL_SHA256):
            raise SystemExit("Existing weights fail the official SHA-256 prefix check")
        print(f"Verified existing weights: {args.output} ({digest})")
        return
    temp = args.output.with_suffix(".partial")
    with urlopen(OFFICIAL_URL) as response, temp.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    digest = hashlib.sha256(temp.read_bytes()).hexdigest()
    if not digest.startswith(OFFICIAL_SHA256):
        temp.unlink()
        raise SystemExit("Downloaded weights fail the official SHA-256 prefix check")
    temp.replace(args.output)
    print(f"Saved {args.output} ({digest})")


if __name__ == "__main__":
    main()
