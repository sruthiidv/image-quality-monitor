"""Record all synthetic version recipes without storing generated image bytes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image

from common import ROOT, read_rows, write_rows
from generate_quality_versions import VERSIONS, make_version
from app.ml.features import OUTPUTS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--originals", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/manifests/quality_versions.csv")
    args = parser.parse_args()
    source_rows = read_rows(args.originals)
    if not source_rows:
        raise SystemExit("Create and review the original split manifest first.")
    rows = []
    # Transform parameters depend on ID and version, not pixels. A tiny placeholder
    # obtains the exact labels and parameters without materializing full images.
    placeholder = Image.new("RGB", (8, 8), "gray")
    for original in source_rows:
        if original["split"] == "excluded":
            continue
        for version in VERSIONS:
            _, labels, parameters = make_version(placeholder, original["original_id"], version)
            rows.append({"original_id": original["original_id"], "split": original["split"],
                         "source_path": original["path"], "version": version,
                         "parameters_json": json.dumps(parameters, sort_keys=True),
                         **dict(zip(OUTPUTS, labels))})
    write_rows(args.output, rows, list(rows[0]))
    print(f"Wrote {len(rows)} version records to {args.output}")


if __name__ == "__main__":
    main()
