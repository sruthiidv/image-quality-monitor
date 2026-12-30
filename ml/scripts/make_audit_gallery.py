"""Build a local gallery of the 900 DIV2K originals for manual clean-image review."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
from urllib.parse import quote

from common import ROOT, read_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=ROOT / "ml/manifests/quality_audit.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/div2k_audit.html")
    args = parser.parse_args()
    rows = read_rows(args.audit)
    if not rows:
        raise SystemExit("Run inspect_div2k.py before building the audit gallery.")
    cards = []
    for row in rows:
        path = quote(row["path"].replace("\\", "/"), safe="/")
        cards.append(f'<article><img loading="lazy" src="../data/div2k/{path}" alt="Original {escape(row["original_id"])}">'
                     f'<strong>{escape(row["original_id"])}</strong><small>brightness {escape(row["luma_mean"])} · '
                     f'sharpness {escape(row["sharpness_proxy"])}</small></article>')
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>DIV2K original audit</title>
<style>body{font:14px system-ui;margin:24px;background:#edf2f4;color:#142330}p{max-width:760px;line-height:1.5}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:15px}
article{padding:10px;background:white;border-radius:10px}img{width:100%;height:180px;object-fit:contain;background:#e5eaec}
strong,small{display:block;margin-top:7px}small{color:#53656f}</style>
<h1>DIV2K original audit</h1><p>Review each image for existing blur, noise, or poor exposure. Record keep/exclude, reason,
and reviewer in quality_audit.csv before splitting. This gallery is local and contains no copied dataset images.</p><main>''' + "".join(cards) + "</main></html>"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"Open {args.output} locally, then fill the audit CSV.")


if __name__ == "__main__":
    main()
