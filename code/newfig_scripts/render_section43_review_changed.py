"""Render the compiled paper for visual QA; never overwrite existing images.

All raster output is confined to paper/figures and has the _changed suffix.
This renders pages only; it does not extract or modify document content.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--dpi", type=int, default=115)
    parser.add_argument("--pages", type=int, nargs="+", help="Optional one-based page numbers")
    args = parser.parse_args()
    if not args.tag.isalnum():
        raise ValueError("The tag must be alphanumeric.")
    root = Path(__file__).resolve().parents[2]
    paper = root / "paper"
    source = paper / "build_4_3" / "example_4_3_review.pdf"
    figures = paper / "figures"
    with pymupdf.open(source) as doc:
        indices = [p - 1 for p in args.pages] if args.pages else list(range(len(doc)))
        if any(i < 0 or i >= len(doc) for i in indices) or len(set(indices)) != len(indices):
            raise ValueError("Page numbers must be valid and unique.")
        paths = [
            figures / f"qa_section43_{args.tag}_page_{i + 1:02d}_changed.png"
            for i in indices
        ]
        if any(path.exists() for path in paths):
            raise FileExistsError("Use a fresh tag; QA images are never overwritten.")
        info = []
        for i, path in zip(indices, paths):
            page = doc[i]
            page.get_pixmap(dpi=args.dpi, alpha=False).save(path)
            info.append({"page": i + 1, "width_pt": page.rect.width,
                         "height_pt": page.rect.height, "png": str(path)})
    metadata = paper / "build_4_3" / f"render_metadata_{args.tag}.json"
    with metadata.open("x", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"pages": len(info), "metadata": str(metadata)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
