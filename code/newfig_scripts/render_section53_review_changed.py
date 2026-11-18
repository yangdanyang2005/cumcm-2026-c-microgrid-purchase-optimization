"""Render section 5.3 for layout review without overwriting any existing image.

All generated PNGs stay in paper/figures and end in _changed.
This script renders pages only; it does not extract document content.
"""
from pathlib import Path
import argparse
import pymupdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    parser.add_argument('--pages', nargs='+', type=int, required=True)
    args = parser.parse_args()
    if not args.tag.isalnum():
        raise ValueError('Use an alphanumeric tag.')
    root = Path(__file__).resolve().parents[2]
    source = root / 'paper/build_5_3/example_5_3_review.pdf'
    figures = root / 'paper/figures'
    outputs = [figures / f'qa_section53_{args.tag}_page_{p:02d}_changed.png'
               for p in args.pages]
    if len(set(args.pages)) != len(args.pages) or any(p.exists() for p in outputs):
        raise FileExistsError('Use unique pages and a fresh tag; images are never overwritten.')
    with pymupdf.open(source) as doc:
        if any(p < 1 or p > len(doc) for p in args.pages):
            raise ValueError('Page number outside document.')
        for page_number, output in zip(args.pages, outputs):
            doc[page_number - 1].get_pixmap(dpi=120, alpha=False).save(output)
            print(output)


if __name__ == '__main__':
    main()
