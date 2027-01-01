"""Build both AIGIS study PDFs from the text and diagrams in this directory."""

import argparse
import os
from importlib import import_module
from pathlib import Path

from render import build

CHAPTER_FILES = [
    'start',
    'molecular',
    'evidence',
    'nomination',
    'placement',
    'library',
    'selective',
    'proteome',
    'delivery',
    'training',
    'measure',
    'research',
    'appendix',
    'recovery',
]
GUIDE = 'AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf'
REFERENCE = 'AIGIS_v1.2.1_Architecture_and_Workflow_Reference.pdf'


def chapters(parts):
    sheets = []
    for i, name in enumerate(CHAPTER_FILES, 1):
        if not parts or i in parts:
            group = import_module(name).sheets()
            assert all(page.ch == i for page in group), name
            sheets.extend(group)
    return sheets


if __name__ == '__main__':
    # Use the date of the research edition in the PDF metadata by default.
    os.environ.setdefault('SOURCE_DATE_EPOCH', '1798761600')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        '--chapters', type=int, nargs='+', choices=range(1, len(CHAPTER_FILES) + 1), help='Build a chapter proof'
    )
    mode.add_argument('--quick', action='store_true', help='Build the short reference only')
    cli.add_argument('--verbose', action='store_true')
    args = cli.parse_args()
    failed = False
    todo = []
    if not args.quick:
        filename = 'AIGIS_study_chapter_proof.pdf' if args.chapters else GUIDE
        todo.append((filename, chapters(args.chapters), False))
    if not args.chapters:
        import quick

        todo.append((REFERENCE, quick.sheets(), True))
    for filename, pages, quick_run in todo:
        data, checks, missing = build(args.out / filename, pages, quick_run)
        if args.verbose:
            for row in data:
                print(*row)
        failed = failed or bool(checks or missing)
    if failed:
        raise SystemExit('Review the layout and character warnings above.')
