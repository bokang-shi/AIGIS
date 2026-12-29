"""Build the operator companion with the signed study guide's rendering code."""

from pathlib import Path
import argparse
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('AIGIS_OPERATOR_ROOT', HERE.parents[2])).resolve()
sys.path.insert(0, str(ROOT / 'docs/study'))
os.environ.setdefault('SOURCE_DATE_EPOCH', '1798502400')

from reportlab.pdfgen import canvas
import render
from layout import A4, CHECKS, MISSING, R, VERSION, fonts
import operations

TITLE = 'AIGIS v1.0 — Manager Cat’s Operator Companion'
PDF = 'AIGIS_v1.0_Manager_Cat_Operator_Companion.pdf'


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / PDF
    fonts()
    CHECKS.clear()
    MISSING.clear()
    pages = operations.pages()
    assert len(pages) == 12 and all(s.ch == 1 for s in pages)
    content = canvas.Canvas(str(out), pagesize=A4, pageCompression=1, invariant=1, lang='en-GB', initialFontName=R)
    content.setTitle(TITLE)
    content.setAuthor('AIGIS research project')
    content.setSubject('How to run and verify the authorised v' + VERSION + ' research workflows')
    content.setCreator('AIGIS study publications')
    content.showOutline()
    content.study_navigation = [
        ('Route map', 'page1'),
        ('Commands', 'page3'),
        ('Browser', 'page5'),
        ('Historical', 'page9'),
    ]
    render.CHAPTERS = [('Operator companion', '')]
    for n, s in enumerate(pages, 1):
        info = render.draw_sheet(content, s, n, len(pages), n, False, n == 1)
        print(*info)
    content.save()
    print(out.name, 'pages', len(pages), 'layout warnings', len(CHECKS), 'missing glyphs', len(MISSING))
    for warning in CHECKS:
        print(warning)
    if MISSING:
        print(sorted(MISSING))
    if CHECKS or MISSING:
        raise SystemExit('Review the layout and font warnings above.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    build(cli.parse_args().out)
