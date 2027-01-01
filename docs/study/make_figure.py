"""Export the same vector figure used in both teaching PDFs to SVG."""
from io import BytesIO
from pathlib import Path
import argparse

import pymupdf
from reportlab.pdfgen.canvas import Canvas

from atlas import circuit, HEIGHT
from layout import CHECKS, MISSING, PH, R, W, fonts


def export(path):
    fonts()
    stream = BytesIO()
    c = Canvas(stream, pagesize=(W, HEIGHT), pageCompression=1, invariant=1, initialFontName=R)
    c.setTitle('AIGIS 1.2.1 | Architecture v1.0')
    c.setAuthor('AIGIS research project')
    c.translate(0, HEIGHT - PH)
    circuit(c, W, HEIGHT)
    c.showPage()
    c.save()
    if CHECKS or MISSING:
        raise ValueError((CHECKS, MISSING))
    path.with_suffix('.pdf').write_bytes(stream.getvalue())
    with pymupdf.open(stream=stream.getvalue(), filetype='pdf') as document:
        svg = document[0].get_svg_image(text_as_path=1)
    idx = svg.index('>', svg.index('<svg '))
    svg = svg[:idx] + ' role="img" aria-labelledby="title description">' + (
        '<title id="title">AIGIS 1.2.1. Six stages of target prediction</title>'
        '<desc id="description">Canonical molecular structures lead to reference-ligand evidence, '
        'protein-aware candidates and molecule or library ranking. Balanced or Selective ranking '
        'yields ten targets per eligible molecule. Additional targets excludes recorded pairs before choosing up to ten supported hypotheses.</desc>'
    ) + svg[idx+1:]
    path.write_text(svg, encoding='utf8', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('architecture.svg'))
    export(parser.parse_args().out)
