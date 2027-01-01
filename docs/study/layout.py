"""AIGIS study publications. Coordinates in points measured from the top."""

from __future__ import annotations

import io
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PW, PH = A4
M = 46
W = PW - M * 2
FOREST, JADE, SAGE, CELADON = '#173D2D', '#36785B', '#91AC87', '#E3EBE1'
FOG, SOFT, INK, GREY = '#F2F6F0', '#F8FAF7', '#202923', '#465B50'
SILVER, STONE, WHITE, WARN, WARM = '#BBCDC0', '#65756C', '#FFFFFF', '#913C34', '#FBF4F1'
R, B, C, Q, S = 'Carlito', 'CarlitoStrong', 'Cousine', 'StudyMath', 'StudyMathBold'
VERSION = '1.2.1'
BOOK = "Manager Cat's Complete Technical and Workflow Guide"
QUICK = 'Architecture and Workflow Reference'
STAGES = [
    'Molecular input and representation',
    'Molecular prediction and reference-ligand evidence',
    'Protein-aware candidate generation',
    'Evidence integration, candidate admission and ranking',
    'Pharmacological refinement and selectivity',
    'Ranked protein-target output',
]
CHAPTERS = [
    ('Orientation', 'Read a prediction as a research hypothesis'),
    ('Molecular input', 'From one parent structure to five views'),
    ('Reference evidence', 'How chemistry and protein relations interact'),
    ('Candidate generation', 'How 2,117 targets become 112 offers'),
    ('Admission and ranking', 'From competing offers to a ranked list'),
    ('Joint Prediction', 'What each additional molecule can change'),
    ('Selectivity and response', 'Separate a ranking decision from a response estimate'),
    ('Full human proteome', 'Trace the 20,429-protein search'),
    ('Delivery', 'Run, inspect and explain a prediction'),
    ('Training', 'Rebuild the evidence without leaking outcomes'),
    ('Benchmark interpretation', 'Choose the correct denominator and comparison'),
    ('Research history', 'Compare earlier methods and archived examples'),
    ('Reference material', 'Find the implementation and supporting evidence'),
    ('Additional targets', 'Recover eligible targets for known compounds'),
]
CHECKS, WIDTHS, MISSING = [], {}, set()


def fonts():
    if R in pm.getRegisteredFontNames():
        return
    root = Path(os.environ.get('AIGIS_STUDY_FONT_DIR', ROOT / 'src/aigis/gui/static/fonts'))
    from matplotlib import get_data_path

    mathdir = Path(get_data_path()) / 'fonts/ttf'
    for name, relative in [(R, 'carlito/Carlito-Regular'), (B, 'carlito/Carlito-Bold'), (C, 'cousine/Cousine-Regular')]:
        p = (root / relative).with_suffix('.ttf')
        if p.is_file():
            raw = str(p)
        else:
            from fontTools.ttLib import TTFont as OpenFont

            f = OpenFont(str(p.with_suffix('.woff2')), recalcTimestamp=False)
            f.flavor = None
            raw = io.BytesIO()
            f.save(raw)
            raw.seek(0)
        pm.registerFont(TTFont(name, raw))
    for name, src in ((Q, 'DejaVuSans.ttf'), (S, 'DejaVuSans-Bold.ttf')):
        pm.registerFont(TTFont(name, str(mathdir / src)))
    pm.registerFontFamily(R, normal=R, bold=B, italic=R, boldItalic=B)
    for font in (R, B, C, Q, S):
        WIDTHS[font] = pm.getFont(font).face.charWidths


def check_chars(txt, f):
    for ch in set(txt):
        if ord(ch) not in WIDTHS[f] and not ch.isspace():
            MISSING.add((f, ch))


def colour(c):
    return HexColor(c)


def rect(c, x, y, w, h, fill, edge=None, sw=0.65, radius=0):
    c.saveState()
    c.setFillColor(colour(fill))
    if edge:
        c.setStrokeColor(colour(edge))
        c.setLineWidth(sw)
    if radius:
        c.roundRect(x, PH - y - h, w, h, radius, fill=1, stroke=int(bool(edge)))
    else:
        c.rect(x, PH - y - h, w, h, fill=1, stroke=int(bool(edge)))
    c.restoreState()


def line(c, x, y, xx, yy, col=SILVER, sw=0.65, dash=()):
    c.saveState()
    c.setStrokeColor(colour(col))
    c.setLineWidth(sw)
    c.setDash(dash)
    c.line(x, PH - y, xx, PH - yy)
    c.restoreState()


def circ(c, x, y, r, fill, edge=None, sw=1):
    c.saveState()
    c.setFillColor(colour(fill))
    if edge:
        c.setStrokeColor(colour(edge))
        c.setLineWidth(sw)
    c.circle(x, PH - y, r, stroke=int(bool(edge)), fill=1)
    c.restoreState()


def poly(c, points, fill, edge=None, sw=1):
    c.saveState()
    path = c.beginPath()
    path.moveTo(points[0][0], PH - points[0][1])
    for x, y in points[1:]:
        path.lineTo(x, PH - y)
    path.close()
    c.setFillColor(colour(fill))
    if edge:
        c.setStrokeColor(colour(edge))
    c.setLineWidth(sw)
    c.drawPath(path, fill=1, stroke=int(bool(edge)))
    c.restoreState()


def arrow(c, x, y, xx, yy, col=JADE, sw=1.2, size=4.7, dash=()):
    a = math.atan2(yy - y, xx - x)
    dx, dy = size * math.cos(a), size * math.sin(a)
    line(c, x, y, xx - dx * 0.78, yy - dy * 0.78, col, sw, dash)
    poly(c, [(xx, yy), (xx - dx - dy * 0.52, yy - dy + dx * 0.52), (xx - dx + dy * 0.52, yy - dy - dx * 0.52)], col)


def text(c, x, y, s, f=R, size=11, col=INK, align='left', limit=None, floor=0.87):
    """y is the baseline from the page top."""
    if c is None:
        return
    check_chars(s, f)
    w = pm.stringWidth(s, f, size)
    if limit and w > limit:
        if limit / w < floor:
            CHECKS.append(('width', c.getPageNumber(), s, round(w, 1), round(limit, 1)))
        size *= limit / w
        w = limit
    left = x if align == 'left' else x - w if align == 'right' else x - w / 2
    if left < -0.01 or left + w > PW + 1 or y > PH:
        CHECKS.append(('bounds', c.getPageNumber(), s))
    c.setFillColor(colour(col))
    c.setFont(f, size)
    c.drawString(left, PH - y, s)


def small(c, x, y, s, col=JADE, limit=None):
    text(c, x, y, s.upper(), B, 9.7, col, 'left', limit)


def oldmark(c, x, y, h, inverse=False):
    """Reuse the project's approved shield vectors with their original colours."""
    path = ROOT / 'website/assets/brand' / ('aigis-mark-inverse.svg' if inverse else 'aigis-mark.svg')
    node = ET.fromstring(path.read_bytes())
    x0, y0, _w0, h0 = map(float, node.attrib['viewBox'].split())

    def walk(thing, style):
        style = {**style, **thing.attrib}
        kind = thing.tag.split('}')[-1]
        if kind in ('svg', 'g'):
            for child in thing:
                walk(child, style)
        elif kind in ('path', 'circle'):
            fill = style.get('fill', '#000000')
            stroke = style.get('stroke', 'none')
            if fill != 'none':
                c.setFillColor(colour(fill))
            if stroke != 'none':
                c.setStrokeColor(colour(stroke))
            c.setLineWidth(float(style.get('stroke-width', 1)))
            c.setLineCap({'round': 1, 'square': 2}.get(style.get('stroke-linecap'), 0))
            c.setLineJoin({'round': 1}.get(style.get('stroke-linejoin'), 0))
            options = {'fill': int(fill != 'none'), 'stroke': int(stroke != 'none')}
            if kind == 'circle':
                c.circle(*(float(style[k]) for k in ('cx', 'cy', 'r')), **options)
                return
            p = c.beginPath()
            digits = re.findall(r'[A-Z]|[-+]?\d+(?:\.\d+)?', style['d'])
            a = b = 0
            cmd = ''
            while digits:
                if digits[0].isalpha():
                    cmd = digits.pop(0)
                if cmd == 'Z':
                    p.close()
                    cmd = ''
                    continue
                val = [float(digits.pop(0)) for _ in range({'M': 2, 'L': 2, 'H': 1, 'V': 1, 'C': 6}[cmd])]
                if cmd == 'M':
                    a, b = val
                    p.moveTo(a, b)
                    cmd = 'L'
                elif cmd == 'C':
                    a, b = val[-2:]
                    p.curveTo(*val)
                else:
                    if cmd == 'H':
                        a = val[0]
                    elif cmd == 'V':
                        b = val[0]
                    else:
                        a, b = val
                    p.lineTo(a, b)
            c.drawPath(p, **options)

    c.saveState()
    c.translate(x, PH - y)
    c.scale(h / h0, -h / h0)
    c.translate(-x0, -y0)
    walk(node, {})
    c.restoreState()


def markup(s):
    parts = re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', s)
    out = []
    for p in parts:
        if p.startswith('**') and p.endswith('**'):
            out.append('<b>' + escape(p[2:-2]) + '</b>')
        elif p.startswith('`') and p.endswith('`'):
            out.append(f'<font name="{C}" size="93%">' + escape(p[1:-1]) + '</font>')
        else:
            out.append(escape(p))
    return ''.join(out).replace('\n', '<br/>')


def paragraph(c, x, y, w, s, f=R, z=12.4, lead=16.7, col=INK, align=0):
    if not s:
        return 0
    style = ParagraphStyle(
        'txt',
        fontName=f,
        fontSize=z,
        leading=lead,
        textColor=colour(col),
        alignment=align,
        allowWidows=1,
        allowOrphans=1,
        splitLongWords=1,
        spaceAfter=0,
        spaceBefore=0,
    )
    content = markup(s).replace('size="93%"', f'size="{round(z * 0.85, 2)}"')
    p = Paragraph(content, style)
    if c:
        for seg in p.frags:
            if hasattr(seg, 'text'):
                check_chars(seg.text, seg.fontName)
    _, h = p.wrap(w, 2000)
    if c:
        p.drawOn(c, x, PH - y - h)
    return h


@dataclass
class Block:
    run: object
    factor: float = 1
    kind: str = 'block'


@dataclass
class Sheet:
    ch: int
    title: str
    short: str
    lead: str
    source: str
    blocks: tuple
    label: str = ''
    anchor: str = ''


def page(ch, title, lead, source, *blocks, label='', short='', anchor=''):
    return Sheet(ch, title, short or title, lead, source, blocks, label, anchor)


def para(s, z=12.4, lead=16.7):
    return Block(lambda c, x, y, w, k: paragraph(c, x, y, w, s, z=z * k, lead=lead * k), kind='text')


def sub(title, desc='', smallhead=False):
    def draw(c, x, y, w, k):
        h = paragraph(
            c, x, y, w, title, B, (13.3 if smallhead else 15.1) * k, (15.5 if smallhead else 18.2) * k, FOREST
        )
        if desc:
            h += 3.5 * k + paragraph(c, x, y + h + 3.5 * k, w, desc, z=12.3 * k, lead=16.4 * k)
        return h

    return Block(draw, 1.06, 'sub')


def note(title, body, warn=False):
    def draw(c, x, y, w, k):
        t = paragraph(None, 0, 0, w - 30, body, z=11.9 * k, lead=15.3 * k)
        h = t + 37 * k
        if c:
            f = WARN if warn else FOREST
            rect(c, x, y, w, h, WARM if warn else FOG)
            rect(c, x, y, 2.9, h, WARN if warn else JADE)
            text(c, x + 14, y + 15.8 * k, title, B, 12.5 * k, f, limit=w - 30)
            paragraph(c, x + 14, y + 21.4 * k, w - 30, body, z=11.9 * k, lead=15.3 * k)
        return h

    return Block(draw, 1.0, 'note')


def mathbox(*lines, title='', caption='', mono=False):
    def draw(c, x, y, w, k):
        buffer = (19 if title else 3) * k
        step = (15.8 if mono else 20.3) * k
        height = buffer + len(lines) * step + 11 * k
        end = 0 if not caption else paragraph(None, 0, 0, w - 24, caption, z=11.3 * k, lead=14.9 * k) + 7 * k
        if c:
            rect(c, x, y, w, height + end, SOFT)
            line(c, x, y, x + w, y, JADE, 1.05)
            if title:
                small(c, x + 12, y + 14 * k, title, JADE, w - 24)
            for j, s in enumerate(lines):
                text(
                    c,
                    x + 12,
                    y + buffer + (j + 0.82) * step,
                    s,
                    C if mono else Q,
                    (10.1 if mono else 11.4) * k,
                    FOREST,
                    limit=w - 24,
                    floor=0.84,
                )
            if caption:
                paragraph(c, x + 12, y + height - 2 * k, w - 24, caption, z=11.3 * k, lead=14.9 * k, col=GREY)
        return height + end

    return Block(draw, 1.05, 'math')


def code(*lines, title='', caption=''):
    return mathbox(*lines, title=title, caption=caption, mono=True)


def table(widths, headers, rows, *, nums=(), strong=(), caption='', font=11.4, pad=5.1):
    """Wrapped columns with optional highlighted rows."""

    def draw(c, x, y, w, k):
        colwidth = [v * w / sum(widths) for v in widths]
        top = y
        for i, row in enumerate([headers, *rows]):
            if len(row) != len(widths):
                raise ValueError(row)
            f = B if i == 0 else R
            z = (font - 0.2 if i == 0 else font) * k
            lead = 1.24 * z
            hpad = 7
            vpad = pad * k
            gap = 2 * vpad
            if i == 0:
                gap += 1.5
            ht = [paragraph(None, 0, 0, d - 2 * hpad, str(s), f, z, lead) for s, d in zip(row, colwidth)]
            height = max(ht) + gap
            if c:
                fill = FOREST if i == 0 else CELADON if i - 1 in strong else WHITE if i % 2 else FOG
                rect(c, x, y, w, height, fill)
                if i and i - 1 in strong:
                    rect(c, x, y, 2.3, height, JADE)
                xx = x
                for j, (s, d, a) in enumerate(zip(row, colwidth, ht)):
                    col = WHITE if i == 0 else FOREST if j == 0 else INK
                    paragraph(
                        c,
                        xx + hpad,
                        y + (height - a) * 0.5 - 0.15,
                        d - 2 * hpad,
                        str(s),
                        f,
                        z,
                        lead,
                        col,
                        2 if j in nums else 0,
                    )
                    xx += d
                if i:
                    line(c, x, y + height, x + w, y + height, SILVER, 0.4)
            y += height
        if caption:
            y += 5 * k
            y += paragraph(c, x + 1, y, w - 2, caption, z=10.8 * k, lead=13.8 * k, col=GREY)
        return y - top

    return Block(draw, 1, 'table')


def columns(left, right, share=0.5):
    def draw(c, x, y, w, k):
        split = (w - 27) * share

        def side(items, xx, d):
            h = 0
            for i, v in enumerate(items):
                h += v.run(c, xx, y + h, d, k)
                if i < len(items) - 1:
                    h += 7 * k
            return h

        a = side(left, x, split)
        b = side(right, x + split + 27, w - split - 27)
        h = max(a, b)
        if c:
            line(c, x + split + 13.5, y, x + split + 13.5, y + h, SILVER)
        return h

    return Block(draw, 1, 'cols')


def figure(h, painter, caption=''):
    """Vector diagram with preserved aspect ratio in [0,W] x [0,h]."""

    def draw(c, x, y, w, k):
        scale = w / W
        if c:
            c.saveState()
            c.translate(x, PH - y)
            c.scale(scale, scale)
            c.translate(0, -PH)
            painter(c, W, h)
            c.restoreState()
        t = h * scale
        if caption:
            t += 5.4 * k
            t += paragraph(c, x, y + t, w, caption, z=11.3 * k, lead=14.6 * k, col=GREY)
        return t

    return Block(draw, 1, 'fig')


def flow(terms, cap=''):
    def painter(c, w, h):
        gap = 16
        n = len(terms)
        cell = (w - (n - 1) * gap) / n
        for i, (n1, n2) in enumerate(terms):
            xx = i * (cell + gap)
            rect(c, xx, 0, cell, 62, FOREST if i == n - 1 else FOG)
            text(c, xx + cell / 2, 26, n1, B, 14.9, WHITE if i == n - 1 else FOREST, 'center', cell - 12)
            text(c, xx + cell / 2, 44.5, n2, R, 10.8, WHITE if i == n - 1 else GREY, 'center', cell - 10)
            if i < len(terms) - 1:
                arrow(c, xx + cell + 2, 31, xx + cell + gap - 2, 31)

    return figure(62, painter, cap)
