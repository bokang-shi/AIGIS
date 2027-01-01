"""Book navigation, page composition and preflight checks."""

import math
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfgen import canvas

from layout import (
    BOOK,
    CELADON,
    CHAPTERS,
    CHECKS,
    FOREST,
    GREY,
    INK,
    JADE,
    MISSING,
    PH,
    PW,
    QUICK,
    SAGE,
    SILVER,
    SOFT,
    VERSION,
    WHITE,
    B,
    C,
    M,
    R,
    W,
    arrow,
    circ,
    fonts,
    line,
    note,
    oldmark,
    paragraph,
    poly,
    rect,
    text,
)


def cat(c, x, y, k=1.0, col=JADE):
    """The reader's study mark. Kept separate from the AIGIS shield."""

    def local(xx, yy):
        return (x + xx * k, y + yy * k)

    for a, b in zip(
        [(2, 12), (2, 0), (10, 5), (17, 5), (24, 0), (24, 12), (21, 19), (13, 22), (6, 19)],
        [(2, 0), (10, 5), (17, 5), (24, 0), (24, 12), (21, 19), (13, 22), (6, 19), (2, 12)],
    ):
        line(c, *local(*a), *local(*b), col, 1.25 * k)
    for xx in [8.5, 17.5]:
        circ(c, *local(xx, 11), 1 * k, col)
    poly(c, [local(11, 13.5), local(15, 13.5), local(13, 15.5)], col)
    for s in [-1, 1]:
        for offset in [0, 3]:
            line(c, *local(13 + 7 * s, 13 + offset), *local(13 + 16 * s, 12 + 1.8 * offset), col, 0.9 * k)


def cover(c, n):
    c.bookmarkPage('front')
    c.addOutlineEntry('AIGIS v1.2.1', 'front')
    rect(c, 0, 0, PW, PH, SOFT)
    oldmark(c, M - 5, 38, 58)
    text(c, M + 54, 77, 'AIGIS', B, 27, FOREST)
    text(c, PW - M, 63, 'SOFTWARE RELEASE', B, 11.5, FOREST, 'right')
    text(c, PW - M, 80, 'v' + VERSION, C, 10.6, JADE, 'right')
    line(c, M, 114, PW - M, 114, JADE, 1)
    cat(c, M + 2, 152, 0.9)
    text(c, M + 40, 171, 'MANAGER CAT’S', B, 15.7, JADE)
    text(c, M - 2, 239, 'Complete Technical', B, 53, FOREST, limit=W + 1)
    text(c, M - 2, 295, 'and Workflow Guide', B, 53, FOREST, limit=W + 1)
    text(c, M + 1, 343, 'AIGIS v1.2.1', B, 21.4, JADE)
    text(c, M + 1, 371, 'Association-Informed Graph Integration and Scoring', R, 15.3, GREY)
    # A molecule, packed bit views, a directed evidence graph and a final rank.
    rect(c, 0, 416, PW, 273, FOREST)
    y = 550
    x = 99
    points = [
        (x + 39 * math.cos(math.radians(30 + 60 * i)), y + 39 * math.sin(math.radians(30 + 60 * i))) for i in range(6)
    ]
    for i, (a, b) in enumerate(zip(points, points[1:] + points[:1])):
        line(c, *a, *b, WHITE, 2)
        if i in (0, 2, 4):
            a1 = (x + (a[0] - x) * 0.81, y + (a[1] - y) * 0.81)
            b1 = (x + (b[0] - x) * 0.81, y + (b[1] - y) * 0.81)
            line(c, *a1, *b1, SAGE, 1.35)
    line(c, *points[4], x, y - 68, WHITE, 1.8)
    text(c, x, y - 76, 'OH', B, 13.5, WHITE, 'center')
    arrow(c, 147, y, 175, y, SAGE, 1.2, 6)
    for i, bits in enumerate(['0011010011', '1011010100', '1110100100', '0100110101', '0110011000']):
        for j, b in enumerate(bits):
            rect(c, 186 + j * 10, y - 26 + i * 11, 7.4, 7.4, WHITE if b == '1' else '#3C604C')
    arrow(c, 296, y, 319, y, SAGE, 1.2, 6)
    locus = [(335, 547), (374, 492), (400, 566), (371, 613), (435, 527), (339, 596)]
    for i, j in [(0, 1), (0, 3), (0, 2), (1, 2), (1, 4), (2, 4), (3, 2), (5, 3), (5, 0)]:
        line(c, *locus[i], *locus[j], SAGE, 1.4)
    for i, (xx, yy) in enumerate(locus):
        circ(c, xx, yy, 9 if i == 2 else 6.5, WHITE if i in (2, 4) else SAGE, FOREST, 1.5)
    arrow(c, 448, y, 468, y, SAGE, 1.2, 6)
    for i, length in enumerate([59, 53, 48, 39, 31, 27, 24, 16, 12, 10]):
        rect(c, 483, y - 51 + i * 11, length, 6, WHITE if i < 3 else SAGE)
    for x, s in [(98, 'STRUCTURE'), (236, 'FIVE VIEWS'), (384, 'TRANSFER'), (514, 'TEN RANKS')]:
        text(c, x, 655, s, B, 10.8, CELADON, 'center')
    text(c, M, 746, 'Independent Prediction   /   Joint Prediction', B, 17.1, FOREST)
    text(c, M, 772, 'Established targets and the reviewed human proteome', R, 13.2, GREY)
    text(c, PW - M, 746, 'ARCHITECTURE v1.0', B, 11, JADE, 'right')
    text(c, PW - M, 772, '01 JAN 2027', C, 10.5, GREY, 'right')
    c.linkRect('Open contents', 'contents', (M, PH - 380, PW - M, PH - 147), relative=0, thickness=0)
    c.showPage()


def base(c, no, n, title, short, quick=False):
    oldmark(c, M - 1, 19, 22)
    text(c, M + 24, 34, 'AIGIS 1.2.1', B, 10.8, FOREST)
    text(c, M + 107, 34, 'Architecture reference' if quick else 'Manager Cat’s study guide', R, 10.5, JADE)
    text(c, PW - M, 34, short.upper(), B, 9.9, FOREST, 'right', 206)
    line(c, M, 49, PW - M, 49, SILVER, 0.8)
    line(c, M, PH - 60, PW - M, PH - 60, SILVER, 0.7)
    text(c, M, PH - 39, title, B, 9.6, GREY, limit=W - 54, floor=0.89)
    text(c, M, PH - 22, 'SOFTWARE   /   v' + VERSION, B, 8.8, JADE)
    for idx, (caption, dest) in enumerate(c.study_navigation):
        xx = M + 150 + idx * 69
        text(c, xx, PH - 22, caption, B, 10.1, JADE, 'center')
        c.linkRect(caption, dest, (xx - 33, 5, xx + 33, 35), relative=0, thickness=0)
    text(c, PW - M, PH - 25, f'{no:02} / {n}', C, 10.1, FOREST, 'right')


def toc(c, sheets, pages, n):
    c.bookmarkPage('contents')
    c.addOutlineEntry('Contents', 'contents')
    base(c, 2, n, 'Click any chapter to open it. The footer of every chapter links back here.', 'Reading plan')
    text(c, M, 89, 'Contents', B, 31, FOREST)
    text(c, M, 115, 'Read top to bottom or follow one question through the software.', R, 14.4, GREY)
    y = 143
    for ch, (name, question) in enumerate(CHAPTERS, 1):
        nos = [pages[i] for i, s in enumerate(sheets) if s.ch == ch]
        if not nos:
            continue
        line(c, M, y, PW - M, y, SILVER, 0.55)
        text(c, M + 2, y + 26, f'{ch:02}', C, 11.1, JADE)
        text(c, M + 31, y + 26, name, B, 13.4, FOREST, limit=151)
        text(c, M + 187, y + 26, question, R, 11.8, GREY, limit=260)
        text(c, PW - M - 3, y + 26, f'{nos[0]}-{nos[-1]}' if len(nos) > 1 else str(nos[0]), B, 11.8, FOREST, 'right')
        c.linkRect(name, 'ch' + str(ch), (M, PH - y - 41, PW - M, PH - y), relative=0, thickness=0)
        y += 42.0
    line(c, M, y, PW - M, y, JADE, 0.9)
    text(c, M, y + 28, 'Find the six-stage map in Chapter 1. Use Chapter 14 for known compounds.', R, 12.4, INK)
    c.showPage()


def studies(c, sheets, pages, n):
    c.bookmarkPage('studies')
    c.addOutlineEntry('Five library sessions', 'studies')
    base(c, 3, n, 'The short architecture reference is a separate companion for meetings.', 'Study plan')
    text(c, M, 91, 'Five library sessions', B, 30, FOREST)
    cat(c, PW - M - 38, 68, 1.1)
    paragraph(
        c,
        M,
        110,
        W,
        'Each session ends with something you can draw, calculate or defend. Use the source names in the footers when you want to inspect the calculation.',
        z=14.1,
        lead=18.1,
        col=GREY,
    )
    y = 164
    topics = [
        (
            'Draw the system',
            [1, 2],
            'Sketch the six stages. Explain why a single chemistry can appear in several rows but vote only once.',
        ),
        (
            'Calculate a ranking',
            [3, 4, 5],
            'Work through one ligand comparison, a protein transfer, the 96-plus-16 proposal rule and a final rank change.',
        ),
        (
            'Change the conditions',
            [6, 7, 8],
            'Recompute a two-contact vote, test a weak-neighbour penalty and decide when the reviewed catalogue is useful.',
        ),
        (
            'Follow the software',
            [9, 10, 14],
            'Run a new molecule and a known parent. Identify which evidence supports a score and which evidence excludes a target.',
        ),
        (
            'Defend the findings',
            [11, 12, 13],
            'Reconstruct the MAP denominator. Select a biological control and explain what is still untested.',
        ),
    ]
    for j, (name, chapters, lesson) in enumerate(topics, 1):
        rect(c, M, y + 3, 34, 34, FOREST)
        text(c, M + 17, y + 26, f'{j:02}', B, 14, WHITE, 'center')
        text(c, M + 49, y + 14, name, B, 15.6, FOREST)
        text(c, PW - M, y + 14, 'CHAPTERS   ' + ', '.join(map(str, chapters)), B, 10.4, JADE, 'right')
        paragraph(c, M + 49, y + 22, W - 49, lesson, z=12.4, lead=16.2)
        line(c, M, y + 74, PW - M, y + 74, SILVER)
        chosen = next((ch for ch in chapters if any(s.ch == ch for s in sheets)), None)
        if chosen is not None:
            c.linkRect(name, 'ch' + str(chosen), (M, PH - y - 74, PW - M, PH - y), relative=0, thickness=0)
        y += 88
    note(
        'What counts as evidence',
        'An illustrative example teaches the arithmetic. A code check shows that a particular implementation ran. A development comparison measures a selected procedure on a defined cohort. Only an untouched evaluation can test a frozen scientific claim independently.',
    ).run(c, M, y + 3, W, 1.06)
    paragraph(
        c,
        M,
        y + 116,
        W,
        'Architecture v1.0 defines six responsibilities. Chapter 12 preserves earlier results. Chapter 14 explains Additional targets, the chemistry-only fallback and the 1.2.1 evidence update.',
        z=11.8,
        lead=15.8,
        col=GREY,
    )
    c.showPage()


def draw_sheet(c, s, no, n, seq, quick, first):
    anchor = s.anchor or 'page' + str(no)
    if first and not quick:
        c.bookmarkPage('ch' + str(s.ch))
        c.addOutlineEntry(f'{s.ch:02}   ' + CHAPTERS[s.ch - 1][0], 'ch' + str(s.ch), level=0, closed=True)
    c.bookmarkPage(anchor)
    c.addOutlineEntry(s.short, anchor, level=(0 if quick else 1))
    base(c, no, n, s.source, ('Architecture v1.0' if quick else f'{s.ch:02}   {CHAPTERS[s.ch - 1][0]}'), quick)
    label = s.label or 'Study guide'
    text(
        c,
        M,
        74,
        (f'REFERENCE   {no:02}' if quick else f'{s.ch:02}.{seq:02}') + '     /     ' + label.upper(),
        B,
        10.9,
        JADE,
        limit=W,
    )
    if not quick:
        rect(c, M + W - 75, 66, 75, 6, CELADON)
        rect(c, M + W - 75, 66, 75 * no / n, 6, JADE)
    title_size = 28.9
    if pm.stringWidth(s.title, B, title_size) > W:
        title_size = max(24.4, W / pm.stringWidth(s.title, B, 1))
    y = 85 + paragraph(c, M, 85, W, s.title, B, title_size, title_size * 1.04, FOREST)
    y += 8
    y += paragraph(c, M, y, W, s.lead, z=14.3, lead=18.4, col=GREY)
    y += 18
    height = PH - 73 - y
    weights = sum(b.factor for b in s.blocks[:-1])
    for size in (1.11, 1.08, 1.05, 1.025, 1, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82):
        hs = [b.run(None, 0, 0, W, size) for b in s.blocks]
        fill = sum(hs)
        space = height - fill
        if space >= 12.4 * size * weights or (size <= 1 and space >= 9 * size * weights):
            break
    gap = 0 if not weights else min(24, space / weights)
    if space < 0 or gap < 0 or size < 0.9:
        CHECKS.append(('overflow', no, s.title, round(space, 1), size))
    if not weights:
        gap = 0
    if c:
        for i, block in enumerate(s.blocks):
            h = block.run(c, M, y, W, size)
            assert abs(h - hs[i]) < 0.05, (s.title, h, hs[i])
            y += h + (block.factor * gap if i + 1 < len(s.blocks) else 0)
        extra = round(PH - 73 - y, 1)
        if extra > 82:
            CHECKS.append(('sparse', no, s.title, extra))
        c.showPage()
        return [no, round(size, 3), extra, s.title]


def build(path, sheets, quick=False):
    fonts()
    CHECKS.clear()
    MISSING.clear()
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    c = canvas.Canvas(str(path), pagesize=A4, pageCompression=1, invariant=1, lang='en-GB', initialFontName=R)
    name = QUICK if quick else BOOK
    c.setTitle('AIGIS v1.2.1 — ' + name)
    c.setAuthor('AIGIS research project')
    c.setSubject('Independent and Joint Prediction of human protein targets')
    c.setCreator('AIGIS study publications')
    c.showOutline()
    offset = 0 if quick else 3
    n = len(sheets) + offset
    pages = [1 + offset + i for i in range(len(sheets))]
    available = {s.anchor or 'page' + str(number) for s, number in zip(sheets, pages)}
    if quick:
        targets = [('Map', 'page1'), ('Modes', 'page3'), ('Commands', 'page6'), ('Evidence', 'page8')]
    else:
        available.update({'contents', 'studies'})
        targets = [('Contents', 'contents'), ('Study plan', 'studies'), ('Map', 'architecture'), ('Glossary', 'terms')]
    targets.append(('Recovery', 'recovery'))
    c.study_navigation = [(label, key) for label, key in targets if key in available]
    if not quick:
        cover(c, n)
        toc(c, sheets, pages, n)
        studies(c, sheets, pages, n)
    seq = 0
    data = []
    for i, s in enumerate(sheets):
        first = i == 0 or sheets[i - 1].ch != s.ch
        seq = 1 if first else seq + 1
        data.append(draw_sheet(c, s, pages[i], n, seq, quick, first))
    c.save()
    print(path.name, 'pages', n, 'checks', len(CHECKS), 'missing', sorted(MISSING), flush=True)
    for e in CHECKS:
        print(e)
    return data, list(CHECKS), sorted(MISSING)
