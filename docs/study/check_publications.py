"""Check the finished, public study set. Requires pypdf, with no AIGIS installation."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from check_examples import match
from observed import LIBRARY, REVIEWED, SELECTIVE, SINGLE

GUIDE = 'AIGIS_v1.2.1_Manager_Cat_Complete_Technical_and_Workflow_Guide.pdf'
REFERENCE = 'AIGIS_v1.2.1_Architecture_and_Workflow_Reference.pdf'


def verify_pdf(filename: Path, title: str, complete: bool):
    pdf = PdfReader(filename, strict=True)
    match(pdf.metadata.title == 'AIGIS v1.2.1 — ' + title, filename.name)
    targets = {page.indirect_reference.idnum for page in pdf.pages}
    pages = []
    count = len(pdf.pages)
    links = 0
    font_types = set()
    for number, page in enumerate(pdf.pages, 1):
        tag = f'{filename.name} page {number}'
        match(
            abs(float(page.mediabox.width) - 595.276) < 0.01 and abs(float(page.mediabox.height) - 841.89) < 0.01, tag
        )
        words = ' '.join(page.extract_text().split())
        pages.append(words)
        if number > 1 or not complete:
            match(len(words) > 200 and f'{number:02} / {count}' in words, tag + ' pagination')
        notices = set()
        for ref in page.get('/Annots', []):
            link = ref.get_object()
            match(link.get('/Subtype') == '/Link' and '/A' not in link, tag + ' link')
            match(link['/Dest'][0].idnum in targets, tag + ' destination')
            notices.add(link.get('/Contents'))
            links += 1
        if complete and number > 1:
            match({'Contents', 'Study plan', 'Map', 'Glossary'} <= notices, tag + ' navigation')
        if not complete:
            match({'Map', 'Modes', 'Commands', 'Evidence'} <= notices, tag + ' quick links')
        if number > 1 or not complete:
            match('Recovery' in notices, tag + ' recovery navigation')
        for font in page['/Resources']['/Font'].values():
            obj = font.get_object()
            match('/FontFile2' in obj['/FontDescriptor'] and '/ToUnicode' in obj, tag + ' embedded font')
            font_types.add(str(obj['/BaseFont']).split('+')[-1])
    match({'Carlito-Regular', 'Carlito-Bold', 'Cousine-Regular', 'DejaVuSans'} <= font_types, 'font set')
    full = ' '.join(pages)
    for phrase in (
        'Independent Prediction',
        'Joint Prediction',
        '2,117',
        '20,429',
        '2,607',
        'AIGIS 1.2.1',
        'Architecture v1.0',
        'Full proteome',
        'aigis serve',
        'aigis predict',
        'MAP@10',
        '0.771726',
        '0.827115',
        '0.675034',
        '0.716624',
        'CHEMBL25',
        'Additional targets',
        '0.2752',
        'PTGS1',
        'PTGS2',
        'Q9Y5N1',
        'Q15858',
        'O76039',
        'response_margin',
    ):
        match(phrase in full, filename.name + ' missing ' + phrase)
    match(
        not re.search(
            r'(?i)[a-z]:[\\/](?:users|windows)[\\/]|/rds/|\.pbs-\d|@imperial\.|BEGIN (?:[A-Z]+ )?PRIVATE KEY|\ufffd',
            full,
        ),
        'unexpected local, private or malformed text',
    )
    match('1.0.0rc1' not in full, 'superseded version in current book')
    if complete:
        starts = [
            pdf.get_destination_page_number(item) + 1
            for item in pdf.outline
            if not isinstance(item, list) and re.match(r'^\d\d ', item.title)
        ]
        match(len(starts) == 14 and starts[0] == 4 and starts == sorted(starts), 'chapter navigation')
        spans = [(a, b - 1) for a, b in zip(starts, starts[1:] + [count + 1])]
        index = Path(__file__).with_name('README.md').read_text(encoding='utf-8')
        indexed = [(int(a), int(b)) for a, b in re.findall(r'\| (\d+)–(\d+) \|', index)]
        match(indexed == spans, 'README guide page ranges must match the chapter outline')
        history, end = spans[11]
        current = ' '.join(pages[:history-1] + pages[end:])
        match('aigis-research' not in current and 'aigis-historical' not in current, 'archived command in current pages')
        for marker in ('7.25 GiB', '70 / 70', '21 / 21', '0.78016519', 'Q7Z5P4', '140 annotations'):
            match(marker in current, 'current methods and evidence ' + marker)
        for heading in (
            'Calculate similarity from real bits',
            'How sign calibration can reverse a decision',
            'Read a learned candidate tensor',
            'How library size affects ordering',
            'Does the learned order survive?',
            'When can a community admit a rival?',
            'Watch one protein move from five to six',
            'Find the model behind each calculation',
            'Calculate the chemistry-only ranking',
            'Use a partially measured library',
            'Verify a recovery and reproduce it',
            'Find the decisive speaker from the downloads',
            'Follow two proteins into the offer set',
            'Follow votes through six molecules',
            'Which neighbour supplied Q15858?',
            'Separate new scores from new routes',
            'Can a missing offer still reach rank two?',
            'Many requests, one model in memory',
            'How to read a competitive scoreboard',
            'Compute a masked message by hand',
            'Compute one neural training loss',
            'Measure the cost of repeated predictions',
            'A different population can change the order',
            'Why the weighting changes the winner',
            'Test what the protein adds to a pair',
            'Choose a companion for the leader',
            'What survives a raw-input reconstruction?',
            'What does Selective give up?',
            'Read a test as an engineering claim',
            'Where the numbers come from',
            'Eight questions for the whiteboard',
        ):
            match(sum(heading in row for row in pages) == 1, 'study page ' + heading)
        for label, rows in [
            ('Independent', SINGLE),
            ('Joint', LIBRARY),
            ('Selective', SELECTIVE),
            ('Reviewed', REVIEWED),
        ]:
            match(any(all(row[0] in text for row in rows) for text in pages), label + ' observations')
    else:
        match(count == 12, 'Unexpected reference page count')
    digest = hashlib.sha256(filename.read_bytes()).hexdigest()
    print(filename.name, count, 'pages,', links, 'internal links, SHA-256', digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    out = parser.parse_args().folder
    verify_pdf(out / GUIDE, "Manager Cat's Complete Technical and Workflow Guide", True)
    verify_pdf(out / REFERENCE, 'Architecture and Workflow Reference', False)

    # The manuscript figure is cropped to the diagram instead of an A4 page.
    figure = PdfReader(out / 'architecture.pdf', strict=True)
    match(len(figure.pages) == 1, 'One manuscript diagram')
    svg = (out / 'architecture.svg').read_text(encoding='utf-8')
    match('role="img"' in svg and '<desc ' in svg and '1.2.1' in svg, 'SVG description')
    content = ' '.join(figure.pages[0].extract_text().split())
    for stage in ('Molecular input and representation', 'Molecular prediction and reference-ligand evidence',
                  'Protein-aware candidate generation', 'Evidence integration, candidate admission and ranking',
                  'Pharmacological refinement and selectivity', 'Ranked protein-target output'):
        match(content.count(stage) == 1, 'manuscript diagram stage ' + stage)
    print('Manuscript figure and SVG checked')
