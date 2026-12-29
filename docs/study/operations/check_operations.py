"""Check all links, page bounds, public example receipts and timing calculations.

The test reads only repository documentation, public examples and the PDF.
It does not import the model, accept private data or launch a prediction.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from math import ceil

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('AIGIS_OPERATOR_ROOT', HERE.parents[2])).resolve()
DOC = ROOT / 'docs'
EXAMPLES = ROOT / 'examples' / 'research'
PDF = 'AIGIS_v1.0_Manager_Cat_Operator_Companion.pdf'
NAV = {'Route map': 1, 'Commands': 3, 'Browser': 5, 'Historical': 9}
PAGES = [
    'Manager Cat’s operator companion',
    'Check an input without a model',
    'Run a prediction on an authorised host',
    'What changed the first prediction?',
    'Use the private browser workspace',
    'Reuse the model across requests',
    'When can repeated rows share work?',
    'Run repeated reviewed-human requests',
    'Reconstruct the historical predictor',
    'Preserve one library across blocks',
    'Why can identical structures disagree?',
    'Keep the result usable after shutdown',
]
inputs = {}


def read(path):
    b = path.read_bytes()
    inputs[path.relative_to(ROOT).as_posix()] = hashlib.sha256(b).hexdigest()
    return b


def document(key):
    return json.loads(read(DOC / (key + '.json')))


def quote(path, *parts):
    page = read(DOC / (path + '.md')).decode()
    for part in parts:
        assert part in page, (path, part)


def book(path):
    reader = PdfReader(path)
    assert len(reader.pages) == len(PAGES)
    assert reader.metadata.title == 'AIGIS v1.0 — Manager Cat’s Operator Companion'
    numbers = {page.indirect_reference.idnum: i for i, page in enumerate(reader.pages, 1)}
    links = 0
    text = ['']
    for i, (page, heading) in enumerate(zip(reader.pages, PAGES, strict=True), 1):
        x, y = float(page.mediabox.width), float(page.mediabox.height)
        assert abs(x - 595.276) < 0.01 and abs(y - 841.890) < 0.01

        def position(part, matrix, origin, _, size):
            if not part.strip():
                return
            a, b, c, d, e, f = matrix
            left = origin[4] * a + origin[5] * c + e
            bottom = origin[4] * b + origin[5] * d + f
            assert 0 <= left < x and 0 <= bottom < y, (i, part, left, bottom, size)

        content = ' '.join(page.extract_text(visitor_text=position).split())
        assert len(content) > 1500 and heading in content and 'v1.0.0rc1' in content, i
        assert f'{i:02d} / 12' in content
        assert not any(t in content for t in ('�', '/rds/', 'C:\\', '.pbs-', '://0.0.0.0'))
        text.append(content)
        entries = page['/Resources']['/Font'].get_object()
        for font in entries.values():
            desc = font.get_object()['/FontDescriptor'].get_object()
            assert len(desc['/FontFile2'].get_object().get_data()) > 1000, i
        nav, extras = {}, []
        for ref in page['/Annots']:
            entry = ref.get_object()
            assert entry['/Subtype'] == '/Link' and '/A' not in entry
            assert entry['/Dest'][1] == '/Fit'
            a, b, c, d = entry['/Rect']
            assert 0 <= a < c <= x and 0 <= b < d <= y
            target = numbers[entry['/Dest'][0].idnum]
            label = entry['/Contents']
            if label in NAV:
                nav[label] = target
            else:
                extras.append(target)
            links += 1
        assert nav == NAV and sorted(extras) == (list(range(2, 13)) if i == 1 else []), i
    assert links == 59
    print(len(PAGES), 'A4 pages,', links, 'links, all page labels, text origins and embedded fonts verified')
    return text


def first(key, leader):
    folder = EXAMPLES / key
    receipt = json.loads(read(folder / 'complete.json'))
    assert set(receipt['files']) == {'predictions.json', 'status.tsv', 'targets.tsv'}
    for file, pin in receipt['files'].items():
        assert hashlib.sha256(read(folder / file)).hexdigest() == pin, key
    delivery = json.loads(read(folder / 'predictions.json'))
    for field in ('coverage', 'mode', 'response', 'objective', 'release', 'submitted', 'request_sha256'):
        assert receipt[field] == delivery[field]
    query = delivery['results'][0]
    assert query['query_id'] == 'example-01' and len(query['targets']) == 10
    item = query['targets'][0]
    assert item['accession'] == leader and item['rank'] == 1
    return query['evidence'], item


def examples(t):
    brace = t[2].index('{')
    request = json.JSONDecoder().raw_decode(t[2][brace:])[0]
    assert request == json.loads(read(EXAMPLES / 'single.json'))
    assert 'prepare single.json prepared' in t[2]
    assert 'verify prepared --request single.json' in t[2]
    first_run = first('outputs/single', 'Q9Y5N1')[1]
    proof, joint = first('outputs/library', 'Q15858')
    reviewed = first('outputs/reviewed', 'O76039')[1]
    alternate = first('agreement/library', 'Q15858')[1]
    assay = first('outputs/selective-response', 'Q15858')[1]
    fields = ['retrieval_score', 'molecular_score', 'ranking_score']
    assert proof['peer_weight'] == 0.85 and proof['contributing_peers'] == 5 and proof['distinct_library_voters'] == 6
    assert all(reviewed[k] is None for k in fields) and reviewed['evidence']['direct_historical_support'] is False
    assert assay['response_status'] != 'not_requested' and f'{assay["response_margin"]:+.6f}'.replace('+0', '+') in t[4]
    assert first_run['ranking_score'] == first_run['molecular_score']
    assert alternate['retrieval_score'] == joint['retrieval_score']
    trace = document('release-walkthrough')
    for identified in (first_run, joint, alternate):
        assert identified['accession'] in t[4]
        for k in fields:
            assert f'{identified[k]:.6f}'[1:] in t[4], (k, identified[k])
    for model, row in (('kernel', joint), ('agreement', alternate)):
        raw = trace[model]['targets']['Q15858']
        assert all(raw[k] == row[k] for k in fields)
        w = trace[model]['trust'][0]
        assert abs((1 - w) * row['molecular_score'] + w * raw['message'] - row['ranking_score']) < 3e-8
    estimate = (round(joint['ranking_score'], 6) - 0.15 * round(joint['molecular_score'], 6)) / 0.85
    present = f'{estimate:.6f}'
    assert present == f'{trace["kernel"]["targets"]["Q15858"]["message"]:.6f}' and present in t[4]
    print('Five prediction packets, 15 issued files and the Joint calculation verified')


def factors(page, fields):
    for a, b, ratio in fields:
        left, right = median(a), median(b)
        assert abs(left / right - ratio) < 0.00001
        values = [f'{left:.3f} s', f'{right:.3f} s', f'{left / right:.2f}×']
        for v in values:
            assert v in page, v


def timing(t):
    verification = document('release-verification')
    cpu = verification['cpu']['restore']
    assert cpu['verified'] and cpu['files'] == 275 and f'{cpu["bytes"] / 2**30:.2f} GiB' in t[3]
    a = verification['agreement']['audit']
    assert a['files'] == cpu['files'] + 24 and a['bytes'] == cpu['bytes'] + a['added']
    assert f'{a["added"]:,}' in t[3]
    quote('research-release', '296 files, 4,990,341,604 bytes', '2,607')
    speed = document('release-acceleration')
    assert f'{ceil(100 * speed["retained_bank_bytes"] / 2**30) / 100:.2f} GiB' in t[6]
    base = speed['models']['kernel']['results']
    factors(
        t[6],
        [
            (base[k]['standard_seconds'], base[k]['accelerated_seconds'], base[k]['median_factor'])
            for k in ('solo', 'library', 'batch', 'large')
        ],
    )
    starts = speed['wheel_check']['sessions']['batch']['runtime_seconds']
    for s in starts:
        if s['case'] == 'single':
            assert f'{s["seconds"]:.3f}' in t[6]
    index = document('target-index')
    pilot = index['pilot']['methods']['kernel']
    assert pilot['index']['edges'] == 2073160 and pilot['index']['t'] == 2117 and pilot['index']['m'] == 953394
    assert f'{pilot["index"]["bytes"] / 2**20:.2f} MiB' in t[6] and '--target-index' in t[6]
    for key in ('solo', 'joint'):
        row = pilot['requests'][key]
        assert f'{median(row["accelerated_seconds"]):.3f} to {median(row["indexed_seconds"]):.3f} s' in t[6]
    release = index['installed']
    assert (
        release['requests_per_option'] * release['checked_files_per_request'] * 2
        == release['checked_files_total']
        == 408
    )
    observation = release['groups']['edge']['cases']['boundary']
    assert (observation['rows'], observation['issued'], observation['distinct']) == (512, 488, 7)
    assert '--target-index' in t[7] and '408' in t[7]
    for key in ('indexed_seconds', 'both_seconds'):
        assert f'{observation[key]:.3f} s' in t[7]
    repeats = document('repeat-acceleration')
    assert repeats['paired'] == 51
    for track, case, total, accepted, distinct in (
        ('batch', 'selective', 161, 161, 6),
        ('edge', 'boundary', 512, 488, 7),
        ('batch', 'wide', 16, 16, 16),
    ):
        values = repeats['tracks'][track]['cases'][case]
        assert (values['submitted'], values['accepted'], values['distinct']) == (total, accepted, distinct)
        assert f'{values["accelerated_seconds"]:.3f} {values["reuse_seconds"]:.3f}' in t[7]
        assert 'Seconds after setup' in t[7]
    human = document('reviewed-acceleration')
    cases = human['paired_timing']['measurements']
    factors(
        t[8],
        [
            (s['reference_seconds'], s['accelerated_seconds'], s['ratio_of_medians'])
            for s in (cases[1], cases[4], cases[5])
        ],
    )
    for idx in (0, 3):
        assert f'{human["source_launcher"]["groups"][idx]["seconds"]:.3f}' in t[8]
    history = verification['historical']
    quote('historical-acquisition', '240.188', '8.14', 'O60885', 'O60760', 'AIGIS_NATIVE')
    assert f'{history["peak_process_kib"] / 2**20:.2f} GiB' in t[9]
    for run in history['tests'].values():
        assert run['inputs'] == 6 and run['rows'] == 60 and f'{run["seconds"]:.3f} s' in t[9]
    library = document('historical-library')
    limits = library['limits']
    assert limits['max_molecular_rows'] * limits['max_blocks'] == limits['max_rows'] == 5120
    for key, n, owners in (('mixed14', 28, 26), ('repeated14', 168, 13)):
        group = library[key]
        assert group['n'] == n and group['owners'] == owners
        assert f'{sum(s["seconds"] for s in group["cost"].values()):,.2f} s' in t[10]
    print('Cold and warmed runtimes, repeat counts, reviewed tests, historical timing and inventory checked')


def systems(t):
    h = document('historical-portability')
    assert h['rows'] == 14 and h['distinct_canonical'] == 13
    assert h['acquisition']['addressed_pairs_per_run'] == 1263 and h['acquisition']['common_pairs'] == 1259
    change = h['cpu_operator']['rank_overlap']['Independent Prediction']['native']['first_occurrences']
    assert (change['order_changes'], change['leader_changes']) == (10, 2)
    assert '10 / 13' in t[11] and '2 / 13' in t[11] and '1,259 / 1,263' in t[11]
    values = h['absolute_embedding_and_query_drift']
    for key in ('molecular_graph', 'molecular_text'):
        assert f'{values[key]["maximum"] * 1e7:.2f} × 10⁻⁷' in t[11]
    assert h['identical_within_device_repetition']
    swap = h['sensitivity_experiment']['detail']['probes']['replace_prior']
    assert swap['changed_fields'] == ['prior']
    assert swap['replacements']['admitted'] == dict(leader=2, order=8, set=4)
    atom = document('historical-atom-order')
    assert atom['changed_bytes_by_view'] == [0, 0, 0, 0, 15]
    assert [sum(r[k] for r in atom['roles']) for k in ('rows', 'different_rows', 'changed_bytes')] == [18323, 8, 15]
    assert '18,323' in t[11] and 'CC1CC1' in t[11] and 'C1CC1C' in t[11]
    for page, word in [
        (3, '--established kernel'),
        (5, '--prepare-only'),
        (5, '127.0.0.1:8765'),
        (5, '30 minutes'),
        (6, '--warm --accelerated'),
        (7, '--accelerated --reuse-repeats'),
        (8, 'reviewed_batch.py'),
        (9, '--receipt-sha256'),
        (9, 'AIGIS_NATIVE'),
        (10, 'historical_library.py'),
        (12, '--request library.json'),
    ]:
        assert word in t[page], (page, word)
    print('Historical drift evidence and workflow boundaries verified')


def main():
    if not __debug__:
        raise SystemExit('Run the checker with Python assertions enabled.')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pdf', nargs='?', type=Path, default=HERE / PDF)
    ap.add_argument('--write-provenance', type=Path)
    cli = ap.parse_args()
    pages = book(cli.pdf)
    examples(pages)
    timing(pages)
    systems(pages)
    for key in ('layout.py', 'render.py'):
        read(DOC / 'study' / key)
    for key in ('carlito/Carlito-Regular', 'carlito/Carlito-Bold', 'cousine/Cousine-Regular'):
        read(ROOT / 'src/aigis/gui/static/fonts' / (key + '.woff2'))
    read(ROOT / 'website/assets/brand/aigis-mark.svg')
    local = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [cli.pdf, HERE / 'make_operations.py', HERE / 'operations.py', HERE / 'check_operations.py']
    }
    if cli.write_provenance:
        assert not cli.write_provenance.exists()
        report = {
            'scope': 'Public release examples and workflow reference. No new predictions.',
            'pages': len(PAGES),
            'links': 59,
            'local': local,
            'observed_inputs': inputs,
        }
        cli.write_provenance.write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf8', newline='\n'
        )
    print('SHA-256', local[cli.pdf.name])


if __name__ == '__main__':
    main()
