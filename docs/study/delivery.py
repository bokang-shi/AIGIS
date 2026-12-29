"""An observed single-molecule and library walkthrough using only the public examples."""

import json
import math

from agreement import operational
from crossing import contrast, detour, incoming, nominates
from dispatch import accelerated, timing
from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    ROOT,
    SILVER,
    WARM,
    WARN,
    WHITE,
    B,
    C,
    circ,
    code,
    figure,
    flow,
    line,
    mathbox,
    note,
    page,
    rect,
    sub,
    table,
    text,
)
from observed import ADMISSIONS, FIRSTS, LIBRARY, REVIEWED, SELECTIVE, SINGLE

EXAMPLE = ROOT / 'examples/research'
SINGLE_SMILES = json.loads((EXAMPLE / 'single.json').read_bytes())['queries'][0]['smiles']
LIBRARY_SMILES = [r['smiles'] for r in json.loads((EXAMPLE / 'library.json').read_bytes())['queries']]
assert SINGLE_SMILES == LIBRARY_SMILES[0] == 'O=C(NC1CCOC1)c1cc(F)c(OC2CC2)c(F)c1'
assert len(LIBRARY_SMILES) == 6


def starts():
    return page(
        9,
        'Start with a model-free check',
        'The research wheel contains the interface and model implementations. An authorised installation supplies the private historical evidence and fitted parameters needed for prediction.',
        'pyproject.toml   /   src/aigis/release/cli.py, contracts.py   /   examples/research/single.json',
        code(
            'python -m pip install ".[research]"',
            'aigis-research --version',
            'aigis-research check',
            title='From the research checkout in a clean Python 3.11 environment',
            caption='Use the matching release and platform guide for the pinned scientific environment. A source check alone does not establish that the private models are present.',
        ),
        sub('Copy one of the included public examples'),
        code(
            'aigis-research example single single.json',
            'aigis-research prepare single.json prepared',
            'aigis-research verify prepared --request single.json',
            title='Every output name must be new',
            caption='The preparation step parses and canonicalises the molecule. It writes queries.smi, queries.tsv and complete.json. The output contains no target predictions.',
        ),
        sub('What belongs in a request?'),
        code(
            '{',
            '  "mode": "Independent Prediction",',
            '  "coverage": "established",',
            '  "objective": "balanced",',
            '  "response": false,',
            '  "queries": [{',
            '    "query_id": "example-01",',
            '    "smiles": "' + SINGLE_SMILES + '"',
            '  }]',
            '}',
            title='The five public fields',
        ),
        note(
            'Input limits',
            'Supply UTF-8 JSON up to 1 MiB with 1 to 512 rows and at most 1,024 characters per SMILES. Query IDs are unique, 1 to 64 ASCII characters, start alphanumeric and otherwise permit letters, digits, full stops, hyphens and underscores. Joint requires two distinct canonical molecules.',
        ),
        label='Practical 1   /   Command line',
    )


def predict():
    return page(
        9,
        'Run a prediction on an installed system',
        'Use a Linux research worker with the approved private asset tree. On CX3, perform scoring inside a scheduled allocation. The reviewed worker requires a PBS job.',
        'src/aigis/release/cli.py · parser   /   installation.py · Installation   /   runner.py · predict',
        sub(
            '1. Bind the operator’s installation',
            'The operator supplies a trusted parent directory containing the campaign asset roots. The installation file records paths, enabled routes and worker settings. Exclude this file and any generated inventory from public repositories.',
        ),
        code(
            'aigis-research configure installed.json --home "$MODEL_HOME"',
            'aigis-research check --installation installed.json',
            title='Established kernel example with an existing asset tree',
            caption='MODEL_HOME here stands for an operator-provided environment variable. Configuration records a location. The subsequent check verifies the installation.',
        ),
        sub('2. Run from the original JSON'),
        code(
            'aigis-research predict single.json result --installation installed.json',
            'aigis-research verify result --request single.json',
            title='A result directory is published once',
            caption='The runner validates the request, snapshots it in private scratch space, calls an isolated worker and checks the resulting receipt. Reuse the request for another comparison with a new output directory.',
        ),
        table(
            [37, 63],
            ['Operator choice', 'Consequence'],
            [
                ('`--established kernel`', 'Recommended guarded full-kernel calculation.'),
                ('`--established average`', 'Requires both full and projected model installations.'),
                ('`--established agreement`', 'Adds five molecular heads and a Joint contact check.'),
                ('`--reviewed`', 'Enable the separately provisioned reviewed worker.'),
                ('`--response`', 'Enable the optional measured-response model.'),
                (
                    '`--auxiliary-python`',
                    'Point to the appropriate second interpreter for the selected auxiliary work.',
                ),
            ],
            font=11.4,
        ),
        note(
            'Operational boundary',
            'The request cannot name a model file or supply a Python executable. A different installation can change which model implements the same user-facing objective. Record the installation choice alongside the result.',
        ),
        label='Practical 2   /   Installed worker',
    )


def molecule(c, w, h):
    # Coordinates computed from the public SMILES by RDKit 2024.03.4 Compute2DCoords.
    points = [
        (-2.117, -1.899),
        (-1.712, -0.455),
        (-2.76, 0.619),
        (-4.213, 0.248),
        (-4.767, -1.146),
        (-6.264, -1.05),
        (-6.635, 0.404),
        (-5.367, 1.206),
        (-0.258, -0.084),
        (0.79, -1.157),
        (2.243, -0.786),
        (3.291, -1.86),
        (2.649, 0.658),
        (4.102, 1.029),
        (5.15, -0.045),
        (6.594, -0.45),
        (5.521, -1.498),
        (1.601, 1.731),
        (2.006, 3.175),
        (0.147, 1.36),
    ]
    bonds = [
        (0, 1, 2),
        (1, 2, 1),
        (2, 3, 1),
        (3, 4, 1),
        (4, 5, 1),
        (5, 6, 1),
        (6, 7, 1),
        (1, 8, 1),
        (8, 9, 2),
        (9, 10, 1),
        (10, 11, 1),
        (10, 12, 2),
        (12, 13, 1),
        (13, 14, 1),
        (14, 15, 1),
        (15, 16, 1),
        (12, 17, 1),
        (17, 18, 1),
        (17, 19, 2),
        (7, 3, 1),
        (19, 8, 1),
        (16, 14, 1),
    ]
    pos = [(146 + x * 19.5, 81 - y * 19.5) for x, y in points]
    center = [sum(pos[i][d] for i in (8, 9, 10, 12, 17, 19)) / 6 for d in (0, 1)]
    for i, j, b in bonds:
        x, y = pos[i]
        u, v = pos[j]
        if b == 1 or i != 0:
            line(c, x, y, u, v, FOREST, 1.45)
        if b == 2:
            if i == 0:
                mag = math.hypot(v - y, u - x)
                for sign in (-1.85, 1.85):
                    dx, dy = sign * (v - y) / mag, -sign * (u - x) / mag
                    line(c, x + dx, y + dy, u + dx, v + dy, FOREST, 1.15)
            else:

                def offset(p):
                    return (center[0] + 0.82 * (p[0] - center[0]), center[1] + 0.82 * (p[1] - center[1]))

                line(c, *offset(pos[i]), *offset(pos[j]), FOREST, 1.15)
    for i, s in [(0, 'O'), (2, 'N'), (6, 'O'), (11, 'F'), (13, 'O'), (18, 'F')]:
        x, y = pos[i]
        circ(c, x, y, 7, WHITE)
        text(c, x, y + 4.25, s, B, 12.8, JADE, 'center')
        if i == 2:
            text(c, x, y - 7.5, 'H', B, 10.5, JADE, 'center')
    line(c, 296, 5, 296, h - 5, SILVER)
    for i, (a, b) in enumerate(
        [('Heavy atoms', '20'), ('Bonds', '22'), ('Connected parents', '1'), ('Fingerprint bytes', '1,280')]
    ):
        y = 23 + 27 * i
        text(c, 317, y, a, B, 12.1, FOREST)
        text(c, w - 4, y, b, C, 11.1, JADE, 'right')
        line(c, 317, y + 9, w - 4, y + 9, SILVER)


def trace():
    return page(
        9,
        'Trace example-01 from the raw SMILES',
        'This walkthrough uses the public single request and an observed research-wheel result. It gives no information about the molecule’s true activity.',
        'examples/research/single.json   /   src/aigis/_molecule.py   /   src/aigis/release/established.py',
        code(SINGLE_SMILES, title='Input and canonical isomeric SMILES'),
        figure(
            127,
            molecule,
            'The structure was drawn from the example string. RDKit 2024.03.4 returned the same canonical string. Missing stereochemical assignments remain unspecified.',
        ),
        table(
            [26, 16, 17, 14, 13, 14],
            ['Measurement', 'Local', 'Features', 'Paths', 'Pairs', 'Torsion'],
            [
                ('Set bits', 39, 33, 405, 151, 37),
                ('Width', 2048, 2048, 2048, 2048, 2048),
            ],
            nums=(1, 2, 3, 4, 5),
            caption='Bit counts recomputed from the example with the repository generators. The primary fingerprint and two connectivity keys participate in the overlap check.',
        ),
        sub(
            'From clearance to a ranked row',
            'The worker issued example-01. On this path it scanned the historical profiles, computed carrier and conditional scores for 2,117 proteins, prepared the core of 96, added 16 distinct kernel candidates and scored the 112 offers. Without peers or a Selective step, the ten highest molecular margins determined the order.',
        ),
        note(
            'What the receipt can prove',
            'The verified output records the mode, applied ordering, identity status, accession list and score fields. The intermediate counts above follow from the code and the separate fingerprint calculation. The receipt does not contain a dump of every intermediate tensor.',
        ),
        label='Practical 3   /   Observed input',
    )


def ranking_table(rows):
    return table(
        [11, 22, 22, 22, 23],
        ['Rank', 'Accession', 'Retrieval', 'Molecular', 'Ranking'],
        [(i + 1, code, f'{r:.6f}', f'{m:.6f}', f'{s:.6f}') for i, (code, r, m, s) in enumerate(rows)],
        nums=(0, 2, 3, 4),
        strong=(0,),
        font=11.8,
        pad=5.4,
        caption='Observed research output, rounded to six decimal places. Accessions identify proteins. Each score is normalised over its own full population, so the ten shown generally sum to less than one.',
    )


def single():
    return page(
        9,
        'Read all ten Independent targets',
        'The kernel worker returned this established Balanced ranking for example-01. Its applied policy was kernel_residual. No separate response was requested.',
        'examples/research/single.json   /   research release · targets.tsv   /   study/check_examples.py',
        ranking_table(SINGLE),
        sub(
            'The same protein can change relative position',
            'Q08493 has a larger retrieval score than Q70CQ3. The molecular placement changes their order. P10275 reaches rank eight despite a smaller retrieval value than Q16539. This illustrates the difference between a full-axis protein posterior and calibrated candidate evidence.',
        ),
        sub(
            'Independent means no peer redistribution',
            'Q9Y5N1 has molecular share 0.181104. Its ranking share is exactly the same. The pre-Selective ranking score equals molecular mass for all ten entries in this result. The first three account for approximately 0.330446 of the total mass.',
        ),
        note(
            'How to read the blank fields',
            'Each target has response status `not_requested` and a missing margin. The Balanced objective has no selection score. Blank values do not mean zero evidence or failed inference.',
        ),
        label='Practical 3   /   Observed Independent Prediction',
    )


def supplied():
    return page(
        9,
        'Submit the six-molecule library',
        'The public library request uses the same first molecule. It changes the mode to Joint Prediction and adds five chemically distinct rows.',
        'examples/research/library.json   /   P20 · joint/peer_interest20.py   /   study/observed.py',
        code(
            'aigis-research example library library.json',
            'aigis-research predict library.json joint --installation installed.json',
            'aigis-research verify joint --request library.json',
            title='One request, one graph',
        ),
        table(
            [10, 57, 15, 18],
            ['Row', 'SMILES', 'Mean T', 'Leader'],
            [
                (f'{i + 1:02}', '`' + s + '`', u, FIRSTS[i])
                for i, (s, u) in enumerate(
                    zip(LIBRARY_SMILES, ['1.0000', '0.9363', '0.6575', '0.7169', '0.3301', '0.1427'])
                )
            ],
            nums=(0, 2),
            font=11.1,
            caption='Mean T is the equal mean of five Tanimoto similarities to example-01, recomputed for explanation. The leader column comes from the observed Joint output.',
        ),
        sub(
            'Why this example is informative',
            'Rows 01 and 02 differ in a small ring, with mean similarity 0.936349. Row 06 is substantially further away at 0.142657. The first five predictions share a leading accession, while row 06 has a different first choice. That pattern alone does not identify which peer caused a change.',
        ),
        note(
            'Count the evidence precisely',
            'The result contains six issued rows and six distinct library voters. The first row has five contributing peers and peer weight 0.85. The graph supplies 85% of the mass. This says nothing about the probability that any protein is active.',
        ),
        label='Practical 4   /   Observed library',
    )


def voted():
    return page(
        9,
        'A different protein now leads',
        'On the same structure, Joint Prediction puts Q15858 first. Its molecular mass was 0.014093, below the Independent top-ten cutoff of 0.017241.',
        'examples/research/library.json   /   research release · targets.tsv, predictions.json   /   study/observed.py',
        ranking_table(LIBRARY),
        mathbox(
            'Joint = 0.15 × molecular + 0.85 × incoming',
            'incoming ≈ (0.212436 − 0.15 × 0.014093) / 0.85 ≈ 0.247438',
            title='Recover the aggregate incoming evidence for Q15858',
            caption='The incoming value is derived from rounded output. The individual edge weights cannot be uniquely recovered from that one number.',
        ),
        sub(
            'Where did the change occur?',
            'Q15858 was a kernel offer but was outside the molecular ten. Its target evidence marks `kernel_offer` true, `molecular_top_ten` false and `balanced_top_ten` true. Q9Y5N1 retained its original molecular score and moved from rank one to rank two after propagation.',
        ),
        note(
            'The scientific conclusion is narrow',
            'The example demonstrates that a supplied library changes the list in a reproducible way. Without activity measurements it gives no accuracy estimate or claim that Q15858 is the correct target.',
        ),
        label='Practical 4   /   Observed Joint Prediction',
    )


def transitions(c, w, h):
    rows = {'single': SINGLE, 'joint': LIBRARY, 'selective': SELECTIVE}
    x = [85, 254, 418]
    labels = ['Independent', 'Joint Balanced', 'Joint Selective']
    for j, (col, items) in enumerate(rows.items()):
        text(c, x[j], 13, labels[j], B, 11.7, FOREST, 'center')
    tracks = {name: {t[0]: i for i, t in enumerate(vals)} for name, vals in rows.items()}
    order = list(rows)

    def y(i):
        return 35 + 22.8 * i

    highlight = {'Q15858', 'Q07343'}
    for sel in (False, True):
        for j in (0, 1):
            before, after = tracks[order[j]], tracks[order[j + 1]]
            for acc, i in before.items():
                if acc in after and ((acc in highlight) == sel):
                    col = FOREST if acc == 'Q15858' else WARN if acc == 'Q07343' else SILVER
                    line(c, x[j] + 36, y(i), x[j + 1] - 36, y(after[acc]), col, 1.75 if acc in highlight else 0.8)
                elif acc not in after and not sel:
                    line(c, x[j] + 36, y(i), x[j] + 58, y(i), SILVER, 0.9, (3, 2))
                    circ(c, x[j] + 61, y(i), 1.9, SILVER)
            if not sel:
                for acc, i in after.items():
                    if acc not in before:
                        line(c, x[j + 1] - 58, y(i), x[j + 1] - 36, y(i), JADE, 1.1, (3, 2))
                        circ(c, x[j + 1] - 61, y(i), 2.2, JADE)
    for j, vals in enumerate(rows.values()):
        for i, t in enumerate(vals):
            acc = t[0]
            col = FOREST if acc == 'Q15858' else WARN if acc == 'Q07343' else GREY
            rect(c, x[j] - 34, y(i) - 9, 68, 18, FOG if acc not in highlight else CELADON if acc == 'Q15858' else WARM)
            text(c, x[j], y(i) + 3.8, acc, C, 10.5, col, 'center')
            if j == 0:
                text(c, 17, y(i) + 3.5, str(i + 1), B, 10.5, GREY, 'right')


def trace_change():
    return page(
        9,
        'Follow one accession through three lists',
        'Lines connect the same accession in adjacent outputs. A broken line marks a protein entering or leaving the displayed set.',
        'examples/research · single.json, library.json, selective-response.json   /   study/check_examples.py',
        figure(
            254,
            transitions,
            'Observed orders for example-01. Green marks the new Joint leader. Red follows Q07343 from rank six to five, then nine. Neither colour conveys an experimental label.',
        ),
        sub(
            'Independent to Joint',
            'Seven of the ten proteins remain. Q15858, Q9UKP6 and P28223 enter. O60341, P10275 and Q16539 leave. These changes arise in an unlabelled six-molecule request.',
        ),
        sub(
            'Balanced to Selective',
            'All ten members remain in this example. Positions one to three are protected. Q07343 moves down four places and four other targets move up one position each. The Selective request also asked for response margins, which were attached afterwards.',
        ),
        note(
            'A useful exercise',
            'For a top-ten membership comparison, intersection over union is 7 / 13 = 0.5385 between Independent and Joint, then 10 / 10 = 1 between the Joint lists. A set-based statistic cannot reveal the change in order.',
        ),
        label='Practical 4   /   Rank comparison',
    )


def observed_selective():
    rows = [
        (i + 1, acc, slot, f'{risk:.4f}', f'{score:.5f}' if score is not None else 'Protected', f'{resp:+.5f}')
        for i, (acc, slot, risk, score, resp) in enumerate(SELECTIVE)
    ]
    return page(
        9,
        'Read Selective and response together',
        'The selective-response example uses the same six-row Joint library. It requires both the established model and optional response installation.',
        'examples/research/selective-response.json   /   src/aigis/release/established.py · _select',
        table(
            [9, 19, 11, 14, 23, 24],
            ['Rank', 'Protein', 'Slot', 'Risk', 'Selection', 'Response'],
            rows,
            nums=(0, 2, 3, 4, 5),
            strong=(8,),
            font=11.5,
            caption='Observed example-01. Slot is the rank in the Selective panel before the penalty. The first three have no numerical selection priority. Every displayed response status is available.',
        ),
        sub(
            'Why did Q07343 move?',
            'Its nearest active similarity was 0.291667 and its weak similarity was 0.314286. The weak proximity term was approximately 0.2857. The advantage over the active match was approximately 0.1508 after scaling. The smaller term determined the penalty.',
        ),
        mathbox(
            'risk ≈ (0.314286 − 0.291667) / 0.15 = 0.15079',
            'selection ≈ −5.10008 − 1.6 × 0.15079 = −5.34135',
            caption='The first number on the second line is the reconstructed slot spacing. The resulting priority is below P28223 and above P34972.',
        ),
        note(
            'A larger margin need not lead',
            'O60760 has response margin +3.20723 at rank four. Q15858 remains first with +0.27160. The response comparison answers a separate question and cannot reorder the list.',
        ),
        label='Practical 5   /   Observed annotations',
    )


def broader():
    yn = lambda val: 'Yes' if val else 'No'
    return page(
        9,
        'Read the reviewed result differently',
        'Changing the coverage field runs a separate worker. The reviewed Independent Balanced example returns ten ordinal predictions with an evidence record for each.',
        'examples/research/reviewed.json   /   P20 · reviewed.py   /   research release · predictions.json',
        table(
            [10, 18, 14, 18, 20, 20],
            ['Rank', 'Protein', 'Anchor', 'Recovery', 'Historical', '2024 record'],
            [(i + 1, t, r if r is not None else '-', k, yn(d), yn(u)) for i, (t, r, k, d, u) in enumerate(REVIEWED)],
            nums=(0, 2, 3, 4, 5),
            strong=(0, 3),
            font=11.4,
            caption='Anchor is the original protected order. A dash means absent from the anchor ten. Recovery is the independent reference position recorded by the reviewed worker. Historical and 2024 flags refer to supporting records on this target.',
        ),
        sub(
            'What the metadata adds',
            'O76039 leads without direct historical support or a 2024 registration flag. Its presence demonstrates that the worker can propose that accession. It cannot establish the correctness of this unfamiliar-target prediction. Q07343 entered beyond the anchor list and occupies rank four.',
        ),
        sub(
            'What happens on the six-row library?',
            'A reviewed Joint Balanced check applied the tail policy to four queries with qualifying peers. Two unlinked rows used the recovery fallback. The optional response model covered 39 of 60 positions. A separate reviewed Independent Selective check covered 5 of 10.',
        ),
        note(
            'Do not fill in absent scores',
            'The reviewed export leaves retrieval, molecular, ranking and selection scores blank. Its ranks remain usable. The response field can also be missing for an accession outside the 2,607-protein response axis.',
        ),
        label='Practical 6   /   Reviewed coverage',
    )


def schema():
    return page(
        9,
        'What to keep from a completed run',
        'Keep the exact request and entire verified result directory. A targets table alone loses unissued rows, release provenance and integrity information.',
        'src/aigis/release/contracts.py · EVIDENCE, exports, deliver, verify   /   established.py · _rank',
        table(
            [31, 69],
            ['Result file', 'Use it for'],
            [
                (
                    '`complete.json`',
                    'Read the release and request identity, canonical input digest and output-file hashes. The writer creates this receipt last.',
                ),
                ('`status.tsv`', 'Account for every submitted query, including withheld entries.'),
                ('`predictions.json`', 'Inspect nested prediction, query evidence, provenance and score definitions.'),
                (
                    '`targets.tsv`',
                    'Analyse one row per returned accession. Evidence fields are JSON inside TSV columns.',
                ),
            ],
        ),
        sub('Interpret the columns before plotting'),
        table(
            [34, 66],
            ['Field', 'Meaning in the research release'],
            [
                ('`rank` and `accession`', 'Authoritative ordinal position and UniProt identifier.'),
                ('`retrieval_score`', 'Protein posterior mass across all 2,117 eligible targets.'),
                ('`molecular_score`', 'Normalised calibrated offer mass, with ID-aligned averaging if installed.'),
                ('`ranking_score`', 'After any library sharing and before Selective adjustment.'),
                ('`selection_score`', 'Final unprotected Selective priority on the established route.'),
                ('`response_margin`', 'Separate standardised comparison among measured-response positions.'),
                ('`response_status`', '`available`, `not_requested`, `overlap_guard` or `outside_response_axis`.'),
            ],
            font=11.6,
        ),
        note(
            'Reproduce before comparing',
            'Use `verify` with the original request. The request digest is based on a consistent JSON encoding. A separate digest binds the canonical query table. A valid receipt checks the recorded files and fields. It cannot certify scientific accuracy.',
        ),
        label='Stage 6   /   Output contract',
    )


def web():
    return page(
        9,
        'Use the private staging interface',
        'The research interface connects to a private local service. A visible input form or a rendered molecule alone does not establish a working predictor.',
        'src/aigis/release/staging.py · Staging, Jobs, serve   /   stage/index.html, stage/app.js',
        flow(
            [
                ('Authorise', 'private session'),
                ('Submit', 'one JSON request'),
                ('Predict', 'isolated worker'),
                ('Download', 'verified result'),
            ]
        ),
        sub(
            '1. Start a private session',
            'The operator starts `serve` with the CLI installation file. Connect on the same host via the authorised interface. The service listens on IPv4 loopback and defaults to port 8765. Keep session credentials out of reports.',
        ),
        sub(
            '2. Choose a route available in that installation',
            'Select coverage, mode, objective and optional response. Review the submitted rows and preview the structure where useful. The server validates the same request fields as the command line. A preview is a chemistry check only.',
        ),
        sub(
            '3. Preserve the evidence',
            'Save the request and all four downloads promptly. The server accepts up to three jobs, runs one at a time and retains at most eight job records. Downloads disappear from memory at shutdown or after 30 minutes. A private reviewed result may also persist outside the browser.',
        ),
        table(
            [32, 68],
            ['Interface state', 'What it demonstrates'],
            [
                ('Structure preview', 'The chemistry parser can interpret this structure.'),
                ('Request accepted', 'The request fits a supported profile. No ranking is available yet.'),
                (
                    'Verified result',
                    'The worker completed a calculation and the recorded files passed consistency checks.',
                ),
            ],
        ),
        note(
            'Deployment status',
            'This is private research staging. Public operation would require a separate deployment decision, data-handling review and a supported inference service.',
        ),
        label='Practical 7   /   Private staging',
    )


def troubleshooting():
    return page(
        9,
        'Diagnose a result without changing it',
        'Start with the request and the completion record. If a result is valid but surprising, inspect the applied policy before questioning a score.',
        'src/aigis/release/contracts.py, installation.py, runner.py   /   P20 · backends.py, direct.py',
        table(
            [30, 32, 38],
            ['Symptom', 'Likely reason', 'Next action'],
            [
                (
                    'Preparation fails.',
                    'Malformed JSON, repeated ID, non-parent structure or unavailable profile.',
                    'Check the five public fields, row limits and canonical structures.',
                ),
                (
                    'Preparation succeeds but prediction fails.',
                    'A source or private installation check failed, or an auxiliary worker is unavailable.',
                    'Run the installation check in its supported environment. Keep the error and restore only authorised, matching assets.',
                ),
                (
                    'No complete receipt.',
                    'The worker did not finish writing the result.',
                    'Treat the directory as incomplete. Diagnose the failure and use a new folder for any retry.',
                ),
                (
                    'Fewer results than submitted.',
                    'The established overlap guard withheld one or more rows.',
                    'Inspect status.tsv and report the eligible denominator. Do not substitute lookups for withheld rows.',
                ),
                (
                    'An alert retains ten ranks.',
                    'A reviewed protection or fallback was applied.',
                    'Read the applied route and identity fields. Check the missing response explanation.',
                ),
                (
                    'Joint equals Independent.',
                    'No useful peers, low trust, or an unchanged final order.',
                    'Inspect contributing contacts and shared status. Check the actual library supplied.',
                ),
                (
                    'Ranking scores look out of order.',
                    'Selective changed unprotected positions.',
                    'Read the recorded rank, panel slot and selection priority.',
                ),
                (
                    'Response is blank.',
                    'Off, withheld or outside the response axis.',
                    'Read the status for the specific accession.',
                ),
            ],
            font=11.6,
            pad=5.6,
        ),
        note(
            'Preserve the original files',
            'A changed file breaks the recorded digest. Analyse a copy and retain the comparison code. If the issue concerns an identifier, check the exact axis before merging on a name.',
        ),
        label='Stage 6   /   Troubleshooting',
    )


def sheets():
    return [
        starts(),
        predict(),
        trace(),
        nominates(),
        single(),
        supplied(),
        first_neighbour(),
        voted(),
        donor_bound(),
        detour(),
        incoming(),
        trace_change(),
        observed_selective(),
        placement_numbers(),
        operational(),
        contrast(),
        peer_admission(),
        broader(),
        schema(),
        web(),
        staging_checks(),
        session(),
        accelerated(),
        timing(),
        troubleshooting(),
    ]


def staging_checks():
    return page(
        9,
        'What passed through private staging?',
        'Eleven checks on the installed research worker exercised ordinary predictions, an optional installation, overlap handling and repeated structures. All used unlabelled inputs.',
        'docs/release-verification.json · http   /   docs/private-staging.md, examples/research/',
        table(
            [40, 15, 15, 15, 15],
            ['Request', 'Rows', 'Issued', 'Targets', 'Margins'],
            [
                ('Established single', '1', '1', '10', 'Off'),
                ('Established library', '6', '6', '60', 'Off'),
                ('Independent batch', '6', '6', '60', 'Off'),
                ('Independent Selective', '6', '6', '60', '60'),
                ('Joint Selective', '6', '6', '60', '60'),
                ('Joint, equal average', '6', '6', '60', 'Off'),
                ('Repeated structures', '8', '8', '80', 'Off'),
                ('Overlap example', '2', '1', '10', 'Off'),
                ('Reviewed single', '1', '1', '10', 'Off'),
                ('Reviewed Independent Selective', '1', '1', '10', '5'),
                ('Reviewed Joint Balanced', '6', '6', '60', '39'),
            ],
            nums=(1, 2, 3, 4),
            font=11.5,
            pad=4.35,
            caption='Margins count targets with available separate response evidence. Off means the request did not ask for a response. A withheld query has no target rows.',
        ),
        sub(
            'Two useful checks on counting',
            'Eight rows with repeated structures produced eight issued lists and only six distinct library voters. For the overlap example one row was withheld. The issued prediction had one eligible voter in total and no contributing peers.',
        ),
        sub(
            'An ordinary fallback within one library',
            'The reviewed Joint test applied the tail to four rows and retained recovery on two. Its first query had three qualifying peers. The different routes are visible within the same response.',
        ),
        note(
            'What the checks establish',
            'The interface and workers exchanged data successfully. The counts show what was issued. Without outcome labels these inputs cannot establish precision, efficacy or superiority of one strategy.',
        ),
        label='Practical 8   /   Verified examples',
    )


def session():
    return page(
        9,
        'Many requests, one model in memory',
        'A warm process keeps fitted assets available between requests. Each request still has its own chemical identity checks, library graph, output directory and verification record.',
        'src/aigis/release/session.py · Session, batch   /   docs/release-verification.json · cpu, warm',
        code(
            'aigis-research batch series single.json library.json --installation cpu.json',
            'aigis-research verify series/0001 --request single.json',
            'aigis-research verify series/0002 --request library.json',
            title='Separate requests on an authorised established CPU installation',
            caption='The series includes an index in batch.json. The first request cannot vote in the second. A scientific library must arrive as a single Joint request.',
        ),
        sub(
            'What loading costs',
            'The kernel installation used 275 files occupying 4.24 GiB. A relocation test copied those assets, checked their digests and reproduced the single and library predictions. The average installation used 296 files and 4.65 GiB. Environment and temporary files are additional.',
        ),
        table(
            [38, 20, 21, 21],
            ['Five threads, full kernel', 'Fresh CLI', 'Warm A', 'Warm B'],
            [
                ('One molecule, Independent', '49.058 s', '7.633 s', '6.384 s'),
                ('Six molecules, Joint', '51.731 s', '9.788 s', '7.849 s'),
            ],
            nums=(1, 2, 3),
            font=11.45,
            caption='Wall times from individual CPU tests. The first single request in the warm series took 50.676 s. A and B denote subsequent calls in that series.',
        ),
        mathbox(
            'Six rows / 7.849 s = 0.764 rows per second in this call',
            'Largest process in the warm series ≈ 2.71 GiB resident',
            title='Read one measurement',
            caption='A maximum over processes can be below the total memory requirement. Loading, compilation, caches and concurrent work can all affect timing.',
        ),
        sub(
            'When this is useful',
            'The batch command and the private server with `--warm` can amortise setup for any established CPU profile. Choose a regular worker for reviewed coverage or separate response.',
        ),
        note(
            'A boundary check is different from a scaling curve',
            'Across four session tests, 28 requests completed. A 161-row case had six distinct voters. The 512-row case had just six eligible rows. Neither measures the cost of 512 distinct eligible structures.',
        ),
        label='Practical 9   /   Repeated requests',
    )


def first_neighbour():
    return page(
        9,
        'Why example-02 is the closest peer',
        'The simple average on the previous page is a descriptive comparison. The actual first neighbour search weights the primary fingerprint more heavily. We can reproduce it from the public structures.',
        'examples/research/library.json   /   P20 · joint/context_kernel20.py   /   study/check_structures.py',
        table(
            [20, 14, 14, 19, 14, 19],
            ['View', 'Shared', 'Union', 'Tanimoto', 'Weight', 'Product'],
            [
                ('Local', '38', '42', '.904762', '.6288', '.568914'),
                ('Features', '33', '34', '.970588', '.1044', '.101329'),
                ('Paths', '400', '418', '.956938', '.1044', '.099904'),
                ('Pairs', '151', '163', '.926380', '.0812', '.075222'),
                ('Torsions', '36', '39', '.923077', '.0812', '.074954'),
                ('Total', '', '', '', '1.0000', '.920324'),
            ],
            nums=(1, 2, 3, 4, 5),
            font=11.45,
            pad=4.4,
            strong=(5,),
            caption='For example-01 versus example-02. Each product uses the exact fraction. Display rounding explains the final decimal if you sum the printed values.',
        ),
        mathbox(
            'Local term = 0.6288 × (38 / 42) = 0.5689143',
            'Total = sum of the five terms = 0.9203239',
            title='First chemical search',
            caption='The same pair has equal-view mean 0.9363490. Both numbers describe the same two structures, with different weights.',
        ),
        table(
            [28, 14, 14, 14, 14, 16],
            ['Peer order', '02', '04', '03', '05', '06'],
            [
                ('First search', '.920324', '.665656', '.642634', '.319770', '.136618'),
            ],
            nums=(1, 2, 3, 4, 5),
            font=11.5,
        ),
        sub(
            'Which search supplied each contact?',
            'The six molecules have distinct voting identities. Excluding example-01 leaves just five peers. The first search has room for twelve. All five enter here, so the alternative chemistry and distribution-overlap searches cannot add further identities. In a larger library they can.',
        ),
        note(
            'A reproducible boundary',
            'The model then combines chemical comparisons with predicted target evidence. The value 0.920324 ranks a potential neighbour. The trained contact model decides how much information should actually travel.',
        ),
        label='Practical 4   /   Recomputed contact candidates',
    )


def placement_numbers():
    return page(
        9,
        'Recover a real placement calculation',
        'The public single and selective-response results contain enough information to cross-check a hidden intermediate for example-01. Use the same guarded kernel in both files.',
        'P20 · selective_kernel.py · adjust   /   joint/residual_relay20.py · payload   /   study/check_examples.py',
        sub(
            '1. Identify two different occupants of slot four',
            'O60341 is fourth in the molecular ranking. O60760 is fourth in the Joint panel. The panel uses the original **molecular spacing** at position four. O60760 has zero risk, so its selection score equals the fourth molecular log sigmoid, with no penalty.',
        ),
        mathbox(
            'ln sigmoid(z₄) = −5.0383526613',
            'u₄ = exp(−5.0383526613) = 0.0064844216',
            'p₄ = 0.0277127456     from the molecular row for O60341',
            'D = Σᵢ uᵢ = u₄ / p₄ ≈ 0.23398698',
            title='2. Reconstruct the normalising sum over 112 offers',
            caption='The slot refers to the molecular order before Joint sharing. Dividing by O60760’s own molecular share here would mix two different positions.',
        ),
        mathbox(
            'u₁ = D × 0.1811042726 ≈ 0.04237604',
            'z₁ = ln[u₁ / (1 − u₁)] ≈ −3.117872',
            title='3. Return to the Independent leader Q9Y5N1',
        ),
        table(
            [24, 25, 25, 26],
            ['Protein', 'Molecular mass', 'Sigmoid u', 'Raw margin z'],
            [
                ('Q9Y5N1', '.18110427', '.04237604', '−3.11787'),
                ('O60341', '.02771275', '.00648442', '−5.03185'),
                ('Q15858', '.01409309', '.00329760', '−5.71126'),
            ],
            nums=(1, 2, 3),
            font=11.3,
            pad=4.7,
            caption='Derived from the unrounded public results. The final two columns are reconstructed quantities. The molecular mass for Q15858 comes from its Joint record.',
        ),
        note(
            'A useful consistency check',
            'For a penalised slot, first add 1.6 times its risk back to its selection score. All seven slots agree within 0.00000002. A separate trace measured D = 0.2339869834 and confirmed all three margins. This inversion does not apply to an average of two masses.',
        ),
        label='Practical 5   /   Derived from public outputs',
    )


def peer_admission():
    return page(
        9,
        'Can a missing offer still reach rank two?',
        'Example-01 had Q15858 in its 112 offers. Example-05 shows the stronger effect of Joint Prediction. Other molecules introduce targets that the recipient did not nominate at all.',
        'examples/research · outputs/library/ and agreement/library/   /   study/observed.py, check_examples.py',
        table(
            [20, 10, 17, 18, 18, 17],
            ['Model', 'Rank', 'Protein', 'Retrieval', 'Incoming', 'Ranking'],
            [
                (model, rank, code, f'{retrieval:.6f}', f'{incoming:.6f}', f'{ranking:.6f}')
                for model, (_, rows) in ADMISSIONS.items()
                for rank, code, retrieval, incoming, ranking in rows
            ],
            nums=(1, 3, 4, 5),
            strong=(0, 4),
            font=11.35,
            pad=4.9,
            caption='All six displayed rows have `kernel_offer` false and molecular score zero. The incoming column divides the unrounded ranking score by the recipient’s trust. The output is the Joint Balanced result.',
        ),
        mathbox(
            'If p = 0, then ranking = (1 − trust) × 0 + trust × incoming',
            'Kernel          0.617223 × 0.104621 ≈ 0.064575     rank 2',
            'Agreement   0.437503 × 0.094176 ≈ 0.041202     rank 4',
            title='Why Q9Y5N1 can compete on example-05',
            caption='The retrieval score of approximately 0.000266 comes from upstream scoring of all 2,117 proteins. A zero placement mass here means the offer was absent, regardless of that nonzero retrieval field.',
        ),
        sub(
            'What changed in the second installation?',
            'The candidate set is the same. Both the level of trust and the message have changed. Q9Y5N1 and Q9UKP6 still enter the ten. O60760 and Q07343 no longer make the cut.',
        ),
        note(
            'Which ceiling applies?',
            'For a fixed Independent model, scoring alone cannot recover a protein outside the offers. A Joint library can admit it through another speaker. An analysis of Joint coverage must therefore consider the reachable speakers as well as the receiver.',
        ),
        label='Operator comparison   /   Peer admission',
    )


def donor_bound():
    return page(
        9,
        'Find the decisive speaker from the downloads',
        'Can we identify the main source of the Q15858 vote before seeing any internal weights? Yes. One peer must supply over 95% of the incoming mass on this protein.',
        'examples/research/outputs/library/predictions.json   /   P20 · joint/two_step20.py   /   study/check_examples.py',
        table(
            [14, 22, 64],
            ['Speaker', 'Mass p', 'How to find it'],
            [
                ('02', '0.017064', 'Closest chemical neighbour. Read molecular_score for Q15858.'),
                ('03', '0.814617', 'The largest molecular mass on Q15858 among the five peers.'),
                ('04', '0.008834', 'Read the same field in example-04.'),
                ('05', '0.008293', 'Read the same field in example-05.'),
                ('06', '< 0.005899', 'Q15858 is missing from its ten. Use the cutoff below.'),
            ],
            nums=(1,),
            font=11.4,
            pad=4.3,
            strong=(1,),
        ),
        mathbox(
            'Joint score on 06 ≥ (1 − 0.021369) × p₀₆',
            'p₀₆ ≤ 0.00577224 / (1 − 0.021369) ≈ 0.0058983',
            title='Bound the missing mass from the tenth score',
            caption='A nonnegative peer message can only add to the retained molecular term. A missing target cannot rank above the tenth score on this Balanced list.',
        ),
        mathbox(
            '0.247438 ≤ w × 0.814617 + (1 − w) × 0.017064',
            'w ≥ (0.247438 − 0.017064) / (0.814617 − 0.017064) ≈ 0.288851',
            'Fraction from 03 ≥ 0.288851 × 0.814617 / 0.247438 ≈ 0.95096',
            title='Let w be the effective weight on 03 among all speakers',
            caption='Every other peer contributes at most 0.017064 per unit weight. Giving all remaining weight to this upper limit yields the smallest possible w. Rounded here after computing on the full output.',
        ),
        note(
            'Why the distinction matters',
            'A lower bound near 29% on the speaker’s voting weight implies over 95% of this target’s incoming mass. A different target can depend on a different speaker in the very same graph.',
        ),
        label='Practical 4   /   A bound from public scores',
    )
