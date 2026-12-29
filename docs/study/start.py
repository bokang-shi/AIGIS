"""The scientific question, six computational responsibilities, and route selection."""

import math

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    INK,
    JADE,
    SAGE,
    SOFT,
    STAGES,
    WHITE,
    B,
    R,
    arrow,
    circ,
    columns,
    figure,
    line,
    note,
    page,
    para,
    rect,
    small,
    sub,
    table,
    text,
)
from workshop import routes


def circuit(c, w, h):
    # Left margin marks stable responsibilities. Each lane follows a distinct worker.
    x1, x2 = 27, 270
    d = 233

    def group(x, y, head, desc, col=FOREST):
        rect(c, x, y, d, 33, col)
        text(c, x + d / 2, y + 14, head, B, 12.5, WHITE, 'center', d - 8)
        text(c, x + d / 2, y + 26, desc, R, 10.2, CELADON, 'center', d - 8)

    def stage(y, i):
        circ(c, 10, y, 9, FOREST)
        text(c, 10, y + 3.7, str(i), B, 11.4, WHITE, 'center')
        text(c, 26, y + 4, STAGES[i - 1], B, 13.1, FOREST, limit=454)

    def box(x, y, width, label, what, fill=FOG):
        rect(c, x, y, width, 40, fill)
        text(c, x + 8, y + 15, label, B, 11.6, FOREST, limit=width - 14)
        text(c, x + 8, y + 30, what, R, 10.8, INK, limit=width - 14)

    def link(x, y, z):
        arrow(c, x, y, x, z, JADE, 1.2, 4)

    for previous, following in zip((10, 130, 209, 288, 367), (130, 209, 288, 367, 446)):
        arrow(c, 10, previous + 11, 10, following - 11, SAGE, 1.15, 4.5)
    stage(10, 1)
    box(
        x1,
        24,
        w - x1,
        'SMILES plus unique query identifiers',
        'Validate a single parent, canonicalise and check identities. Select one target catalogue.',
        CELADON,
    )
    for xx in (x1 + d / 2, x2 + d / 2):
        link(xx, 64, 77)
    group(x1, 78, 'Established targets', '2,117 eligible proteins')
    group(x2, 78, 'Reviewed human proteins', '20,429 catalogue positions', JADE)
    for y, i, aa, bb, cc, dd in [
        (
            130,
            2,
            'Five fingerprints and signed banks',
            'Molecular heads, protein scores and kernel',
            'Historical and refreshed predictions',
            'Compute evidence against the installed banks',
        ),
        (
            209,
            3,
            'Form a shortlist for each molecule',
            '96 consensus offers plus 16 kernel additions',
            'Transfer to less familiar proteins',
            'Align protein evidence and propose challengers',
        ),
        (
            288,
            4,
            'Score offers using 213 features',
            'Place targets, then allow Joint messages',
            'Evaluate admissions against the anchor',
            'Joint tail policy protects the first five ranks',
        ),
        (
            367,
            5,
            'Balanced or Selective',
            'Selective can replace ranks 4 to 10',
            'Policy chosen with the reviewed worker',
            'Selective requires Independent Prediction',
        ),
        (
            446,
            6,
            'An issued row has ten distinct targets',
            'Record withheld queries and guard reasons',
            'Keep route and fallback information',
            'Record where protected results were used',
        ),
    ]:
        stage(y, i)
        box(x1, y + 14, d, aa, bb, FOG if i % 2 == 0 else SOFT)
        box(x2, y + 14, d, cc, dd, FOG if i % 2 == 0 else SOFT)
        # A common left rail links the six duties. Each lane has the same sequence.
    for xx in (x1 + d / 2, x2 + d / 2):
        link(xx, 500, 513)
    box(
        x1,
        514,
        w - x1,
        'Optional measured-response annotation follows the final order',
        'Attach a separate margin or reason for missing evidence. Preserve every returned rank.',
        CELADON,
    )


def architecture():
    return page(
        1,
        'The six-stage architecture',
        'Follow one column from top to bottom. The numbers identify scientific responsibilities. A worker may compute several of them together.',
        'docs/architecture.md   /   P20 · CANDIDATE.md, reviewed.py   /   docs/research-release.md',
        figure(555, circuit),
        label='System map',
        anchor='architecture',
    )


def mechanism(c, w, h):
    for x, title, subtitle in [
        (0, 'Reference ligands', 'Recorded assays'),
        (184, 'New structure', 'Similar fragments'),
        (360, 'Related proteins', 'Biological context'),
    ]:
        small(c, x, 12, title)
        text(c, x, 30, subtitle, R, 11.6, GREY)

    # Molecules are schematic. Two share a ring and one differs in substituents.
    def ring(x, y, col, arm, extension):
        points = [(x + 20 * math.cos(i * math.pi / 3), y + 20 * math.sin(i * math.pi / 3)) for i in range(6)]
        for a, b in zip(points, points[1:] + points[:1]):
            line(c, *a, *b, col, 2)
        line(c, x + 20, y, x + 36, y + arm, col, 2)
        if extension:
            line(c, x + 36, y + arm, x + 50, y + arm - 10, col, 2)
        line(c, x - 20, y, x - 30, y - 9, col, 2)

    ring(39, 70, JADE, 8, False)
    ring(39, 135, GREY, -8, True)
    ring(219, 102, FOREST, 9, True)
    arrow(c, 100, 70, 183, 98, JADE, 1.2, 5)
    arrow(c, 100, 135, 183, 106, GREY, 1.2, 5)
    text(c, 143, 72, 'close', B, 10.9, JADE, 'center')
    text(c, 143, 139, 'further', B, 10.9, GREY, 'center')
    for i, (x, y, label) in enumerate([(390, 69, 'P'), (465, 102, 'R'), (390, 137, 'Q')]):
        if i == 0:
            line(c, 390, 69, 465, 102, SAGE, 3.5)
            line(c, 390, 137, 465, 102, SAGE, 1.1, dash=(3, 3))
        circ(c, x, y, 17, JADE if i == 0 else FOREST if i == 1 else GREY)
        text(c, x, y + 4.6, label, B, 13.3, WHITE, 'center')
    arrow(c, 277, 102, 369, 71, JADE, 1.2, 5)
    arrow(c, 277, 102, 369, 135, GREY, 1.2, 5)
    text(c, 321, 69, 'active', B, 11, JADE, 'center')
    text(c, 321, 139, 'weak', B, 11, GREY, 'center')
    text(c, 433, 57, 'related', R, 10.2, GREY)
    text(c, 432, 151, 'distant', R, 10.2, GREY)


def why():
    return page(
        1,
        'Which proteins deserve a closer look?',
        'AIGIS ranks candidate human protein targets from a small molecule’s structure. The scientific question is which ten hypotheses to investigate first.',
        'README.md   /   docs/architecture.md   /   P20 · README.md, CANDIDATE.md',
        sub(
            'Start with an imperfect but useful observation',
            'A **ligand** is a molecule considered in relation to a protein. Structurally similar ligands often share targets. A useful first predictor finds similar recorded molecules and collects their measured targets. One molecule may be active against several proteins, so more than one answer can be right.',
        ),
        figure(
            161,
            mechanism,
            'Illustration. The two reference records point towards P and Q with different signs. A biological relationship supplies an additional reason to consider R.',
        ),
        sub(
            'Why chemistry alone can mislead',
            'Small changes in a molecule can alter activity sharply. Distant structures may act on the same protein. Extensively studied proteins accumulate many records, while an unfamiliar protein can have almost none. An algorithm rewarded for predicting what was studied can appear to recognise binding.',
        ),
        sub(
            'Why combine three kinds of evidence',
            '**Chemical similarity** relates the query to known ligands. **Protein relationships** connect targets whose evidence may transfer. **Pharmacological measurements** distinguish strong from weak observations. The model must decide how far to trust each source and whether it earns a place in ten.',
        ),
        note(
            'A useful scientific boundary',
            'A rank is a prioritisation decision. It establishes no affinity, mechanism of action, causal effect, clinical benefit or suitable dose. Unmeasured pairs stay unknown.',
        ),
        label='Scientific motivation',
    )


def axes():
    return page(
        1,
        'Choose the prediction you need',
        'Make three decisions before choosing a model. Record all three with the results. A fourth switch controls whether to request response evidence.',
        'P20 · CANDIDATE.md, reviewed.py   /   docs/research-release.md',
        table(
            [24, 35, 41],
            ['Choice', 'First option', 'Second option'],
            [
                (
                    'Context',
                    '**Independent Prediction**\nRank from the molecule and fixed historical evidence.',
                    '**Joint Prediction**\nAllow other eligible molecules in the supplied library to influence the result.',
                ),
                (
                    'Coverage',
                    '**Established**\n2,117 eligible human targets with historical representation.',
                    '**Reviewed**\n20,429 positions in a dated human protein catalogue. Includes weakly supported proteins.',
                ),
                (
                    'Objective',
                    '**Balanced**\nUse the ordinary ranking policy for this route.',
                    '**Selective**\nPrefer a route intended to reduce weak returns, subject to protection rules.',
                ),
                (
                    'Annotation',
                    '**Off**\nRequest the target list alone.',
                    '**Measured response**\nAttach a separate assay-derived score where eligible.',
                ),
            ],
            font=11.5,
        ),
        sub('Which combinations are exposed?'),
        table(
            [28, 25, 23, 24],
            ['Coverage', 'Context', 'Balanced', 'Selective'],
            [
                ('Established', 'Independent', 'Yes, default', 'Yes'),
                ('Established', 'Joint', 'Yes', 'Yes'),
                ('Reviewed', 'Independent', 'Yes', 'Yes'),
                ('Reviewed', 'Joint', 'Yes', 'Unavailable'),
            ],
            strong=(0,),
        ),
        note(
            'Recommended starting point',
            'For a single new compound start with the guarded full-kernel model, established coverage, Independent Prediction and Balanced ranking. Leave response off unless assay interpretation is a separate question. Operators can also install Agreement or the two-model average.',
        ),
        para(
            'Use Joint Prediction for a deliberately assembled library. A queue of unrelated requests from different users has no scientific justification as a common library.'
        ),
        label='Operating choices',
    )


def contract():
    return page(
        1,
        'What the ten ranks actually mean',
        'Suppose an issued row returns proteins P, Q and R at the top. Only later do we obtain the information needed to assess the ranking.',
        'P20 · interface.py, direct.py, native/chemical_measure20.py   /   docs/architecture.md',
        table(
            [12, 20, 24, 44],
            ['Rank', 'Protein', 'Known later', 'What an evaluator can say'],
            [
                ('1', 'P', 'Measured active', 'A recovered active target and a successful first rank.'),
                ('2', 'Q', 'Unmeasured', 'An unknown pair. It occupies a slot and earns no measured credit.'),
                ('3', 'R', 'Measured weak', 'A weak return. It may indicate genuine recognition of an assayed pair.'),
                ('4 to 10', 'Seven others', 'Unmeasured', 'No further measured credit in this example.'),
                (
                    'Outside ten',
                    'S',
                    'Measured active',
                    'A missed active. Inspect nomination, admission and ordering separately.',
                ),
            ],
            caption='Illustration with fictitious protein letters. Chapter 11 derives the metrics on a larger example.',
        ),
        columns(
            [
                sub('What changed if S rises?', smallhead=True),
                para(
                    'Moving S from rank 11 to rank 9 gains one active in ten. Moving S from 9 to 2 improves early precision while the active count stays fixed.'
                ),
            ],
            [
                sub('What changed if R falls?', smallhead=True),
                para(
                    'Replacing R with an unknown removes one measured weak hit. Without another measurement, this cannot establish that the replacement is biologically safer.'
                ),
            ],
        ),
        sub(
            'The denominator matters',
            'Count input rows, identities eligible to vote, issued predictions, withheld rows and queries with a measured active separately. Report the subset used for each metric. Otherwise an apparent gain could result from refusing difficult inputs.',
        ),
        note(
            'Do not extrapolate across rows',
            'The evidence scale depends on the procedure and competitors for this molecule. A value twice as large need not imply twice the chance of activity. The declared rank is authoritative even when auxiliary scores differ.',
        ),
        label='Reading a result',
    )


def editions():
    return page(
        1,
        'One architecture, several generations',
        'Architecture v1.0 fixes the six duties. A software release identifies the actual calculations and assets that perform them.',
        'docs/architecture.md   /   P20 · README.md, DIRECT.md, CANDIDATE.md, CLOSEOUT.md',
        table(
            [28, 38, 34],
            ['Generation', 'What it established', 'How to use it here'],
            [
                (
                    'Earlier public architecture',
                    'Five fingerprints, learned molecular embeddings, ligand transfer, multiview attention, dose-aware ordering and replacement.',
                    'Read for design rationale and historical experiments. Its 72-candidate description belongs to that generation.',
                ),
                (
                    'Expanded catalogue',
                    'An aligned 20,429-position axis, biological support for less familiar proteins and conservative admission rules.',
                    'The reviewed worker retains a separate evidence and policy stack.',
                ),
                (
                    'Phase XX molecular route',
                    'A reproducible calculation from a submitted structure with identity checks, a similarity kernel and learned placement.',
                    'The guarded kernel underlies established coverage in the research release.',
                ),
                (
                    'Phase XXII research release',
                    'The research interface adds Agreement as an optional model. It preserves safeguards and records output provenance.',
                    'Use this version for commands and interpretation. Check the installation as well as the source revision.',
                ),
            ],
            font=11.6,
        ),
        sub(
            'Three claims require three kinds of evidence',
            '**A historical score** belongs to the recorded benchmark and information available at that time. **A runnable-model comparison** must reconstruct features without the held rows. **A software test** can prove that a request completed and its output passed checks. These answer different questions.',
        ),
        note(
            'Reading rule',
            'Where a description differs across generations, use the worker and assets named by the current installation. Chapters 2 to 7 follow the established route. Chapter 8 describes the separate reviewed route. Chapter 12 explains why the distinction matters.',
        ),
        label='Version guide',
    )


def sheets():
    return [why(), architecture(), axes(), contract(), reading(), editions(), routes()]


def reading():
    return page(
        1,
        'Read one score from left to right',
        'Track the molecule along a row and the protein down a column. Most implementation details make sense once you know which rows and columns a calculation can use.',
        'Notation for Chapters 2 to 10   /   P20 · native/KERNEL_RESULTS.md, joint/forecast_service20.py',
        table(
            [24, 39, 37],
            ['Object', 'Meaning', 'Concrete example'],
            [
                (
                    'Query',
                    'A submitted molecule whose target list you need.',
                    'One SMILES string with a unique query identifier.',
                ),
                (
                    'Profile',
                    'A record of how a reference ligand relates to proteins.',
                    'A historical ligand with three measurements.',
                ),
                (
                    'Carrier',
                    'A profile with recorded evidence for the protein currently being considered.',
                    'One of those three measurements belongs to protein P.',
                ),
                (
                    'Axis',
                    'An ordered set of identities shared across arrays.',
                    'Column 14 must denote the same protein in each score matrix.',
                ),
                (
                    'Mask',
                    'A yes-or-no field controlling which entries may contribute.',
                    'A protein can be known but outside a particular benchmark.',
                ),
                (
                    'Offer',
                    'An eligible target selected for detailed ranking.',
                    'P reaches a list of 112. It can still miss the final ten.',
                ),
            ],
            font=11.35,
            pad=4.7,
        ),
        sub(
            'Three often-confused numbers',
            'A **margin** is a real-valued model output. A **mass** is a nonnegative share that sums to one across a declared set. A **rank** is a position after a decision rule. Values 6, 3 and 1 could be normalised to masses 0.6, 0.3 and 0.1, then ordered first, second and third. The workers use specific transformations before normalisation.',
        ),
        sub(
            'Three model terms',
            'A **head** learns one output, such as the chance that a report exists. A **kernel** measures similarity between two inputs so a fitted model can reuse information across examples. **Calibration** here usually means a fitted adjustment for ranking. Test separately whether any number is a reliable probability.',
        ),
        note(
            'What a role means in the current worker',
            'Role numbers 0 to 3 identify development partitions. A model omitting role 2 was fitted without examples from that group. A fresh request can use several such fits. Chapter 10 explains why the development estimate must follow a stricter rule.',
        ),
        label='Working vocabulary',
    )
