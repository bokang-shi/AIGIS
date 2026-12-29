"""Molecular input, exact fingerprint demonstration and route-specific identity rules."""

import math

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    SILVER,
    SOFT,
    WARM,
    WARN,
    WHITE,
    B,
    C,
    R,
    circ,
    figure,
    flow,
    line,
    mathbox,
    note,
    page,
    para,
    rect,
    sub,
    table,
    text,
)


def structures(c, w, h):
    def benzene(cx, cy, methyl):
        r = 27
        pts = [
            (cx + r * math.cos(-math.pi / 2 + i * math.pi / 3), cy + r * math.sin(-math.pi / 2 + i * math.pi / 3))
            for i in range(6)
        ]
        for j, (a, b) in enumerate(zip(pts, pts[1:] + pts[:1])):
            line(c, *a, *b, FOREST, 1.6)
            if j % 2 == 0:

                def inside(p):
                    return cx + 0.78 * (p[0] - cx), cy + 0.78 * (p[1] - cy)

                line(c, *inside(a), *inside(b), FOREST, 1.15)
        line(c, cx, cy - r, cx, cy - r - 15, FOREST, 1.55)
        text(c, cx, cy - r - 19, 'OH', B, 12.4, FOREST, 'center')
        if methyl:
            x, y = pts[1]
            line(c, x, y, x + 17, y - 9, JADE, 1.65)
            text(c, x + 22, y - 6, 'CH', B, 12, JADE)
            text(c, x + 35.5, y - 4, '3', B, 10, JADE)

    rect(c, 0, 0, w, h, SOFT)
    for x, word, name, special in [(49, 'Oc1ccccc1', 'Phenol', False), (294, 'Cc1ccccc1O', '2-Methylphenol', True)]:
        benzene(x, 68, special)
        text(c, x + 79, 46, name, B, 13.5, FOREST)
        text(c, x + 79, 67, word, C, 10.5, GREY)
        text(c, x + 79, 87, '8 heavy atoms' if special else '7 heavy atoms', R, 11.3, JADE)
    line(c, 243, 14, 243, h - 14, SILVER)


def parse():
    return page(
        2,
        'Read a molecule as a graph',
        'SMILES is a compact way to write a molecular graph. Atoms become vertices, bonds become edges and matching digits close a ring.',
        'P20 · interface.py · Request.parse   /   molecules.py · canonical   /   direct.py · KernelRequest',
        figure(
            112,
            structures,
            'Two demonstration structures. The second adds a methyl group next to the hydroxyl group. The diagrams show connectivity, independent of how the strings were written.',
        ),
        sub(
            'Read `c1ccccc1O` from left to right',
            'The six lower-case `c` symbols denote aromatic carbons. The two `1` symbols close the ring. Oxygen has a single connection to the ring and an implicit hydrogen. RDKit validates the graph and writes a **canonical** string, a reproducible representation under a given engine. Here the output is `Oc1ccccc1`.',
        ),
        table(
            [27, 22, 51],
            ['Input', 'Decision', 'Reason'],
            [
                ('`c1ccccc1O`', 'Parse', 'One connected molecule. It still needs clearance.'),
                ('`Oc1ccccc1`', 'Same graph', 'A second spelling provides no extra evidence.'),
                ('`CCO.[Na+]`', 'Reject', 'The public request must contain one parent per row.'),
                ('`[*]CC`', 'Reject', 'A wildcard position does not specify an atom.'),
                ('`[CH3:1]O`', 'Reject', 'An atom-mapping index is outside the input contract.'),
                ('`CCO sample`', 'Reject', 'Names and spaces belong outside the SMILES field.'),
            ],
        ),
        note(
            'What is preserved',
            'The entry point preserves charge, isotope labels and specified stereochemistry in the canonical string. Its separate neutralisation check serves identity screening. It does not make the neutralised form the model input.',
        ),
        label='Stage 1   /   Input contract',
    )


def fpstrip(c, w, h):
    patterns = [
        '011000101000100001100010001110001',
        '011100101001100001100010011100100',
        '011101101100110010110111111100111',
        '000011100001101010111001010100001',
        '010101100000010010010100010000110',
    ]
    for i, (name, bits) in enumerate(zip(('Local', 'Features', 'Paths', 'Pairs', 'Torsions'), patterns)):
        y = 6 + 17 * i
        text(c, 0, y + 10, name, B, 11, FOREST)
        for j, ch in enumerate(bits):
            rect(c, 63 + 11 * j, y, 9.5, 10, JADE if ch == '1' else CELADON)
        text(c, w - 1, y + 9.6, '2,048 bits', R, 10.8, GREY, 'right')
    line(c, 63, h - 12, 425, h - 12, JADE)
    for xx in [63, 425]:
        line(c, xx, h - 17, xx, h - 8, JADE)
    rect(c, 173, h - 20, 141, 20, WHITE)
    text(c, 243.5, h - 8.5, 'Five complementary views', B, 10.9, FOREST, 'center')


def views():
    return page(
        2,
        'Five ways to describe the same graph',
        'A fingerprint records whether structural patterns are present. Hashing maps many possible patterns into a fixed number of positions. Distinct patterns can share a bit.',
        'src/aigis/_molecule.py · fingerprints   /   P20 · native/carrier20.py · chemistry',
        figure(
            112,
            fpstrip,
            'Schematic strips. Each dark square represents a set bit. The patterns are illustrative. The next page uses real molecular fingerprints.',
        ),
        table(
            [22, 34, 44],
            ['View', 'How it is built', 'What it can distinguish'],
            [
                (
                    '`r2`',
                    'Morgan atom neighbourhoods, radius 2.',
                    'Local atomic environments extending up to two bonds. A primary identity check also uses this view.',
                ),
                (
                    '`feat`',
                    'Morgan, radius 2, using feature-based atom invariants.',
                    'Related local chemical roles can match even if the exact atom labels differ.',
                ),
                (
                    '`path`',
                    'RDKit fingerprint, maximum path length 6.',
                    'Bond connectivity and extended arrangements of substructures.',
                ),
                (
                    '`pairs`',
                    'Atom-pair fingerprint with chirality enabled.',
                    'Atom types separated by particular graph distances.',
                ),
                (
                    '`torsion`',
                    'Topological torsion fingerprint with chirality enabled.',
                    'Local sequences of connected atoms. These describe graph paths without requiring a 3D conformer.',
                ),
            ],
        ),
        mathbox(
            '5 × 2,048 bits = 10,240 bits = 1,280 bytes per molecule',
            'n molecules → unsigned byte array of shape (n, 5, 256)',
            title='Storage before model-specific transformations',
            caption='Packing groups eight positions into a byte. A 512-row request occupies 655,360 bytes for these views alone. Index arrays, libraries and model state require separate memory.',
        ),
        para(
            'A chiral input can still share a primary Morgan fingerprint with another stereoisomer. Preserving stereochemistry in the string and using it in every calculation are separate decisions.'
        ),
        label='Stage 1   /   Molecular representation',
    )


def compare(c, w, h):
    aa = {65, 389, 745, 807, 1088, 1199, 1380, 1602, 1750, 1778, 1873}
    bb = {287, 807, 1057, 1088, 1199, 1380, 1391, 1602, 1607, 1619, 1722, 1750, 1831, 1873, 1999}
    positions = sorted(aa | bb)
    text(c, 0, 13, 'Position', B, 10.8, FOREST)
    for j, num in enumerate(positions):
        x = 80 + j * 22
        text(c, x + 9, 13, str(num), R, 10.25, GREY, 'center', 21)
        for i, s in enumerate((aa, bb, aa & bb)):
            rect(c, x, 22 + 20 * i, 18, 15, FOREST if i == 2 and num in s else JADE if num in s else FOG)
    for i, s in enumerate(['Phenol', '2-Methylphenol', 'Shared']):
        text(c, 0, 33 + 20 * i, s, B, 10.4, FOREST, limit=75)
    text(c, 80, h - 1, 'Only the 19 occupied positions of the primary 2,048-bit vectors are shown.', R, 10.4, GREY)


def overlap():
    return page(
        2,
        'Calculate similarity from real bits',
        'Let A and B denote sets of positions containing a one. Intersection counts shared bits. Union counts every occupied position once.',
        'src/aigis/_molecule.py   /   P20 · native/chemical_learn20.py · formula   /   RDKit 2024.03.4',
        figure(97, compare),
        mathbox(
            'Tanimoto     T = |A ∩ B| / |A ∪ B| = 7 / (11 + 15 − 7) = 0.368421',
            'Dice             D = 2 |A ∩ B| / (|A| + |B|) = 14 / 26 = 0.538462',
            title='Primary fingerprint',
            caption='For non-empty unions, D = 2T / (1 + T). The ordering for one view is monotone. Averaging after transforming each view need not preserve that ordering.',
        ),
        table(
            [25, 11, 11, 14, 14, 25],
            ['View', '|A|', '|B|', 'Shared', 'Union', 'Tanimoto'],
            [
                ('Local', 11, 15, 7, 19, '0.368421'),
                ('Features', 8, 13, 7, 14, '0.500000'),
                ('Paths', 36, 76, 36, 76, '0.473684'),
                ('Pairs', 19, 26, 15, 30, '0.500000'),
                ('Torsions', 8, 11, 4, 15, '0.266667'),
                ('Mean', '', '', '', '', '0.421754'),
            ],
            nums=(1, 2, 3, 4, 5),
            strong=(5,),
            caption='Computed with the repository fingerprint generators. No training data, target measurements or predictor access are required.',
        ),
        sub(
            'Why average the five values?',
            'Combining every bit in one long vector would give the path fingerprint far more influence here. A mean of the five Tanimoto values gives each view equal influence. The calibrated kernel then transforms that mean. The historical evidence search uses its own similarity calculations.',
        ),
        note(
            'Handle empty views explicitly',
            'The kernel calculation sets T to 1 for two empty views. A non-empty view compared with an empty one gives 0. Other search routines may use a different convention.',
        ),
        label='Stage 1   /   Reproducible calculation',
    )


def guardfig(c, w, h):
    for x, label, status in [(33, 'A', 'join'), (164, 'B', 'join'), (302, 'C', 'block'), (470, 'D', 'pass')]:
        col = WARN if status == 'block' else GREY if status == 'join' else FOREST
        circ(c, x, 35, 17, col)
        text(c, x, 39.4, label, B, 13.3, WHITE, 'center')
    for a, b, desc in [(33, 164, 'same key'), (164, 302, 'same bits')]:
        line(c, a + 18, 35, b - 18, 35, GREY, 1.5)
        text(c, (a + b) / 2, 25, desc, B, 10.8, GREY, 'center')
    line(c, 341, 13, 341, 91, SILVER, 0.85, (3, 3))
    for x, label in [(33, 'alias'), (164, 'bridge'), (302, 'alert'), (470, 'clear')]:
        text(c, x, 67, label, B, 10.7, JADE if x > 345 else WARN, 'center')
    rect(c, 0, 78, 323, 25, WARM)
    text(c, 162, 95, 'Withhold all three linked rows', B, 12.3, WARN, 'center')
    rect(c, 359, 78, w - 359, 25, FOG)
    text(c, (359 + w) / 2, 95, 'Issue one row', B, 12.3, FOREST, 'center')


def identity():
    return page(
        2,
        'Who is allowed to vote?',
        'The established route screens for historical and development overlap. It also groups aliases so that copying a molecule cannot manufacture independent support.',
        'P20 · direct.py · clearance   /   native/chemistry_clear20.py   /   joint/library_graph19.py · canonical',
        sub(
            'Three ways to connect rows',
            'The implementation uses the first 14 characters of an InChIKey as a connectivity identifier. It computes one for the input and one for the uncharged form. A SHA-256 digest of the packed primary fingerprint supplies a third identity test. Equality on any of these can link two rows.',
        ),
        figure(
            104,
            guardfig,
            'Illustrative links. A and C need not match directly. B connects them, so all three share the consequence of the alert.',
        ),
        sub(
            'Check a component before selecting a representative',
            'A **component** is a set of rows connected through any sequence of links. Compare the rows with signed historical identity indices and the union of later training chemistry. A veto propagates through a linked group. A clear component can supply multiple output rows but contributes only one representative to the voting graph.',
        ),
        table(
            [33, 67],
            ['Situation', 'Interpretation'],
            [
                ('Invalid SMILES', 'The request fails validation. Correct the input and submit it anew.'),
                ('Overlap guard', 'The chemistry is withheld. No replacement prediction is fabricated.'),
                ('One usable identity', 'There is no independent sender. Context cannot supply an extra vote.'),
                ('A nearby analogue', 'Chemical similarity without a matching identity can be useful evidence.'),
            ],
        ),
        note(
            'Use the correct guard for the route',
            'The reviewed worker has different historical and refresh protections. It can retain a protected list where the established worker would withhold. Report these states separately.',
            True,
        ),
        label='Stage 1   /   Identity and leakage',
    )


def representations():
    return page(
        2,
        'Where do molecular embeddings fit?',
        'An embedding is a learned numerical representation. A chemical fingerprint instead applies specified rules. Both can be fixed inputs to a separate learned model.',
        'docs/architecture.md · stages 1 and 2   /   P20 · native/carrier20.py, native/KERNEL_RESULTS.md',
        sub(
            'The earlier multiview predictor',
            'In the earlier system a graph network, **CheMeleon**, encoded the bonded structure and a language model, **MoLFormer**, encoded molecular tokens. Their selected internal layers supplied frozen vectors. The language representation used a canonical string without stereochemistry.',
        ),
        table(
            [32, 24, 44],
            ['Historical input', 'Width', 'What entered the mixer'],
            [
                ('Fingerprint block', '10,240 bits', 'One joint token and five individual view tokens.'),
                ('CheMeleon layer 6', '2,048 values', 'One token from the molecular graph.'),
                ('MoLFormer layer 11', '768 values', 'One token from the molecular string.'),
                (
                    'Multiview attention',
                    '8 × 256 values',
                    'Two mixing layers and eight attention heads. Missing views were masked.',
                ),
            ],
            caption='A token is a vector the network processes as one unit. Learned pooling combined the tokens for three roles. The historical attention network had about 45.9 million parameters.',
        ),
        sub(
            'The established research worker',
            'The current molecular calculation uses the five packed fingerprints directly. It compares them with signed historical ligand records and with a fitted support set. A **kernel** maps a pair of structures to a similarity value that a regression can combine across many examples. Chapter 4 works through the solve.',
        ),
        flow(
            [
                ('5 views', 'packed bits'),
                ('Similarity', 'historical ligands'),
                ('Scores', '2,117 targets'),
                ('Offers', '112 per model'),
            ]
        ),
        note(
            'A common reading mistake',
            'The older 8-token network explains a research result in its own setting. Adding its vector widths to the current established model would give a fictitious input dimension. The reviewed worker has a separate asset chain in Chapter 8.',
        ),
        label='Stage 1   /   Representation lineage',
    )


def sheets():
    return [parse(), views(), overlap(), identity(), representations()]
