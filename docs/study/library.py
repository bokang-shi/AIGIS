"""The established Joint Prediction graph and supplied-library dependence."""

import math

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    SAGE,
    SILVER,
    WARN,
    WHITE,
    B,
    Q,
    R,
    arrow,
    circ,
    figure,
    line,
    mathbox,
    note,
    page,
    rect,
    sub,
    table,
    text,
)


def library_map(c, w, h):
    text(c, 0, 11, 'INDEPENDENT PREDICTION', B, 10.7, FOREST)
    text(c, 272, 11, 'JOINT PREDICTION', B, 10.7, FOREST)
    line(c, 249, 4, 249, h - 4, SILVER)
    for base in (0, 272):
        for i, label in enumerate(('A', 'B', 'C')):
            t = base + 24
            y = 51 + 56 * i
            circ(c, t, y, 15, FOREST)
            text(c, t, y + 4.7, label, B, 12.5, WHITE, 'center')
            arrow(c, t + 17, y, t + 45, y)
            rect(c, t + 47, y - 15, 57, 30, FOG)
            text(c, t + 75.5, y + 4, 'p' + label, B, 12.9, FOREST, 'center')
            if base:
                y2 = 107 if i != 1 else 51
                arrow(c, t + 105, y + 6 * (1 if i == 0 else -1), t + 154, y2, JADE, 0.95, 4.5)
                if i == 1:
                    arrow(c, t + 105, y + 5, t + 154, 163, JADE, 0.95, 4.5)
            arrow(c, t + 106, y, t + 154, y)
            rect(c, t + 157, y - 15, 45, 30, CELADON)
            text(c, t + 179.5, y + 4.2, 'Top 10', B, 11.6, FOREST, 'center')
    text(c, 0, h - 1, 'One distribution per molecule', R, 11.2, GREY)
    text(c, 272, h - 1, 'Context can change several ranks', R, 11.2, GREY)


def context():
    return page(
        6,
        'A library changes the question',
        'Independent Prediction depends on the submitted structure and the installed model. Joint Prediction also conditions on the other eligible molecules supplied together.',
        'P20 · CANDIDATE.md   /   joint/PAIR_TRAINING.md, relay_runtime20.py · network',
        figure(
            203,
            library_map,
            'Each p is a target distribution. The links on the right are illustrative. No measured label from A, B or C enters their Joint predictions.',
        ),
        sub(
            'When context is scientifically meaningful',
            'A collection of related analogues can provide several partial views of the same target programme. A weak hint for A can become more convincing if B and C agree and a separate model judges that their measured target panels are likely to overlap.',
        ),
        sub(
            'When context is a liability',
            'A heterogeneous screen can mix unrelated objectives. An analogue series can also share a weak measurement, a counter-screen or an assay bias. A high chance of sharing a report is compatible with different true activities.',
        ),
        table(
            [33, 67],
            ['Question', 'Choice'],
            [
                (
                    'What can one structure tell us?',
                    'Use Independent Prediction. Batch distinct rows for convenience without exchanging target evidence.',
                ),
                (
                    'What does this specific library suggest?',
                    'Use Joint Prediction and preserve every submitted row, identity decision and library boundary.',
                ),
                (
                    'How stable is the answer?',
                    'Compare the same query independently and in prespecified library compositions. Keep the two results separate.',
                ),
            ],
        ),
        label='Stage 4   /   Context',
    )


def contact():
    return page(
        6,
        'How a molecule finds its peers',
        'A peer is an eligible representative of another chemical identity. The established worker proposes contacts through two chemical searches and a prediction-overlap search.',
        'P20 · joint/context_kernel20.py · numpy_search   /   peer_interest20.py · candidates   /   ballot_live20.py',
        table(
            [26, 13, 13, 13, 15, 20],
            ['Chemical search', 'Local', 'Feature', 'Path', 'Pairs', 'Torsion'],
            [
                ('First 12', '0.6288', '0.1044', '0.1044', '0.0812', '0.0812'),
                ('Next 12', '0.1000', '0.3400', '0.1800', '0.2200', '0.1600'),
            ],
            nums=(1, 2, 3, 4, 5),
            caption='Weights on the five Tanimoto values. The second search excludes identities selected by the first. Both exclude the recipient’s own component.',
        ),
        sub(
            'A numerical comparison',
            'For the pair in Chapter 2, the first weighted similarity is approximately 0.39557. The second is 0.44477. A different emphasis on chemical features can discover an analogue that a primary-fingerprint search missed.',
        ),
        sub(
            'Find up to 24 more identities',
            'The next search compares the assigned carrier-list distributions on the entire target axis. It uses a Bhattacharyya coefficient, the dot product of the square roots of the two distributions. Chemical selections are excluded.',
        ),
        mathbox(
            'p = [0.64, 0.36]                  q = [0.25, 0.75]',
            'overlap = √(0.64 × 0.25) + √(0.36 × 0.75)',
            '             = 0.4000 + 0.5196 ≈ 0.9196',
            caption='The worker rounds square roots multiplied by 32,767 before taking dot products. This fixes ties across block layouts. The illustration uses unrounded arithmetic.',
        ),
        note(
            'Count distinct eligible identities',
            'With m eligible representatives, a recipient obtains min(m - 1, 48) candidate contacts. A 14-row library with 12 eligible owners supplies at most 11 neighbours per received prediction. A second spelling cannot add a second sender.',
        ),
        label='Stage 4   /   Graph construction',
    )


def edge():
    return page(
        6,
        'Learn whether a contact is useful',
        'For a directed pair of molecules i and j, the edge learner estimates whether the historical labels of the two molecules share any reported target.',
        'P20 · joint/peer_interest20.py · features, columns   /   peer_weight20.py   /   PAIR_TRAINING.md',
        table(
            [24, 39, 37],
            ['Training pair', '2nd molecule reports', 'Shared-report label'],
            [
                ('First reports P, Q', 'Q weak and R active', '1, because Q is reported by both.'),
                ('First reports P, Q', 'R and S active', '0, because no report overlaps.'),
            ],
            caption='Only training pairs have this label. Either sign counts. A zero need not mean that the molecules have disjoint binding profiles.',
        ),
        sub(
            'Ninety-six inputs to the selected edge model',
            'Sixteen chemistry features cover five Tanimotos, extrema, two blends, five relative bit counts and two overall sizes. Five selected molecular distributions each contribute 16 comparisons. They describe concentration, shared first choices, overlap at three and twelve, cross-scores and common mass.',
        ),
        mathbox(
            '16 + 5 × 16 = 96 selected columns',
            title='Inputs to the shared-report fit',
            caption='The descriptor builder prepares 128 columns. The selected model uses Assigned, Reports, response-adjusted Assigned, Protein and Consensus. Two reassigned comparisons are reserved for controls.',
        ),
        sub(
            'Direction matters',
            'A narrow distribution for i and a diffuse one for j can make the two directions different. The model sees their ordered peaks and how much evidence each assigns to the other’s preferred proteins. Identity numbers, publication names, dates and assay labels are excluded from these features.',
        ),
        note(
            'How it was trained',
            'Each of four omitted-role LightGBM fits uses 110 rounds, at most 25 leaves, maximum depth 6 and learning rate 0.08. Training includes entire roles, random libraries near 96 and chemically close libraries near 96. The fresh worker averages the four edge estimates.',
        ),
        label='Stage 4   /   Directed pair prediction',
    )


def relay_edges(c, w, h):
    loc = {'A': (74, 78), 'B': (218, 24), 'C': (218, 132)}
    for a, b, s in [
        ('A', 'B', 0.8),
        ('A', 'C', 0.4),
        ('B', 'A', 0.6),
        ('B', 'C', 0.6),
        ('C', 'A', 0.4),
        ('C', 'B', 0.2),
    ]:
        x, y = loc[a]
        u, v = loc[b]
        d = math.hypot(u - x, v - y)
        dx = (u - x) / d
        dy = (v - y) / d
        col = FOREST if a == 'A' else JADE
        arrow(
            c,
            x + 18 * dx - 5 * dy,
            y + 18 * dy + 5 * dx,
            u - 19 * dx - 5 * dy,
            v - 19 * dy + 5 * dx,
            col,
            1.9 * s + 0.35,
            5,
        )
        text(c, (x + u) * 0.5 - 17 * dy, (y + v) * 0.5 + 17 * dx + 3.5, f'{s:.1f}', B, 11.4, col, 'center')
    for name, (x, y) in loc.items():
        circ(c, x, y, 18, FOREST if name == 'A' else JADE)
        text(c, x, y + 4.8, name, B, 13, WHITE, 'center')
    line(c, 279, 6, 279, h - 6, SILVER)
    for i, (a, t) in enumerate(
        [
            ('A consults B and C', 'Report estimates 0.8 and 0.4'),
            ('B consults A and C', 'Report estimates 0.6 and 0.6'),
            ('C consults A and B', 'Report estimates 0.4 and 0.2'),
        ]
    ):
        text(c, 302, 26 + 46 * i, a, B, 12.5, FOREST)
        text(c, 302, 43 + 46 * i, t, R, 11.5, GREY)


def trust():
    return page(
        6,
        'How much evidence should A borrow?',
        'Arrows point from a receiver towards a peer it consults. The maximum pair score sets total trust. Squared pair scores divide that trust among contacts.',
        'P20 · joint/two_step20.py · transition   /   relay_runtime20.py · network',
        figure(
            156,
            relay_edges,
            'Toy library of three eligible molecular owners. Pair scores are illustrative outputs of the edge models.',
        ),
        mathbox(
            'τᵢ = min(0.85, maxⱼ sᵢⱼ)              Wᵢⱼ = sᵢⱼ² / Σₖ sᵢₖ²',
            title='For a row with positive contact weight',
            caption='If the sum is zero, the worker sets trust to zero and retains the molecular answer. At least 15% of the original distribution remains even at maximum trust.',
        ),
        table(
            [19, 17, 26, 38],
            ['Receiver', 'Trust', 'Sum of squares', 'Normalised contacts'],
            [
                ('A', '0.80', '0.64 + 0.16', 'B 0.80, C 0.20'),
                ('B', '0.60', '0.36 + 0.36', 'A 0.50, C 0.50'),
                ('C', '0.40', '0.16 + 0.04', 'A 0.80, B 0.20'),
            ],
        ),
        sub(
            'A single exchange',
            'Let pA, pB and pC be molecular target distributions. A keeps 20% of pA and places 80% of its borrowed weight on B. The result of a single exchange would be 0.20 pA + 0.64 pB + 0.16 pC. The selected procedure allows B and C to consult other contacts once.',
        ),
        note(
            'Why both trust and relative weight?',
            'If the only peer scores 0.04, its normalised weight is still one. The trust term limits that peer to 4% of the total. This prevents automatic full borrowing from a weak neighbourhood.',
        ),
        label='Stage 4   /   Worked library example',
    )


def echo(c, w, h):
    for i, (name, steps, decision) in enumerate(
        [
            ('Path ending at another owner', ('A', 'B', 'C'), 'Keep C’s contribution'),
            ('Attempted return to A', ('A', 'B', 'A'), 'Leave this part with B'),
        ]
    ):
        y = 33 + i * 65
        text(c, 0, y - 19, name, B, 11.8, FOREST)
        for j, label in enumerate(steps):
            x = 21 + j * 83
            col = WARN if i == 1 and j == 2 else FOREST if j == 0 else JADE
            circ(c, x, y + 4, 15, col)
            text(c, x, y + 8, label, B, 12, WHITE, 'center')
            if j > 0:
                arrow(c, x - 66, y + 4, x - 17, y + 4, col, 1.3, 5)
        text(c, 222, y + 8, decision, B, 12.2, WARN if i else JADE)
        if i:
            line(c, 174, y - 9, 200, y + 17, WHITE, 1.3)
            arrow(c, 180, y + 24, 105, y + 24, WARN, 1.05, 4.5)
    text(c, w - 3, 44, 'A → B → C', Q, 11.4, FOREST, 'right')
    text(c, w - 3, 109, 'A → B → B', Q, 11.4, FOREST, 'right')


def second():
    return page(
        6,
        'Prevent a molecule from vouching for itself',
        'A second contact can bring information from another compound. A path returning to the receiver or one of its aliases would duplicate its own evidence.',
        'P20 · joint/two_step20.py · route, advance, mix   /   joint/residual_relay20.py · combine',
        figure(131, echo),
        sub(
            'What B sends to A',
            'B keeps 40% of its direct evidence. Its trust is 0.60 and half its contacts point back to A, so another 0.60 × 0.50 = 0.30 stays with B. The remaining 0.30 comes from C. For C, 0.40 × 0.80 returns to A and is redirected to C.',
        ),
        mathbox(
            'B to A     mᴮ = (0.40 + 0.60 × 0.50) pᴮ + 0.60 × 0.50 pᶜ',
            '                      = 0.70 pᴮ + 0.30 pᶜ',
            'C to A     mᶜ = (0.60 + 0.40 × 0.80) pᶜ + 0.40 × 0.20 pᴮ',
            '                      = 0.92 pᶜ + 0.08 pᴮ',
            title='First avoid the self-return',
        ),
        mathbox(
            'Message to A = 0.80 mᴮ + 0.20 mᶜ = 0.576 pᴮ + 0.424 pᶜ',
            'Final A = 0.20 pᴬ + 0.80 × (0.576 pᴮ + 0.424 pᶜ)',
            '            = 0.20 pᴬ + 0.4608 pᴮ + 0.3392 pᶜ',
            title='Then mix using A’s original contact weights and trust',
        ),
        note(
            'A useful audit',
            'The final three coefficients add to one. A’s own coefficient is still exactly 0.20. A two-contact path may introduce evidence from a molecule outside A’s first contact set, but no path routes A’s own evidence back into the borrowed part.',
        ),
        label='Stage 4   /   Two-contact propagation',
    )


def stripes(c, w, h):
    labs = 'PQRS'
    groups = [(0.5, 0.3, 0.2, 0), (0.1672, 0.5048, 0.1568, 0.1712), (0.170784, 0.420576, 0.180096, 0.228544)]
    cols = [FOREST, JADE, '#557261', '#7B8D73']
    for i, (tag, v) in enumerate(zip(('Independent', 'One exchange', 'Two contacts'), groups)):
        y = 13 + i * 36
        text(c, 0, y + 16, tag, B, 11.6, FOREST)
        x = 93
        for j, a in enumerate(v):
            size = (w - 93) * a
            if a:
                rect(c, x, y, size - 1, 24, cols[j])
                text(c, x + size / 2, y + 16, f'{labs[j]}  {a:.2f}', B, 10.8, WHITE, 'center', size - 4)
            x += size


def numerical():
    return page(
        6,
        'How does the calibrated order change?',
        'Apply the three coefficients to a miniature four-target universe. The live calculation uses all 2,117 columns, including zero mass outside each molecular offer set.',
        'P20 · joint/residual_relay20.py · payload, combine   /   two_step20.py · advance, mix',
        table(
            [23, 15, 15, 15, 17, 15],
            ['Protein', 'A', 'B', 'C', 'Final A', 'Rank'],
            [
                ('P', '0.50', '0.08', '0.10', '0.170784', '4'),
                ('Q', '0.30', '0.65', '0.18', '0.420576', '1'),
                ('R', '0.20', '0.12', '0.25', '0.180096', '3'),
                ('S', '0', '0.15', '0.47', '0.228544', '2'),
            ],
            nums=(1, 2, 3, 4, 5),
            strong=(1,),
        ),
        mathbox(
            'Q = 0.20 × 0.30 + 0.4608 × 0.65 + 0.3392 × 0.18',
            '    = 0.060000 + 0.299520 + 0.061056 = 0.420576',
            'S = 0.20 × 0 + 0.4608 × 0.15 + 0.3392 × 0.47 = 0.228544',
            title='Two rows of the matrix multiplication',
        ),
        figure(
            113,
            stripes,
            'Illustrative shares for A. The bars keep the target order fixed so the changing amount assigned to each protein is visible. Rounding can make displayed values sum to slightly over or under one.',
        ),
        sub(
            'The leading target changes from P to Q',
            'The Independent order is P, Q, R, S. After two contacts it is Q, S, R, P. S had no local mass for A. Its strong contribution from C gives it second place. A protein absent from A’s initial 112 can reach the calibrated ten. A verified learned order can still take precedence.',
        ),
        note(
            'The effect is conditional',
            'The example contains no measurements for A, B or C, so it cannot tell us whether the change is correct. That requires a separate evaluation on known outcomes.',
        ),
        label='Stage 4   /   Joint target ordering',
    )


SUPPLY = [
    ('Random 96', 0.683381, 0.684474, 0.684880),
    ('Dispersed 96', 0.683130, 0.683730, 0.684665),
    ('Chemically close 96', 0.695269, 0.694323, 0.696413),
    ('Random 512', 0.697613, 0.697426, 0.698492),
    ('Complete roles', 0.710219, 0.710858, 0.711978),
]


def supply(c, w, h):
    low = 0.67
    high = 0.715

    def xx(x):
        return 123 + (w - 157) * (x - low) / (high - low)

    for a in [0.67, 0.68, 0.69, 0.70, 0.71]:
        x = xx(a)
        line(c, x, 22, x, h - 6, CELADON)
        text(c, x, 13, f'{a:.2f}', R, 10.6, GREY, 'center')
    line(c, xx(0.671951), 20, xx(0.671951), h - 6, JADE, 0.95, (3, 2))
    for i, (label, one, two, avg) in enumerate(SUPPLY):
        y = 36 + i * 23
        text(c, 0, y + 4, label, B, 11.2, FOREST)
        line(c, xx(0.671951), y, xx(two), y, SAGE, 2)
        circ(c, xx(two), y, 4.1, FOREST)
        text(c, w - 1, y + 4, f'{two:.4f}', B, 11.1, FOREST, 'right')


def experiment():
    return page(
        6,
        'Will a smaller library work as well?',
        'The same later molecules were repeatedly arranged into different development libraries. The graph was rebuilt inside each collection.',
        'P20 · joint/TANIMOTO_EVIDENCE.md · Changing the supplied library',
        figure(
            147,
            supply,
            'Later MAP@10. The dashed line marks Independent Prediction at 0.671951. Each dot shows the full-kernel two-contact result. The horizontal axis starts at 0.67.',
        ),
        table(
            [39, 20, 20, 21],
            ['Library', 'One contact', 'Two contacts', 'Average, two'],
            [(tag, f'{a:.6f}', f'{b:.6f}', f'{c:.6f}') for tag, a, b, c in SUPPLY],
            nums=(1, 2, 3),
            strong=(2,),
            caption='18,323 later queries, 14,631 with a measured active. The last column uses the two-model molecular average. All five layouts reuse the same cohort.',
        ),
        sub(
            'Relatedness helps, but more propagation can hurt',
            'At about 96 owners, chemical clustering moved two-contact MAP from 0.684474 to 0.694323. Under that clustered layout the single-contact version scored 0.695269. Related molecules make useful contacts easier to find and can also reinforce redundant information.',
        ),
        note(
            'Do not promise the complete-role figure to a client',
            'A full held role contains thousands of molecules. The research request limit is 512 rows. Splitting one intended Joint library into chunks changes the graph. Report the supplied collection and its size with each comparison.',
            True,
        ),
        label='Stage 4   /   Library sensitivity',
    )


def audit():
    return page(
        6,
        'Explain a library-dependent result',
        'A fair report names the molecules allowed to influence one another, the ranking procedure and the observations used to judge the output.',
        'P20 · joint/TANIMOTO_EVIDENCE.md, PAIR_TRAINING.md   /   CANDIDATE.md',
        sub(
            '1. Preserve the comparison unit',
            'Record the request digest, group boundaries, objectives, model installation and the number of accepted identities. Keep a matched Independent result for the same chemistry. If the question concerns external validity, predefine whether the entire test library will be available together.',
        ),
        sub(
            '2. Separate gains from costs',
            'In the pooled development comparison, full-kernel Joint Prediction changed 3,741 leaders. At ten, 732 active records entered and 244 were displaced. Weak returns also increased. Counting only the new actives would hide both costs.',
        ),
        table(
            [31, 18, 18, 17, 16],
            ['Record in ten', 'Entered', 'Left', 'Net', 'Meaning'],
            [
                ('Active', '732', '244', '+488', 'Gain'),
                ('Weak', '737', '315', '+422', 'Cost'),
                ('Unknown', '65,749', '66,659', '-910', 'Open'),
                ('Total', '67,218', '67,218', '0', 'Fixed'),
            ],
            nums=(1, 2, 3),
            caption='Unknown entries follow by subtraction from the reported 67,218 exchanges. A fixed ten conserves the number of slots. The earlier 3,518 queries retained their Independent result.',
        ),
        sub(
            '3. Separate a useful change from its explanation',
            'Pooled mean average precision rose from 0.678226 to 0.709592. The change in active-over-weak preference was +0.017087, with an interval from -0.006959 to +0.041133. The clearer finding concerns retrieval. Shared reporting can explain some of the gain even when response directions differ.',
        ),
        note(
            'Supervisor question',
            'Would a single compound from a new laboratory attain the complete-library result? No estimate here establishes that. The relevant starting point would be the guarded Independent procedure on a comparable cohort.',
        ),
        label='Stage 4   /   Scientific interpretation',
    )


def sheets():
    from production import community, consistency, library_order
    return [context(), contact(), edge(), consistency(), trust(), second(), numerical(), library_order(), community()]
