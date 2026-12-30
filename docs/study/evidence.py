"""Established historical census and separate ligand and protein conditioning steps."""

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    INK,
    JADE,
    SILVER,
    WARN,
    WHITE,
    B,
    R,
    arrow,
    circ,
    columns,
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


def history():
    return page(
        3,
        'What is stored about a ligand?',
        'A historical profile connects one fingerprint identity to the human proteins for which some evidence exists. A carrier of P is a profile with a record for P.',
        'P20 · admission/curve20.py · registration   /   native/carrier20.py, native/POSTERIOR.md',
        flow(
            [
                ('Source records', 'ligand and target'),
                ('Consolidate', 'primary identity'),
                ('Assign signs', 'preserve conflicts'),
                ('Index', '953,394 profiles'),
            ]
        ),
        sub(
            'Keep the source of a sign',
            'A **sign** distinguishes an active from a weak report. **Exposure** means that some association or observation exists. A ligand can supply exposure without an interpretable sign. Repeated records for the same profile and target set flags in one combined record.',
        ),
        table(
            [21, 33, 46],
            ['Source code', 'Historical meaning', 'What the established census accepts'],
            [
                (
                    'C and P23',
                    'Quantitative ChEMBL records and the BindingDB patent collection through 2023.',
                    'An unopposed sign takes priority. Conflicting signs remain exposure only, even if W has an apparent answer.',
                ),
                (
                    'W',
                    'The wider association library with its own positive and weak records.',
                    'Use an unopposed proxy sign only in the absence of a C/P23 record for this pair.',
                ),
                ('B', 'Broad association evidence.', 'Contributes registration without assigning a measured sign.'),
                (
                    'No record',
                    'An unmeasured pair.',
                    'No carrier entry for this target. An unknown can still enter as a ranking alternative.',
                ),
            ],
            font=11.5,
        ),
        sub(
            'An example of precedence',
            'C active plus W weak gives an active C/P record. C active plus P23 weak gives an unresolved record. W weak alone gives a proxy weak. B alone gives exposure. None of those cases can be reconstructed reliably from “the ligand was in a database”.',
        ),
        note(
            'The clock is part of the model',
            'The later bank used here has 953,394 distinct primary profiles. The earlier historical experiment had 794,027. The mixture of source vintages and contemporary annotations makes the pooled comparison retrospective.',
        ),
        label='Stage 2   /   Historical evidence',
    )


def matrix(c, w, h):
    cells = [
        ('L1', '0.84', 'A', 'W', '', 'B', ''),
        ('L2', '0.80', 'A', '', '', 'W', ''),
        ('L3', '0.78', '', 'W', 'A', '', ''),
        ('L4', '0.63', '?', 'A', '', '', 'W'),
        ('L5', '0.57', '', '', 'B', '', 'A'),
    ]
    for j, name in enumerate(['Profile', 'Similarity', 'P', 'Q', 'R', 'S', 'T']):
        xx = [30, 119, 210, 272, 334, 396, 458][j]
        text(c, xx, 13, name, B, 11.7, FOREST, 'center')
    for i, row in enumerate(cells):
        y = 20 + 21 * i
        text(c, 30, y + 13.3, row[0], B, 11.1, FOREST, 'center')
        rect(c, 81, y + 3, 76 * float(row[1]), 11, CELADON)
        text(c, 165, y + 13.2, row[1], R, 10.9, INK, 'right')
        for j, s in enumerate(row[2:]):
            x = 182 + 62 * j
            f = {'A': JADE, 'W': WARN, '?': GREY, 'B': CELADON, '': FOG}[s]
            rect(c, x, y, 56, 17.7, f)
            text(c, x + 28, y + 12.5, s, B, 10.7, FOREST if s == 'B' else WHITE, 'center')
    for x, s, t in [
        (0, 'A', 'active'),
        (88, 'W', 'weak'),
        (170, 'B', 'broad only'),
        (286, '?', 'conflict'),
        (383, '', 'no record'),
    ]:
        f = {'A': JADE, 'W': WARN, '?': GREY, 'B': CELADON, '': FOG}[s]
        rect(c, x, 135, 21, 16, f)
        text(c, x + 10.5, 146.7, s, B, 10.8, FOREST if s == 'B' else WHITE, 'center')
        text(c, x + 26, 146.7, t, R, 11.1, GREY)


def ordering():
    return page(
        3,
        'Search across all historical profiles',
        'For one query, the same chemical order supports many target-specific searches. Each column of the illustration tells a different story.',
        'P20 · admission/excess20.cpp · sim, add   /   admission/CURVE.md   /   native/carrier20.py',
        figure(
            154,
            matrix,
            'Illustrative records ordered by chemical similarity. P has two close active profiles. Q has two close weak profiles and a more distant active one. The first active profile for T is outside the first four rows.',
        ),
        sub(
            'A weighted Tanimoto search',
            'Let t1 to t5 be similarities in the five views from Chapter 2. This census gives the primary view two votes. An empty union contributes zero here. The scanner rounds onto a 16-bit scale and gives tied similarities the rank at the end of their block.',
        ),
        mathbox(
            's = (2t₁ + t₂ + t₃ + t₄ + t₅) / 6',
            's = (5 × 0.421754386 + 0.368421053) / 6 = 0.412865497',
            'stored bin = floor(65,535 × s + 0.5) = 27,057',
            title='Chapter 2 pair, using the census rule',
        ),
        columns(
            [
                sub('A global prefix', smallhead=True),
                para(
                    'Keeping only the first two ligands in this picture would omit R and T entirely. Frequent targets can crowd out rare ones.'
                ),
            ],
            [
                sub('A search for each target', smallhead=True),
                para(
                    'The scanner follows every eligible column. A separate local calculation selects up to 12 carriers of each protein, including more distant ones.'
                ),
            ],
        ),
        note(
            'Keep two budgets separate',
            'A ligand retrieval depth k controls which historical profiles enter a calculation. The final budget K = 10 controls how many proteins a successful prediction returns. Neither is the 112-offer ranking width.',
        ),
        label='Stage 2   /   Similarity census',
    )


def prevalence():
    return page(
        3,
        'When is a cluster surprising?',
        'A protein observed in half the library should appear often near any query. A prevalence correction asks whether its carriers arrive earlier than expected.',
        'P20 · admission/excess20.cpp   /   admission/curve20.py · R, D   /   native/carrier_features20.py',
        mathbox(
            'Expected count     e = r × p / M',
            'Positive excess      E = max(k − e, 0) / √(k + e + 1)',
            title='At depth r in a library of M profiles',
            caption='p is the number of profiles carrying this target and evidence type. k counts those already reached. The scanner retains the maximum excess and its earliest attaining point.',
        ),
        table(
            [19, 18, 22, 41],
            ['Depth r', 'Seen k', 'Expected e', 'E for M = 1,000 and p = 50'],
            [
                ('10', 1, '0.50', '0.5 / sqrt(2.5) = 0.316'),
                ('20', 2, '1.00', '1 / sqrt(4) = 0.500'),
                ('80', 3, '4.00', '0 / sqrt(8) = 0'),
            ],
            nums=(0, 1, 2),
            strong=(1,),
            caption='Illustrative first three arrivals. The second has the strongest excess so far. A later concentration of carriers can change the peak. This statistic is a feature, without a p-value interpretation.',
        ),
        sub(
            'The full census contains 12 evidence channels',
            'Four channels record any exposure, known sign, active and weak. Five distinguish C/P active, C/P weak, W active, W weak and B exposure. Three supply controls with reassigned active, weak or exposure records. Reassignment preserves selected counts while changing their association with chemistry.',
        ),
        table(
            [17, 83],
            ['Fields', 'Per target and evidence channel'],
            [
                ('1', 'Log of one plus the total carrier count.'),
                (
                    '3 + 3',
                    'Log ranks and similarities of the first three carriers. Missing ranks use M + 1 before taking logs.',
                ),
                ('3', 'Peak positive excess, log of one plus the peak count and log depth.'),
                ('1', 'Log of one plus the number found within the nearest one per cent.'),
            ],
        ),
        mathbox(
            '2,117 × 12 × 11 = 279,444 cells per query before feature selection',
            caption='The worker stores the census at half precision, then expands selected fields for the learned models.',
        ),
        label='Stage 2   /   Worked neighbourhood feature',
    )


def local_sketch(c, w, h):
    for i, (x, s1, s2, s3) in enumerate([(102, 'Q', '0.80', '0.65'), (392, 'Q', '0.80', '0.65')]):
        cx = x
        line(c, cx - 65, 98, cx, 23, JADE, 1.8)
        line(c, cx + 65, 98, cx, 23, JADE, 1.4)
        line(c, cx - 65, 98, cx + 65, 98, GREY, 3 if i else 0.8, (3, 2) if i == 0 else ())
        for xx, y, name in [(cx, 23, 'Q'), (cx - 65, 98, 'L1'), (cx + 65, 98, 'L2')]:
            circ(c, xx, y, 14.9, FOREST if name == 'Q' else JADE)
            text(c, xx, y + 4.1, name, B, 11.5, WHITE, 'center')
        text(c, cx - 47, 56, s2, R, 11.3, GREY, 'center')
        text(c, cx + 47, 56, s3, R, 11.3, GREY, 'center')
        text(c, cx, 89, '0.60' if not i else '0.82', B, 11.8, FOREST, 'center')
        text(c, cx, 133, 'Less redundant support' if not i else 'More redundant support', B, 12.1, FOREST, 'center')
    line(c, w / 2, 5, w / 2, h - 4, SILVER)


def conditional():
    return page(
        3,
        'Do two similar ligands count twice?',
        'The nearest matches tell us how similar each ligand is to the query. A second calculation asks how similar those ligands are to one another.',
        'P20 · admission/DUAL.md, dual20.py · Carrier   /   admission/dual20.cpp · apply20',
        figure(
            139,
            local_sketch,
            'Schematic. Query similarities are held fixed. When the reference ligands are very similar to each other, they provide less independent information about the query.',
        ),
        sub(
            'Build a small system for each protein',
            'Take up to 12 of its closest historical profiles from the chemical order. Recalculate unrounded similarities. Apply the kernel below to query-to-ligand similarities to form a vector c and to ligand-to-ligand similarities to form a square matrix G. Set the diagonal of G to one.',
        ),
        mathbox(
            'g(s) = 0.55s² + 0.45s⁵',
            '(G + 0.12 I) a = c',
            'active support = Σ aⱼ over active carriers',
            'weak support   = Σ aⱼ over weak carriers',
            title='Conditional ligand weights a',
            caption='I is an identity matrix. The diagonal addition, called a ridge, limits unstable coefficients when two carriers are nearly redundant. The compiled solver uses a Cholesky factorisation.',
        ),
        sub(
            'Why the output is useful',
            'The model receives separate sums by role, an estimate of how much of the query the neighbourhood explains, total absolute influence, first-carrier influence and squared coefficient norm. Coefficients can be negative when a record largely duplicates stronger evidence.',
        ),
        note(
            'Two kernels serve different purposes',
            'This calculation solves a small system anew for each protein and query. Chapter 4 describes a different kernel fitted in advance across thousands of development molecules.',
        ),
        label='Stage 2   /   Local chemical conditioning',
    )


def solve():
    return page(
        3,
        'Work through a two-ligand solve',
        'Take the left triangle on the previous page. Suppose L1 has an active record and L2 a weak one for the same target. These values are illustrative.',
        'P20 · admission/dual20.cpp · exact20, kernel20, apply20   /   admission/dual_train20.py · design',
        mathbox(
            'c₁ = 0.55 × 0.80² + 0.45 × 0.80⁵ = 0.499456',
            'c₂ = 0.55 × 0.65² + 0.45 × 0.65⁵ = 0.284588',
            'b   = 0.55 × 0.60² + 0.45 × 0.60⁵ = 0.232992',
            title='1   Transform the three similarities',
        ),
        mathbox(
            '1.12 a₁ + 0.232992 a₂ = 0.499456',
            '0.232992 a₁ + 1.12 a₂ = 0.284588',
            'determinant = 1.12² − 0.232992² = 1.200115',
            title='2   Add the ridge to each diagonal entry',
        ),
        mathbox(
            'a₁ = (1.12 × 0.499456 − 0.232992 × 0.284588) / 1.200115',
            '     = 0.410864',
            'a₂ = (1.12 × 0.284588 − 0.232992 × 0.499456) / 1.200115',
            '     = 0.168625',
            title='3   Eliminate the other unknown in each equation',
        ),
        table(
            [34, 30, 36],
            ['Feature', 'Calculation', 'Result'],
            [
                ('Active support', 'a1', '0.410864'),
                ('Weak support', 'a2', '0.168625'),
                ('Active minus weak', 'a1 minus a2', '0.242239'),
                ('Reconstruction', 'c1 a1 + c2 a2', '0.253197'),
                ('Absolute influence', '|a1| + |a2|', '0.579489'),
            ],
        ),
        note(
            'Interpret the sign',
            'The chemically stronger active neighbour contributes more here. The evidence still includes the measured weak neighbour. A later learner can compare both inputs with broader prevalence and support at related proteins.',
        ),
        label='Stage 2   /   Numerical example',
    )


def biological(c, w, h):
    names = ['Sequence', 'ESM', 'Family', 'Function', 'Pathway']
    weights = [0.32, 0.34, 0.13, 0.13, 0.08]
    offsets = [0, 0.32, 0.66, 0.79, 0.92]
    for s, b, a in zip(names, weights, offsets):
        col = (
            FOREST
            if a == 0
            else JADE
            if a == 0.32
            else '#487359'
            if a == 0.66
            else '#537159'
            if a == 0.79
            else '#42594B'
        )
        rect(c, w * a, 0, w * b - 1, 29, col)
        text(c, w * (a + b * 0.5), 19, f'{int(b * 100)}%', B, 11.2, WHITE, 'center')
        text(c, w * (a + b * 0.5), 43, s, B, 10.7, FOREST, 'center', w * b - 1)
    for x, t in [(w * 0.33, 'Sequence-derived similarity  ·  66%'), (w * 0.83, 'Annotations  ·  34%')]:
        text(c, x, 67, t, B, 11.5, GREY, 'center')
    line(c, 0, 52, w * 0.66 - 4, 52, SILVER)
    line(c, w * 0.66 + 4, 52, w, 52, SILVER)


def relations():
    return page(
        3,
        'How similar are two proteins?',
        'For the established catalogue, the scorer reads five fixed protein relation matrices. Each becomes a 2,117 by 2,117 array in exactly the same target order.',
        'P20 · admission/wave20.py · kernels   /   src/aigis/phase15/biology/_graph.py · protein_views',
        figure(
            73,
            biological,
            'The coloured widths are fixed coefficients in the biological matrix. They describe a calculation. They cannot establish each modality’s effect on accuracy.',
        ),
        table(
            [25, 45, 15, 15],
            ['Relation', 'Information supplied', 'Example', 'Weighted'],
            [
                ('Sequence', 'Primary amino-acid similarity.', '0.80', '0.256'),
                ('ESM', 'Similarity of learned protein language representations.', '0.70', '0.238'),
                ('Family', 'Overlap in domain and family annotations.', '0.50', '0.065'),
                ('Molecular function', 'Common annotated activities.', '0.60', '0.078'),
                ('Pathway', 'Participation in related pathways.', '0.40', '0.032'),
                ('Total', 'Illustrative off-diagonal entry.', '', '0.669'),
            ],
            nums=(2, 3),
            strong=(5,),
        ),
        sub(
            'Why matrix quality matters',
            'A **Gram matrix** lists pairwise inner products or kernel similarities. The code checks symmetry, restores the diagonal to one and examines its smallest eigenvalue. A very negative value would spoil the interpretation as a covariance and could make a linear solve unstable.',
        ),
        mathbox(
            'δ = max(0, 0.00001 − smallest eigenvalue)',
            'H = (H₀ + δ I) / (1 + δ)',
            caption='This keeps the diagonal at one and shrinks off-diagonal similarity if a correction is needed. The 0.669 example assumes no correction.',
        ),
        note(
            'Where structural evidence enters',
            'The five inputs encode sequence, learned sequence context and annotations. The established kernel has no explicit atomic docking calculation or physical-interaction term. Other AIGIS components and earlier studies can use different relations.',
        ),
        label='Stage 3   /   Protein relationships',
    )


def assay():
    return page(
        3,
        'What if two proteins are assayed together?',
        'Protein similarity and assay co-occurrence can both predict a reported target. Separating them exposes a source of apparent biological gains.',
        'P20 · admission/register20.py · history   /   admission/wave20.py · kernels',
        sub(
            'Build an incidence matrix',
            'Rows represent historical profiles and columns represent targets. A profile covering d targets receives weight 1 divided by the square root of d in each qualifying cell. A broad screen then influences a pair less than a narrow panel. The historical record controls d.',
        ),
        table(
            [24, 16, 20, 20, 20],
            ['Profile', 'd', 'P', 'Q', 'Product'],
            [
                ('L1', 2, '0.7071', '0.7071', '0.5000'),
                ('L2', 1, '1.0000', '0', '0'),
                ('L3', 4, '0.5000', '0.5000', '0.2500'),
                ('L4', 1, '0', '1.0000', '0'),
                ('Norms² and dot', '', '1.75', '1.75', '0.7500'),
            ],
            nums=(1, 2, 3, 4),
            caption='Illustrative exposure columns. d includes other targets omitted from the table. Each column’s sum of squared entries is 1.75.',
        ),
        mathbox(
            'cosine = (P · Q) / √[(P · P + 1.25)(Q · Q + 1.25)]',
            '            = 0.75 / √[(1.75 + 1.25)(1.75 + 1.25)] = 0.25',
            title='Shrink small-support coincidences',
        ),
        mathbox(
            'panel = 0.60 × any-report cosine + 0.40 × measured-source cosine',
            '          = 0.60 × 0.25 + 0.40 × 0.15 = 0.21',
            'union = 0.55 × 0.669 + 0.45 × 0.21 = 0.46245',
            caption='The second cosine is illustrative. It uses measured-source coverage without B-only records. The mixture uses the corrected matrices.',
        ),
        note(
            'Separate the controls',
            'Reassigning biological rows and columns together changes which proteins are related. Keeping the panel term unchanged lets us ask whether aligned biology adds information beyond co-measurement.',
        ),
        label='Stage 3   /   Historical relationships',
    )


def donor_selection():
    return page(
        3,
        'Select donors for this molecule',
        'A donor is another protein whose historical ligands provide information about the query. Different queries can therefore use different donors for the same recipient.',
        'P20 · admission/wave20.py · witness, select   /   admission/dual_graph20.py · terms',
        sub(
            'Weight the first three witnesses',
            'For each carrier type, let m be log(1 + support), r the natural log of rank and s its similarity. The worker combines chemical closeness, ordinal position and a prevalence adjustment. A missing witness has zero similarity.',
        ),
        mathbox(
            'z = max[ln(953,394) − m − r, 0]',
            'u = s² (1 + 0.14 z) / (1 + r / 9)',
            'witness score = 2.7 u₁ + 1.3 u₂ + 0.9 u₃',
            title='Later established bank',
        ),
        table(
            [22, 18, 20, 20, 20],
            ['Carrier rank', 's', 'r', 'u', 'Multiplier'],
            [
                (5, '0.80', '1.6094', '0.9281', '2.7'),
                (16, '0.65', '2.7726', '0.4996', '1.3'),
                (24, '0.60', '3.1781', '0.3964', '0.9'),
            ],
            nums=(0, 1, 2, 3, 4),
            caption='Illustration using 1,199 carriers and m = ln(1,200) = 7.0901. The weighted sum is 2.7 × 0.9281 + 1.3 × 0.4996 + 0.9 × 0.3964, or approximately 3.512. The engine uses quantised census fields.',
        ),
        sub(
            'Choose donors without looking at direction',
            'Priority h equals the witness score for all records plus 0.35 times the witness score for known signs. The active or weak direction is irrelevant to this ordering. Sort by decreasing h and retain 25 proteins. For each recipient, drop its own entry if present. Otherwise drop the last one. Exactly 24 other proteins remain.',
        ),
        mathbox(
            'Noise for donor j = 0.12 + 0.45 / (0.12 + hⱼ)',
            'h = 1.98  →  noise = 0.3343        h = 0.88  →  noise = 0.5700',
            caption='Greater support gives a smaller diagonal penalty. A model can still discount near-duplicate proteins through their mutual covariance.',
        ),
        label='Stage 3   /   Donor reliability',
    )


def message(c, w, h):
    yy = h * 0.5
    for y, i in [(24, 1), (h - 24, 2)]:
        label = 'P' if i == 1 else 'Q'
        edge = (267, yy - 5 if i == 1 else yy + 5)
        line(c, 65, y, 65, yy, GREY, 1.3)
        arrow(c, 90, y, *edge, JADE, 2.4 if i == 1 else 1.15, 5.5)
        circ(c, 65, y, 18, JADE)
        text(c, 65, y + 4.4, label, B, 13.4, WHITE, 'center')
        text(c, 117, y - 4 if i == 1 else y + 10, '0.669' if i == 1 else '0.320', B, 11.2, FOREST, 'center')
    text(c, 55, yy + 4, '0.300', R, 10.9, GREY, 'right')
    circ(c, 291, yy, 21, FOREST)
    text(c, 291, yy + 4.3, 'R', B, 14, WHITE, 'center')
    arrow(c, 320, yy, 349, yy)
    for i, (name, val, col) in enumerate([('Active', 0.3683, JADE), ('Weak', 0.1504, WARN)]):
        y = yy - 24 + 28 * i
        rect(c, 355, y, val * 180, 16, col)
        text(c, 430, y + 11, name, B, 11.3, col)
        text(c, w, y + 11, f'{val:.3f}', R, 10.5, GREY, 'right')
    text(c, 290, yy + 40, 'recipient', R, 10.9, GREY, 'center')


def transfer():
    return page(
        3,
        'Compute an incoming biological signal',
        'Use only two donors here to show the algebra. The live model repeats the calculation with 24 donors for every recipient.',
        'P20 · admission/wave20.py · project   /   admission/dual_graph20.py · verify',
        figure(
            111,
            message,
            'Illustration. Edge labels show protein similarity. The two bars are weighted sums of the donors’ local chemical evidence for this query.',
        ),
        mathbox(
            'Solve  (Hᴰᴰ + diag(noise)) v = Hᴰᴿ',
            '1.334286 v₁ + 0.300000 v₂ = 0.669',
            '0.300000 v₁ + 1.570000 v₂ = 0.320',
            title='1   Combine similarity and reliability',
            caption='H is the biological matrix. D indexes donors P and Q. R is the recipient. The diagonal entries use the two noise values calculated previously.',
        ),
        mathbox(
            'd = 1.334286 × 1.570000 − 0.300² = 2.004829',
            'v₁ = (1.57 × 0.669 − 0.300 × 0.320) / d = 0.476016',
            'v₂ = (1.334286 × 0.320 − 0.300 × 0.669) / d = 0.112863',
            title='2   Solve for the influence of each donor',
        ),
        mathbox(
            'Active = 0.476016 × 0.75 + 0.112863 × 0.10 = 0.36830',
            'Weak  = 0.476016 × 0.15 + 0.112863 × 0.70 = 0.15041',
            'Contrast = 0.36830 − 0.15041 = 0.21789',
            title='3   Transfer the active and weak fields separately',
        ),
        note(
            'How the live worker avoids self-support',
            'It inverts one 25 by 25 matrix and uses a Schur complement to remove one donor for each recipient. This algebraic shortcut is equivalent to refitting the 24-donor system. The recipient’s own evidence remains available separately.',
        ),
        label='Stage 3   /   Worked biological transfer',
    )


def families():
    return page(
        3,
        'What the fitted heads learn',
        'A head is a fitted scoring function with a particular target. The established worker combines two families of boosted decision trees before selecting any proteins.',
        'P20 · joint/forecast_service20.py   /   native/carrier_features20.py   /   admission/dual_train20.py',
        sub(
            'Family A gives eight carrier margins',
            'A **margin** is a raw model score before a probability transformation. Four feature sets each supply a list margin and a measured-sign margin. The list fits compete across 2,117 targets. The sign fits compare active with weak observations on recorded pairs alone.',
        ),
        table(
            [23, 14, 63],
            ['Set', 'Width', 'What differs'],
            [
                (
                    'Assigned',
                    82,
                    'All and signed exposure, observed active and weak roles, relative support and contrasts.',
                ),
                ('Permuted', 82, 'The same layout with control assignments of historical signs.'),
                ('Presence', 39, 'All and signed exposure. Its list objective rewards recorded actives.'),
                (
                    'Reports',
                    39,
                    'As for Presence. Its list objective rewards any measured report. The sign margins of these two sets agree.',
                ),
            ],
            nums=(1,),
        ),
        sub(
            'Family B gives six conditional margins',
            'Here the common base contains 75 features, including 44 direct summaries, 20 source-specific values, four witness scores, four gaps to their peaks and three similarity gaps. Eight local-chemistry values give 83 direct inputs. For each protein projection, 17 additional values give 100 inputs.',
        ),
        table(
            [25, 75],
            ['Model', 'Incoming correction'],
            [
                ('Direct', 'None. The model still uses measured historical chemistry.'),
                ('Protein / Scrambled', 'Aligned biological relationships or a reassigned counterpart.'),
                ('Consensus / Relocated', 'Biology plus assay overlap or reassigned biology plus the same overlap.'),
                ('Panel', 'Historical co-measurement alone.'),
            ],
        ),
        note(
            'Why control scores can appear in a live model',
            'Fourteen raw margins enter the placement features, including reassigned controls. A contribution test must rerun a defined contrast. Counting model names cannot establish dependence or causality.',
        ),
        label='Stages 2 and 3   /   Model inventory',
    )


def synthesis(c, w, h):
    def b(x, y, d, t, s, f=FOG):
        rect(c, x, y, d, 45, f)
        text(c, x + d / 2, y + 18, t, B, 12.3, FOREST, 'center', d - 9)
        text(c, x + d / 2, y + 33, s, R, 10.7, GREY, 'center', d - 9)

    b(
        0,
        0,
        w,
        'One authorised molecule and its historical evidence',
        '2,117 target identities fixed throughout the calculation',
        CELADON,
    )
    cols = [0, 174, 348]
    centers = [x + 77.3 for x in cols]
    for x, t, s in zip(
        cols,
        ['Carrier census', 'Local chemistry', 'Protein relations'],
        ['12 channels × 11 fields', 'Up to 12 carriers per target', 'Five views plus assay panel'],
    ):
        b(x, 76, 155, t, s)
        arrow(c, x + 77.5, 45, x + 77.5, 75)
    b(0, 163, 155, 'List and sign models', 'Four sets × two margins')
    b(208, 163, 295, 'Direct and transferred evidence', 'Six conditional margins per target')
    arrow(c, centers[0], 121, centers[0], 162)
    arrow(c, centers[0] + 12, 121, 224, 162)
    arrow(c, centers[1], 121, 274, 162)
    arrow(c, centers[2], 121, 405, 162)
    b(0, 247, w, 'Aligned feature matrix', '2,117 rows × 14 raw margins per molecule', CELADON)
    arrow(c, 77, 208, 77, 246)
    arrow(c, 356, 208, 356, 246)
    arrow(c, w / 2, 292, w / 2, 318)
    b(0, 319, w, 'Nine transformed scores', 'Six nominate the shared set of 96 proteins. All nine inform placement.')


def bridge():
    return page(
        3,
        'One matrix, two kinds of evidence',
        'The calibrated calculation scores the full Established catalogue before narrowing the field. Peers and learned admission can still supply other targets.',
        'P20 · joint/forecast_service20.py · Collect   /   native/tail_score20.py · aligned, probabilities',
        figure(365, synthesis),
        sub(
            'Check the logic before moving on',
            'If the same ligand appears as both active and weak for P in the primary measured bank, does P vanish? No. Exposure remains available even when the direction is unresolved. If Q is biologically close to P, can Q import the query’s own evidence for Q? The recipient is removed from its incoming projection.',
        ),
        note(
            'A second graph arrives later',
            'These calculations connect historical ligands and proteins for a single query. Joint Prediction later connects different supplied molecules. Evidence on a protein graph does not by itself make a prediction Joint.',
        ),
        label='Stage 3   /   Evidence flow',
    )


def sheets():
    return [
        history(),
        ordering(),
        prevalence(),
        conditional(),
        solve(),
        relations(),
        assay(),
        donor_selection(),
        transfer(),
        families(),
        bridge(),
    ]
