"""Experimental established calibration and the matched Phase XXII comparison."""

from layout import (
    CELADON,
    FOG,
    FOREST,
    GREY,
    JADE,
    SILVER,
    B,
    C,
    R,
    arrow,
    circ,
    code,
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


def components(c, w, h):
    def panel(x, y, width, high, label, detail, colour=FOG):
        rect(c, x, y, width, high, colour)
        text(c, x + width / 2, y + 16, label, B, 11.9, FOREST, 'center', width - 12)
        text(c, x + width / 2, y + 30, detail, R, 10.8, GREY, 'center', width - 12)

    panel(
        0,
        0,
        w,
        40,
        'One molecule   /   112 offers from the full kernel',
        'The same 213 inputs enter the original placement model and all five additional fits',
        CELADON,
    )
    for i, (label, detail) in enumerate(
        [
            ('Original', 'margin z'),
            ('Seen', 'S'),
            ('Fraction', 'F'),
            ('Active', 'A'),
            ('Conditional', 'C'),
            ('Weak', 'W'),
        ]
    ):
        xpos = i * 85.1
        mid = xpos + 38.5
        arrow(c, mid, 40, mid, 58)
        panel(xpos, 59, 77, 40, label, detail)
        arrow(c, mid, 99, mid, 117)
    panel(
        0,
        118,
        w,
        40,
        'Combine before averaging roles',
        'Adjust the original score, combine estimates of active evidence and favour a positive measured sign',
        CELADON,
    )
    arrow(c, 120, 158, 120, 177)
    arrow(c, 383, 158, 383, 177)
    panel(0, 178, 240, 40, 'Independent Prediction', 'Compare the new molecular margins')
    panel(263, 178, 240, 40, 'Joint Prediction', 'Send updated mass through adjusted edges')


def agreement():
    return page(
        5,
        'A second reading of the same offers',
        'A candidate with many historical records can seem attractive even if much of its measured history is weak. The optional Agreement model separates those questions.',
        'src/aigis/release/experimental.py   /   Phase XXII archive · native/learn22.py, native/frames22.py',
        figure(219, components),
        table(
            [23, 29, 48],
            ['Head', 'Training target', 'What its estimate reflects'],
            [
                ('Seen   S', '1 for a report', 'The chance of either measured sign.'),
                (
                    'Fraction   F',
                    'Report indicator / N',
                    'Recorded evidence with less weight per candidate when many actives are known.',
                ),
                ('Active   A', '1 for active', 'Recorded activity in the full candidate set.'),
                (
                    'Conditional   C',
                    '1 for active among measured pairs',
                    'The sign given that a report exists. Unmeasured pairs carry zero weight.',
                ),
                ('Weak   W', '1 for weak', 'A measured weak outcome in the candidate set.'),
            ],
            font=11.45,
            pad=4.45,
            caption='N is the number of known actives across the training axis, with a minimum of one. F is a fractional regression target. These models have separate losses and need not add up.',
        ),
        sub(
            'How the model was fitted',
            'Each of four omitted roles has five extra LightGBM fits. Cross-entropy, inherited group weights, learning rate 0.055 and depth at most seven are shared. Conditional has at most 21 leaves per tree. The other four have up to 39. Inference takes the first 165 of 270 boosting rounds.',
        ),
        note(
            'A placement change',
            'The core of 96 and 16 challengers stay intact. A different within-list order can still admit a different tenth protein. Chapter 12 compares this intervention with an additional change to Joint contacts.',
        ),
        label='Stage 4   /   Optional Agreement profile',
    )


def calculation():
    return page(
        5,
        'How Agreement can reverse a decision',
        'Consider two of the same 112 offers in one fitted role. All values here are illustrative. Let L(p) = ln[p / (1 − p)] denote log odds.',
        'src/aigis/release/experimental.py · combine   /   Phase XXII archive · joint/response22.py',
        table(
            [26, 13, 12, 12, 12, 12, 13],
            ['Candidate', 'z', 'S', 'F', 'A', 'C', 'W'],
            [
                ('P', '−0.70', '.80', '.32', '.39', '.45', '.41'),
                ('Q', '−1.15', '.60', '.28', '.50', '.80', '.10'),
            ],
            nums=(1, 2, 3, 4, 5, 6),
            font=11.6,
            caption='P leads on the original raw margin z. Q has a more favourable sign among measured pairs and lower risk of an explicit weak report.',
        ),
        mathbox(
            'X = S × C       Y = F × C       M = (X + Y + A) / 3',
            'D = 0.65 z + 0.35 L(Y) − 1.3 W',
            'New margin = 0.5 D + 0.5 L(M) + 0.21 ln C',
            title='The actual decision rule',
            caption='X factors the chance of a recorded active. Y downweights multiply active queries. M mixes both with the direct estimate. The coefficients are development choices.',
        ),
        table(
            [48, 26, 26],
            ['Intermediate', 'P', 'Q'],
            [
                ('X, Y', '.360, .144', '.480, .224'),
                ('M', '.298000', '.401333'),
                ('L(Y)', '−1.782457', '−1.242506'),
                ('D', '−1.611860', '−1.312377'),
                ('L(M)', '−.856840', '−.399913'),
                ('0.21 ln C', '−.167687', '−.046860'),
                ('New margin', '−1.402037', '−.903005'),
            ],
            nums=(1, 2),
            font=11.25,
            pad=3.9,
            strong=(6,),
        ),
        sub(
            'Why Q now leads',
            'For P, D = 0.65 × (−0.70) + 0.35 × (−1.782457) − 1.3 × 0.41. Q loses less to W and ln C. The final sigmoid values are 0.19749 and 0.28843. Their common normalising denominator preserves that reversal.',
        ),
        note(
            'Numerical details',
            'Each extra margin is converted to float32 before its sigmoid. Log odds bound p to [0.00000001, 0.9999999]. The final natural log uses a floor of 0.00001 for C. This score belongs to retrieval. The separate 2,607-accession response margin cannot affect it.',
        ),
        label='Stage 4   /   Numerical example',
    )


def evidence():
    return page(
        12,
        'Which part of Agreement helps?',
        'The Phase XXII study crosses the new molecular margin in Chapter 5 with the contact adjustment on the previous page. The same later cohort supplies every comparison.',
        'P22 · evidence/response_voting/metrics.tsv, paired.tsv   /   Phase XXII archive · joint/combined22.py',
        table(
            [33, 17, 12, 12, 13, 13],
            ['Model', 'MAP@10', 'A1', 'W1', 'A10', 'W10'],
            [
                ('Independent, base', '.671951', '9,108', '1,370', '14,199', '6,687'),
                ('Independent, new', '.675034', '9,196', '1,339', '14,212', '6,655'),
                ('Joint, base', '.710858', '9,751', '1,577', '14,687', '7,109'),
                ('Joint, gate only', '.712374', '9,783', '1,587', '14,678', '7,116'),
                ('Joint, margin only', '.714947', '9,832', '1,512', '14,734', '7,038'),
                ('Joint, both', '.716624', '9,858', '1,522', '14,748', '7,014'),
            ],
            nums=(1, 2, 3, 4, 5),
            font=11.5,
            pad=4.8,
            strong=(1, 5),
            caption='A and W count measured active and weak returns at one or in ten over 18,323 molecules. MAP uses 14,631 positives. Each Joint library contains the full omitted role.',
        ),
        sub(
            'Trace the message, keeping the gate active',
            'Start at 0.712374. Change only the receiving molecule’s own margin and MAP reaches 0.713056. Change only what its neighbours send and MAP reaches 0.715980. Change both and it reaches 0.716624. Better messages account for much of the gain in this large-library setting.',
        ),
        mathbox(
            'Joint gain = 0.716624 − 0.710858 = 0.005766',
            'Interaction = 0.005766 − 0.001516 − 0.004088 = 0.000162',
            title='Separate two changes   /   rounded MAP values',
            caption='Subtract before rounding the scores. The combined gain is close to the sum of individual gains. This interaction alone cannot establish synergy.',
        ),
        sub(
            'What happened at first place?',
            'Of 1,053 changed leaders, 30 moved from weak to active and six reversed. A further 148 moved from unknown to active and 65 reversed. Net active gain = 30 − 6 + 148 − 65 = 107. Hit@1 increased from 0.66646 to 0.67377.',
        ),
        note(
            'Keep the comparison paired',
            'With the gate already present, adding the new molecular margin gave +0.004250 MAP, paired study range +0.000769 to +0.007731. The same molecules and evidence limits applied on both sides.',
        ),
        label='Phase XXII   /   Agreement experiment',
    )


EFFECTS = [
    ('Independent', 0.003083, 0.000892, 0.005275),
    ('Joint, whole role', 0.005766, 0.002307, 0.009225),
    ('Joint, hash 512', 0.006881, 0.003594, 0.010168),
    ('Joint, hash 96', 0.005536, 0.002721, 0.008352),
    ('Joint, similar 96', 0.006328, 0.002437, 0.010219),
    ('Joint, dispersed 96', 0.005568, 0.003155, 0.007982),
]


def plot(c, w, h):
    base = 136
    span = 282

    def px(amount):
        return base + span * amount / 0.011

    for i in range(6):
        x = px(i * 0.002)
        line(c, x, 22, x, h - 5, SILVER if i else JADE, 0.7 if i else 1.4)
        text(c, x, 12, '0' if not i else f'.{2 * i:03}', R, 10.5, GREY, 'center')
    text(c, 0, 12, 'MAP@10 gain', B, 11.4, FOREST)
    text(c, w, 12, 'Estimate', B, 11.4, FOREST, 'right')
    for i, (label, point, lo, hi) in enumerate(EFFECTS):
        y = 36 + 23 * i
        col = FOREST if not i else JADE
        text(c, 0, y + 4, label, B if not i else R, 11.8, FOREST, limit=base - 10)
        line(c, px(lo), y, px(hi), y, col, 1.6)
        for q in (lo, hi):
            line(c, px(q), y - 4, px(q), y + 4, col, 1.2)
        circ(c, px(point), y, 4.1, col)
        text(c, w, y + 4, f'+{point:.6f}', C, 10.8, col, 'right')


def library_effects():
    return page(
        12,
        'Does the gain survive smaller libraries?',
        'A strong Joint result may depend on a few influential neighbours. Here the same molecules vote within different groups. Compare Agreement with the standard kernel inside each layout.',
        'P22 · evidence/response_voting/metrics.tsv, paired.tsv   /   Later development cohort',
        figure(
            164,
            plot,
            'Points are paired MAP changes on 14,631 positive queries. Bars show 95% study-group intervals. The five Joint layouts reuse the same outcomes. They are sensitivity checks.',
        ),
        table(
            [27, 18, 18, 9, 9, 10, 9],
            ['Layout', 'Base', 'New', 'A1', 'W1', 'A10', 'W10'],
            [
                ('Whole role', '.710858', '.716624', '+107', '−55', '+61', '−95'),
                ('Hash, 512', '.697426', '.704307', '+130', '−56', '+123', '−79'),
                ('Hash, 96', '.684474', '.690010', '+124', '−45', '+83', '−93'),
                ('Similar, 96', '.694323', '.700651', '+140', '−79', '+59', '−128'),
                ('Dispersed, 96', '.683730', '.689298', '+120', '−50', '+80', '−87'),
            ],
            nums=(1, 2, 3, 4, 5, 6),
            font=11.2,
            pad=4.1,
            caption='Base and New are MAP. Other columns are changes in counts over 18,323 eligible molecules. Hash-based grouping ignores similarity. Similar and dispersed change chemical relatedness.',
        ),
        sub(
            'Which gains are precise?',
            'For the whole role the change in active leaders was +5.84 per 1,000 eligible molecules, paired range +1.20 to +10.48. In ten the changes were +3.33 active and −5.18 weak, with ranges −0.95 to +7.60 and −18.71 to +8.34. Counts moved favourably in every layout. Their uncertainty differs.',
        ),
        note(
            'A useful result with a specific scope',
            'The MAP gain persists when peer availability changes. This is a selected, later-period, role-omitted comparison. Reusing outcomes across layouts and choosing the model on development data limit the claim. A fresh installed prediction has different model averaging and no known outcome.',
        ),
        label='Phase XXII   /   Agreement across layouts',
    )


def operational():
    return page(
        9,
        'Change the fitted model, keep the query',
        'The operator can install Agreement for established coverage. The request still specifies the same molecules, context, objective and response choice. Only the fitted scoring procedure changes.',
        'src/aigis/release/experimental.py   /   examples/research/agreement/   /   docs/agreement.md',
        code(
            'aigis-research configure alt.json --home "$ROOT" --established agreement',
            'aigis-research check --installation alt.json',
            'aigis-research predict library.json alt-joint --installation alt.json',
            'aigis-research verify alt-joint --request library.json',
            title='Authorised operator with the full kernel and the additional model assets',
            caption='ROOT denotes the existing private asset parent. In this profile 20 molecular and four contact models add 23,481,724 bytes. Select Agreement or the average as a single operator choice.',
        ),
        table(
            [21, 16, 14, 18, 16, 15],
            ['Profile', 'Protein', 'Rank', 'Retrieval', 'Molecule', 'Ranking'],
            [
                ('Kernel, Ind.', 'Q9Y5N1', '1', '.109874', '.181104', '.181104'),
                ('Agreement, Ind.', 'Q9Y5N1', '1', '.109874', '.154654', '.154654'),
                ('Agreement, Ind.', 'Q15858', '10', '.016332', '.018856', '.018856'),
                ('Kernel, Joint', 'Q15858', '1', '.016332', '.014093', '.212436'),
                ('Agreement, Joint', 'Q15858', '1', '.016332', '.018856', '.222385'),
            ],
            nums=(2, 3, 4, 5),
            strong=(2, 4),
            font=11.2,
            pad=4.1,
            caption='Observed example-01 on the single and library requests, rounded to six decimals. Ind. means Independent. In the kernel single result Q15858 was outside the ten.',
        ),
        sub(
            'Where did the increase come from?',
            'With Agreement, Q15858 starts in the molecular ten. Its retrieval score is unchanged because the upstream protein calculation is the same. Five neighbours still contribute with total weight 0.85. Their implied incoming mass is (0.222385 − 0.15 × 0.018856) / 0.85 ≈ 0.25830.',
        ),
        sub(
            'Check what remains independent',
            'In the Agreement Selective library, O60341 enters at ten with a response margin of −0.830448. Q15858 retains first place and the same +0.271604 response margin as in the kernel example. Response evidence does not choose the ranking.',
        ),
        note(
            'Two checks with different meanings',
            'Thirty requests, including seven kernel controls, and 17 cross-checks passed. A separate omitted-role replay matched 916,150 ordered positions per strategy across 20 role and layout combinations. Each molecule appears in several layouts.',
        ),
        label='Operator comparison   /   Optional Agreement profile',
    )


def tradeoff():
    return page(
        12,
        'Why use 165 boosting rounds?',
        'An extra decision tree can help one use case and hurt another. The research release keeps one Agreement profile across Independent and Joint Prediction.',
        'docs/agreement.md   /   P22 · evidence/response_voting/metrics.tsv   /   Whole omitted role',
        table(
            [29, 17, 17, 18, 19],
            ['Molecular rule', 'Ind. MAP', 'Joint MAP', 'Joint A10', 'Joint W10'],
            [
                ('Fusion, 100 rounds', '.674754', '.715952', '14,706', '7,048'),
                ('Fusion, 165 rounds', '.675034', '.716624', '14,748', '7,014'),
                ('Fusion, 270 rounds', '.673574', '.716814', '14,727', '6,915'),
                ('Alternative mixture', '.674673', '.716930', '14,740', '7,128'),
            ],
            nums=(1, 2, 3, 4),
            strong=(1,),
            font=11.55,
            pad=5.0,
            caption='In each Joint row the conflict discount is active. A10 and W10 count active and weak records in ten. Fusion denotes the margin formula from Chapter 5.',
        ),
        sub(
            'What the longer fit buys',
            'Moving from 165 to 270 rounds improved Joint MAP by about 0.000189 and avoided 99 more weak entries in ten. It also gained 21 active leaders. But it lost 21 active entries in ten, and Independent MAP fell by 0.001461. The preferred model depends on how those outcomes are valued.',
        ),
        sub(
            'Why the largest Joint number is different',
            'The alternative combines 45% of the original margin with 55% of the log odds of the three-way mean M from Chapter 5. It raises Joint MAP by 0.000306 over the installed Agreement option while returning 114 more weak entries and eight fewer active entries in ten.',
        ),
        mathbox(
            'Independent difference = 0.675034 − 0.671951 = +0.003083',
            'Whole-role Joint difference = 0.716624 − 0.710858 = +0.005766',
            title='Quote the version the operator can select',
            caption='Use the matched kernel within each strategy. The 165-round option gave the strongest Independent MAP and the most Joint active returns among these four candidates.',
        ),
        note(
            'What this choice can support',
            'The results justify trying Agreement alongside the guarded kernel under the stated conditions. The selection itself used these development outcomes. An untouched set is still needed to assess how much improvement transfers.',
        ),
        label='Phase XXII   /   Model selection',
    )
